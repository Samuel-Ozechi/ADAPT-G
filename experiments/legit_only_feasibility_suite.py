#!/usr/bin/env python3
"""Single-run feasibility suite for legitimate-only temporal fraud anomaly detection.

This is an experimental screening harness, not a production detector. Labels are
used only to select clean fit/calibration rows in the CLEAN_REFERENCE condition
and to calculate evaluation metrics. An optional unfiltered-fit sensitivity condition trains on all historical rows
without using labels. Event histories are causal:
rows are sorted before features are built, same-timestamp events are scored as a
batch before any of them update entity state, and only past events are used.

Datasets expected under --data-root:
  aml/HI-Small_Trans.csv
  ieee_cis/train_transaction.csv (+ train_identity.csv if present)
  handbook/*.pkl OR --handbook-file <concatenated csv>

Dependencies: numpy, pandas, scikit-learn. PyTorch is NOT required.
"""
from __future__ import annotations
import argparse, json, logging, math, sys
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import OneHotEncoder, RobustScaler

LOG = logging.getLogger("legit_only_suite")


def args_parser():
    p=argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', choices=['aml','handbook','ieee_cis','all'], default='all')
    p.add_argument('--data-root',type=Path,default=Path('experiments/data'))
    p.add_argument('--handbook-file',type=Path)
    p.add_argument('--output-dir',type=Path,default=Path('experiments/results/legit_only_suite'))
    p.add_argument('--train-frac',type=float,default=.60); p.add_argument('--cal-frac',type=float,default=.20)
    p.add_argument('--target-fpr',type=float,default=.001)
    p.add_argument('--fit-mode',choices=['clean','unfiltered'],default='clean',help='clean selects legitimate fit rows using labels; unfiltered fits on all historical rows without labels')
    p.add_argument('--max-train',type=int,default=50000,help='Maximum fit rows per model; 0 = all')
    p.add_argument('--max-test',type=int,default=0,help='Development-only chronological test cap; 0 = all')
    p.add_argument('--trees',type=int,default=200); p.add_argument('--seed',type=int,default=42)
    p.add_argument('--sequence-length',type=int,default=5)
    p.add_argument('--rolling-window',type=int,default=20000)
    p.add_argument('--self-test',action='store_true',help='Run deterministic synthetic checks; no dataset needed')
    p.add_argument('--rerun-completed',action='store_true',help='Rerun datasets that already have result CSVs; without this flag, completed datasets are skipped')
    p.add_argument('--verbose',action='store_true')
    return p.parse_args()


def need(path):
    if not path.exists(): raise FileNotFoundError(f'Missing required path: {path}')

def num(s): return pd.to_numeric(s,errors='coerce').replace([np.inf,-np.inf],np.nan)

def load_data(name,root,handbook_file=None):
    if name=='aml':
        f=root/'aml'/'HI-Small_Trans.csv'; need(f); x=pd.read_csv(f,low_memory=False)
        req=['Timestamp','From Bank','Account','To Bank','Account.1','Amount Paid','Amount Received','Is Laundering']
        miss=[c for c in req if c not in x]
        if miss: raise ValueError(f'AML missing columns: {miss}')
        d=pd.DataFrame({'time':pd.to_datetime(x.Timestamp,errors='coerce'),'y':num(x['Is Laundering']).fillna(0).astype(int),
          'amount':num(x['Amount Paid']).fillna(num(x['Amount Received'])),'entity':x['From Bank'].astype(str)+'|'+x.Account.astype(str),
          'counterparty':x['To Bank'].astype(str)+'|'+x['Account.1'].astype(str),
          'cat_payment':x.get('Payment Format',pd.Series('NA',index=x.index)).astype('string'),
          'cat_currency':x.get('Payment Currency',pd.Series('NA',index=x.index)).astype('string')})
        d['event_id']=np.arange(len(d)); d['dataset']=name
        return d
    if name=='ieee_cis':
        f=root/'ieee_cis'/'train_transaction.csv'; need(f); x=pd.read_csv(f,low_memory=False)
        if not {'TransactionDT','isFraud'}<=set(x): raise ValueError('IEEE file requires TransactionDT and isFraud')
        ident=root/'ieee_cis'/'train_identity.csv'
        if ident.exists(): x=x.merge(pd.read_csv(ident,low_memory=False),on='TransactionID',how='left',validate='one_to_one')
        # Explicit proxy entity only; not a verified customer identifier.
        keys=[c for c in ['card1','addr1','P_emaildomain','DeviceInfo'] if c in x]
        ent=x[keys].astype('string').fillna('NA').agg('|'.join,axis=1) if keys else pd.Series('unknown',index=x.index)
        cols=[c for c in ['TransactionAmt','dist1','dist2','C1','C2','C5','C6','C7','C8','C9','C10','C11','C12','C13','C14','D1','D2','D3','D4','D5'] if c in x]
        d=pd.DataFrame({'time':num(x.TransactionDT),'y':num(x.isFraud).fillna(0).astype(int),'amount':num(x.get('TransactionAmt')),'entity':ent,'event_id':x.get('TransactionID',pd.Series(np.arange(len(x))))})
        for c in cols: d['f_'+c]=num(x[c])
        for c in ['ProductCD','card4','card6','DeviceType']:
            if c in x: d['c_'+c]=x[c].astype('string')
        d['dataset']=name; return d
    if name=='handbook':
        if handbook_file:
            need(handbook_file); x=pd.read_csv(handbook_file,low_memory=False)
        else:
            folder=root/'handbook'; need(folder); files=sorted(folder.rglob('*.pkl'))
            if not files: raise FileNotFoundError(f'No .pkl files in {folder}; pass --handbook-file')
            x=pd.concat([pd.read_pickle(f) for f in files],ignore_index=True)
        req=['TX_DATETIME','CUSTOMER_ID','TERMINAL_ID','TX_AMOUNT','TX_FRAUD']
        miss=[c for c in req if c not in x]
        if miss: raise ValueError(f'Handbook missing columns: {miss}')
        d=pd.DataFrame({'time':pd.to_datetime(x.TX_DATETIME,errors='coerce'),'y':num(x.TX_FRAUD).fillna(0).astype(int),
          'amount':num(x.TX_AMOUNT),'entity':x.CUSTOMER_ID.astype(str),'counterparty':x.TERMINAL_ID.astype(str),
          'event_id':x.get('TRANSACTION_ID',pd.Series(np.arange(len(x))))})
        # Scenario labels deliberately excluded from model inputs.
        d['dataset']=name; return d
    raise ValueError(name)


def causal_features(d):
    """Past-only entity/counterparty/edge histories. Equal-time rows see same prior state."""
    d=d.sort_values(['time','event_id'],kind='mergesort').reset_index(drop=True).copy()
    n=len(d); out={k:np.full(n,np.nan,dtype=float) for k in ['entity_count','entity_mean','entity_std','entity_gap','cp_count','edge_count']}
    states={}; cpstates={}; edges={}; last_global=None
    # Process timestamp groups atomically to prevent within-timestamp leakage.
    for _,idxs in d.groupby('time',sort=False).groups.items():
        idxs=list(idxs); batch=[]
        for i in idxs:
            t=d.at[i,'time']; e=str(d.at[i,'entity']); a=d.at[i,'amount']; c=str(d.at[i,'counterparty']) if 'counterparty' in d else 'NA'
            s=states.get(e,[]); cs=cpstates.get(c,[]); es=edges.get((e,c),[])
            out['entity_count'][i]=len(s); out['entity_mean'][i]=float(np.mean([z[1] for z in s])) if s else np.nan
            out['entity_std'][i]=float(np.std([z[1] for z in s])) if len(s)>1 else np.nan
            out['entity_gap'][i]=float((t-s[-1][0]).total_seconds()) if s and hasattr(t,'to_pydatetime') else (float(t-s[-1][0]) if s else np.nan)
            out['cp_count'][i]=len(cs); out['edge_count'][i]=len(es)
            batch.append((e,c,t,float(a) if pd.notna(a) else np.nan))
        for e,c,t,a in batch:
            states.setdefault(e,[]).append((t,a)); cpstates.setdefault(c,[]).append((t,a)); edges.setdefault((e,c),[]).append((t,a))
    for k,v in out.items(): d['h_'+k]=v
    return d


def split_time(d,tf,cf):
    if tf<=0 or cf<=0 or tf+cf>=1: raise ValueError('train-frac + cal-frac must be below 1')
    # Split on unique timestamps so a timestamp never straddles partitions.
    times=np.array(sorted(d.time.dropna().unique()))
    if len(times)<10: raise ValueError('Too few unique timestamps for chronological split')
    a=times[max(1,min(len(times)-2,int(len(times)*tf)))]
    b=times[max(2,min(len(times)-1,int(len(times)*(tf+cf))))]
    return d[d.time<a].copy(),d[(d.time>=a)&(d.time<b)].copy(),d[d.time>=b].copy()


def feature_matrix(train,cal,test,cols):
    # Fit imputation/scaling/categories on fit data only; compact OHE avoids arbitrary column truncation.
    numcols=[c for c in cols if c=='amount' or c.startswith(('f_','h_'))]
    catcols=[c for c in cols if c.startswith('c_') or c.startswith('cat_')]

    def clean_categories(frame):
        if not catcols:
            return frame
        clean=frame.copy()
        for c in catcols:
            clean[c]=clean[c].astype('string').fillna('NA').astype(str)
        return clean

    def prep_fit(frame):
        mats=[]; state={}
        if numcols:
            imp=SimpleImputer(strategy='median',add_indicator=True); sc=RobustScaler(quantile_range=(5,95))
            z=imp.fit_transform(frame[numcols]); z=sc.fit_transform(z); state.update(imp=imp,sc=sc); mats.append(z)
        if catcols:
            impc=SimpleImputer(strategy='most_frequent')
            try: enc=OneHotEncoder(handle_unknown='ignore',min_frequency=20,max_categories=30,sparse_output=False)
            except TypeError: enc=OneHotEncoder(handle_unknown='ignore',min_frequency=20,max_categories=30,sparse=False)
            z=impc.fit_transform(clean_categories(frame)[catcols]); z=enc.fit_transform(z); state.update(impc=impc,enc=enc); mats.append(z)
        return np.concatenate(mats,axis=1).astype('float32'),state
    def transform(frame,state):
        mats=[]
        if numcols: mats.append(state['sc'].transform(state['imp'].transform(frame[numcols])))
        if catcols: mats.append(state['enc'].transform(state['impc'].transform(clean_categories(frame)[catcols])))
        return np.concatenate(mats,axis=1).astype('float32')
    xtr,state=prep_fit(train); return xtr,transform(cal,state),transform(test,state)


def cap_rows(x,limit,seed):
    if limit and len(x)>limit:
        rng=np.random.default_rng(seed); ix=np.sort(rng.choice(len(x),limit,replace=False)); return x[ix]
    return x


def fit_ae(xtr,xv,seed,denoise=False):
    rng=np.random.default_rng(seed); target=xtr
    inp=xtr
    if denoise:
        noise=rng.normal(0,.10,size=xtr.shape).astype('float32'); inp=np.vstack([xtr,xtr+noise]); target=np.vstack([xtr,xtr])
    m=MLPRegressor(hidden_layer_sizes=(64,24,64),activation='relu',solver='adam',alpha=1e-4,batch_size=256,
      learning_rate_init=1e-3,max_iter=100,early_stopping=True,validation_fraction=.1,n_iter_no_change=10,random_state=seed)
    m.fit(inp,target)
    rec=m.predict(xv); recon=np.mean((xv-rec)**2,axis=1)
    # Extract the 24-dimensional bottleneck representation from the fitted MLP.
    z=xv.copy()
    for j in range(2): z=np.maximum(0,z@m.coefs_[j]+m.intercepts_[j])
    ztr=xtr.copy()
    for j in range(2): ztr=np.maximum(0,ztr@m.coefs_[j]+m.intercepts_[j])
    return recon,ztr,z


def mahal_score(ztr,zv):
    mu=ztr.mean(axis=0); cov=np.cov(ztr,rowvar=False); cov=np.atleast_2d(cov)
    cov+=np.eye(cov.shape[0])*1e-4
    inv=np.linalg.pinv(cov); delta=zv-mu
    return np.einsum('ij,jk,ik->i',delta,inv,delta)


def if_score(xtr,xv,trees,seed):
    m=IsolationForest(n_estimators=trees,contamination='auto',n_jobs=-1,random_state=seed,max_samples='auto')
    m.fit(xtr); return -m.score_samples(xv)


def sequence_frame(d,k):
    """Order-sensitive last-k amount and interarrival history per entity; no current/future event."""
    d=d.sort_values(['time','event_id'],kind='mergesort').reset_index(drop=True).copy()
    seq=np.zeros((len(d),2*k),dtype='float32'); state={}
    for _,ixs in d.groupby('time',sort=False).groups.items():
        batch=[]
        for i in list(ixs):
            e=str(d.at[i,'entity']); t=d.at[i,'time']; a=d.at[i,'amount']; hist=state.get(e,[])
            vals=[]
            for j in range(k):
                if len(hist)>j:
                    ht,ha=hist[-1-j]
                    gap=(t-ht).total_seconds() if hasattr(t,'to_pydatetime') else float(t-ht)
                    vals.extend([math.log1p(max(0,ha)) if np.isfinite(ha) else 0.,
                      math.log1p(max(0,float(gap)))])
                else:
                    vals.extend([0.,0.])
            seq[i]=vals; batch.append((e,t,float(a) if pd.notna(a) else np.nan))
        for e,t,a in batch: state.setdefault(e,[]).append((t,a))
    return seq


def seq_predict_score(xtr, ytr, xeval, yeval, seed):
    # Normal-only predictor of current log amount from preceding ordered events.
    m=MLPRegressor(hidden_layer_sizes=(32,16),max_iter=100,early_stopping=True,validation_fraction=.1,
      n_iter_no_change=10,random_state=seed,alpha=1e-3,learning_rate_init=5e-4)
    target=np.log1p(np.maximum(0,ytr)).reshape(-1)
    m.fit(xtr,target); pred=m.predict(xeval).reshape(-1)
    return np.abs(np.log1p(np.maximum(0,yeval))-pred)


def qthreshold(s,fpr):
    if not 0<fpr<1: raise ValueError('target-fpr must be between 0 and 1')
    return float(np.quantile(np.asarray(s),1-fpr,method='higher'))


def metrics(name,y,s,threshold,cal_fpr=None):
    y=np.asarray(y,dtype=int); s=np.asarray(s,dtype=float); pred=s>threshold
    neg=y==0; pos=y==1; fp=int(np.sum(pred&neg)); tp=int(np.sum(pred&pos)); tn=int(np.sum(~pred&neg)); fn=int(np.sum(~pred&pos))
    return {'model':name,'n_test':len(y),'fraud':int(y.sum()),'prevalence':float(y.mean()),'threshold':float(threshold),
      'calibration_fpr':cal_fpr,'test_fpr':fp/max(1,fp+tn),'recall':tp/max(1,tp+fn),'precision':tp/max(1,tp+fp),
      'alerts_per_10000':10000*(tp+fp)/max(1,len(y)),'auprc':float(average_precision_score(y,s)) if len(np.unique(y))>1 else None,
      'auroc':float(roc_auc_score(y,s)) if len(np.unique(y))>1 else None,'tp':tp,'fp':fp,'tn':tn,'fn':fn}


def rolling_threshold_scores(cal_scores,test_scores,target_fpr,window):
    # Unlabelled rolling threshold: each test score is scored against past calibration/test scores.
    # Scores are appended only after scoring; fraud contamination is intentionally possible.
    hist=list(np.asarray(cal_scores,dtype=float)); out=np.zeros(len(test_scores)); thresholds=np.zeros(len(test_scores))
    for i,s in enumerate(test_scores):
        ref=np.asarray(hist[-window:] if window and len(hist)>window else hist,dtype=float)
        th=qthreshold(ref,target_fpr); thresholds[i]=th; out[i]=s
        hist.append(float(s))
    return out,thresholds


def run_dataset(name,args):
    LOG.info('Loading %s',name); d=load_data(name,args.data_root,args.handbook_file)
    d=d.dropna(subset=['time']).copy(); d['y']=d.y.astype(int)
    if not set(d.y.unique()).issubset({0,1}): raise ValueError('Labels must be binary 0/1')
    d=causal_features(d); train,cal,test=split_time(d,args.train_frac,args.cal_frac)
    if args.max_test and len(test)>args.max_test: test=test.iloc[:args.max_test].copy()
    clean_train=train[train.y==0].copy(); clean_cal=cal[cal.y==0].copy()
    if min(len(clean_train),len(clean_cal),len(test))<100: raise ValueError('Insufficient rows after split/filtering')
    # Main condition: label-curated legitimate-only fit and calibration.
    fit=clean_train if args.fit_mode=='clean' else train.copy()
    if args.max_train and len(fit)>args.max_train: fit=fit.sample(args.max_train,random_state=args.seed).sort_values(['time','event_id'])
    cols=[c for c in d.columns if c=='amount' or c.startswith(('f_','c_','cat_','h_'))]
    event_cols=[c for c in cols if not c.startswith('h_')]
    xtr,xc,xt=feature_matrix(fit,clean_cal,test,cols)
    xtr_event,xc_event,xt_event=feature_matrix(fit,clean_cal,test,event_cols)
    xtr=cap_rows(xtr,args.max_train,args.seed)
    rows=[]; score_cache={}
    # Event/tabular baselines and representation models.
    s_cal=if_score(xtr_event,xc_event,args.trees,args.seed); s_test=if_score(xtr_event,xt_event,args.trees,args.seed)
    score_cache['isolation_forest_event_only']=(s_cal,s_test)
    s_cal=if_score(xtr,xc,args.trees,args.seed); s_test=if_score(xtr,xt,args.trees,args.seed)
    score_cache['isolation_forest_event_plus_causal_history']=(s_cal,s_test)
    for denoise,label in [(False,'standard_ae'),(True,'denoising_ae')]:
        # The same fitted AE must score calibration and test. Fit once on stacked evaluation rows.
        # Refit deterministically to avoid any test-label access; test features are inference-only.
        model=MLPRegressor(hidden_layer_sizes=(64,24,64),activation='relu',solver='adam',alpha=1e-4,batch_size=256,
          learning_rate_init=1e-3,max_iter=100,early_stopping=True,validation_fraction=.1,n_iter_no_change=10,random_state=args.seed)
        if denoise:
            rng=np.random.default_rng(args.seed); model.fit(np.vstack([xtr,xtr+rng.normal(0,.1,xtr.shape)]),np.vstack([xtr,xtr]))
        else: model.fit(xtr,xtr)
        def ae_scores(x):
            pred=model.predict(x); rec=np.mean((x-pred)**2,axis=1); z=x.copy()
            for j in range(2): z=np.maximum(0,z@model.coefs_[j]+model.intercepts_[j])
            return rec,z
        rc,zc=ae_scores(xc); rt,zt=ae_scores(xt); zfit=xtr.copy()
        for j in range(2): zfit=np.maximum(0,zfit@model.coefs_[j]+model.intercepts_[j])
        score_cache[label+'_reconstruction']=(rc,rt)
        score_cache[label+'_latent_mahalanobis']=(mahal_score(zfit,zc),mahal_score(zfit,zt))
    # PCA + Mahalanobis control.
    ncomp=max(1,min(24,xtr.shape[1],len(xtr)-1)); pca=PCA(n_components=ncomp,random_state=args.seed)
    pfit=pca.fit_transform(xtr); pc=pca.transform(xc); pt=pca.transform(xt)
    score_cache['pca_latent_mahalanobis']=(mahal_score(pfit,pc),mahal_score(pfit,pt))
    # Ordered entity sequence predictor; compare with order-insensitive sorted-history control.
    seq=sequence_frame(d,args.sequence_length); # align by reset chronological ordering used in causal_features
    # d and sequence_frame both stable-sort; indices correspond.
    ix_train=train.index.to_numpy(); ix_cal=clean_cal.index.to_numpy(); ix_test=test.index.to_numpy()
    # Reindex via event_id for safety.
    seqmap={eid:i for i,eid in enumerate(d.event_id)}; pos=lambda fr: np.array([seqmap[e] for e in fr.event_id])
    st=seq[pos(fit)]; sc=seq[pos(clean_cal)]; sx=seq[pos(test)]
    yfit=fit.amount.fillna(0).to_numpy(); yc=clean_cal.amount.fillna(0).to_numpy(); yt=test.amount.fillna(0).to_numpy()
    seq_cal=seq_predict_score(st,yfit,sc,yc,args.seed); seq_test=seq_predict_score(st,yfit,sx,yt,args.seed)
    score_cache['ordered_sequence_predictor']=(seq_cal,seq_test)
    # Same history content with lag positions sorted independently per feature: removes event order.
    def unordered(a):
        z=a.copy().reshape(len(a),args.sequence_length,2); z.sort(axis=1); return z.reshape(len(a),-1)
    un_cal=seq_predict_score(unordered(st),yfit,unordered(sc),yc,args.seed)
    un_test=seq_predict_score(unordered(st),yfit,unordered(sx),yt,args.seed)
    score_cache['unordered_history_predictor']=(un_cal,un_test)
    # AML-only edge-history graph feature baseline. It is engineered graph history, NOT a GNN.
    if name=='aml':
        gcols=['h_entity_count','h_entity_mean','h_entity_std','h_entity_gap','h_cp_count','h_edge_count']
        gxtr,gxc,gxt=feature_matrix(fit,clean_cal,test,gcols)
        score_cache['aml_graph_history_iforest']=(if_score(gxtr,gxc,args.trees,args.seed),if_score(gxtr,gxt,args.trees,args.seed))
    y=test.y.to_numpy(dtype=int)
    for nm,(cs,ts) in score_cache.items():
        th=qthreshold(cs,args.target_fpr); rows.append(metrics(nm,y,ts,th,float(np.mean(cs>th))))
        # Adaptive rolling threshold; metric uses per-event threshold, not a single global cut.
        _,ths=rolling_threshold_scores(cs,ts,args.target_fpr,args.rolling_window)
        pred=ts>ths; neg=y==0; pos=y==1; fp=int(np.sum(pred&neg)); tp=int(np.sum(pred&pos)); tn=int(np.sum(~pred&neg)); fn=int(np.sum(~pred&pos))
        rows.append({'model':nm+'_rolling_unlabelled_calibration','n_test':len(y),'fraud':int(y.sum()),'prevalence':float(y.mean()),
          'threshold':'per-event rolling','calibration_fpr':None,'test_fpr':fp/max(1,fp+tn),'recall':tp/max(1,tp+fn),
          'precision':tp/max(1,tp+fp),'alerts_per_10000':10000*(tp+fp)/max(1,len(y)),
          'auprc':float(average_precision_score(y,ts)) if len(np.unique(y))>1 else None,
          'auroc':float(roc_auc_score(y,ts)) if len(np.unique(y))>1 else None,'tp':tp,'fp':fp,'tn':tn,'fn':fn})
    for r in rows:
        r.update(dataset=name,train_rows=len(train),fit_rows=len(fit),calibration_rows=len(cal),clean_cal_rows=len(clean_cal),
          test_start=str(test.time.min()),test_end=str(test.time.max()),fit_condition=('label_curated_legitimate_only' if args.fit_mode=='clean' else 'unfiltered_historical_fit'),
          note='IEEE entity is a proxy; sequence model predicts amount from past entity events; graph model is engineered history, not GNN; calibration remains clean-label selected')
    return rows


def append_unique_csv(path, rows):
    """Append unique result rows to a dataset CSV without discarding prior runs."""
    incoming=pd.DataFrame(rows)
    if incoming.empty:
        return pd.DataFrame()
    existing=pd.read_csv(path) if path.exists() and path.stat().st_size else pd.DataFrame()
    combined=pd.concat([existing,incoming],ignore_index=True) if not existing.empty else incoming.copy()
    combined=combined.drop_duplicates(ignore_index=True)
    path.parent.mkdir(parents=True,exist_ok=True)
    combined.to_csv(path,index=False)
    return combined


def read_existing_combined(path):
    csv_path=path/'combined_results.csv'
    if csv_path.exists() and csv_path.stat().st_size:
        return pd.read_csv(csv_path)
    json_path=path/'combined_results.json'
    if json_path.exists() and json_path.stat().st_size:
        try:
            return pd.DataFrame(json.loads(json_path.read_text(encoding='utf-8')))
        except json.JSONDecodeError:
            pass
    return pd.DataFrame()


def read_existing_failures(path):
    failures_path=path/'failures.json'
    if not failures_path.exists() or not failures_path.stat().st_size:
        return {}
    try:
        items=json.loads(failures_path.read_text(encoding='utf-8'))
        return {item['dataset']:item for item in items}
    except (json.JSONDecodeError, KeyError, TypeError):
        return {}


def self_test():
    # Deterministic checks for timestamp batching, causal histories, split boundaries,
    # score threshold direction, rolling calibration, and end-to-end model execution.
    d=pd.DataFrame({'time':pd.to_datetime(['2024-01-01','2024-01-01','2024-01-02','2024-01-03']),
      'event_id':[1,2,3,4],'entity':['a','a','a','b'],'counterparty':['x','x','x','y'],
      'amount':[10.,20.,30.,5.],'y':[0,0,0,0]})
    f=causal_features(d)
    assert f.loc[0,'h_entity_count']==0 and f.loc[1,'h_entity_count']==0 and f.loc[2,'h_entity_count']==2
    many=pd.DataFrame({'time':pd.date_range('2024-01-01',periods=20,freq='D'),'event_id':np.arange(20),'entity':['a']*20,'counterparty':['x']*20,'amount':np.arange(20,dtype=float),'y':np.zeros(20,dtype=int)})
    tr,ca,te=split_time(many,.6,.2)
    assert tr.time.max()<ca.time.min() and ca.time.max()<te.time.min()
    assert qthreshold(np.arange(1000),.01)>=989
    vals,ths=rolling_threshold_scores(np.arange(100,dtype=float),np.array([101.,102.]),.05,50)
    assert len(vals)==2 and len(ths)==2 and np.all(np.isfinite(ths))
    rng=np.random.default_rng(4); x=rng.normal(size=(300,8)).astype('float32')
    rc,ztr,zc=fit_ae(x[:200],x[200:],4,False); assert len(rc)==100 and zc.shape[1]==24
    assert np.all(np.isfinite(mahal_score(ztr,zc)))
    print('SELF-TEST PASSED: causal timestamp batching, temporal split, thresholding, rolling calibration, AE and latent scoring.')


def main():
    a=args_parser(); logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    if a.self_test: self_test(); return
    a.output_dir.mkdir(parents=True,exist_ok=True)
    names=['aml','handbook','ieee_cis'] if a.dataset=='all' else [a.dataset]
    combined=read_existing_combined(a.output_dir)
    failures=read_existing_failures(a.output_dir)

    for name in names:
        dataset_csv=a.output_dir/f'{name}_results.csv'
        completed=dataset_csv.exists() and dataset_csv.stat().st_size>0

        if completed and not a.rerun_completed:
            existing=pd.read_csv(dataset_csv)
            combined=pd.concat([combined,existing],ignore_index=True).drop_duplicates(ignore_index=True)
            failures.pop(name,None)
            LOG.info('Skipping %s: completed results found at %s',name,dataset_csv)
            continue

        try:
            rr=run_dataset(name,a)
            append_unique_csv(dataset_csv,rr)
            combined=pd.concat([combined,pd.DataFrame(rr)],ignore_index=True).drop_duplicates(ignore_index=True)
            failures.pop(name,None)
            LOG.info('%s complete: %d model/calibration rows',name,len(rr))
        except Exception as e:
            LOG.exception('%s failed',name)
            failures[name]={'dataset':name,'error':str(e)}
            if a.dataset!='all': raise

    if not combined.empty:
        combined.to_csv(a.output_dir/'combined_results.csv',index=False)
        (a.output_dir/'combined_results.json').write_text(json.dumps(combined.to_dict(orient='records'),indent=2,default=str),encoding='utf-8')

    failures_list=list(failures.values())
    (a.output_dir/'failures.json').write_text(json.dumps(failures_list,indent=2,default=str),encoding='utf-8')
    if failures_list: LOG.warning('Completed with dataset failures: %s',failures_list)
    LOG.info('Results: %s',a.output_dir.resolve())

if __name__=='__main__': main()
