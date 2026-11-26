"""Download the shared IEEE-CIS CSVs and precomputed cache from Google Drive."""
from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

import gdown

FILES = (
    "train_transaction.csv",
    "train_identity.csv",
    "test_transaction.csv",
    "test_identity.csv",
)
DRIVE_FOLDER_URL = (
    "https://drive.google.com/drive/folders/"
    "1YT3_HhW66pF51OwKlikQiswseV7Y_e1n?usp=sharing"
)
CACHE_FOLDER_URL = (
    "https://drive.google.com/drive/folders/"
    "1i6zkWA1Iy2fST-4AMAGMKqdl14paI-7e?usp=sharing"
)
CACHE_FILES = (
    "cache_meta.json",
    "train/meta.json",
    "train/sequences.npz",
    "train/snapshots.pkl",
    "train/ids.npy",
    "train/y.npy",
    "train/dt.npy",
    "val/meta.json",
    "val/sequences.npz",
    "val/snapshots.pkl",
    "val/ids.npy",
    "val/y.npy",
    "val/dt.npy",
    "test/meta.json",
    "test/sequences.npz",
    "test/snapshots.pkl",
    "test/ids.npy",
    "test/y.npy",
    "test/dt.npy",
)
LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"
REPO_ROOT = Path(__file__).resolve().parents[2]


def _needs_download(path: Path, *, force: bool) -> bool:
    if force or not path.is_file() or path.stat().st_size == 0:
        return True
    with path.open("rb") as file:
        return file.read(len(LFS_POINTER_PREFIX)).startswith(LFS_POINTER_PREFIX)


def _download_folder(url: str, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    gdown.download_folder(
        url=url,
        output=str(output_dir),
        quiet=False,
        use_cookies=False,
    )


def download_csvs(output_dir: Path, *, force: bool = False) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    targets = tuple(
        name for name in FILES if _needs_download(output_dir / name, force=force)
    )
    if not targets:
        print(f"All IEEE-CIS CSVs already exist in {output_dir.resolve()} (use --force to replace).")
        return

    with tempfile.TemporaryDirectory(prefix="adapt-g-ieee-cis-") as temp_dir:
        download_dir = Path(temp_dir) / "drive-download"
        _download_folder(DRIVE_FOLDER_URL, download_dir)

        members_by_name: dict[str, list[Path]] = {name: [] for name in FILES}
        for path in download_dir.rglob("*"):
            if path.is_file() and path.name in members_by_name:
                members_by_name[path.name].append(path)

        missing = [name for name, paths in members_by_name.items() if len(paths) != 1]
        if missing:
            raise RuntimeError(
                "The shared Google Drive folder must contain exactly one copy "
                "of each required CSV; missing or duplicated: "
                f"{', '.join(missing)}. Check the folder's link-sharing access."
            )

        for name in targets:
            shutil.copy2(members_by_name[name][0], output_dir / name)

    print(f"Downloaded {', '.join(targets)} to {output_dir.resolve()}")


def download_cache(cache_dir: Path, *, force: bool = False) -> None:
    targets = tuple(
        name for name in CACHE_FILES
        if _needs_download(cache_dir / name, force=force)
    )
    if not targets:
        print(f"All cached folds already exist in {cache_dir.resolve()} (use --force to replace).")
        return

    with tempfile.TemporaryDirectory(prefix="adapt-g-cache-") as temp_dir:
        download_dir = Path(temp_dir) / "drive-download"
        _download_folder(CACHE_FOLDER_URL, download_dir)

        manifests = list(download_dir.rglob("cache_meta.json"))
        roots = [path.parent for path in manifests]
        if len(roots) != 1:
            raise RuntimeError(
                "The shared cache Google Drive folder must contain exactly one "
                "cache_meta.json. Check the folder's link-sharing access and contents."
            )

        source_root = roots[0]
        missing = [name for name in CACHE_FILES if not (source_root / name).is_file()]
        if missing:
            raise RuntimeError(
                "The shared cache folder is missing required files: "
                f"{', '.join(missing)}. Check the folder's contents."
            )

        for name in targets:
            destination = cache_dir / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source_root / name, destination)

    print(f"Downloaded cached folds ({', '.join(targets)}) to {cache_dir.resolve()}")


def download(
    output_dir: Path,
    *,
    force: bool = False,
    cache_dir: Path | None = None,
    skip_cache: bool = False,
) -> None:
    download_csvs(output_dir, force=force)
    if not skip_cache:
        download_cache(cache_dir or REPO_ROOT / "cache" / "ieee_cis", force=force)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "data" / "raw" / "ieee_cis",
        help="Destination directory (default: data/raw/ieee_cis)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace existing IEEE-CIS CSVs and cached-fold files.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=REPO_ROOT / "cache" / "ieee_cis",
        help="Cache destination directory (default: cache/ieee_cis)",
    )
    parser.add_argument(
        "--skip-cache",
        action="store_true",
        help="Download only the IEEE-CIS CSVs, not the precomputed cache.",
    )
    args = parser.parse_args()

    download(
        args.output_dir,
        force=args.force,
        cache_dir=args.cache_dir,
        skip_cache=args.skip_cache,
    )


if __name__ == "__main__":
    main()
