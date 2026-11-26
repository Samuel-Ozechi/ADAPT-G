from pathlib import Path

from scripts.data import download_ieee_cis


def _write_shared_cache(root: Path) -> None:
    for relative_path in download_ieee_cis.CACHE_FILES:
        path = root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"fixture:{relative_path}".encode())


def test_download_cache_places_files_in_expected_layout(tmp_path, monkeypatch) -> None:
    cache_dir = tmp_path / "cache" / "ieee_cis"
    requested_urls = []

    def fake_download_folder(*, url, output, quiet, use_cookies):
        assert quiet is False
        assert use_cookies is False
        requested_urls.append(url)
        _write_shared_cache(Path(output))

    monkeypatch.setattr(download_ieee_cis.gdown, "download_folder", fake_download_folder)

    download_ieee_cis.download_cache(cache_dir)

    assert requested_urls == [download_ieee_cis.CACHE_FOLDER_URL]
    for relative_path in download_ieee_cis.CACHE_FILES:
        assert (cache_dir / relative_path).read_bytes() == f"fixture:{relative_path}".encode()


def test_download_cache_replaces_lfs_pointer(tmp_path, monkeypatch) -> None:
    cache_dir = tmp_path / "cache"
    pointer = cache_dir / "train" / "snapshots.pkl"
    pointer.parent.mkdir(parents=True)
    pointer.write_bytes(
        download_ieee_cis.LFS_POINTER_PREFIX + b"\n oid sha256:0000 size 3500000000\n"
    )

    def fake_download_folder(*, url, output, quiet, use_cookies):
        assert url == download_ieee_cis.CACHE_FOLDER_URL
        assert quiet is False
        assert use_cookies is False
        _write_shared_cache(Path(output))

    monkeypatch.setattr(download_ieee_cis.gdown, "download_folder", fake_download_folder)

    download_ieee_cis.download_cache(cache_dir)

    assert pointer.read_bytes() == b"fixture:train/snapshots.pkl"