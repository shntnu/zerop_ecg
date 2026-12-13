#!/usr/bin/env python3
"""
Download open-access benchmark datasets from PhysioNet into data/:
  1. PTB-XL v1.0.3 (21,799 clinical 12-lead ECGs, Germany)
  2. PTB-XL+ v1.0.1 tabular feature banks (Uni-G, ECGDeli, 12SL, feature descriptions)
  3. CPSC 2018 shards g1 through g7 (6,877 clinical 12-lead ECGs across 11 Chinese hospitals)
  4. Chapman-Shaoxing shards g1 through g11 (10,247 clinical 12-lead ECGs, PhysioNet Challenge 2021)
"""

import argparse
import http.client
import shutil
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

PTBXL_ZIP_URL = (
    "https://physionet.org/static/published-projects/ptb-xl/"
    "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip"
)
PTBXL_SUBDIR = "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"

PTBXL_PLUS_BASE_URL = "https://physionet.org/files/ptb-xl-plus/1.0.1/features"
PTBXL_PLUS_SUBDIR = "ptb-xl-plus-1.0.1"
PTBXL_PLUS_FILES = [
    "feature_description.csv",
    "unig_features.csv",
    "ecgdeli_features.csv",
    "12sl_features.csv",
]

CPSC_BASE_URL = "https://physionet.org/files/challenge-2021/1.0.3/training/cpsc_2018"
CPSC_ALL_SHARDS = ("g1", "g2", "g3", "g4", "g5", "g6", "g7")

CHAPMAN_BASE_URL = "https://physionet.org/files/challenge-2021/1.0.3/training/chapman_shaoxing"
CHAPMAN_ALL_SHARDS = tuple(f"g{i}" for i in range(1, 12))


def _fetch_bytes(url: str, retries: int = 5, timeout: int = 60) -> bytes:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "zerop-ecg/0.3"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise
            if attempt == retries - 1:
                raise
            time.sleep(1.0 * (attempt + 1))
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"Failed to download {url}")


def _stream_download(url: str, dst: Path, timeout: int = 300) -> None:
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "zerop-ecg/0.3"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as out_f:
        shutil.copyfileobj(resp, out_f)
    tmp.replace(dst)


def download_ptbxl(data_dir: Path = DATA_DIR) -> Path:
    target = data_dir / PTBXL_SUBDIR
    if (target / "ptbxl_database.csv").exists() and (target / "records500").exists():
        print(f"PTB-XL already present at {target}")
        return target

    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / "ptbxl.zip"
    print(f"Downloading PTB-XL 1.0.3 (~1.75 GB) from {PTBXL_ZIP_URL} ...")
    _stream_download(PTBXL_ZIP_URL, zip_path, timeout=300)

    print("Extracting PTB-XL archive...")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(data_dir)
    zip_path.unlink(missing_ok=True)
    print(f"PTB-XL ready at {target}")
    return target


def download_ptbxl_plus(data_dir: Path = DATA_DIR, files: list[str] | None = None) -> Path:
    feat_dir = data_dir / PTBXL_PLUS_SUBDIR / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)
    targets = files if files is not None else PTBXL_PLUS_FILES

    for fname in targets:
        dst = feat_dir / fname
        if dst.exists() and dst.stat().st_size > 0:
            print(f"PTB-XL+ {fname} already present ({dst.stat().st_size / 1e6:.1f} MB)")
            continue
        url = f"{PTBXL_PLUS_BASE_URL}/{fname}"
        print(f"Downloading PTB-XL+ {fname} from {url} ...", flush=True)
        _stream_download(url, dst, timeout=300)
        print(f"  Saved {dst} ({dst.stat().st_size / 1e6:.1f} MB)", flush=True)
    return feat_dir


def _download_challenge_shard(
    *,
    label: str,
    base_url: str,
    all_shards: tuple[str, ...],
    root_dir: Path,
    shard: str,
    max_ecgs: int | None = None,
    workers: int = 12,
    fallback_next_shard: bool = False,
) -> Path:
    shard_dir = root_dir / shard
    shard_dir.mkdir(parents=True, exist_ok=True)
    shard_url = f"{base_url}/{shard}"
    rec_file = shard_dir / "RECORDS"
    if not (rec_file.exists() and rec_file.stat().st_size > 0):
        rec_file.write_bytes(_fetch_bytes(f"{shard_url}/RECORDS"))

    rec_ids = [ln.strip() for ln in rec_file.read_text().splitlines() if ln.strip()]
    if max_ecgs is not None:
        rec_ids = rec_ids[:max_ecgs]

    missing = []
    for rid in rec_ids:
        for ext in (".hea", ".mat"):
            dst = shard_dir / f"{rid}{ext}"
            if not (dst.exists() and dst.stat().st_size > 0):
                missing.append((f"{rid}{ext}", dst))

    if not missing:
        print(f"{label} {shard} already present at {shard_dir} ({len(rec_ids)} RECORDS)")
        return shard_dir

    print(
        f"Downloading {len(missing)} {label} {shard} files ({len(rec_ids)} ECGs) with {workers} workers...",
        flush=True,
    )

    parsed = urllib.parse.urlsplit(shard_url)
    host = parsed.netloc
    base_path = parsed.path.rstrip("/")
    tls = threading.local()

    def _get_conn() -> http.client.HTTPSConnection:
        conn = getattr(tls, "conn", None)
        if conn is None:
            conn = http.client.HTTPSConnection(host, timeout=60)
            tls.conn = conn
        return conn

    def _reset_conn() -> None:
        conn = getattr(tls, "conn", None)
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass
            tls.conn = None

    def _one(item: tuple[str, Path]) -> bool:
        rel, dst = item
        path = f"{base_path}/{rel}"
        for attempt in range(5):
            try:
                conn = _get_conn()
                conn.request(
                    "GET",
                    path,
                    headers={"User-Agent": "zerop-ecg/0.3", "Connection": "keep-alive"},
                )
                resp = conn.getresponse()
                data = resp.read()
                if resp.status == 200:
                    dst.write_bytes(data)
                    return True
                if resp.status == 404:
                    # PhysioNet Challenge 2021 stores CPSC boundary records A1000..A6000 in the next shard (g2..g7)
                    if fallback_next_shard and shard in all_shards:
                        idx_s = all_shards.index(shard)
                        if idx_s + 1 < len(all_shards):
                            next_shard = all_shards[idx_s + 1]
                            try:
                                dst.write_bytes(_fetch_bytes(f"{base_url}/{next_shard}/{rel}", retries=2))
                                return True
                            except urllib.error.HTTPError:
                                pass
                    return False
                if resp.status in (301, 302, 303, 307, 308):
                    loc = resp.getheader("Location")
                    if loc:
                        dst.write_bytes(_fetch_bytes(loc))
                        return True
                _reset_conn()
            except Exception:
                _reset_conn()
            if attempt == 4:
                return False
            time.sleep(0.5 * (attempt + 1))
        return False

    done = 0
    skipped = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_one, item) for item in missing]
        for fut in as_completed(futures):
            if fut.result():
                done += 1
            else:
                skipped += 1
            if (done + skipped) % 400 == 0 or (done + skipped) == len(missing):
                print(
                    f"  [{shard}] {done}/{len(missing)} files downloaded ({skipped} unavailable on server)",
                    flush=True,
                )
    return shard_dir


def download_cpsc_shard(
    shard: str,
    data_dir: Path = DATA_DIR,
    max_ecgs: int | None = None,
    workers: int = 12,
) -> Path:
    # Reuse legacy data/cpsc2018_g1 if downloading g1 and it already exists
    cpsc_root = data_dir / "cpsc2018"
    shard_dir = cpsc_root / shard
    legacy_g1 = data_dir / "cpsc2018_g1"
    if shard == "g1" and legacy_g1.exists() and not shard_dir.exists():
        cpsc_root.mkdir(parents=True, exist_ok=True)
        shard_dir.symlink_to(legacy_g1.resolve())

    return _download_challenge_shard(
        label="CPSC 2018",
        base_url=CPSC_BASE_URL,
        all_shards=CPSC_ALL_SHARDS,
        root_dir=cpsc_root,
        shard=shard,
        max_ecgs=max_ecgs,
        workers=workers,
        fallback_next_shard=True,
    )


def download_cpsc_all(
    data_dir: Path = DATA_DIR,
    shards: tuple[str, ...] = CPSC_ALL_SHARDS,
    workers: int = 12,
) -> Path:
    for shard in shards:
        download_cpsc_shard(shard, data_dir=data_dir, workers=workers)
    return data_dir / "cpsc2018"


def download_cpsc_g1(data_dir: Path = DATA_DIR, max_ecgs: int = 1000, workers: int = 12) -> Path:
    return download_cpsc_shard("g1", data_dir=data_dir, max_ecgs=max_ecgs, workers=workers)


def download_chapman_shard(
    shard: str,
    data_dir: Path = DATA_DIR,
    max_ecgs: int | None = None,
    workers: int = 12,
) -> Path:
    return _download_challenge_shard(
        label="Chapman-Shaoxing",
        base_url=CHAPMAN_BASE_URL,
        all_shards=CHAPMAN_ALL_SHARDS,
        root_dir=data_dir / "chapman_shaoxing",
        shard=shard,
        max_ecgs=max_ecgs,
        workers=workers,
        fallback_next_shard=False,
    )


def download_chapman_all(
    data_dir: Path = DATA_DIR,
    shards: tuple[str, ...] = CHAPMAN_ALL_SHARDS,
    workers: int = 12,
) -> Path:
    for shard in shards:
        download_chapman_shard(shard, data_dir=data_dir, workers=workers)
    return data_dir / "chapman_shaoxing"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download PTB-XL, PTB-XL+, CPSC 2018 (g1..g7), and Chapman-Shaoxing (g1..g11) from PhysioNet."
    )
    parser.add_argument(
        "--dataset",
        choices=["all", "ptbxl", "ptbxl_plus", "cpsc", "chapman"],
        default="all",
    )
    parser.add_argument(
        "--cpsc-shards",
        default=",".join(CPSC_ALL_SHARDS),
        help="Comma-separated CPSC 2018 shards (default: g1,g2,g3,g4,g5,g6,g7)",
    )
    parser.add_argument(
        "--chapman-shards",
        default=",".join(CHAPMAN_ALL_SHARDS),
        help="Comma-separated Chapman-Shaoxing shards (default: g1..g11)",
    )
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    if args.dataset in ("all", "ptbxl"):
        download_ptbxl()
    if args.dataset in ("all", "ptbxl_plus"):
        download_ptbxl_plus()
    if args.dataset in ("all", "cpsc"):
        shards = tuple(s.strip() for s in args.cpsc_shards.split(",") if s.strip())
        download_cpsc_all(shards=shards, workers=args.workers)
    if args.dataset in ("all", "chapman"):
        shards = tuple(s.strip() for s in args.chapman_shards.split(",") if s.strip())
        download_chapman_all(shards=shards, workers=args.workers)


if __name__ == "__main__":
    main()
