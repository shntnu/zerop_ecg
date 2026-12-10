#!/usr/bin/env python3
"""
Download open-access benchmark datasets from PhysioNet into data/:
  1. PTB-XL v1.0.3 (21,799 clinical 12-lead ECGs, Germany)
  2. CPSC 2018 shard g1 (1,000 clinical 12-lead ECGs across 11 Chinese hospitals)
"""

import argparse
import shutil
import time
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
CPSC_G1_URL = "https://physionet.org/files/challenge-2021/1.0.3/training/cpsc_2018/g1"


def _fetch_bytes(url: str, retries: int = 4, timeout: int = 60) -> bytes:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "zerop-ecg/0.2"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"Failed to download {url}")


def download_ptbxl(data_dir: Path = DATA_DIR) -> Path:
    target = data_dir / PTBXL_SUBDIR
    if (target / "ptbxl_database.csv").exists() and (target / "records500").exists():
        print(f"PTB-XL already present at {target}")
        return target

    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / "ptbxl.zip"
    print(f"Downloading PTB-XL 1.0.3 (~1.75 GB) from {PTBXL_ZIP_URL} ...")
    req = urllib.request.Request(PTBXL_ZIP_URL, headers={"User-Agent": "zerop-ecg/0.2"})
    with urllib.request.urlopen(req, timeout=300) as resp, open(zip_path, "wb") as out_f:
        shutil.copyfileobj(resp, out_f)

    print("Extracting PTB-XL archive...")
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(data_dir)
    zip_path.unlink(missing_ok=True)
    print(f"PTB-XL ready at {target}")
    return target


def download_cpsc_g1(data_dir: Path = DATA_DIR, max_ecgs: int = 1000, workers: int = 6) -> Path:
    cpsc_dir = data_dir / "cpsc2018_g1"
    cpsc_dir.mkdir(parents=True, exist_ok=True)
    rec_file = cpsc_dir / "RECORDS"
    if not (rec_file.exists() and rec_file.stat().st_size > 0):
        rec_file.write_bytes(_fetch_bytes(f"{CPSC_G1_URL}/RECORDS"))

    rec_ids = [ln.strip() for ln in rec_file.read_text().splitlines() if ln.strip()][:max_ecgs]
    missing = []
    for rid in rec_ids:
        for ext in (".hea", ".mat"):
            dst = cpsc_dir / f"{rid}{ext}"
            if not (dst.exists() and dst.stat().st_size > 0):
                missing.append((f"{rid}{ext}", dst))

    if not missing:
        print(f"CPSC 2018 g1 already present at {cpsc_dir} ({len(rec_ids)} ECGs)")
        return cpsc_dir

    print(f"Downloading {len(missing)} CPSC 2018 g1 files ({len(rec_ids)} ECGs) with {workers} workers...")

    def _one(item: tuple[str, Path]) -> bool:
        rel, dst = item
        try:
            data = _fetch_bytes(f"{CPSC_G1_URL}/{rel}")
            dst.write_bytes(data)
            return True
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return False
            raise

    done = 0
    skipped = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_one, item) for item in missing]
        for fut in as_completed(futures):
            if fut.result():
                done += 1
            else:
                skipped += 1
            if (done + skipped) % 200 == 0 or (done + skipped) == len(missing):
                print(f"  {done}/{len(missing)} files downloaded ({skipped} unavailable on server)")
    return cpsc_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Download PTB-XL and CPSC 2018 g1 datasets from PhysioNet.")
    parser.add_argument("--dataset", choices=["all", "ptbxl", "cpsc"], default="all")
    parser.add_argument("--cpsc-max", type=int, default=1000, help="Number of CPSC 2018 g1 records (up to 1000)")
    args = parser.parse_args()

    if args.dataset in ("all", "ptbxl"):
        download_ptbxl()
    if args.dataset in ("all", "cpsc"):
        download_cpsc_g1(max_ecgs=args.cpsc_max)


if __name__ == "__main__":
    main()
