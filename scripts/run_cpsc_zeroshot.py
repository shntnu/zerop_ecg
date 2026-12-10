#!/usr/bin/env python3
"""
Cross-Hospital Zero-Shot External Validation (Full CPSC 2018 Cohort):
  Source (Gallery / Train): German PTB-XL Folds 1 to 8 (17,418 ECGs)
  Source Validation:        German PTB-XL Fold 9 (2,183 ECGs; hyperparameters tuned strictly here)
  External Target:          Chinese CPSC 2018 shards g1 through g7 (6,877 ECGs across 11 Chinese hospitals)

Zero CPSC 2018 data is touched for whitening, standardization, imputation, or hyperparameter tuning.

Evaluates across all 9 CPSC 2018 classes (both AUROC and AUPRC):
  - Median beat (1,200D)
  - Beat-retaining waveform (2,037D)
  - 0p-ECG full (2,054D)
  - Leave-one-block-out 0p-ECG variants (-intrinsic, -torso, -atrial, -rhythm)
under both:
  (a) Gradient-free whitened retrieval (UnsupervisedWhitener + CSLS + vMF LSE-LLR, Fold-9 grid)
  (b) Source-trained L2 LogisticRegression (Fold-9 grid on Winsorized Z-scored German PTB-XL)

Computes 1,000-resample paired record-level bootstrap confidence intervals for key comparisons
and exports per-record CPSC 2018 prediction arrays with a SHA-256 manifest.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from download_data import CPSC_ALL_SHARDS, download_cpsc_all
from zerop_ecg.engine import ALL_BLOCKS
from zerop_ecg.eval import (
    LOGREG_C_GRID,
    RETRIEVAL_REG_GRID,
    RETRIEVAL_TEMP_GRID,
    collect_run_provenance,
    paired_cluster_bootstrap_auroc,
    safe_macro_auprc,
    safe_macro_auroc,
    save_predictions_npz,
    tune_and_score_logreg_tasks,
    tune_and_score_retrieval_tasks,
    write_manifest,
)
from zerop_ecg.features import extract_0p_ecg
from zerop_ecg.io import load_wfdb_ecg

CPSC_ROOT = ROOT / "data" / "cpsc2018"
PTBXL_DIR = ROOT / "data" / "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"
RESULTS_DIR = ROOT / "results"
PRED_DIR = RESULTS_DIR / "predictions"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CPSC_TASKS = [
    ("NORM (Sinus Normal)", {"426783006"}, "superclasses", {"NORM"}),
    ("AFIB (Atrial Fib)", {"164889003"}, "rhythms", {"AFIB"}),
    ("CLBBB (Left BBB)", {"164909002"}, "scp_codes", {"CLBBB"}),
    ("RBBB (Comp/Incomp)", {"59118001", "713427006"}, "scp_codes", {"CRBBB", "IRBBB"}),
    ("1AVB (1st-deg AVB)", {"270492004"}, "scp_codes", {"1AVB"}),
    ("STD (ST Depression)", {"429622005"}, "scp_codes", {"STD_"}),
    ("STE (ST Elevation)", {"164931005"}, "scp_codes", {"STE_"}),
    ("PAC (Prem Atrial)", {"284470004"}, "scp_codes", {"PAC"}),
    ("PVC (Prem Ventric)", {"164884008"}, "scp_codes", {"PVC"}),
]


EXPECTED_CPSC_FEATURE_DIMS: dict[str, int] = {
    "intrinsic": 364,
    "torso": 1384,
    "atrial": 251,
    "rhythm": 55,
    "raw_beat": 1200,
    "waveform_rich": 2037,
}


def discover_cpsc_records(
    shards: tuple[str, ...] = CPSC_ALL_SHARDS,
    require_complete: bool = True,
) -> list[tuple[str, Path]]:
    """Return sorted list of (record_id, path_without_ext) across CPSC 2018 shards.

    When require_complete=True (default), verifies that every requested shard directory
    exists with a RECORDS manifest and that every listed record has non-empty .hea/.mat files.
    """
    recs: list[tuple[str, Path]] = []
    seen: set[str] = set()
    missing_shards: list[str] = []
    missing_records: list[str] = []
    for shard in shards:
        sdir = CPSC_ROOT / shard
        rec_file = sdir / "RECORDS"
        if not rec_file.exists():
            missing_shards.append(shard)
            continue
        for ln in rec_file.read_text().splitlines():
            rid = ln.strip()
            if not rid or rid in seen:
                continue
            hea = sdir / f"{rid}.hea"
            mat = sdir / f"{rid}.mat"
            if hea.exists() and mat.exists() and mat.stat().st_size > 0:
                seen.add(rid)
                recs.append((rid, sdir / rid))
            else:
                missing_records.append(f"{shard}/{rid}")
    if require_complete and (missing_shards or missing_records):
        raise FileNotFoundError(
            f"Incomplete CPSC 2018 dataset under {CPSC_ROOT}: "
            f"missing_shards={missing_shards}, missing_records={len(missing_records)} "
            f"(found {len(recs)} complete records). Run `python scripts/download_data.py --dataset cpsc` "
            "or pass --allow-partial explicitly."
        )
    return recs


def parse_cpsc_dx(rec_path: Path) -> set[str]:
    hea = rec_path.with_suffix(".hea").read_text(errors="replace")
    for ln in hea.splitlines():
        if ln.startswith("# Dx:") or ln.startswith("#Dx:"):
            return {c.strip() for c in ln.split(":", 1)[1].split(",") if c.strip()}
    return set()


def _featurize_cpsc_one(rec_path_str: str) -> dict[str, np.ndarray]:
    ecg, fs = load_wfdb_ecg(Path(rec_path_str), target_fs=250.0)
    if len(ecg) > 3750:
        ecg = ecg[:3750]
    return extract_0p_ecg(ecg, fs=fs)


def load_ptbxl_labels() -> list[dict]:
    diag_super = {}
    rhythm_codes = set()
    with open(PTBXL_DIR / "scp_statements.csv", newline="") as f:
        for row in csv.DictReader(f):
            code = row[""]
            if row.get("diagnostic") in ("1", "1.0") and row["diagnostic_class"]:
                diag_super[code] = row["diagnostic_class"]
            if row.get("rhythm") in ("1", "1.0"):
                rhythm_codes.add(code)

    records = []
    with open(PTBXL_DIR / "ptbxl_database.csv", newline="") as f:
        for row in csv.DictReader(f):
            scp = ast.literal_eval(row["scp_codes"])
            records.append(
                {
                    "ecg_id": int(row["ecg_id"]),
                    "fold": int(row["strat_fold"]),
                    "superclasses": {diag_super[k] for k in scp if k in diag_super},
                    "rhythms": {k for k in scp if k in rhythm_codes},
                    "scp_codes": set(scp.keys()),
                }
            )
    return records


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full CPSC 2018 (g1..g7) zero-shot validation.")
    parser.add_argument("--download", action="store_true", help="Download missing CPSC 2018 shards first.")
    parser.add_argument("--allow-partial", action="store_true", help="Allow running on an incomplete CPSC shard subset.")
    parser.add_argument("--n-boot", type=int, default=1000, help="Paired record-level bootstrap resamples.")
    parser.add_argument("--no-save-predictions", action="store_true", help="Skip saving CPSC prediction archive.")
    args = parser.parse_args()

    if not (RESULTS_DIR / "ptbxl_500hz_features.npz").exists():
        raise FileNotFoundError(
            "Cached PTB-XL features not found at results/ptbxl_500hz_features.npz. "
            "Run `python scripts/run_ptbxl_benchmark.py` first."
        )

    if args.download:
        download_cpsc_all()

    cpsc_recs = discover_cpsc_records(CPSC_ALL_SHARDS, require_complete=not args.allow_partial)
    if len(cpsc_recs) == 0:
        raise FileNotFoundError(
            f"No CPSC 2018 records found under {CPSC_ROOT}. "
            "Run `python scripts/download_data.py --dataset cpsc` first."
        )

    rec_ids = [rid for rid, _ in cpsc_recs]
    rec_paths = [p for _, p in cpsc_recs]
    cpsc_dx = [parse_cpsc_dx(p) for p in rec_paths]

    cache_cpsc = RESULTS_DIR / "cpsc2018_all_features.npz"
    need_extract = True
    if cache_cpsc.exists():
        with np.load(cache_cpsc) as z:
            shapes_ok = all(
                k in z.files and z[k].shape == (len(rec_ids), dim)
                for k, dim in EXPECTED_CPSC_FEATURE_DIMS.items()
            )
            if (
                "rec_ids" in z.files
                and shapes_ok
                and len(z["rec_ids"]) == len(rec_ids)
                and list(z["rec_ids"]) == rec_ids
            ):
                cpsc_blocks = {k: z[k] for k in z.files if k != "rec_ids"}
                need_extract = False
                print(f"Loaded cached full CPSC 2018 features ({len(rec_ids)} records) from {cache_cpsc}", flush=True)

    if need_extract:
        n_workers = min(10, os.cpu_count() or 4)
        print(f"Featurizing {len(rec_ids)} CPSC 2018 ECGs (g1..g7) across {n_workers} CPU cores...", flush=True)
        t0 = time.perf_counter()
        keys = ["intrinsic", "torso", "atrial", "rhythm", "track", "raw_beat", "waveform_rich"]
        out = {k: [] for k in keys}
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for idx, res in enumerate(ex.map(_featurize_cpsc_one, [str(p) for p in rec_paths], chunksize=32), 1):
                for k in keys:
                    out[k].append(res[k])
                if idx % 1000 == 0 or idx == len(rec_ids):
                    dt = time.perf_counter() - t0
                    print(f"  {idx:5d}/{len(rec_ids)} done ({dt:5.1f}s)", flush=True)
        cpsc_blocks = {k: np.stack(v, axis=0) for k, v in out.items()}
        np.savez(cache_cpsc, rec_ids=np.array(rec_ids, dtype="U32"), **cpsc_blocks)
        print(f"Saved {cache_cpsc} ({len(rec_ids)} records, {time.perf_counter() - t0:.1f}s)", flush=True)

    # Load German PTB-XL source features with ecg_id and shape verification
    ptb_recs = load_ptbxl_labels()
    expected_ptb_ids = np.array([r["ecg_id"] for r in ptb_recs], dtype=np.int64)
    ptb_cache = RESULTS_DIR / "ptbxl_500hz_features.npz"
    with np.load(ptb_cache) as z_ptb:
        ptb_arrays = {k: z_ptb[k] for k in z_ptb.files}
    if "ecg_id" not in ptb_arrays or not np.array_equal(
        np.asarray(ptb_arrays["ecg_id"], dtype=np.int64), expected_ptb_ids
    ):
        raise ValueError(
            f"{ptb_cache} is missing a matching 'ecg_id' array for ptbxl_database.csv. "
            "Regenerate it via `python scripts/run_ptbxl_benchmark.py`."
        )
    if "waveform_rich" not in ptb_arrays:
        wf_cache = RESULTS_DIR / "ptbxl_waveform_rich.npz"
        if not wf_cache.exists():
            raise FileNotFoundError(
                f"{wf_cache} not found. Run `python scripts/run_ptbxl_benchmark.py` first."
            )
        with np.load(wf_cache) as zw:
            if "ecg_id" not in zw.files or not np.array_equal(
                np.asarray(zw["ecg_id"], dtype=np.int64), expected_ptb_ids
            ):
                raise ValueError(
                    f"{wf_cache} is missing a matching 'ecg_id' array for ptbxl_database.csv. "
                    "Regenerate it via `python scripts/run_ptbxl_benchmark.py`."
                )
            ptb_arrays["waveform_rich"] = zw["waveform_rich"]
    for k, dim in EXPECTED_CPSC_FEATURE_DIMS.items():
        if k not in ptb_arrays or ptb_arrays[k].shape != (len(expected_ptb_ids), dim):
            raise ValueError(
                f"PTB-XL feature array {k!r} has invalid shape "
                f"{ptb_arrays[k].shape if k in ptb_arrays else None}; expected {(len(expected_ptb_ids), dim)}."
            )
    g_idx = np.array([i for i, r in enumerate(ptb_recs) if r["fold"] <= 8], dtype=np.int64)
    v_idx = np.array([i for i, r in enumerate(ptb_recs) if r["fold"] == 9], dtype=np.int64)

    Y_g = np.zeros((len(g_idx), len(CPSC_TASKS)), dtype=np.float32)
    Y_v = np.zeros((len(v_idx), len(CPSC_TASKS)), dtype=np.float32)
    Y_ext = np.zeros((len(rec_ids), len(CPSC_TASKS)), dtype=np.float32)
    for j, (_, snomeds, ptb_field, ptb_codes) in enumerate(CPSC_TASKS):
        for r_i, orig_i in enumerate(g_idx):
            if ptb_recs[orig_i][ptb_field] & ptb_codes:
                Y_g[r_i, j] = 1.0
        for r_i, orig_i in enumerate(v_idx):
            if ptb_recs[orig_i][ptb_field] & ptb_codes:
                Y_v[r_i, j] = 1.0
        for r_i, dx in enumerate(cpsc_dx):
            if dx & snomeds:
                Y_ext[r_i, j] = 1.0

    # Single task spec: tune strictly on German PTB-XL Fold 9 (Y_v), test on Chinese CPSC 2018 (Y_ext)
    cpsc_task_spec = {
        "cpsc9": {
            "gm": np.ones(len(g_idx), dtype=bool),
            "vm": np.ones(len(v_idx), dtype=bool),
            "tm": np.ones(len(rec_ids), dtype=bool),
            "Yg": Y_g,
            "Yv": Y_v,
            "Yt": Y_ext,
        }
    }

    def _build_pair(blocks: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        X_ptb = np.hstack([ptb_arrays[k] for k in blocks]).astype(np.float32)
        X_ext = np.hstack([cpsc_blocks[k] for k in blocks]).astype(np.float32)
        return X_ptb[g_idx], X_ptb[v_idx], X_ext

    method_specs: dict[str, list[str]] = {
        "median_beat": ["raw_beat"],
        "beat_retaining_waveform": ["waveform_rich"],
        "zerop_ecg": list(ALL_BLOCKS),
        "minus_intrinsic": ["torso", "atrial", "rhythm"],
        "minus_torso": ["intrinsic", "atrial", "rhythm"],
        "minus_atrial": ["intrinsic", "torso", "rhythm"],
        "minus_rhythm": ["intrinsic", "torso", "atrial"],
    }

    scores_ext: dict[str, np.ndarray] = {}
    out_res: dict = {
        "provenance": collect_run_provenance(ROOT),
        "n_source_gallery": int(len(g_idx)),
        "n_source_val": int(len(v_idx)),
        "n_external": int(len(rec_ids)),
        "shards": list(CPSC_ALL_SHARDS),
        "validation_grids": {
            "retrieval_reg": list(RETRIEVAL_REG_GRID),
            "retrieval_temp": list(RETRIEVAL_TEMP_GRID),
            "logreg_C": list(LOGREG_C_GRID),
            "csls_k": 20,
            "clip": 6.0,
        },
        "class_counts": {
            label: {"n_gallery": int(Y_g[:, j].sum()), "n_val": int(Y_v[:, j].sum()), "n_external": int(Y_ext[:, j].sum())}
            for j, (label, *_) in enumerate(CPSC_TASKS)
        },
        "methods": {"retrieval": {}, "logreg": {}},
    }

    print(
        f"\nRunning full CPSC 2018 zero-shot validation (German PTB-XL {len(g_idx)} -> Chinese CPSC {len(rec_ids)})...",
        flush=True,
    )
    for mname, blks in method_specs.items():
        Xg, Xv, Xext = _build_pair(blks)

        t0 = time.perf_counter()
        ret_r = tune_and_score_retrieval_tasks(Xg, Xv, Xext, cpsc_task_spec)["cpsc9"]
        dt_r = time.perf_counter() - t0
        sc_r = ret_r["test_scores"]
        scores_ext[f"retrieval__{mname}"] = sc_r

        t0 = time.perf_counter()
        lr_r = tune_and_score_logreg_tasks(Xg, Xv, Xext, cpsc_task_spec)["cpsc9"]
        dt_l = time.perf_counter() - t0
        sc_l = lr_r["test_scores"]
        scores_ext[f"logreg__{mname}"] = sc_l

        for scorer, res_obj, sc_mat, dt in (
            ("retrieval", ret_r, sc_r, dt_r),
            ("logreg", lr_r, sc_l, dt_l),
        ):
            per_cls = {}
            aucs, aps = [], []
            for j, (label, *_) in enumerate(CPSC_TASKS):
                a = float(roc_auc_score(Y_ext[:, j], sc_mat[:, j]))
                ap = float(average_precision_score(Y_ext[:, j], sc_mat[:, j]))
                aucs.append(a)
                aps.append(ap)
                per_cls[label] = {"auroc": round(a, 4), "auprc": round(ap, 4)}
            entry = {
                "dim": int(Xg.shape[1]),
                "val_auroc_ptbxl_f9": round(float(res_obj["val_auroc"]), 4),
                "macro_auroc_all9": round(float(np.mean(aucs)), 4),
                "macro_auprc_all9": round(float(np.mean(aps)), 4),
                "elapsed_sec": round(dt, 2),
                "per_class": per_cls,
            }
            if scorer == "retrieval":
                entry["reg"] = res_obj["reg"]
                entry["temp"] = res_obj["temp"]
            else:
                entry["C"] = res_obj["C"]
            out_res["methods"][scorer][mname] = entry

        print(
            f"  {mname:<24s} (D={Xg.shape[1]:4d}) | "
            f"ret AUROC={out_res['methods']['retrieval'][mname]['macro_auroc_all9']:.4f} "
            f"AUPRC={out_res['methods']['retrieval'][mname]['macro_auprc_all9']:.4f} | "
            f"lr AUROC={out_res['methods']['logreg'][mname]['macro_auroc_all9']:.4f} "
            f"AUPRC={out_res['methods']['logreg'][mname]['macro_auprc_all9']:.4f}",
            flush=True,
        )

    # Print per-class summary table for main methods
    print("\n" + "=" * 124)
    print(f"FULL CPSC 2018 ZERO-SHOT TRANSFER (N={len(rec_ids)}, 9 CLASSES): AUROC / AUPRC")
    print("=" * 124)
    cols_show = [
        ("MedBeat-Ret", "retrieval", "median_beat"),
        ("BeatRet-Ret", "retrieval", "beat_retaining_waveform"),
        ("0p-Ret", "retrieval", "zerop_ecg"),
        ("0p-noInt-Ret", "retrieval", "minus_intrinsic"),
        ("BeatRet-LR", "logreg", "beat_retaining_waveform"),
        ("0p-LR", "logreg", "zerop_ecg"),
        ("0p-noInt-LR", "logreg", "minus_intrinsic"),
    ]
    print(f"{'CPSC 2018 Class':<22} | {'n_pos':>5} | " + " | ".join(f"{h:>12}" for h, _, _ in cols_show))
    print("-" * 124)
    for j, (label, *_) in enumerate(CPSC_TASKS):
        n_pos = int(Y_ext[:, j].sum())
        cells = [
            f"{out_res['methods'][sc][m]['per_class'][label]['auroc']:.3f}/{out_res['methods'][sc][m]['per_class'][label]['auprc']:.3f}"
            for _, sc, m in cols_show
        ]
        print(f"{label:<22} | {n_pos:5d} | " + " | ".join(f"{c:>12}" for c in cells))
    print("-" * 124)
    macro_cells = [
        f"{out_res['methods'][sc][m]['macro_auroc_all9']:.3f}/{out_res['methods'][sc][m]['macro_auprc_all9']:.3f}"
        for _, sc, m in cols_show
    ]
    print(f"{'Macro Mean (all 9)':<22} | {'':>5} | " + " | ".join(f"{c:>12}" for c in macro_cells))

    # Paired record-level bootstrap on CPSC 2018 (1,000 resamples)
    print(f"\nRunning paired record-level bootstrap ({args.n_boot} resamples) on CPSC 2018 (N={len(rec_ids)})...", flush=True)
    rec_cluster_ids = np.arange(len(rec_ids), dtype=np.int64)
    boot_pairs = [
        ("zerop_vs_beat_retaining_ret", "retrieval__zerop_ecg", "retrieval__beat_retaining_waveform"),
        ("zerop_vs_beat_retaining_lr", "logreg__zerop_ecg", "logreg__beat_retaining_waveform"),
        ("zerop_vs_median_beat_ret", "retrieval__zerop_ecg", "retrieval__median_beat"),
        ("zerop_vs_median_beat_lr", "logreg__zerop_ecg", "logreg__median_beat"),
        ("zerop_vs_minus_intrinsic_ret", "retrieval__zerop_ecg", "retrieval__minus_intrinsic"),
        ("zerop_vs_minus_intrinsic_lr", "logreg__zerop_ecg", "logreg__minus_intrinsic"),
        ("zerop_vs_minus_torso_ret", "retrieval__zerop_ecg", "retrieval__minus_torso"),
        ("zerop_vs_minus_torso_lr", "logreg__zerop_ecg", "logreg__minus_torso"),
        ("zerop_vs_minus_atrial_ret", "retrieval__zerop_ecg", "retrieval__minus_atrial"),
        ("zerop_vs_minus_atrial_lr", "logreg__zerop_ecg", "logreg__minus_atrial"),
        ("zerop_vs_minus_rhythm_ret", "retrieval__zerop_ecg", "retrieval__minus_rhythm"),
        ("zerop_vs_minus_rhythm_lr", "logreg__zerop_ecg", "logreg__minus_rhythm"),
        ("zerop_ret_vs_lr", "retrieval__zerop_ecg", "logreg__zerop_ecg"),
        ("beat_retaining_ret_vs_lr", "retrieval__beat_retaining_waveform", "logreg__beat_retaining_waveform"),
    ]
    boot_res = {}
    for cname, ka, kb in boot_pairs:
        res_b = paired_cluster_bootstrap_auroc(
            Y_ext, scores_ext[ka], scores_ext[kb], rec_cluster_ids, n_boot=args.n_boot, seed=42
        )
        boot_res[cname] = {"model_a": ka, "model_b": kb, **res_b}
        print(
            f"  {cname:<32s} | delta={res_b['delta']:+.4f} [{res_b['ci95_lo']:+.4f}, {res_b['ci95_hi']:+.4f}]",
            flush=True,
        )
    out_res["paired_bootstrap"] = {
        "n_boot": args.n_boot,
        "cluster_unit": "record_id",
        "comparisons": boot_res,
    }

    if not args.no_save_predictions:
        pred_arrays: dict[str, np.ndarray] = {
            "cpsc_record_id": np.array(rec_ids, dtype="U32"),
            "classes": np.array([lbl for lbl, *_ in CPSC_TASKS], dtype="U32"),
            "y_true": Y_ext.astype(np.uint8),
        }
        for key, mat in scores_ext.items():
            pred_arrays[f"score__{key}"] = mat.astype(np.float32)

        pred_path = PRED_DIR / "cpsc2018_predictions.npz"
        pred_meta = save_predictions_npz(pred_path, pred_arrays)
        manifest_path = RESULTS_DIR / "predictions_manifest.json"
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        manifest["cpsc2018_all"] = {"n_records": int(len(rec_ids)), **pred_meta}
        write_manifest(manifest_path, manifest)
        print(
            f"\nSaved CPSC 2018 predictions to {pred_path} "
            f"({pred_meta['size_bytes'] / 1e6:.2f} MB, sha256={pred_meta['sha256'][:16]}...)",
            flush=True,
        )

    out_path = RESULTS_DIR / "cpsc2018_zeroshot_results.json"
    out_path.write_text(json.dumps(out_res, indent=2) + "\n")
    print(f"Saved full CPSC 2018 results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
