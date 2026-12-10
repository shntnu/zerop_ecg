#!/usr/bin/env python3
"""
Upgraded PTB-XL Benchmark for zerop_ecg (21,799 clinical 12-lead ECGs, 500 Hz -> 250 Hz).
Official patient-disjoint split (Wagner et al. 2020; Strodthoff et al. 2021):
  - Gallery / Train: Folds 1 to 8 (17,418 ECGs; 17,414 complete-case across PTB-XL+)
  - Validation:      Fold 9       ( 2,183 ECGs)
  - Test:            Fold 10      ( 2,198 ECGs)

Evaluates:
  1. Head-to-head comparison across all 6 official PTB-XL tasks (superdiagnostic,
     subdiagnostic, diagnostic, form, rhythm, all) for Median beat, Beat-retaining
     waveform, PTB-XL+ ECGDeli, PTB-XL+ Uni-G, PTB-XL+ 12SL, 0p-ECG, and 0p-ECG + Uni-G
     under the exact same two scorers and exact same automated Fold-9 validation grids:
       (a) Gradient-free whitened retrieval (UnsupervisedWhitener + CSLS + vMF LSE-LLR)
       (b) Supervised regularized linear probe (L2 LogisticRegression)
     Reported on both all 21,799 aligned records and complete-case (21,795) records.
  2. Unconfounded metric ablation ladder on the unified 2,054D 0p-ECG vector:
     L0a (raw cosine, csls_k=0) -> L0b (+CSLS) -> L1 (+Winsorized Z-score) -> L2 (+ZCA).
  3. Single-block, torso sub-block, and leave-one-block-out feature ablations under both
     whitened retrieval and L2 LogisticRegression across all 6 official tasks.
  4. Paired patient_id-clustered bootstrap (1,000 resamples) for key head-to-head
     comparisons on PTB-XL Fold 10.
  5. Calibration (Simplified Venn-Abers + Conformal Recall Control), few-shot retrieval,
     and OOD corrupted-waveform diagnostics.
  6. Per-record Fold-10 prediction archive (results/predictions/ptbxl_fold10_predictions.npz)
     and SHA-256 verification manifest (results/predictions_manifest.json).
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

from zerop_ecg.engine import (
    ALL_BLOCKS,
    WhitenedZeroPIndex,
    conformal_recall_threshold,
    simplified_venn_abers,
)
from zerop_ecg.eval import (
    LOGREG_C_GRID,
    RETRIEVAL_REG_GRID,
    RETRIEVAL_TEMP_GRID,
    collect_run_provenance,
    fit_fold_imputation,
    paired_cluster_bootstrap_auroc,
    safe_macro_auprc,
    safe_macro_auroc,
    save_predictions_npz,
    tune_and_score_logreg_tasks,
    tune_and_score_retrieval_tasks,
    write_manifest,
)
from zerop_ecg.features import (
    TORSO_SUBBLOCK_SLICES,
    extract_0p_ecg,
    extract_beat_retaining_waveform,
)
from zerop_ecg.io import load_wfdb_ecg

PTBXL_DIR = ROOT / "data" / "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"
PTBXL_PLUS_DIR = ROOT / "data" / "ptb-xl-plus-1.0.1" / "features"
RESULTS_DIR = ROOT / "results"
PRED_DIR = RESULTS_DIR / "predictions"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CACHE_PATH = RESULTS_DIR / "ptbxl_500hz_features.npz"
WAVEFORM_RICH_CACHE = RESULTS_DIR / "ptbxl_waveform_rich.npz"

OFFICIAL_TASKS = ["superdiagnostic", "subdiagnostic", "diagnostic", "form", "rhythm", "all"]


def _featurize_one(rel_path: str) -> dict[str, np.ndarray]:
    ecg, fs = load_wfdb_ecg(PTBXL_DIR / rel_path, target_fs=250.0)
    return extract_0p_ecg(ecg, fs=fs)


def _featurize_waveform_rich_one(rel_path: str) -> np.ndarray:
    ecg, fs = load_wfdb_ecg(PTBXL_DIR / rel_path, target_fs=250.0)
    return extract_beat_retaining_waveform(ecg, fs=fs)


def load_ptbxl_metadata() -> tuple[list[dict], dict[str, dict]]:
    if not (PTBXL_DIR / "ptbxl_database.csv").exists():
        raise FileNotFoundError(
            f"PTB-XL dataset not found at {PTBXL_DIR}. "
            "Run `python scripts/download_data.py --dataset ptbxl` first."
        )

    scp_meta = {}
    with open(PTBXL_DIR / "scp_statements.csv", newline="") as f:
        for row in csv.DictReader(f):
            code = row[""]
            is_diag = row.get("diagnostic") in ("1", "1.0")
            scp_meta[code] = {
                "diag": is_diag,
                "form": row.get("form") in ("1", "1.0"),
                "rhythm": row.get("rhythm") in ("1", "1.0"),
                "super": row["diagnostic_class"] if is_diag and row["diagnostic_class"] else None,
                "sub": row["diagnostic_subclass"] if is_diag and row["diagnostic_subclass"] else None,
            }

    records = []
    with open(PTBXL_DIR / "ptbxl_database.csv", newline="") as f:
        for row in csv.DictReader(f):
            scp = ast.literal_eval(row["scp_codes"])
            keys = set(scp.keys())
            records.append(
                {
                    "ecg_id": int(row["ecg_id"]),
                    "patient_id": int(float(row["patient_id"])),
                    "fold": int(row["strat_fold"]),
                    "filename_hr": row["filename_hr"],
                    "superdiagnostic": sorted(
                        {scp_meta[k]["super"] for k in keys if k in scp_meta and scp_meta[k]["super"]}
                    ),
                    "subdiagnostic": sorted(
                        {scp_meta[k]["sub"] for k in keys if k in scp_meta and scp_meta[k]["sub"]}
                    ),
                    "diagnostic": sorted({k for k in keys if k in scp_meta and scp_meta[k]["diag"]}),
                    "form": sorted({k for k in keys if k in scp_meta and scp_meta[k]["form"]}),
                    "rhythm": sorted({k for k in keys if k in scp_meta and scp_meta[k]["rhythm"]}),
                    "all": sorted({k for k in keys if k in scp_meta}),
                    "scp_codes": sorted(keys),
                }
            )
    return records, scp_meta


EXPECTED_FEATURE_SHAPES: dict[str, tuple[int, ...]] = {
    "intrinsic": (364,),
    "torso": (1384,),
    "atrial": (251,),
    "rhythm": (55,),
    "raw_beat": (1200,),
    "waveform_rich": (2037,),
}


def _validate_ptbxl_cache(
    arrays: dict[str, np.ndarray],
    expected_ecg_ids: np.ndarray,
    cache_path: Path,
    required_keys: list[str],
) -> None:
    """Validate that a cached PTB-XL feature archive matches expected ecg_id order and shapes."""
    if "ecg_id" not in arrays:
        raise ValueError(
            f"Feature cache {cache_path} lacks an 'ecg_id' index array and cannot be safely aligned. "
            "Delete the stale cache file and rerun to regenerate it with verified ecg_id alignment."
        )
    cached_ids = np.asarray(arrays["ecg_id"], dtype=np.int64)
    if cached_ids.shape != expected_ecg_ids.shape or not np.array_equal(cached_ids, expected_ecg_ids):
        raise ValueError(
            f"Feature cache {cache_path} ecg_id ordering or row count does not match ptbxl_database.csv "
            f"(cache len={len(cached_ids)}, expected len={len(expected_ecg_ids)}). "
            "Delete the stale cache file and rerun."
        )
    n_expected = len(expected_ecg_ids)
    for k in required_keys:
        if k not in arrays:
            raise ValueError(f"Feature cache {cache_path} is missing required key {k!r}.")
        exp_tail = EXPECTED_FEATURE_SHAPES.get(k)
        if arrays[k].shape[0] != n_expected or (exp_tail is not None and arrays[k].shape[1:] != exp_tail):
            raise ValueError(
                f"Feature cache {cache_path} array {k!r} has shape {arrays[k].shape}; "
                f"expected {(n_expected, *exp_tail) if exp_tail is not None else (n_expected,)}."
            )


def featurize_or_load(records: list[dict]) -> dict[str, np.ndarray]:
    expected_ids = np.array([r["ecg_id"] for r in records], dtype=np.int64)
    if CACHE_PATH.exists():
        print(f"Loading cached 0p-ECG features from {CACHE_PATH}...", flush=True)
        with np.load(CACHE_PATH) as z:
            arrays = {k: z[k] for k in z.files}
        _validate_ptbxl_cache(
            arrays, expected_ids, CACHE_PATH, required_keys=["intrinsic", "torso", "atrial", "rhythm", "raw_beat"]
        )
    else:
        n_workers = min(10, os.cpu_count() or 4)
        paths = [r["filename_hr"] for r in records]
        print(f"Featurizing {len(paths)} 500 Hz PTB-XL ECGs across {n_workers} CPU cores...", flush=True)
        t0 = time.perf_counter()
        keys = ["intrinsic", "torso", "atrial", "rhythm", "track", "raw_beat", "waveform_rich"]
        out = {k: [] for k in keys}
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for idx, res in enumerate(ex.map(_featurize_one, paths, chunksize=64), 1):
                for k in keys:
                    out[k].append(res[k])
                if idx % 2500 == 0 or idx == len(paths):
                    dt = time.perf_counter() - t0
                    print(f"  {idx:5d}/{len(paths)} done ({dt:5.1f}s, {1000*dt/idx:.2f} ms/ECG wall)", flush=True)
        arrays = {k: np.stack(v, axis=0) for k, v in out.items()}
        arrays["ecg_id"] = expected_ids
        np.savez(CACHE_PATH, **arrays)

    if "waveform_rich" not in arrays:
        if WAVEFORM_RICH_CACHE.exists():
            print(f"Loading cached beat-retaining waveform features from {WAVEFORM_RICH_CACHE}...", flush=True)
            with np.load(WAVEFORM_RICH_CACHE) as zw:
                wf_loaded = {k: zw[k] for k in zw.files}
            _validate_ptbxl_cache(
                wf_loaded, expected_ids, WAVEFORM_RICH_CACHE, required_keys=["waveform_rich"]
            )
            arrays["waveform_rich"] = wf_loaded["waveform_rich"]
        else:
            n_workers = min(10, os.cpu_count() or 4)
            paths = [r["filename_hr"] for r in records]
            print(
                f"Extracting beat-retaining waveform baseline (2,037D) for {len(paths)} PTB-XL ECGs "
                f"across {n_workers} CPU cores...",
                flush=True,
            )
            t0 = time.perf_counter()
            vecs = []
            with ProcessPoolExecutor(max_workers=n_workers) as ex:
                for idx, v in enumerate(ex.map(_featurize_waveform_rich_one, paths, chunksize=64), 1):
                    vecs.append(v)
                    if idx % 5000 == 0 or idx == len(paths):
                        dt = time.perf_counter() - t0
                        print(f"  {idx:5d}/{len(paths)} done ({dt:5.1f}s)", flush=True)
            wf_arr = np.stack(vecs, axis=0)
            np.savez(WAVEFORM_RICH_CACHE, ecg_id=expected_ids, waveform_rich=wf_arr)
            arrays["waveform_rich"] = wf_arr
    else:
        _validate_ptbxl_cache(arrays, expected_ids, CACHE_PATH, required_keys=["waveform_rich"])

    return arrays


def load_ptbxl_plus_table(csv_path: Path, ecg_ids: list[int]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Load a PTB-XL+ feature CSV strictly aligned by `ecg_id` (dropping `ecg_id` from features).
    Returns (matrix [N, D] float64 with NaN for missing cells/rows, present_mask [N] bool, col_names).
    """
    if not csv_path.exists():
        raise FileNotFoundError(
            f"PTB-XL+ feature table not found at {csv_path}. "
            "Run `python scripts/download_data.py --dataset ptbxl_plus` first."
        )
    with open(csv_path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        id_idx = header.index("ecg_id")
        feat_cols = [c for j, c in enumerate(header) if j != id_idx]
        n_feat = len(feat_cols)

        by_id: dict[int, list[float]] = {}
        for row in reader:
            eid = int(float(row[id_idx]))
            vals = []
            for j, val in enumerate(row):
                if j == id_idx:
                    continue
                if val == "" or val.lower() in ("nan", "na", "none", "null"):
                    vals.append(np.nan)
                else:
                    vals.append(float(val))
            by_id[eid] = vals

    mat = np.full((len(ecg_ids), n_feat), np.nan, dtype=np.float64)
    present = np.zeros(len(ecg_ids), dtype=bool)
    for i, eid in enumerate(ecg_ids):
        row_vals = by_id.get(eid)
        if row_vals is not None:
            mat[i] = row_vals
            present[i] = True
    return mat, present, feat_cols


def build_label_matrix(records: list[dict], idx: np.ndarray, field: str, classes: list[str]) -> np.ndarray:
    Y = np.zeros((len(idx), len(classes)), dtype=np.float32)
    c2i = {c: i for i, c in enumerate(classes)}
    for row_i, rec_i in enumerate(idx):
        for tag in records[rec_i][field]:
            if tag in c2i:
                Y[row_i, c2i[tag]] = 1.0
    return Y


def build_task_specs(records: list[dict], g_idx: np.ndarray, v_idx: np.ndarray, t_idx: np.ndarray) -> dict[str, dict]:
    specs: dict[str, dict] = {}
    for task in OFFICIAL_TASKS:
        classes = sorted({c for r in records for c in r[task]})
        gm = np.array([len(records[i][task]) > 0 for i in g_idx], dtype=bool)
        vm = np.array([len(records[i][task]) > 0 for i in v_idx], dtype=bool)
        tm = np.array([len(records[i][task]) > 0 for i in t_idx], dtype=bool)
        Yg = build_label_matrix(records, g_idx[gm], task, classes)
        Yv = build_label_matrix(records, v_idx[vm], task, classes)
        Yt = build_label_matrix(records, t_idx[tm], task, classes)
        specs[task] = {
            "classes": classes,
            "gm": gm,
            "vm": vm,
            "tm": tm,
            "Yg": Yg,
            "Yv": Yv,
            "Yt": Yt,
            "test_patient_ids": np.array([records[i]["patient_id"] for i in t_idx[tm]], dtype=np.int64),
            "test_ecg_ids": np.array([records[i]["ecg_id"] for i in t_idx[tm]], dtype=np.int64),
        }
    return specs


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    ece = 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (y_prob >= lo) & (y_prob < hi + (1e-9 if b == n_bins - 1 else 0.0))
        if np.any(mask):
            ece += float(np.mean(mask)) * abs(float(np.mean(y_true[mask])) - float(np.mean(y_prob[mask])))
    return ece


def _summarize_task_run(res_by_task: dict[str, dict], task_specs: dict[str, dict], scorer: str) -> dict[str, dict]:
    out = {}
    for task in OFFICIAL_TASKS:
        Yt = task_specs[task]["Yt"]
        sc_t = res_by_task[task]["test_scores"]
        auc = safe_macro_auroc(Yt, sc_t)
        ap = safe_macro_auprc(Yt, sc_t)
        entry = {
            "auroc": round(auc, 4),
            "auprc": round(ap, 4),
            "val_auroc": round(float(res_by_task[task]["val_auroc"]), 4),
            "n_classes": int(Yt.shape[1]),
            "n_test": int(Yt.shape[0]),
        }
        if scorer == "retrieval":
            entry["reg"] = res_by_task[task]["reg"]
            entry["temp"] = res_by_task[task]["temp"]
        else:
            entry["C"] = res_by_task[task]["C"]
        out[task] = entry
    return out


def _print_6task_table(title: str, rows: list[tuple[str, dict[str, dict]]]) -> None:
    print("\n" + "=" * 116)
    print(title)
    print("=" * 116)
    hdr = (
        f"{'Method':<44} | {'super(5)':>8} | {'sub(23)':>8} | {'diag(44)':>8} | "
        f"{'form(19)':>8} | {'rhy(12)':>8} | {'all(71)':>8}"
    )
    print(hdr)
    print("-" * len(hdr))
    for name, task_dict in rows:
        vals = [f"{task_dict[t]['auroc']:.4f}" for t in OFFICIAL_TASKS]
        print(f"{name:<44} | " + " | ".join(f"{v:>8}" for v in vals))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run upgraded PTB-XL benchmarks for zerop_ecg.")
    parser.add_argument("--n-boot", type=int, default=1000, help="Paired patient-clustered bootstrap resamples.")
    parser.add_argument("--no-save-predictions", action="store_true", help="Skip saving Fold-10 prediction archive.")
    args = parser.parse_args()

    t_start = time.perf_counter()
    records, scp_meta = load_ptbxl_metadata()
    ecg_ids = [r["ecg_id"] for r in records]
    arrays = featurize_or_load(records)

    # Load PTB-XL+ feature tables strictly aligned by ecg_id
    unig_raw, unig_pres, unig_cols = load_ptbxl_plus_table(PTBXL_PLUS_DIR / "unig_features.csv", ecg_ids)
    deli_raw, deli_pres, deli_cols = load_ptbxl_plus_table(PTBXL_PLUS_DIR / "ecgdeli_features.csv", ecg_ids)
    sl12_raw, sl12_pres, sl12_cols = load_ptbxl_plus_table(PTBXL_PLUS_DIR / "12sl_features.csv", ecg_ids)

    complete_mask = unig_pres & deli_pres & sl12_pres
    g_idx_all = np.array([i for i, r in enumerate(records) if r["fold"] <= 8], dtype=np.int64)
    v_idx_all = np.array([i for i, r in enumerate(records) if r["fold"] == 9], dtype=np.int64)
    t_idx_all = np.array([i for i, r in enumerate(records) if r["fold"] == 10], dtype=np.int64)

    g_idx_cc = np.array([i for i in g_idx_all if complete_mask[i]], dtype=np.int64)
    v_idx_cc = np.array([i for i in v_idx_all if complete_mask[i]], dtype=np.int64)
    t_idx_cc = np.array([i for i in t_idx_all if complete_mask[i]], dtype=np.int64)

    print(
        f"\nPTB-XL alignment: all_aligned=(gal={len(g_idx_all)}, val={len(v_idx_all)}, test={len(t_idx_all)}), "
        f"complete_case=(gal={len(g_idx_cc)}, val={len(v_idx_cc)}, test={len(t_idx_cc)})",
        flush=True,
    )
    print(
        f"PTB-XL+ raw rows present: Uni-G={int(unig_pres.sum())}/{len(records)} ({len(unig_cols)} cols), "
        f"ECGDeli={int(deli_pres.sum())}/{len(records)} ({len(deli_cols)} cols), "
        f"12SL={int(sl12_pres.sum())}/{len(records)} ({len(sl12_cols)} cols)",
        flush=True,
    )

    task_specs_all = build_task_specs(records, g_idx_all, v_idx_all, t_idx_all)
    task_specs_cc = build_task_specs(records, g_idx_cc, v_idx_cc, t_idx_cc)

    # Fold-1-to-8-only imputation for PTB-XL+ feature tables (all aligned)
    unig_g, unig_v, unig_t = fit_fold_imputation(
        unig_raw[g_idx_all], unig_raw[v_idx_all], unig_raw[t_idx_all], add_missing_indicators=True
    )
    deli_g, deli_v, deli_t = fit_fold_imputation(
        deli_raw[g_idx_all], deli_raw[v_idx_all], deli_raw[t_idx_all], add_missing_indicators=True
    )
    sl12_g, sl12_v, sl12_t = fit_fold_imputation(
        sl12_raw[g_idx_all], sl12_raw[v_idx_all], sl12_raw[t_idx_all], add_missing_indicators=True
    )

    # Complete-case Fold-1-to-8-only imputation
    unig_g_cc, unig_v_cc, unig_t_cc = fit_fold_imputation(
        unig_raw[g_idx_cc], unig_raw[v_idx_cc], unig_raw[t_idx_cc], add_missing_indicators=True
    )
    deli_g_cc, deli_v_cc, deli_t_cc = fit_fold_imputation(
        deli_raw[g_idx_cc], deli_raw[v_idx_cc], deli_raw[t_idx_cc], add_missing_indicators=True
    )
    sl12_g_cc, sl12_v_cc, sl12_t_cc = fit_fold_imputation(
        sl12_raw[g_idx_cc], sl12_raw[v_idx_cc], sl12_raw[t_idx_cc], add_missing_indicators=True
    )

    X_zerop_all = np.hstack([arrays[k] for k in ALL_BLOCKS]).astype(np.float32)

    main_feature_sets_all: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {
        "median_beat": (arrays["raw_beat"][g_idx_all], arrays["raw_beat"][v_idx_all], arrays["raw_beat"][t_idx_all]),
        "beat_retaining_waveform": (
            arrays["waveform_rich"][g_idx_all],
            arrays["waveform_rich"][v_idx_all],
            arrays["waveform_rich"][t_idx_all],
        ),
        "ecgdeli": (deli_g, deli_v, deli_t),
        "unig": (unig_g, unig_v, unig_t),
        "12sl": (sl12_g, sl12_v, sl12_t),
        "zerop_ecg": (X_zerop_all[g_idx_all], X_zerop_all[v_idx_all], X_zerop_all[t_idx_all]),
        "zerop_plus_unig": (
            np.hstack([X_zerop_all[g_idx_all], unig_g]),
            np.hstack([X_zerop_all[v_idx_all], unig_v]),
            np.hstack([X_zerop_all[t_idx_all], unig_t]),
        ),
    }

    main_feature_sets_cc: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {
        "median_beat": (arrays["raw_beat"][g_idx_cc], arrays["raw_beat"][v_idx_cc], arrays["raw_beat"][t_idx_cc]),
        "beat_retaining_waveform": (
            arrays["waveform_rich"][g_idx_cc],
            arrays["waveform_rich"][v_idx_cc],
            arrays["waveform_rich"][t_idx_cc],
        ),
        "ecgdeli": (deli_g_cc, deli_v_cc, deli_t_cc),
        "unig": (unig_g_cc, unig_v_cc, unig_t_cc),
        "12sl": (sl12_g_cc, sl12_v_cc, sl12_t_cc),
        "zerop_ecg": (X_zerop_all[g_idx_cc], X_zerop_all[v_idx_cc], X_zerop_all[t_idx_cc]),
        "zerop_plus_unig": (
            np.hstack([X_zerop_all[g_idx_cc], unig_g_cc]),
            np.hstack([X_zerop_all[v_idx_cc], unig_v_cc]),
            np.hstack([X_zerop_all[t_idx_cc], unig_t_cc]),
        ),
    }

    results_json: dict = {
        "provenance": collect_run_provenance(ROOT),
        "split_sizes": {
            "all_aligned": {"gallery": int(len(g_idx_all)), "val": int(len(v_idx_all)), "test": int(len(t_idx_all))},
            "complete_case": {"gallery": int(len(g_idx_cc)), "val": int(len(v_idx_cc)), "test": int(len(t_idx_cc))},
            "missing_rows_by_table": {
                "unig": int((~unig_pres).sum()),
                "ecgdeli": int((~deli_pres).sum()),
                "12sl": int((~sl12_pres).sum()),
                "missing_unig_folds": [int(records[i]["fold"]) for i in np.where(~unig_pres)[0]],
            },
        },
        "feature_dims": {
            **{k: int(arrays[k].shape[1]) for k in ALL_BLOCKS},
            "torso_subblocks": {k: int(sl.stop - sl.start) for k, sl in TORSO_SUBBLOCK_SLICES.items()},
            "median_beat": int(arrays["raw_beat"].shape[1]),
            "beat_retaining_waveform": int(arrays["waveform_rich"].shape[1]),
            "ecgdeli_raw": len(deli_cols),
            "ecgdeli_imputed_with_indicators": int(deli_g.shape[1]),
            "unig_raw": len(unig_cols),
            "unig_imputed_with_indicators": int(unig_g.shape[1]),
            "12sl_raw": len(sl12_cols),
            "12sl_imputed_with_indicators": int(sl12_g.shape[1]),
            "zerop_plus_unig": int(X_zerop_all.shape[1] + unig_g.shape[1]),
        },
        "validation_grids": {
            "retrieval_reg": list(RETRIEVAL_REG_GRID),
            "retrieval_temp": list(RETRIEVAL_TEMP_GRID),
            "logreg_C": list(LOGREG_C_GRID),
            "csls_k": 20,
            "clip": 6.0,
        },
    }

    # Store Fold-10 test score matrices for paired bootstrap and prediction export
    f10_scores: dict[str, dict[str, np.ndarray]] = {}

    # =========================================================================
    # BENCHMARK 1: Head-to-Head Comparison Across All 6 PTB-XL Tasks
    # =========================================================================
    print("\nRunning Benchmark 1 (All 21,799 aligned records): Retrieval & L2 LogReg...", flush=True)
    b1_ret_all: dict[str, dict] = {}
    b1_lr_all: dict[str, dict] = {}
    for name, (Xg, Xv, Xt) in main_feature_sets_all.items():
        t0 = time.perf_counter()
        ret_res = tune_and_score_retrieval_tasks(Xg, Xv, Xt, task_specs_all)
        dt_r = time.perf_counter() - t0
        b1_ret_all[name] = _summarize_task_run(ret_res, task_specs_all, "retrieval")
        f10_scores[f"retrieval__{name}"] = {t: ret_res[t]["test_scores"] for t in OFFICIAL_TASKS}

        t0 = time.perf_counter()
        lr_res = tune_and_score_logreg_tasks(Xg, Xv, Xt, task_specs_all)
        dt_l = time.perf_counter() - t0
        b1_lr_all[name] = _summarize_task_run(lr_res, task_specs_all, "logreg")
        f10_scores[f"logreg__{name}"] = {t: lr_res[t]["test_scores"] for t in OFFICIAL_TASKS}
        print(
            f"  [all-aligned] {name:<24s} (D={Xg.shape[1]:4d}): "
            f"ret all={b1_ret_all[name]['all']['auroc']:.4f} ({dt_r:4.1f}s) | "
            f"lr all={b1_lr_all[name]['all']['auroc']:.4f} ({dt_l:4.1f}s)",
            flush=True,
        )

    _print_6task_table(
        "BENCHMARK 1a: Gradient-Free Retrieval (ZCA + CSLS + vMF LSE-LLR, Fold-9 Grid, All 21,799 Aligned)",
        [(k, b1_ret_all[k]) for k in main_feature_sets_all],
    )
    _print_6task_table(
        "BENCHMARK 1b: Supervised Linear Probe (L2 LogisticRegression, Fold-9 Grid, All 21,799 Aligned)",
        [(k, b1_lr_all[k]) for k in main_feature_sets_all],
    )

    print("\nRunning Benchmark 1 (Complete-case 21,795 records) check...", flush=True)
    b1_ret_cc: dict[str, dict] = {}
    b1_lr_cc: dict[str, dict] = {}
    for name, (Xg, Xv, Xt) in main_feature_sets_cc.items():
        ret_res = tune_and_score_retrieval_tasks(Xg, Xv, Xt, task_specs_cc)
        lr_res = tune_and_score_logreg_tasks(Xg, Xv, Xt, task_specs_cc)
        b1_ret_cc[name] = _summarize_task_run(ret_res, task_specs_cc, "retrieval")
        b1_lr_cc[name] = _summarize_task_run(lr_res, task_specs_cc, "logreg")
        print(
            f"  [complete-case] {name:<22s}: ret all={b1_ret_cc[name]['all']['auroc']:.4f} | "
            f"lr all={b1_lr_cc[name]['all']['auroc']:.4f}",
            flush=True,
        )

    results_json["benchmark1_head_to_head"] = {
        "all_aligned": {"retrieval": b1_ret_all, "logreg": b1_lr_all},
        "complete_case": {"retrieval": b1_ret_cc, "logreg": b1_lr_cc},
    }

    # =========================================================================
    # BENCHMARK 2: Unconfounded Metric Ablation Ladder (Unified 2,054D 0p-ECG)
    # =========================================================================
    print("\nRunning Benchmark 2: Unconfounded Metric Ablation Ladder (Unified 2,054D)...", flush=True)
    Xz_g, Xz_v, Xz_t = main_feature_sets_all["zerop_ecg"]
    ladder_configs = [
        ("L0a_raw_cosine_csls0", dict(standardize=False, gamma=0.0, csls_k=0)),
        ("L0b_raw_cosine_plus_csls", dict(standardize=False, gamma=0.0, csls_k=20)),
        ("L1_winsor_diag_zscore_plus_csls", dict(standardize=True, gamma=0.0, csls_k=20)),
        ("L2_zca_power_whiten_plus_csls", dict(standardize=True, gamma=0.50, csls_k=20)),
    ]
    ladder_res: dict[str, dict] = {}
    for lname, cfg in ladder_configs:
        if lname == "L2_zca_power_whiten_plus_csls":
            ladder_res[lname] = b1_ret_all["zerop_ecg"]
            f10_scores[f"ladder__{lname}"] = f10_scores["retrieval__zerop_ecg"]
        else:
            r_l = tune_and_score_retrieval_tasks(Xz_g, Xz_v, Xz_t, task_specs_all, **cfg)
            ladder_res[lname] = _summarize_task_run(r_l, task_specs_all, "retrieval")
            f10_scores[f"ladder__{lname}"] = {t: r_l[t]["test_scores"] for t in OFFICIAL_TASKS}

    _print_6task_table(
        "BENCHMARK 2: Unconfounded Metric Ablation Ladder (Unified 2,054D 0p-ECG, Fold-9 Temp/Reg Grid)",
        [(k, ladder_res[k]) for k, _ in ladder_configs],
    )
    results_json["benchmark2_metric_ablation_ladder"] = ladder_res

    # =========================================================================
    # BENCHMARK 3: Single-Block, Torso Sub-Block, and Leave-One-Block-Out Ablations
    # =========================================================================
    print("\nRunning Benchmark 3: Feature Block & Leave-One-Block-Out Ablations...", flush=True)
    ablation_mats: dict[str, np.ndarray] = {
        "only_intrinsic": arrays["intrinsic"],
        "only_torso": arrays["torso"],
        "only_torso_phase_warped": arrays["torso"][:, TORSO_SUBBLOCK_SLICES["torso_phase_warped"]],
        "only_torso_clinical": arrays["torso"][:, TORSO_SUBBLOCK_SLICES["torso_clinical"]],
        "only_torso_spectral": arrays["torso"][:, TORSO_SUBBLOCK_SLICES["torso_spectral"]],
        "only_atrial": arrays["atrial"],
        "only_rhythm": arrays["rhythm"],
        "minus_intrinsic": np.hstack([arrays["torso"], arrays["atrial"], arrays["rhythm"]]),
        "minus_torso": np.hstack([arrays["intrinsic"], arrays["atrial"], arrays["rhythm"]]),
        "minus_atrial": np.hstack([arrays["intrinsic"], arrays["torso"], arrays["rhythm"]]),
        "minus_rhythm": np.hstack([arrays["intrinsic"], arrays["torso"], arrays["atrial"]]),
    }

    b3_ret: dict[str, dict] = {"full_zerop_ecg": b1_ret_all["zerop_ecg"]}
    b3_lr: dict[str, dict] = {"full_zerop_ecg": b1_lr_all["zerop_ecg"]}
    for aname, Amat in ablation_mats.items():
        Amat = Amat.astype(np.float32)
        Xg, Xv, Xt = Amat[g_idx_all], Amat[v_idx_all], Amat[t_idx_all]
        r_ret = tune_and_score_retrieval_tasks(Xg, Xv, Xt, task_specs_all)
        r_lr = tune_and_score_logreg_tasks(Xg, Xv, Xt, task_specs_all)
        b3_ret[aname] = _summarize_task_run(r_ret, task_specs_all, "retrieval")
        b3_lr[aname] = _summarize_task_run(r_lr, task_specs_all, "logreg")
        f10_scores[f"retrieval__{aname}"] = {t: r_ret[t]["test_scores"] for t in OFFICIAL_TASKS}
        f10_scores[f"logreg__{aname}"] = {t: r_lr[t]["test_scores"] for t in OFFICIAL_TASKS}
        print(
            f"  [ablation] {aname:<24s} (D={Amat.shape[1]:4d}): "
            f"ret all={b3_ret[aname]['all']['auroc']:.4f} | lr all={b3_lr[aname]['all']['auroc']:.4f}",
            flush=True,
        )

    ablation_order = ["full_zerop_ecg"] + list(ablation_mats.keys())
    _print_6task_table(
        "BENCHMARK 3a: Single-Block & Leave-One-Block-Out Ablations (Whitened Retrieval, Fold-9 Grid)",
        [(k, b3_ret[k]) for k in ablation_order],
    )
    _print_6task_table(
        "BENCHMARK 3b: Single-Block & Leave-One-Block-Out Ablations (L2 LogisticRegression, Fold-9 Grid)",
        [(k, b3_lr[k]) for k in ablation_order],
    )
    results_json["benchmark3_feature_ablations"] = {"retrieval": b3_ret, "logreg": b3_lr}

    # =========================================================================
    # BENCHMARK 4: Paired Patient-Clustered Bootstrap (1,000 Resamples, Fold 10)
    # =========================================================================
    print(f"\nRunning Benchmark 4: Paired Patient-Clustered Bootstrap ({args.n_boot} resamples)...", flush=True)
    comparisons = [
        ("zerop_vs_beat_retaining_ret", "retrieval__zerop_ecg", "retrieval__beat_retaining_waveform"),
        ("zerop_vs_beat_retaining_lr", "logreg__zerop_ecg", "logreg__beat_retaining_waveform"),
        ("zerop_vs_median_beat_ret", "retrieval__zerop_ecg", "retrieval__median_beat"),
        ("zerop_vs_median_beat_lr", "logreg__zerop_ecg", "logreg__median_beat"),
        ("zerop_vs_unig_ret", "retrieval__zerop_ecg", "retrieval__unig"),
        ("zerop_vs_unig_lr", "logreg__zerop_ecg", "logreg__unig"),
        ("zerop_vs_ecgdeli_ret", "retrieval__zerop_ecg", "retrieval__ecgdeli"),
        ("zerop_vs_ecgdeli_lr", "logreg__zerop_ecg", "logreg__ecgdeli"),
        ("zerop_vs_12sl_ret", "retrieval__zerop_ecg", "retrieval__12sl"),
        ("zerop_vs_12sl_lr", "logreg__zerop_ecg", "logreg__12sl"),
        ("zerop_plus_unig_vs_unig_ret", "retrieval__zerop_plus_unig", "retrieval__unig"),
        ("zerop_plus_unig_vs_unig_lr", "logreg__zerop_plus_unig", "logreg__unig"),
        ("zerop_plus_unig_vs_zerop_ret", "retrieval__zerop_plus_unig", "retrieval__zerop_ecg"),
        ("zerop_plus_unig_vs_zerop_lr", "logreg__zerop_plus_unig", "logreg__zerop_ecg"),
        ("zerop_vs_minus_intrinsic_ret", "retrieval__zerop_ecg", "retrieval__minus_intrinsic"),
        ("zerop_vs_minus_intrinsic_lr", "logreg__zerop_ecg", "logreg__minus_intrinsic"),
        ("zerop_vs_minus_torso_ret", "retrieval__zerop_ecg", "retrieval__minus_torso"),
        ("zerop_vs_minus_torso_lr", "logreg__zerop_ecg", "logreg__minus_torso"),
        ("zerop_vs_minus_atrial_ret", "retrieval__zerop_ecg", "retrieval__minus_atrial"),
        ("zerop_vs_minus_atrial_lr", "logreg__zerop_ecg", "logreg__minus_atrial"),
        ("zerop_vs_minus_rhythm_ret", "retrieval__zerop_ecg", "retrieval__minus_rhythm"),
        ("zerop_vs_minus_rhythm_lr", "logreg__zerop_ecg", "logreg__minus_rhythm"),
        ("zerop_ret_vs_lr", "retrieval__zerop_ecg", "logreg__zerop_ecg"),
        ("unig_ret_vs_lr", "retrieval__unig", "logreg__unig"),
        ("ecgdeli_ret_vs_lr", "retrieval__ecgdeli", "logreg__ecgdeli"),
        ("12sl_ret_vs_lr", "retrieval__12sl", "logreg__12sl"),
        ("beat_retaining_ret_vs_lr", "retrieval__beat_retaining_waveform", "logreg__beat_retaining_waveform"),
    ]
    boot_results: dict[str, dict] = {}
    for cname, key_a, key_b in comparisons:
        boot_results[cname] = {"model_a": key_a, "model_b": key_b, "tasks": {}}
        for task in OFFICIAL_TASKS:
            spec = task_specs_all[task]
            boot_results[cname]["tasks"][task] = paired_cluster_bootstrap_auroc(
                spec["Yt"],
                f10_scores[key_a][task],
                f10_scores[key_b][task],
                spec["test_patient_ids"],
                n_boot=args.n_boot,
                seed=42,
            )
        all_b = boot_results[cname]["tasks"]["all"]
        sup_b = boot_results[cname]["tasks"]["superdiagnostic"]
        print(
            f"  {cname:<30s} | all(71): {all_b['delta']:+.4f} [{all_b['ci95_lo']:+.4f}, {all_b['ci95_hi']:+.4f}] "
            f"| super(5): {sup_b['delta']:+.4f} [{sup_b['ci95_lo']:+.4f}, {sup_b['ci95_hi']:+.4f}]",
            flush=True,
        )
    results_json["benchmark4_paired_bootstrap"] = {
        "n_boot": args.n_boot,
        "cluster_unit": "patient_id",
        "comparisons": boot_results,
    }

    # =========================================================================
    # BENCHMARK 5: Calibration, Few-Shot Retrieval, and OOD Diagnostics (Unified 2054D)
    # =========================================================================
    print("\nRunning Benchmark 5: Calibration, Few-Shot Retrieval, and OOD Diagnostics...", flush=True)
    best_all_reg = b1_ret_all["zerop_ecg"]["all"]["reg"]
    best_all_temp = b1_ret_all["zerop_ecg"]["all"]["temp"]
    idx_uni = WhitenedZeroPIndex(
        {"x": Xz_g}, ["x"], gamma=0.50, reg=best_all_reg, csls_k=20, temp=best_all_temp, clip=6.0
    )
    S_uni_v = idx_uni.similarity({"x": Xz_v})
    S_uni_t = idx_uni.similarity({"x": Xz_t})

    super_classes = ["NORM", "MI", "STTC", "CD", "HYP"]
    Y_g_cal = np.hstack([
        build_label_matrix(records, g_idx_all, "superdiagnostic", super_classes),
        build_label_matrix(records, g_idx_all, "rhythm", ["AFIB"]),
    ])
    Y_v_cal = np.hstack([
        build_label_matrix(records, v_idx_all, "superdiagnostic", super_classes),
        build_label_matrix(records, v_idx_all, "rhythm", ["AFIB"]),
    ])
    Y_t_cal = np.hstack([
        build_label_matrix(records, t_idx_all, "superdiagnostic", super_classes),
        build_label_matrix(records, t_idx_all, "rhythm", ["AFIB"]),
    ])
    sc_cal_v = idx_uni.score_labels({"x": Xz_v}, Y_g_cal, sim_matrix=S_uni_v)
    sc_cal_t = idx_uni.score_labels({"x": Xz_t}, Y_g_cal, sim_matrix=S_uni_t)

    cal_res = {}
    for j, cname in enumerate(super_classes + ["AFIB"]):
        p_pt, p_lo, p_hi = simplified_venn_abers(sc_cal_v[:, j], Y_v_cal[:, j], sc_cal_t[:, j])
        auc = float(roc_auc_score(Y_t_cal[:, j], p_pt))
        ece = compute_ece(Y_t_cal[:, j], p_pt, n_bins=10)
        va_w = float(np.mean(p_hi - p_lo))
        thr = conformal_recall_threshold(sc_cal_v[:, j], Y_v_cal[:, j], target_fnr=0.10)
        preds = (sc_cal_t[:, j] >= thr).astype(int)
        rec = float(np.mean(preds[Y_t_cal[:, j] == 1]))
        fpr = float(np.mean(preds[Y_t_cal[:, j] == 0]))
        cal_res[cname] = {
            "auroc": round(auc, 4),
            "ece": round(ece, 4),
            "va_width": round(va_w, 4),
            "conformal_90_recall": round(rec, 4),
            "conformal_90_fpr": round(fpr, 4),
        }
    results_json["benchmark5_calibration"] = cal_res

    # Few-shot rare-class retrieval
    rare_codes = ["CLBBB", "CRBBB", "WPW", "AFLT", "LAFB", "1AVB"]
    Y_g_scp = build_label_matrix(records, g_idx_all, "scp_codes", rare_codes)
    Y_t_scp = build_label_matrix(records, t_idx_all, "scp_codes", rare_codes)
    rng_fs = np.random.default_rng(42)
    fewshot_res = {}
    for j, code in enumerate(rare_codes):
        pos_g = np.where(Y_g_scp[:, j] == 1)[0]
        neg_g = np.where(Y_g_scp[:, j] == 0)[0]
        n_tpos = int(Y_t_scp[:, j].sum())
        sc_full = idx_uni.score_labels({"x": Xz_t}, Y_g_scp[:, j : j + 1], sim_matrix=S_uni_t)[:, 0]
        auc_full = float(roc_auc_score(Y_t_scp[:, j], sc_full))
        aucs_n = {}
        for n_shot in (10, 25):
            if len(pos_g) < n_shot:
                continue
            trial_aucs = []
            for _ in range(5):
                sel_pos = rng_fs.choice(pos_g, size=n_shot, replace=False)
                sel_neg = rng_fs.choice(neg_g, size=500, replace=False)
                sub_g = np.concatenate([sel_pos, sel_neg])
                sub_y = np.concatenate([np.ones(n_shot), np.zeros(500)]).astype(np.float32)[:, None]
                sc_fs = idx_uni.score_labels({"x": Xz_t}, sub_y, sim_matrix=S_uni_t[:, sub_g])[:, 0]
                trial_aucs.append(float(roc_auc_score(Y_t_scp[:, j], sc_fs)))
            aucs_n[str(n_shot)] = round(float(np.mean(trial_aucs)), 4)
        fewshot_res[code] = {"n_test": n_tpos, "full": round(auc_full, 4), **aucs_n}
    results_json["benchmark5_fewshot"] = fewshot_res

    # OOD diagnostics on unified 2,054D index
    real_ood = idx_uni.ood_diagnostics({"x": Xz_t})
    real_max_csls = np.max(S_uni_t, axis=1)
    rng_ood = np.random.default_rng(123)
    t_grid = np.arange(2500)[:, None] / 250.0
    ood_signals = {
        "gaussian_noise_0p5mv": rng_ood.normal(0.0, 0.5, size=(2500, 12)),
        "powerline_60hz_drift": 0.4 * np.sin(2 * np.pi * 60.0 * t_grid)
        + 0.2 * np.sin(2 * np.pi * 0.2 * t_grid)
        + rng_ood.normal(0, 0.01, (2500, 12)),
        "powerline_50hz": 0.5 * np.sin(2 * np.pi * 50.0 * t_grid) + rng_ood.normal(0, 0.005, (2500, 12)),
        "near_flatline_1uv": rng_ood.normal(0.0, 0.001, size=(2500, 12)),
        "square_wave_saturation": 5.0 * np.sign(np.sin(2 * np.pi * 2.0 * t_grid)) * np.ones((1, 12)),
    }
    ood_res = {
        "real_fold10_mahalanobis_p50": round(float(np.median(real_ood["mahalanobis_radius"])), 3),
        "real_fold10_mahalanobis_p95": round(float(np.percentile(real_ood["mahalanobis_radius"], 95)), 3),
        "real_fold10_mahalanobis_p99": round(float(np.percentile(real_ood["mahalanobis_radius"], 99)), 3),
        "corrupted_cases": {},
    }
    for name, sig in ood_signals.items():
        feats = extract_0p_ecg(sig, fs=250.0)
        xq = np.hstack([feats[k] for k in ALL_BLOCKS])[None, :].astype(np.float32)
        diag = idx_uni.ood_diagnostics({"x": xq})
        mcsls = float(np.max(idx_uni.similarity({"x": xq})))
        csls_pct = float(np.mean(real_max_csls <= mcsls) * 100.0)
        rad = float(diag["mahalanobis_radius"][0])
        rad_pct = float(np.mean(real_ood["mahalanobis_radius"] <= rad) * 100.0)
        z5 = float(diag["outlier_z5_fraction"][0])
        ood_res["corrupted_cases"][name] = {
            "mahalanobis_radius": round(rad, 3),
            "real_test_radius_percentile": round(rad_pct, 2),
            "outlier_z5_fraction": round(z5, 4),
            "max_csls_similarity": round(mcsls, 4),
            "real_test_csls_percentile": round(csls_pct, 2),
        }
    results_json["benchmark5_ood"] = ood_res

    # =========================================================================
    # Per-record Fold-10 prediction archive + SHA-256 verification manifest
    # =========================================================================
    if not args.no_save_predictions:
        pred_arrays: dict[str, np.ndarray] = {
            "fold10_ecg_id": np.array([records[i]["ecg_id"] for i in t_idx_all], dtype=np.int64),
            "fold10_patient_id": np.array([records[i]["patient_id"] for i in t_idx_all], dtype=np.int64),
        }
        for task in OFFICIAL_TASKS:
            spec = task_specs_all[task]
            pred_arrays[f"mask__{task}"] = spec["tm"].astype(np.bool_)
            pred_arrays[f"y_true__{task}"] = spec["Yt"].astype(np.uint8)
            pred_arrays[f"classes__{task}"] = np.array(spec["classes"], dtype="U32")
            for mkey, tmap in f10_scores.items():
                pred_arrays[f"score__{mkey}__{task}"] = tmap[task].astype(np.float32)

        pred_path = PRED_DIR / "ptbxl_fold10_predictions.npz"
        pred_meta = save_predictions_npz(pred_path, pred_arrays)
        manifest_path = RESULTS_DIR / "predictions_manifest.json"
        manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        manifest["ptbxl_fold10"] = {
            "n_test_records": int(len(t_idx_all)),
            "n_test_patients": int(len(set(records[i]["patient_id"] for i in t_idx_all))),
            **pred_meta,
        }
        write_manifest(manifest_path, manifest)
        print(
            f"\nSaved Fold-10 per-record predictions to {pred_path} "
            f"({pred_meta['size_bytes'] / 1e6:.2f} MB, sha256={pred_meta['sha256'][:16]}...)",
            flush=True,
        )

    out_path = RESULTS_DIR / "ptbxl_tier1_results.json"
    out_path.write_text(json.dumps(results_json, indent=2) + "\n")
    print(f"Saved full PTB-XL results to {out_path} (total wall time {time.perf_counter() - t_start:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
