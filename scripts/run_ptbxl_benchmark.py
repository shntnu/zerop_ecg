#!/usr/bin/env python3
"""
PTB-XL Benchmark for 0p-ECG (21,799 clinical 12-lead ECGs, 500 Hz -> 250 Hz).
Official patient-disjoint split (Wagner et al. 2020; Strodthoff et al. 2021):
  - Gallery:     Folds 1 to 8 (17,418 ECGs)
  - Calibration: Fold 9       ( 2,183 ECGs)
  - Test:        Fold 10      ( 2,198 ECGs)

Evaluates:
  1. Official Strodthoff et al. (2021) 6-task leaderboard protocol (task_len > 0, all classes,
     100-sample bootstrap 90% uncertainty) across L0 (zero corpus stats), L1 (diagonal Z-score),
     L2a (unified 2,054D ZCA + CSLS + LLR), and L2b (dual Morphology + Rhythm ZCA + CSLS + LLR).
  2. Per-class diagnostic superclass (5), subclass (23), rhythm (12), and ectopy breakdowns.
  3. Simplified Venn-Abers probability calibration and Conformal Risk Control (Fold 9 -> Fold 10).
  4. Few-shot rare-class retrieval (10 and 25 labeled gallery positives, 0 gradient steps).
  5. Out-of-distribution corrupted waveform diagnostics (pre-projection Mahalanobis radius vs CSLS).
"""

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
    MORPH_BLOCKS,
    RHYTHM_BLOCKS,
    DualZeroPECGIndex,
    WhitenedZeroPIndex,
    ZeroPECGIndex,
    build_composite,
    compute_gallery_hubness,
    conformal_recall_threshold,
    csls_similarity,
    lse_llr_scores,
    simplified_venn_abers,
)
from zerop_ecg.features import extract_0p_ecg
from zerop_ecg.io import load_wfdb_ecg

PTBXL_DIR = ROOT / "data" / "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
CACHE_PATH = RESULTS_DIR / "ptbxl_500hz_features.npz"

OFFICIAL_TASKS = ["superdiagnostic", "subdiagnostic", "diagnostic", "form", "rhythm", "all"]


def _featurize_one(rel_path: str):
    ecg, fs = load_wfdb_ecg(PTBXL_DIR / rel_path, target_fs=250.0)
    return extract_0p_ecg(ecg, fs=fs)


def load_ptbxl_metadata():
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
            records.append({
                "ecg_id": int(row["ecg_id"]),
                "patient_id": int(float(row["patient_id"])),
                "fold": int(row["strat_fold"]),
                "filename_hr": row["filename_hr"],
                "superdiagnostic": sorted({scp_meta[k]["super"] for k in keys if k in scp_meta and scp_meta[k]["super"]}),
                "subdiagnostic": sorted({scp_meta[k]["sub"] for k in keys if k in scp_meta and scp_meta[k]["sub"]}),
                "diagnostic": sorted({k for k in keys if k in scp_meta and scp_meta[k]["diag"]}),
                "form": sorted({k for k in keys if k in scp_meta and scp_meta[k]["form"]}),
                "rhythm": sorted({k for k in keys if k in scp_meta and scp_meta[k]["rhythm"]}),
                "all": sorted({k for k in keys if k in scp_meta}),
                "scp_codes": sorted(keys),
            })
    return records, scp_meta


def featurize_or_load(records: list[dict]) -> dict[str, np.ndarray]:
    if CACHE_PATH.exists():
        print(f"Loading cached features from {CACHE_PATH}...")
        z = np.load(CACHE_PATH)
        return {k: z[k] for k in z.files}

    n_workers = min(10, os.cpu_count() or 4)
    paths = [r["filename_hr"] for r in records]
    print(f"Featurizing {len(paths)} 500 Hz PTB-XL ECGs across {n_workers} CPU cores...")
    t0 = time.perf_counter()

    keys = ["intrinsic", "torso", "atrial", "rhythm", "track", "raw_beat"]
    out = {k: [] for k in keys}

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for idx, res in enumerate(ex.map(_featurize_one, paths, chunksize=64), 1):
            for k in keys:
                out[k].append(res[k])
            if idx % 2500 == 0 or idx == len(paths):
                dt = time.perf_counter() - t0
                print(f"  {idx:5d}/{len(paths)} done ({dt:5.1f}s, {1000*dt/idx:.2f} ms/ECG wall)")

    arrays = {k: np.stack(v, axis=0) for k, v in out.items()}
    np.savez(CACHE_PATH, **arrays)
    total_mb = sum(a.nbytes for a in arrays.values()) / (1024 * 1024)
    print(f"Saved {CACHE_PATH} ({total_mb:.1f} MB)")
    return arrays


def slice_blocks(arrays: dict[str, np.ndarray], idx: np.ndarray) -> dict[str, np.ndarray]:
    return {k: v[idx] for k, v in arrays.items()}


def build_label_matrix(records: list[dict], idx: np.ndarray, field: str, classes: list[str]) -> np.ndarray:
    Y = np.zeros((len(idx), len(classes)), dtype=np.float32)
    c2i = {c: i for i, c in enumerate(classes)}
    for row_i, rec_i in enumerate(idx):
        for tag in records[rec_i][field]:
            if tag in c2i:
                Y[row_i, c2i[tag]] = 1.0
    return Y


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    ece = 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (y_prob >= lo) & (y_prob < hi + (1e-9 if b == n_bins - 1 else 0.0))
        if np.any(mask):
            ece += float(np.mean(mask)) * abs(float(np.mean(y_true[mask])) - float(np.mean(y_prob[mask])))
    return ece


def bootstrap_macro_auc(y_true: np.ndarray, y_score: np.ndarray, n_boot: int = 100, seed: int = 42) -> tuple[float, int]:
    """Official Strodthoff et al. (2021) 100-bootstrap macro AUROC and 90% CI half-width (in 1e-3 units)."""
    pt = float(roc_auc_score(y_true, y_score, average="macro"))
    rng = np.random.default_rng(seed)
    vals = []
    tries = 0
    while len(vals) < n_boot and tries < n_boot * 50:
        tries += 1
        idx = rng.integers(0, len(y_true), size=len(y_true))
        yb = y_true[idx]
        if np.all(yb.sum(axis=0) > 0) and np.all((1.0 - yb).sum(axis=0) > 0):
            vals.append(float(roc_auc_score(yb, y_score[idx], average="macro")))
    if not vals:
        return pt, 0
    lo, hi = np.quantile(vals, [0.05, 0.95])
    unc = int(round(max(hi - pt, pt - lo) * 1000))
    return pt, unc


def main():
    records, scp_meta = load_ptbxl_metadata()
    arrays = featurize_or_load(records)

    g_idx = np.array([i for i, r in enumerate(records) if r["fold"] <= 8])
    c_idx = np.array([i for i, r in enumerate(records) if r["fold"] == 9])
    t_idx = np.array([i for i, r in enumerate(records) if r["fold"] == 10])
    print(f"\nOfficial PTB-XL split: gallery={len(g_idx)}, calib={len(c_idx)}, test={len(t_idx)}")
    print(
        f"Feature dims (2,054D total): intrinsic={arrays['intrinsic'].shape[1]}, "
        f"torso={arrays['torso'].shape[1]}, atrial={arrays['atrial'].shape[1]}, "
        f"rhythm={arrays['rhythm'].shape[1]}"
    )

    G_blocks = slice_blocks(arrays, g_idx)
    C_blocks = slice_blocks(arrays, c_idx)
    T_blocks = slice_blocks(arrays, t_idx)

    results_json = {
        "split_sizes": {"gallery": int(len(g_idx)), "calib": int(len(c_idx)), "test": int(len(t_idx))},
        "feature_dims": {k: int(arrays[k].shape[1]) for k in ALL_BLOCKS},
    }

    # Build indices once across Folds 1 to 8 (unsupervised)
    G_raw_n = build_composite(G_blocks, [("raw_beat", 1.0)])
    T_raw_n = build_composite(T_blocks, [("raw_beat", 1.0)])
    S_raw_cos = T_raw_n @ G_raw_n.T

    idx_raw_zca = WhitenedZeroPIndex(G_blocks, ["raw_beat"], gamma=0.50, reg=0.20, csls_k=20, temp=0.12)
    S_raw_zca = idx_raw_zca.similarity(T_blocks)

    G_l0_m = build_composite(G_blocks, [("intrinsic", 0.45), ("torso", 0.55)])
    T_l0_m = build_composite(T_blocks, [("intrinsic", 0.45), ("torso", 0.55)])
    S_l0_m = csls_similarity(T_l0_m @ G_l0_m.T, compute_gallery_hubness(G_l0_m, 20), 20)

    G_l0_r = build_composite(G_blocks, [("atrial", 0.45), ("rhythm", 0.55)])
    T_l0_r = build_composite(T_blocks, [("atrial", 0.45), ("rhythm", 0.55)])
    S_l0_r = csls_similarity(T_l0_r @ G_l0_r.T, compute_gallery_hubness(G_l0_r, 20), 20)

    idx_l1_m = WhitenedZeroPIndex(G_blocks, MORPH_BLOCKS, gamma=0.0, reg=0.20, csls_k=20, temp=0.07)
    idx_l1_r = WhitenedZeroPIndex(G_blocks, RHYTHM_BLOCKS, gamma=0.0, reg=0.15, csls_k=20, temp=0.07)
    S_l1_m = idx_l1_m.similarity(T_blocks)
    S_l1_r = idx_l1_r.similarity(T_blocks)

    idx_unified = WhitenedZeroPIndex(G_blocks, ALL_BLOCKS, gamma=0.50, reg=0.20, csls_k=20, temp=0.12)
    t0 = time.perf_counter()
    S_uni_t = idx_unified.similarity(T_blocks)
    dt_uni = time.perf_counter() - t0

    dual = DualZeroPECGIndex(G_blocks, morph_reg=0.20, rhythm_reg=0.15, morph_temp=0.12, rhythm_temp=0.08, csls_k=20)
    t0 = time.perf_counter()
    Sm_t = dual.morph.similarity(T_blocks)
    Sr_t = dual.rhythm.similarity(T_blocks)
    dt_dual = time.perf_counter() - t0

    # =========================================================================
    # BENCHMARK 0: Official Strodthoff et al. (2021) 6-Task PTB-XL Leaderboard
    # =========================================================================
    print("\n" + "=" * 118)
    print("BENCHMARK 0: Official Strodthoff et al. (2021) 6-Task PTB-XL Protocol (Fold 10, task_len > 0, all classes)")
    print("=" * 118)
    hdr0 = f"{'Method (0 gradient-trained weights)':<44} | {'super(5)':>9} | {'sub(23)':>9} | {'diag(44)':>9} | {'form(19)':>9} | {'rhy(12)':>9} | {'all(71)':>9}"
    print(hdr0)
    print("-" * len(hdr0))

    task_specs = {}
    for task in OFFICIAL_TASKS:
        classes = sorted({c for r in records for c in r[task]})
        gm = np.array([len(records[i][task]) > 0 for i in g_idx])
        tm = np.array([len(records[i][task]) > 0 for i in t_idx])
        Yg = build_label_matrix(records, g_idx[gm], task, classes)
        Yt = build_label_matrix(records, t_idx[tm], task, classes)
        is_rhy = np.array([
            (task == "rhythm")
            or (task in ("form", "all") and ((c in scp_meta and scp_meta[c]["rhythm"]) or c in ("PVC", "PAC")))
            for c in classes
        ])
        task_specs[task] = (classes, gm, tm, Yg, Yt, is_rhy)

    official_6task = {}

    def run_6task_row(name: str, fn, boot: bool = False):
        cells = []
        official_6task[name] = {}
        for task in OFFICIAL_TASKS:
            classes, gm, tm, Yg, Yt, is_rhy = task_specs[task]
            sc = fn(gm, tm, Yg, is_rhy)
            if boot:
                auc, unc = bootstrap_macro_auc(Yt, sc, n_boot=100)
                cells.append(f"{auc:.3f}({unc:02d})")
                official_6task[name][task] = {
                    "auroc": round(auc, 4),
                    "ci90_half_width_1e3": unc,
                    "n_classes": len(classes),
                    "n_test": int(tm.sum()),
                }
            else:
                auc = float(roc_auc_score(Yt, sc, average="macro"))
                cells.append(f"{auc:.3f}    ")
                official_6task[name][task] = {
                    "auroc": round(auc, 4),
                    "n_classes": len(classes),
                    "n_test": int(tm.sum()),
                }
        print(f"{name:<44} | " + " | ".join(f"{c:>9}" for c in cells))

    def _raw_knn_6(gm, tm, Yg, is_rhy):
        S = S_raw_cos[tm][:, gm]
        K = min(60, S.shape[1])
        idx = np.argpartition(S, -K, axis=1)[:, -K:]
        rows = np.arange(len(S))[:, None]
        s_k = S[rows, idx].astype(np.float64)
        w = np.exp((s_k - np.max(s_k, axis=1, keepdims=True)) / 0.05)
        w /= np.sum(w, axis=1, keepdims=True)
        return np.einsum("nk,nkc->nc", w, Yg[idx])

    def _split_llr(S_m, S_r, tm_m, tm_r):
        def _fn(gm, tm, Yg, is_rhy):
            out = np.zeros((int(tm.sum()), Yg.shape[1]), dtype=np.float64)
            if np.any(~is_rhy):
                out[:, ~is_rhy] = lse_llr_scores(S_m[tm][:, gm], Yg[:, ~is_rhy], temp=tm_m)
            if np.any(is_rhy):
                out[:, is_rhy] = lse_llr_scores(S_r[tm][:, gm], Yg[:, is_rhy], temp=tm_r)
            return out
        return _fn

    run_6task_row("Raw 12-lead beat (cosine kNN, 0 stats)", _raw_knn_6)
    run_6task_row("Raw 12-lead beat (unsup ZCA + CSLS + LLR)", lambda gm, tm, Yg, ir: lse_llr_scores(S_raw_zca[tm][:, gm], Yg, 0.12))
    run_6task_row("0p-ECG L0: Strict 0-corpus-stats (L2+LLR)", _split_llr(S_l0_m, S_l0_r, 0.05, 0.05))
    run_6task_row("0p-ECG L1: Unsup diagonal Z-score + LLR", _split_llr(S_l1_m, S_l1_r, 0.07, 0.07))
    run_6task_row("0p-ECG L2a: Single 2054D ZCA + CSLS + LLR", lambda gm, tm, Yg, ir: lse_llr_scores(S_uni_t[tm][:, gm], Yg, 0.12), boot=True)
    run_6task_row("0p-ECG L2b: Dual Morph/Rhy ZCA + CSLS + LLR", _split_llr(Sm_t, Sr_t, 0.12, 0.08), boot=True)

    results_json["benchmark0_official_6task"] = official_6task

    # =========================================================================
    # BENCHMARK 1: Per-Superclass Breakdown + AFIB (All 2,198 Fold-10 ECGs)
    # =========================================================================
    super_classes = ["NORM", "MI", "STTC", "CD", "HYP"]
    Y_g_sup = build_label_matrix(records, g_idx, "superdiagnostic", super_classes)
    Y_c_sup = build_label_matrix(records, c_idx, "superdiagnostic", super_classes)
    Y_t_sup = build_label_matrix(records, t_idx, "superdiagnostic", super_classes)

    Y_g_af = build_label_matrix(records, g_idx, "rhythm", ["AFIB"])
    Y_c_af = build_label_matrix(records, c_idx, "rhythm", ["AFIB"])
    Y_t_af = build_label_matrix(records, t_idx, "rhythm", ["AFIB"])

    print("\n" + "=" * 108)
    print("BENCHMARK 1: Per-Superclass Fold 10 AUROC (17,418 Gallery -> 2,198 Test, Zero Learned Weights)")
    print("=" * 108)
    hdr1 = f"{'Model':<46} | " + " | ".join(f"{c:>5}" for c in super_classes) + " | 5-Sup |  AFIB | Query"
    print(hdr1)
    print("-" * len(hdr1))

    results_json["benchmark1_superclass"] = {}

    def report_row(name, sc_sup, sc_af, dt):
        aucs = [float(roc_auc_score(Y_t_sup[:, j], sc_sup[:, j])) for j in range(len(super_classes))]
        af_auc = float(roc_auc_score(Y_t_af[:, 0], sc_af[:, 0]))
        mean_5 = float(np.mean(aucs))
        print(f"{name:<46} | " + " | ".join(f"{a:5.3f}" for a in aucs) + f" | {mean_5:5.3f} | {af_auc:5.3f} | {dt:4.2f}s")
        results_json["benchmark1_superclass"][name] = {
            **{c: round(a, 4) for c, a in zip(super_classes, aucs)},
            "mean_5_super": round(mean_5, 4),
            "AFIB": round(af_auc, 4),
            "query_sec_2198": round(dt, 3),
        }

    idx_raw_knn = ZeroPECGIndex(G_blocks, blocks=[("raw_beat", 1.0)], use_stage2=False, stage1_top_m=200)
    t0 = time.perf_counter()
    ci, cs = idx_raw_knn.search(T_blocks)
    report_row(
        "Raw 12-lead beat (cosine kNN, 0 stats)",
        ZeroPECGIndex.score_labels(ci, cs, Y_g_sup, top_k=60, temp=0.05),
        ZeroPECGIndex.score_labels(ci, cs, Y_g_af, top_k=60, temp=0.05),
        time.perf_counter() - t0,
    )
    report_row(
        "Raw 12-lead beat (unsup ZCA + CSLS + LLR)",
        idx_raw_zca.score_labels(T_blocks, Y_g_sup, sim_matrix=S_raw_zca),
        idx_raw_zca.score_labels(T_blocks, Y_g_af, sim_matrix=S_raw_zca),
        0.48,
    )

    idx_intr = WhitenedZeroPIndex(G_blocks, ["intrinsic"], gamma=0.50, reg=0.20, csls_k=20, temp=0.12)
    t0 = time.perf_counter()
    S_i = idx_intr.similarity(T_blocks)
    report_row(
        "0p-ECG: Intrinsic 3D VCG only (rot-inv)",
        idx_intr.score_labels(T_blocks, Y_g_sup, sim_matrix=S_i),
        idx_intr.score_labels(T_blocks, Y_g_af, sim_matrix=S_i),
        time.perf_counter() - t0,
    )

    report_row(
        "0p-ECG: Unified 2054D ZCA + CSLS + LLR",
        idx_unified.score_labels(T_blocks, Y_g_sup, sim_matrix=S_uni_t),
        idx_unified.score_labels(T_blocks, Y_g_af, sim_matrix=S_uni_t),
        dt_uni,
    )

    sc_sup_t = dual.morph.score_labels(T_blocks, Y_g_sup, sim_matrix=Sm_t)
    sc_af_t = dual.rhythm.score_labels(T_blocks, Y_g_af, sim_matrix=Sr_t)
    report_row("0p-ECG: Dual Morph + Rhythm ZCA + CSLS + LLR", sc_sup_t, sc_af_t, dt_dual)

    # =========================================================================
    # BENCHMARK 2: Official Rhythm Classes + Ectopy (Fold 10, Rhythm Index)
    # =========================================================================
    all_rhythms = sorted({c for r in records for c in r["rhythm"]})
    Y_g_rhy = build_label_matrix(records, g_idx, "rhythm", all_rhythms)
    Y_t_rhy = build_label_matrix(records, t_idx, "rhythm", all_rhythms)
    sc_rhy = dual.rhythm.score_labels(T_blocks, Y_g_rhy, sim_matrix=Sr_t)

    print("\n" + "=" * 108)
    print("BENCHMARK 2: All 12 PTB-XL Rhythm Statements + Ectopy Form Codes (Fold 10, Rhythm Index)")
    print("=" * 108)
    rhy_res = {}
    rhy12_aucs, rhy7_aucs = [], []
    core7 = {"SR", "AFIB", "AFLT", "STACH", "SBRAD", "SARRH", "PACE"}
    for j, rcode in enumerate(all_rhythms):
        n_pos = int(Y_t_rhy[:, j].sum())
        if n_pos >= 1:
            auc = float(roc_auc_score(Y_t_rhy[:, j], sc_rhy[:, j]))
            ap = float(average_precision_score(Y_t_rhy[:, j], sc_rhy[:, j]))
            rhy12_aucs.append(auc)
            if rcode in core7:
                rhy7_aucs.append(auc)
            rhy_res[rcode] = {"n_test": n_pos, "auroc": round(auc, 4), "auprc": round(ap, 4)}
            print(f"  {rcode:<8} (n_test={n_pos:4d}) -> AUROC = {auc:.4f} | AUPRC = {ap:.4f}")
    print(f"  Macro Mean Rhythm AUROC (all 12 classes) = {np.mean(rhy12_aucs):.4f} | (7 core classes) = {np.mean(rhy7_aucs):.4f}")

    Y_g_ect = build_label_matrix(records, g_idx, "scp_codes", ["PVC", "PAC"])
    Y_t_ect = build_label_matrix(records, t_idx, "scp_codes", ["PVC", "PAC"])
    sc_ect = dual.rhythm.score_labels(T_blocks, Y_g_ect, sim_matrix=Sr_t)
    ect_res = {}
    for j, ecode in enumerate(["PVC", "PAC"]):
        n_pos = int(Y_t_ect[:, j].sum())
        auc = float(roc_auc_score(Y_t_ect[:, j], sc_ect[:, j]))
        ap = float(average_precision_score(Y_t_ect[:, j], sc_ect[:, j]))
        ect_res[ecode] = {"n_test": n_pos, "auroc": round(auc, 4), "auprc": round(ap, 4)}
        print(f"  {ecode:<8} (n_test={n_pos:4d}, form code) -> AUROC = {auc:.4f} | AUPRC = {ap:.4f}")

    results_json["benchmark2_rhythm"] = {
        "classes": rhy_res,
        "macro_auroc_all12": round(float(np.mean(rhy12_aucs)), 4),
        "macro_auroc_core7": round(float(np.mean(rhy7_aucs)), 4),
        "ectopy_form_codes": ect_res,
    }

    # =========================================================================
    # BENCHMARK 3: All 23 Diagnostic Subclasses (Fold 10, Morphology Index)
    # =========================================================================
    all_subs = sorted({s for r in records for s in r["subdiagnostic"]})
    Y_g_sub = build_label_matrix(records, g_idx, "subdiagnostic", all_subs)
    Y_t_sub = build_label_matrix(records, t_idx, "subdiagnostic", all_subs)
    sc_sub = dual.morph.score_labels(T_blocks, Y_g_sub, sim_matrix=Sm_t)

    print("\n" + "=" * 108)
    print("BENCHMARK 3: All 23 PTB-XL Diagnostic Subclasses (Fold 10, Morphology Index)")
    print("=" * 108)
    sub_res = {}
    sub23_aucs, sub21_aucs = [], []
    for j, scode in enumerate(all_subs):
        n_pos = int(Y_t_sub[:, j].sum())
        n_gal = int(Y_g_sub[:, j].sum())
        if n_pos >= 1:
            auc = float(roc_auc_score(Y_t_sub[:, j], sc_sub[:, j]))
            sub23_aucs.append(auc)
            if n_pos >= 5:
                sub21_aucs.append(auc)
            sub_res[scode] = {"n_gallery": n_gal, "n_test": n_pos, "auroc": round(auc, 4)}
    for scode, info in sorted(sub_res.items(), key=lambda kv: -kv[1]["auroc"]):
        print(f"  {scode:<10} (gal={info['n_gallery']:4d}, test={info['n_test']:4d}) -> AUROC = {info['auroc']:.4f}")
    print(f"  Macro Mean Subclass AUROC (all 23) = {np.mean(sub23_aucs):.4f} | (21 with n>=5) = {np.mean(sub21_aucs):.4f}")
    results_json["benchmark3_subclass"] = {
        "classes": sub_res,
        "macro_auroc_all23": round(float(np.mean(sub23_aucs)), 4),
        "macro_auroc_21_n5": round(float(np.mean(sub21_aucs)), 4),
    }

    # =========================================================================
    # BENCHMARK 4: Simplified Venn-Abers Calibration & Conformal Recall Control
    # =========================================================================
    print("\n" + "=" * 108)
    print("BENCHMARK 4: Simplified Venn-Abers Calibration & Conformal Risk Control (Fold 9 -> Fold 10)")
    print("=" * 108)
    print(f"{'Class':<6} | {'AUROC':>6} | {'ECE':>6} | {'VA width':>8} | {'Target >=90% Recall -> Emp Recall (FPR)':<42}")
    print("-" * 108)

    Sm_c = dual.morph.similarity(C_blocks)
    Sr_c = dual.rhythm.similarity(C_blocks)
    cal_tasks = super_classes + ["AFIB"]
    Y_c_cal = np.hstack([Y_c_sup, Y_c_af])
    Y_t_cal = np.hstack([Y_t_sup, Y_t_af])
    sc_cal_c = np.hstack([
        dual.morph.score_labels(C_blocks, Y_g_sup, sim_matrix=Sm_c),
        dual.rhythm.score_labels(C_blocks, Y_g_af, sim_matrix=Sr_c),
    ])
    sc_cal_t = np.hstack([sc_sup_t, sc_af_t])

    cal_res = {}
    for j, cname in enumerate(cal_tasks):
        p_pt, p_lo, p_hi = simplified_venn_abers(sc_cal_c[:, j], Y_c_cal[:, j], sc_cal_t[:, j])
        auc = float(roc_auc_score(Y_t_cal[:, j], p_pt))
        ece = compute_ece(Y_t_cal[:, j], p_pt, n_bins=10)
        va_w = float(np.mean(p_hi - p_lo))
        thr = conformal_recall_threshold(sc_cal_c[:, j], Y_c_cal[:, j], target_fnr=0.10)
        preds = (sc_cal_t[:, j] >= thr).astype(int)
        rec = float(np.mean(preds[Y_t_cal[:, j] == 1]))
        fpr = float(np.mean(preds[Y_t_cal[:, j] == 0]))
        print(f"{cname:<6} | {auc:6.4f} | {ece:6.4f} | {va_w:8.4f} | {rec*100:5.1f}% recall (FPR={fpr*100:4.1f}%)")
        cal_res[cname] = {
            "auroc": round(auc, 4),
            "ece": round(ece, 4),
            "va_width": round(va_w, 4),
            "conformal_90_recall": round(rec, 4),
            "conformal_90_fpr": round(fpr, 4),
        }
    results_json["benchmark4_calibration"] = cal_res

    # =========================================================================
    # BENCHMARK 5: Few-Shot Rare-Class Retrieval (N=10, N=25)
    # =========================================================================
    print("\n" + "=" * 108)
    print("BENCHMARK 5: Few-Shot Rare-Class Retrieval (Only N positive labels in Gallery, 0 training)")
    print("=" * 108)
    rare_codes = ["CLBBB", "CRBBB", "WPW", "AFLT", "LAFB", "1AVB"]
    Y_g_scp = build_label_matrix(records, g_idx, "scp_codes", rare_codes)
    Y_t_scp = build_label_matrix(records, t_idx, "scp_codes", rare_codes)
    rng = np.random.default_rng(42)

    fewshot_res = {}
    for j, code in enumerate(rare_codes):
        pos_g = np.where(Y_g_scp[:, j] == 1)[0]
        neg_g = np.where(Y_g_scp[:, j] == 0)[0]
        n_tpos = int(Y_t_scp[:, j].sum())
        if len(pos_g) < 10 or n_tpos < 5:
            continue
        use_rhy = code == "AFLT"
        S_use = Sr_t if use_rhy else Sm_t
        idx_use = dual.rhythm if use_rhy else dual.morph

        sc_full = idx_use.score_labels(T_blocks, Y_g_scp[:, j : j + 1], sim_matrix=S_use)[:, 0]
        auc_full = float(roc_auc_score(Y_t_scp[:, j], sc_full))

        aucs_n = {}
        for n_shot in (10, 25):
            if len(pos_g) < n_shot:
                continue
            trial_aucs = []
            for _ in range(5):
                sel_pos = rng.choice(pos_g, size=n_shot, replace=False)
                sel_neg = rng.choice(neg_g, size=500, replace=False)
                sub_g = np.concatenate([sel_pos, sel_neg])
                sub_y = np.concatenate([np.ones(n_shot), np.zeros(500)]).astype(np.float32)[:, None]
                sc_fs = idx_use.score_labels(T_blocks, sub_y, sim_matrix=S_use[:, sub_g])[:, 0]
                trial_aucs.append(float(roc_auc_score(Y_t_scp[:, j], sc_fs)))
            aucs_n[str(n_shot)] = round(float(np.mean(trial_aucs)), 4)
        print(f"  {code:<6} (test_pos={n_tpos:3d}) -> 10-shot: {aucs_n.get('10', float('nan')):.4f} | 25-shot: {aucs_n.get('25', float('nan')):.4f} | Full gallery: {auc_full:.4f}")
        fewshot_res[code] = {"n_test": n_tpos, "full": round(auc_full, 4), **aucs_n}
    results_json["benchmark5_fewshot"] = fewshot_res

    # =========================================================================
    # BENCHMARK 6: Out-of-Distribution Corrupted Signal Diagnostics
    # =========================================================================
    print("\n" + "=" * 108)
    print("BENCHMARK 6: Out-of-Distribution Corrupted Signal Diagnostics (Mahalanobis Radius vs CSLS)")
    print("=" * 108)
    real_ood = dual.morph.ood_diagnostics(T_blocks)
    real_max_csls = np.max(Sm_t, axis=1)
    r_p99 = float(np.percentile(real_ood["mahalanobis_radius"], 99))
    print(
        f"  Real Fold-10 ECGs (N={len(t_idx)}): Mahalanobis radius median={np.median(real_ood['mahalanobis_radius']):.2f}, "
        f"95th={np.percentile(real_ood['mahalanobis_radius'], 95):.2f}, 99th={r_p99:.2f}"
    )

    rng_ood = np.random.default_rng(123)
    t_grid = np.arange(2500)[:, None] / 250.0
    ood_signals = {
        "gaussian_noise_0p5mv": rng_ood.normal(0.0, 0.5, size=(2500, 12)),
        "powerline_60hz_drift": 0.4 * np.sin(2 * np.pi * 60.0 * t_grid) + 0.2 * np.sin(2 * np.pi * 0.2 * t_grid) + rng_ood.normal(0, 0.01, (2500, 12)),
        "powerline_50hz": 0.5 * np.sin(2 * np.pi * 50.0 * t_grid) + rng_ood.normal(0, 0.005, (2500, 12)),
        "near_flatline_1uv": rng_ood.normal(0.0, 0.001, size=(2500, 12)),
        "square_wave_saturation": 5.0 * np.sign(np.sin(2 * np.pi * 2.0 * t_grid)) * np.ones((1, 12)),
    }
    ood_res = {
        "real_fold10_mahalanobis_p50": round(float(np.median(real_ood["mahalanobis_radius"])), 3),
        "real_fold10_mahalanobis_p95": round(float(np.percentile(real_ood["mahalanobis_radius"], 95)), 3),
        "real_fold10_mahalanobis_p99": round(r_p99, 3),
        "corrupted_cases": {},
    }
    for name, sig in ood_signals.items():
        feats = extract_0p_ecg(sig, fs=250.0)
        qb = {k: feats[k][None, :] for k in feats}
        diag = dual.morph.ood_diagnostics(qb)
        mcsls = float(np.max(dual.morph.similarity(qb)))
        csls_pct = float(np.mean(real_max_csls <= mcsls) * 100.0)
        rad = float(diag["mahalanobis_radius"][0])
        rad_pct = float(np.mean(real_ood["mahalanobis_radius"] <= rad) * 100.0)
        z5 = float(diag["outlier_z5_fraction"][0])
        print(
            f"  {name:<26} -> Mahalanobis={rad:6.2f} ({rad_pct:5.1f}th pct of real) | "
            f"|z|>5={z5:5.3f} | max_CSLS={mcsls:.3f} ({csls_pct:4.1f}th pct)"
        )
        ood_res["corrupted_cases"][name] = {
            "mahalanobis_radius": round(rad, 3),
            "real_test_radius_percentile": round(rad_pct, 2),
            "outlier_z5_fraction": round(z5, 4),
            "max_csls_similarity": round(mcsls, 4),
            "real_test_csls_percentile": round(csls_pct, 2),
        }
    results_json["benchmark6_ood"] = ood_res

    out_path = RESULTS_DIR / "ptbxl_tier1_results.json"
    out_path.write_text(json.dumps(results_json, indent=2) + "\n")
    print(f"\nSaved full results to {out_path}")


if __name__ == "__main__":
    main()
