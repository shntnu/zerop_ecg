#!/usr/bin/env python3
"""
Cross-Hospital Zero-Shot External Validation:
  Gallery: German PTB-XL (Folds 1 to 8, 17,418 ECGs; unsupervised whitener fit ONLY on German gallery)
  Query:   Chinese CPSC 2018 (shard g1: 999 clinical 12-lead ECGs across 11 Chinese hospitals)

Compares zero-learned-weights retrieval (Unified 2,054D and Dual Morph+Rhythm) against both
raw 12-lead waveform retrieval and supervised classifiers (L2 Logistic Regression and 2-layer MLP)
trained on German PTB-XL Folds 1 to 8 (regularization selected on Fold 9).
"""

import ast
import csv
import json
import os
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from download_data import download_cpsc_g1
from zerop_ecg.engine import ALL_BLOCKS, DualZeroPECGIndex, WhitenedZeroPIndex, ZeroPECGIndex
from zerop_ecg.features import extract_0p_ecg
from zerop_ecg.io import load_wfdb_ecg

CPSC_DIR = ROOT / "data" / "cpsc2018_g1"
PTBXL_DIR = ROOT / "data" / "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CPSC_TASKS = [
    ("NORM (Sinus Normal)",  {"426783006"},               "superclasses", {"NORM"},           "morph"),
    ("AFIB (Atrial Fib)",    {"164889003"},               "rhythms",      {"AFIB"},           "rhythm"),
    ("CLBBB (Left BBB)",     {"164909002"},               "scp_codes",    {"CLBBB"},          "morph"),
    ("RBBB (Comp/Incomp)",   {"59118001", "713427006"},   "scp_codes",    {"CRBBB", "IRBBB"}, "morph"),
    ("1AVB (1st-deg AVB)",   {"270492004"},               "scp_codes",    {"1AVB"},           "morph"),
    ("STD (ST Depression)",  {"429622005"},               "scp_codes",    {"STD_"},           "morph"),
    ("STE (ST Elevation)",   {"164931005"},               "scp_codes",    {"STE_"},           "morph"),
    ("PAC (Prem Atrial)",    {"284470004"},               "scp_codes",    {"PAC"},            "rhythm"),
    ("PVC (Prem Ventric)",   {"164884008"},               "scp_codes",    {"PVC"},            "rhythm"),
]


def load_complete_cpsc_ids(max_ecgs: int = 1000) -> list[str]:
    download_cpsc_g1(max_ecgs=max_ecgs)
    rec_ids = [ln.strip() for ln in (CPSC_DIR / "RECORDS").read_text().splitlines() if ln.strip()][:max_ecgs]
    return [
        rid for rid in rec_ids
        if (CPSC_DIR / f"{rid}.hea").exists()
        and (CPSC_DIR / f"{rid}.mat").exists()
        and (CPSC_DIR / f"{rid}.mat").stat().st_size > 0
    ]


def parse_cpsc_dx(rid: str) -> set[str]:
    hea = (CPSC_DIR / f"{rid}.hea").read_text(errors="replace")
    for ln in hea.splitlines():
        if ln.startswith("# Dx:") or ln.startswith("#Dx:"):
            return {c.strip() for c in ln.split(":", 1)[1].split(",") if c.strip()}
    return set()


def _featurize_cpsc_one(rid: str):
    ecg, fs = load_wfdb_ecg(CPSC_DIR / rid, target_fs=250.0)
    if len(ecg) > 3750:
        ecg = ecg[:3750]
    return extract_0p_ecg(ecg, fs=fs)


def load_ptbxl_labels():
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
            records.append({
                "fold": int(row["strat_fold"]),
                "superclasses": {diag_super[k] for k in scp if k in diag_super},
                "rhythms": {k for k in scp if k in rhythm_codes},
                "scp_codes": set(scp.keys()),
            })
    return records


def main():
    if not (RESULTS_DIR / "ptbxl_500hz_features.npz").exists():
        raise FileNotFoundError(
            "Cached PTB-XL features not found at results/ptbxl_500hz_features.npz. "
            "Run `python scripts/run_ptbxl_benchmark.py` first."
        )

    rec_ids = load_complete_cpsc_ids(max_ecgs=1000)
    cpsc_dx = [parse_cpsc_dx(rid) for rid in rec_ids]

    cache_cpsc = RESULTS_DIR / "cpsc2018_g1_features.npz"
    need_extract = True
    if cache_cpsc.exists():
        z = np.load(cache_cpsc)
        if len(z["intrinsic"]) == len(rec_ids):
            cpsc_blocks = {k: z[k] for k in z.files}
            need_extract = False
    if need_extract:
        n_workers = min(10, os.cpu_count() or 4)
        print(f"Featurizing {len(rec_ids)} CPSC 2018 ECGs across {n_workers} CPU cores...", flush=True)
        t0 = time.perf_counter()
        keys = ["intrinsic", "torso", "atrial", "rhythm", "track", "raw_beat"]
        out = {k: [] for k in keys}
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            for res in ex.map(_featurize_cpsc_one, rec_ids, chunksize=32):
                for k in keys:
                    out[k].append(res[k])
        cpsc_blocks = {k: np.stack(v, axis=0) for k, v in out.items()}
        np.savez(cache_cpsc, **cpsc_blocks)
        print(f"Featurized {len(rec_ids)} ECGs in {time.perf_counter() - t0:.2f}s", flush=True)

    z_ptb = np.load(RESULTS_DIR / "ptbxl_500hz_features.npz")
    ptb_arrays = {k: z_ptb[k] for k in z_ptb.files}
    ptb_recs = load_ptbxl_labels()

    g_idx = np.array([i for i, r in enumerate(ptb_recs) if r["fold"] <= 8])
    v_idx = np.array([i for i, r in enumerate(ptb_recs) if r["fold"] == 9])
    G_blocks = {k: v[g_idx] for k, v in ptb_arrays.items()}

    Y_g = np.zeros((len(g_idx), len(CPSC_TASKS)), dtype=np.float32)
    Y_v = np.zeros((len(v_idx), len(CPSC_TASKS)), dtype=np.float32)
    Y_ext = np.zeros((len(rec_ids), len(CPSC_TASKS)), dtype=np.float32)
    for j, (_, snomeds, ptb_field, ptb_codes, _) in enumerate(CPSC_TASKS):
        for r_i, orig_i in enumerate(g_idx):
            if ptb_recs[orig_i][ptb_field] & ptb_codes:
                Y_g[r_i, j] = 1.0
        for r_i, orig_i in enumerate(v_idx):
            if ptb_recs[orig_i][ptb_field] & ptb_codes:
                Y_v[r_i, j] = 1.0
        for r_i, dx in enumerate(cpsc_dx):
            if dx & snomeds:
                Y_ext[r_i, j] = 1.0

    # 1. Raw 12-lead median beat (cosine kNN)
    idx_raw = ZeroPECGIndex(G_blocks, blocks=[("raw_beat", 1.0)], use_stage2=False, stage1_top_m=200)
    ci_raw, cs_raw = idx_raw.search(cpsc_blocks)
    sc_raw_knn = ZeroPECGIndex.score_labels(ci_raw, cs_raw, Y_g, top_k=60, temp=0.05)

    # 2. Raw 12-lead median beat (unsupervised ZCA + CSLS + LLR)
    idx_raw_zca = WhitenedZeroPIndex(G_blocks, ["raw_beat"], gamma=0.50, reg=0.20, csls_k=20, temp=0.12)
    sc_raw_zca = idx_raw_zca.score_labels(cpsc_blocks, Y_g)

    # 3. 0p-ECG Unified 2,054D index (zero task routing, zero learned weights)
    idx_uni = WhitenedZeroPIndex(G_blocks, ALL_BLOCKS, gamma=0.50, reg=0.20, csls_k=20, temp=0.12)
    t0 = time.perf_counter()
    sc_uni = idx_uni.score_labels(cpsc_blocks, Y_g)
    dt_uni = time.perf_counter() - t0

    # 4. 0p-ECG Dual Morph + Rhythm index (zero learned weights)
    dual = DualZeroPECGIndex(G_blocks, morph_reg=0.20, rhythm_reg=0.15, morph_temp=0.12, rhythm_temp=0.08, csls_k=20)
    t0 = time.perf_counter()
    Sm_ext = dual.morph.similarity(cpsc_blocks)
    Sr_ext = dual.rhythm.similarity(cpsc_blocks)
    sc_v2_m = dual.morph.score_labels(cpsc_blocks, Y_g, sim_matrix=Sm_ext)
    sc_v2_r = dual.rhythm.score_labels(cpsc_blocks, Y_g, sim_matrix=Sr_ext)
    dt_dual = time.perf_counter() - t0

    sc_dual = np.zeros_like(sc_v2_m)
    for j, (*_, mod) in enumerate(CPSC_TASKS):
        sc_dual[:, j] = sc_v2_r[:, j] if mod == "rhythm" else sc_v2_m[:, j]

    # 5. Supervised classifiers trained on German PTB-XL Folds 1 to 8 (tuned on Fold 9)
    X_ptb_all = np.hstack([ptb_arrays[k] for k in ALL_BLOCKS])
    scaler = StandardScaler()
    X_tr = np.clip(scaler.fit_transform(X_ptb_all[g_idx]), -8.0, 8.0)
    X_va = np.clip(scaler.transform(X_ptb_all[v_idx]), -8.0, 8.0)
    X_ext = np.clip(scaler.transform(np.hstack([cpsc_blocks[k] for k in ALL_BLOCKS])), -8.0, 8.0)

    sc_sup_lr = np.zeros_like(sc_dual)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for j in range(len(CPSC_TASKS)):
            best_a, best_p = -1.0, None
            for c_val in (0.005, 0.02, 0.1):
                clf = LogisticRegression(C=c_val, max_iter=500).fit(X_tr, Y_g[:, j])
                a = float(roc_auc_score(Y_v[:, j], clf.predict_proba(X_va)[:, 1])) if Y_v[:, j].sum() > 0 else 0.0
                if a > best_a:
                    best_a, best_p = a, clf.predict_proba(X_ext)[:, 1]
            sc_sup_lr[:, j] = best_p

        mlp = MLPClassifier(
            hidden_layer_sizes=(256, 128), alpha=5e-2, batch_size=256,
            max_iter=40, early_stopping=True, random_state=42
        ).fit(X_tr, Y_g)
        sc_sup_mlp = mlp.predict_proba(X_ext)

    print("\n" + "=" * 120)
    print(f"CROSS-HOSPITAL ZERO-SHOT VALIDATION: German PTB-XL (17,418) -> Chinese CPSC 2018 (N={len(rec_ids)}) [query={dt_uni:.2f}s]")
    print("=" * 120)
    print(
        f"{'CPSC 2018 Class':<22} | {'n_gal':>5} | {'n_pos':>5} | {'RawkNN':>6} | {'RawLLR':>6} | "
        f"{'0p-Uni':>6} | {'0p-Dual':>7} | {'SupLR':>6} | {'SupMLP':>6} | {'0p AUPRC':>8}"
    )
    print("-" * 120)

    out_res = {
        "n_external": len(rec_ids),
        "query_sec_unified": round(dt_uni, 3),
        "query_sec_dual": round(dt_dual, 3),
        "classes": {},
    }
    rows = []
    for j, (label, _, _, _, mod) in enumerate(CPSC_TASKS):
        n_pos = int(Y_ext[:, j].sum())
        n_gal = int(Y_g[:, j].sum())
        a_rk = float(roc_auc_score(Y_ext[:, j], sc_raw_knn[:, j]))
        a_rz = float(roc_auc_score(Y_ext[:, j], sc_raw_zca[:, j]))
        a_un = float(roc_auc_score(Y_ext[:, j], sc_uni[:, j]))
        a_du = float(roc_auc_score(Y_ext[:, j], sc_dual[:, j]))
        a_lr = float(roc_auc_score(Y_ext[:, j], sc_sup_lr[:, j]))
        a_ml = float(roc_auc_score(Y_ext[:, j], sc_sup_mlp[:, j]))
        ap_u = float(average_precision_score(Y_ext[:, j], sc_uni[:, j]))
        rows.append([a_rk, a_rz, a_un, a_du, a_lr, a_ml])

        print(
            f"{label:<22} | {n_gal:5d} | {n_pos:5d} | {a_rk:6.3f} | {a_rz:6.3f} | "
            f"{a_un:6.3f} | {a_du:7.3f} | {a_lr:6.3f} | {a_ml:6.3f} | {ap_u:8.3f}"
        )
        out_res["classes"][label] = {
            "modality": mod,
            "n_gallery": n_gal,
            "n_pos": n_pos,
            "raw_12l_knn_auroc": round(a_rk, 4),
            "raw_12l_llr_auroc": round(a_rz, 4),
            "zerop_unified_auroc": round(a_un, 4),
            "zerop_dual_auroc": round(a_du, 4),
            "supervised_logreg_auroc": round(a_lr, 4),
            "supervised_mlp_auroc": round(a_ml, 4),
            "zerop_unified_auprc": round(ap_u, 4),
        }

    arr = np.array(rows)
    m7 = arr[:7].mean(axis=0)
    m9 = arr.mean(axis=0)
    print("-" * 120)
    print(f"{'Macro Mean (orig 7)':<22} | {'':>5} | {'':>5} | {m7[0]:6.3f} | {m7[1]:6.3f} | {m7[2]:6.3f} | {m7[3]:7.3f} | {m7[4]:6.3f} | {m7[5]:6.3f} |")
    print(f"{'Macro Mean (all 9)':<22} | {'':>5} | {'':>5} | {m9[0]:6.3f} | {m9[1]:6.3f} | {m9[2]:6.3f} | {m9[3]:7.3f} | {m9[4]:6.3f} | {m9[5]:6.3f} |")

    names = ["raw_knn", "raw_llr", "zerop_unified", "zerop_dual", "supervised_logreg", "supervised_mlp"]
    out_res["macro_orig_7"] = {k: round(float(v), 4) for k, v in zip(names, m7)}
    out_res["macro_all_9"] = {k: round(float(v), 4) for k, v in zip(names, m9)}

    out_path = RESULTS_DIR / "cpsc2018_zeroshot_results.json"
    out_path.write_text(json.dumps(out_res, indent=2) + "\n")
    print(f"\nSaved cross-hospital results to {out_path}")


if __name__ == "__main__":
    main()
