"""
Shared evaluation, imputation, automated Fold-9 model selection, and paired
patient-clustered bootstrap utilities for zerop_ecg benchmarks.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterable

import numpy as np
import scipy
import sklearn
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from .engine import UnsupervisedWhitener, WhitenedZeroPIndex, lse_llr_scores

# Shared automated Fold-9 validation grids across all compared feature sets
RETRIEVAL_REG_GRID: tuple[float, ...] = (0.05, 0.10, 0.20, 0.50, 1.0)
RETRIEVAL_TEMP_GRID: tuple[float, ...] = (0.04, 0.06, 0.08, 0.10, 0.12, 0.16, 0.20, 0.30)
LOGREG_C_GRID: tuple[float, ...] = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0)


def fit_fold_imputation(
    X_train: np.ndarray,
    *others: np.ndarray,
    add_missing_indicators: bool = True,
    min_missing_rate_for_indicator: float = 0.002,
) -> tuple[np.ndarray, ...]:
    """
    Impute non-finite values strictly using training-fold (Folds 1 to 8) column medians.
    Drops columns that are all-missing or constant on the training fold.
    Optionally appends binary missingness indicators for columns whose training-fold
    missing rate is at least `min_missing_rate_for_indicator`.
    """
    X_tr = np.asarray(X_train, dtype=np.float64)
    X_tr = np.where(np.isfinite(X_tr), X_tr, np.nan)

    obs_mask = ~np.isnan(X_tr)
    has_obs = np.any(obs_mask, axis=0)
    medians = np.zeros(X_tr.shape[1], dtype=np.float64)
    if np.any(has_obs):
        medians[has_obs] = np.nanmedian(X_tr[:, has_obs], axis=0)

    X_tr_imp = np.where(obs_mask, X_tr, medians[None, :])
    keep_cols = has_obs & (np.std(X_tr_imp, axis=0) > 1e-9)

    miss_rates = np.mean(np.isnan(X_tr), axis=0)
    ind_cols = (
        keep_cols & (miss_rates >= min_missing_rate_for_indicator) & (miss_rates < 1.0)
        if add_missing_indicators
        else np.zeros(X_tr.shape[1], dtype=bool)
    )

    def _transform(X_in: np.ndarray) -> np.ndarray:
        A = np.asarray(X_in, dtype=np.float64)
        A = np.where(np.isfinite(A), A, np.nan)
        A_nan = np.isnan(A)
        A_imp = np.where(A_nan, medians[None, :], A)[:, keep_cols]
        if np.any(ind_cols):
            ind = A_nan[:, ind_cols].astype(np.float64)
            A_imp = np.hstack([A_imp, ind])
        return A_imp.astype(np.float32)

    out = [_transform(X_tr)]
    for X_o in others:
        out.append(_transform(X_o))
    return tuple(out)


def safe_macro_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Macro AUROC across all columns that contain both positive and negative labels."""
    aucs = []
    for j in range(y_true.shape[1]):
        yj = y_true[:, j]
        n_pos = int(np.sum(yj > 0.5))
        if 0 < n_pos < len(yj):
            aucs.append(float(roc_auc_score(yj, y_score[:, j])))
    return float(np.mean(aucs)) if aucs else float("nan")


def safe_macro_auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Macro AUPRC across all columns that contain at least one positive label."""
    aps = []
    for j in range(y_true.shape[1]):
        yj = y_true[:, j]
        n_pos = int(np.sum(yj > 0.5))
        if 0 < n_pos < len(yj):
            aps.append(float(average_precision_score(yj, y_score[:, j])))
    return float(np.mean(aps)) if aps else float("nan")


def _batched_task_llr(
    S_eff: np.ndarray,
    Y_pos_all: np.ndarray,
    Y_neg_all: np.ndarray,
    n_pos_all: np.ndarray,
    n_neg_all: np.ndarray,
    temp: float,
    chunk: int = 512,
) -> np.ndarray:
    """
    Exact multi-task vMF LSE-LLR computing exp(S_eff / temp) once per query row
    across all tasks simultaneously (mathematically identical to per-task lse_llr_scores).
    """
    N_q = S_eff.shape[0]
    C_tot = Y_pos_all.shape[1]
    out = np.empty((N_q, C_tot), dtype=np.float32)
    inv_t = 1.0 / float(temp)
    for i0 in range(0, N_q, chunk):
        i1 = min(N_q, i0 + chunk)
        s = S_eff[i0:i1].astype(np.float64) * inv_t
        s -= np.max(s, axis=1, keepdims=True)
        ex = np.exp(s)
        pos_mean = (ex @ Y_pos_all) / n_pos_all
        neg_mean = (ex @ Y_neg_all) / n_neg_all
        out[i0:i1] = (np.log(pos_mean + 1e-30) - np.log(neg_mean + 1e-30)).astype(np.float32)
    return out


def tune_and_score_retrieval_tasks(
    X_gal: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    tasks: dict[str, dict],
    reg_grid: Iterable[float] = RETRIEVAL_REG_GRID,
    temp_grid: Iterable[float] = RETRIEVAL_TEMP_GRID,
    gamma: float = 0.50,
    csls_k: int = 20,
    clip: float = 6.0,
    standardize: bool = True,
) -> dict[str, dict]:
    """
    Tune (reg, temp) per task strictly on Fold-9 validation macro AUROC using a single
    shared grid, then score Fold-10 test once with the Fold-9-selected hyperparameters.

    Computes the gallery covariance eigendecomposition once per feature set and evaluates
    all tasks in one batched matrix multiply per (reg, temp) for exact mathematical
    equivalence to per-task WhitenedZeroPIndex + lse_llr_scores at ~10x higher speed.
    """
    from .engine import compute_gallery_hubness, csls_similarity, l2_norm_rows

    reg_list = list(reg_grid) if (standardize and gamma > 0.0) else [0.0]
    temp_list = list(temp_grid)
    task_names = list(tasks.keys())

    # Pre-assemble combined full-gallery positive and negative indicator matrices across all tasks
    N_g = len(X_gal)
    col_slices: dict[str, slice] = {}
    pos_parts, neg_parts = [], []
    col_cursor = 0
    for tname in task_names:
        spec = tasks[tname]
        gm = spec["gm"]
        Yg = spec["Yg"].astype(np.float64)
        c_t = Yg.shape[1]
        yp = np.zeros((N_g, c_t), dtype=np.float64)
        yn = np.zeros((N_g, c_t), dtype=np.float64)
        yp[gm] = Yg
        yn[gm] = 1.0 - Yg
        pos_parts.append(yp)
        neg_parts.append(yn)
        col_slices[tname] = slice(col_cursor, col_cursor + c_t)
        col_cursor += c_t

    Y_pos_all = np.hstack(pos_parts)
    Y_neg_all = np.hstack(neg_parts)
    n_pos_all = np.maximum(np.sum(Y_pos_all, axis=0, keepdims=True), 1.0)
    n_neg_all = np.maximum(np.sum(Y_neg_all, axis=0, keepdims=True), 1.0)

    # Fit base standardization once and eigendecompose covariance once if gamma > 0
    base_std = UnsupervisedWhitener(clip=clip, soft_clip=True, gamma=0.0, standardize=standardize).fit(X_gal)
    Z_gal = base_std.whitened_unnormalized(X_gal)
    Z_val = base_std.whitened_unnormalized(X_val)
    Z_test = base_std.whitened_unnormalized(X_test)

    eigvals = eigvecs = None
    mean_eig = 1.0
    if standardize and gamma > 0.0:
        C = (Z_gal.T @ Z_gal) / max(1, len(Z_gal))
        eigvals, eigvecs = np.linalg.eigh(C)
        eigvals = np.maximum(eigvals, 0.0)
        mean_eig = float(np.mean(eigvals))
        # Project once into eigenbasis so each reg is just a diagonal rescaling
        Z_gal_e = Z_gal @ eigvecs
        Z_val_e = Z_val @ eigvecs
        Z_test_e = Z_test @ eigvecs
    else:
        Z_gal_e = Z_val_e = Z_test_e = None

    best_per_task: dict[str, dict] = {
        t: {"val_auroc": -1.0, "reg": None, "temp": None, "test_scores": None, "val_scores": None}
        for t in task_names
    }

    for reg in reg_list:
        if eigvals is not None:
            inv_pow = (eigvals + reg * mean_eig) ** (-gamma)
            # Orthogonal eigvecs^T preserves all inner products and norms identically
            G = l2_norm_rows(Z_gal_e * inv_pow[None, :])
            Qv = l2_norm_rows(Z_val_e * inv_pow[None, :])
        else:
            G = l2_norm_rows(Z_gal)
            Qv = l2_norm_rows(Z_val)

        r_g = compute_gallery_hubness(G, csls_k=csls_k) if csls_k > 0 else None
        S_val = csls_similarity(Qv @ G.T, r_g, csls_k=csls_k)

        for temp in temp_list:
            sc_v_all = _batched_task_llr(S_val, Y_pos_all, Y_neg_all, n_pos_all, n_neg_all, temp=temp)
            for tname in task_names:
                spec = tasks[tname]
                vm = spec["vm"]
                sc_v = sc_v_all[vm, col_slices[tname]]
                auc_v = _fast_macro_auroc(spec["Yv"], sc_v)
                if auc_v > best_per_task[tname]["val_auroc"]:
                    best_per_task[tname]["val_auroc"] = auc_v
                    best_per_task[tname]["reg"] = float(reg)
                    best_per_task[tname]["temp"] = float(temp)
                    best_per_task[tname]["val_scores"] = sc_v

    # Score held-out test set strictly once per task using frozen validation winners
    tasks_by_reg: dict[float, list[str]] = {}
    for tname in task_names:
        tasks_by_reg.setdefault(best_per_task[tname]["reg"], []).append(tname)

    for reg, reg_tasks in tasks_by_reg.items():
        if eigvals is not None:
            inv_pow = (eigvals + reg * mean_eig) ** (-gamma)
            G = l2_norm_rows(Z_gal_e * inv_pow[None, :])
            Qt = l2_norm_rows(Z_test_e * inv_pow[None, :])
        else:
            G = l2_norm_rows(Z_gal)
            Qt = l2_norm_rows(Z_test)
        r_g = compute_gallery_hubness(G, csls_k=csls_k) if csls_k > 0 else None
        S_test = csls_similarity(Qt @ G.T, r_g, csls_k=csls_k)

        temps_needed: dict[float, list[str]] = {}
        for tname in reg_tasks:
            temps_needed.setdefault(best_per_task[tname]["temp"], []).append(tname)
        for temp, tlist in temps_needed.items():
            sc_t_all = _batched_task_llr(S_test, Y_pos_all, Y_neg_all, n_pos_all, n_neg_all, temp=temp)
            for tname in tlist:
                tm = tasks[tname]["tm"]
                best_per_task[tname]["test_scores"] = sc_t_all[tm, col_slices[tname]]

    return best_per_task


def _fit_logreg_path_val(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    c_list: list[float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit warm-started L2 LogisticRegression path along sorted C values on train and score val only."""
    n_c = len(c_list)
    n_feat = X_tr.shape[1]
    n_pos = int(np.sum(y_tr > 0.5))
    coefs = np.zeros((n_c, n_feat), dtype=np.float64)
    intercepts = np.zeros(n_c, dtype=np.float64)
    if n_pos == 0 or n_pos == len(y_tr):
        p0 = float(n_pos) / max(1, len(y_tr))
        intercepts[:] = p0
        return np.full((n_c, len(X_va)), p0, dtype=np.float32), coefs, intercepts
    sv = np.empty((n_c, len(X_va)), dtype=np.float32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf = LogisticRegression(
            C=c_list[0], solver="lbfgs", max_iter=300, tol=1e-3, warm_start=True
        )
        for ci, c_val in enumerate(c_list):
            clf.set_params(C=c_val)
            clf.fit(X_tr, y_tr)
            coefs[ci] = clf.coef_[0]
            intercepts[ci] = float(clf.intercept_[0])
            sv[ci] = clf.decision_function(X_va).astype(np.float32)
    return sv, coefs, intercepts


def tune_and_score_logreg_tasks(
    X_gal: np.ndarray,
    X_val: np.ndarray,
    X_test: np.ndarray,
    tasks: dict[str, dict],
    c_grid: Iterable[float] = LOGREG_C_GRID,
    clip: float = 6.0,
    max_workers: int = 8,
) -> dict[str, dict]:
    """
    Tune L2 LogisticRegression scalar C per task strictly on Fold-9 validation macro AUROC
    using Winsorized Z-score standardization fit on Folds 1 to 8 only, then score Fold 10
    once with the validation-selected model weights.
    """
    stdz = UnsupervisedWhitener(clip=clip, soft_clip=True, gamma=0.0, standardize=True).fit(X_gal)
    Z_gal = stdz.whitened_unnormalized(X_gal).astype(np.float32)
    Z_val = stdz.whitened_unnormalized(X_val).astype(np.float32)
    Z_test = stdz.whitened_unnormalized(X_test).astype(np.float32)

    c_list = sorted(float(c) for c in c_grid)
    n_c = len(c_list)
    results: dict[str, dict] = {}

    for task_name, spec in tasks.items():
        gm, vm, tm = spec["gm"], spec["vm"], spec["tm"]
        Yg, Yv = spec["Yg"], spec["Yv"]
        X_tr = Z_gal[gm]
        X_va = Z_val[vm]
        X_te = Z_test[tm]
        n_classes = Yg.shape[1]
        n_feat = X_tr.shape[1]

        all_sv = np.empty((n_c, len(X_va), n_classes), dtype=np.float32)
        all_coefs = np.empty((n_c, n_classes, n_feat), dtype=np.float64)
        all_intercepts = np.empty((n_c, n_classes), dtype=np.float64)

        with ThreadPoolExecutor(max_workers=min(max_workers, n_classes)) as pool:
            futs = [
                (j, pool.submit(_fit_logreg_path_val, X_tr, Yg[:, j], X_va, c_list))
                for j in range(n_classes)
            ]
            for j, fut in futs:
                sv_j, coef_j, int_j = fut.result()
                all_sv[:, :, j] = sv_j
                all_coefs[:, j, :] = coef_j
                all_intercepts[:, j] = int_j

        best_val = -1.0
        best_ci = 0
        for ci in range(n_c):
            auc_v = safe_macro_auroc(Yv, all_sv[ci])
            if auc_v > best_val:
                best_val = auc_v
                best_ci = ci

        # Score held-out test set strictly once with the validation-selected C weights
        best_test_scores = (
            X_te.astype(np.float64) @ all_coefs[best_ci].T + all_intercepts[best_ci][None, :]
        ).astype(np.float32)

        results[task_name] = {
            "val_auroc": float(best_val),
            "C": float(c_list[best_ci]),
            "val_scores": all_sv[best_ci],
            "test_scores": best_test_scores,
        }

    return results


def _fast_macro_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact rank-based macro AUROC across all classes present with both positives and negatives."""
    n = y_true.shape[0]
    aucs = []
    for j in range(y_true.shape[1]):
        pos = y_true[:, j] > 0.5
        n_pos = int(np.sum(pos))
        if n_pos == 0 or n_pos == n:
            continue
        ranks = rankdata(y_score[:, j], method="average")
        sum_pos = float(np.sum(ranks[pos]))
        auc = (sum_pos - 0.5 * n_pos * (n_pos + 1)) / (n_pos * (n - n_pos))
        aucs.append(auc)
    return float(np.mean(aucs)) if aucs else float("nan")


def paired_cluster_bootstrap_auroc(
    y_true: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    cluster_ids: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, float | int]:
    """
    Paired cluster-level (patient_id) bootstrap comparison of macro AUROC between
    two models A and B evaluated on the exact same records.

    In each resample, both models are evaluated over the exact same set of classes
    that have at least one positive and one negative in that resample (avoiding
    selection bias from discarding draws that omit n=1 rare-class patients).

    Returns point AUROC(A), AUROC(B), point delta (A - B), and 95% percentile CI
    for delta across `n_boot` valid cluster resamples.
    """
    y_true = np.asarray(y_true)
    if y_true.ndim == 1:
        y_true = y_true[:, None]
    scores_a = np.asarray(scores_a)
    if scores_a.ndim == 1:
        scores_a = scores_a[:, None]
    scores_b = np.asarray(scores_b)
    if scores_b.ndim == 1:
        scores_b = scores_b[:, None]

    pt_a = _fast_macro_auroc(y_true, scores_a)
    pt_b = _fast_macro_auroc(y_true, scores_b)
    pt_delta = pt_a - pt_b

    cluster_ids = np.asarray(cluster_ids)
    uniq_clusters, inv = np.unique(cluster_ids, return_inverse=True)
    n_clusters = len(uniq_clusters)
    order = np.argsort(inv, kind="mergesort")
    sorted_inv = inv[order]
    splits = np.flatnonzero(np.diff(sorted_inv)) + 1
    cluster_rows = np.split(order, splits)
    all_singletons = (n_clusters == len(y_true))

    rng = np.random.default_rng(seed)
    deltas = np.empty(n_boot, dtype=np.float64)
    aucs_a = np.empty(n_boot, dtype=np.float64)
    aucs_b = np.empty(n_boot, dtype=np.float64)
    valid = 0
    tries = 0
    max_tries = n_boot * 10

    while valid < n_boot and tries < max_tries:
        tries += 1
        if all_singletons:
            idx = rng.integers(0, len(y_true), size=len(y_true))
        else:
            sampled_c = rng.integers(0, n_clusters, size=n_clusters)
            idx = np.concatenate([cluster_rows[c] for c in sampled_c])
        yb = y_true[idx]
        aa = _fast_macro_auroc(yb, scores_a[idx])
        ab = _fast_macro_auroc(yb, scores_b[idx])
        if np.isnan(aa) or np.isnan(ab):
            continue
        aucs_a[valid] = aa
        aucs_b[valid] = ab
        deltas[valid] = aa - ab
        valid += 1

    if valid == 0:
        return {
            "auroc_a": round(pt_a, 4),
            "auroc_b": round(pt_b, 4),
            "delta": round(pt_delta, 4),
            "ci95_lo": float("nan"),
            "ci95_hi": float("nan"),
            "n_valid_boot": 0,
            "n_clusters": int(n_clusters),
        }

    d_arr = deltas[:valid]
    lo, hi = np.quantile(d_arr, [0.025, 0.975])
    a_lo, a_hi = np.quantile(aucs_a[:valid], [0.025, 0.975])
    b_lo, b_hi = np.quantile(aucs_b[:valid], [0.025, 0.975])
    return {
        "auroc_a": round(pt_a, 4),
        "auroc_a_ci95": [round(float(a_lo), 4), round(float(a_hi), 4)],
        "auroc_b": round(pt_b, 4),
        "auroc_b_ci95": [round(float(b_lo), 4), round(float(b_hi), 4)],
        "delta": round(pt_delta, 4),
        "ci95_lo": round(float(lo), 4),
        "ci95_hi": round(float(hi), 4),
        "n_valid_boot": int(valid),
        "n_clusters": int(n_clusters),
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_predictions_npz(path: Path, arrays: dict[str, np.ndarray]) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)
    return {
        "file": str(path.name),
        "size_bytes": int(path.stat().st_size),
        "sha256": sha256_file(path),
        "arrays": {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in sorted(arrays.items())},
    }


def write_manifest(manifest_path: Path, payload: dict) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(payload, indent=2) + "\n")


def collect_run_provenance(repo_root: Path | None = None) -> dict[str, str | None]:
    """Capture lightweight code and runtime provenance metadata for benchmark JSON outputs."""
    git_commit: str | None = None
    if repo_root is not None:
        try:
            res = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
                check=True,
            )
            git_commit = res.stdout.strip() or None
        except Exception:
            git_commit = None
    return {
        "git_commit": git_commit,
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
    }
