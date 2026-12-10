"""Unit tests for 0p-ECG biophysical feature extraction, whitening, online retrieval, evaluation, and calibration."""

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from zerop_ecg import (
    ALL_BLOCKS,
    KORS_MATRIX,
    TORSO_SUBBLOCK_SLICES,
    DualZeroPECGIndex,
    WhitenedZeroPIndex,
    conformal_recall_threshold,
    extract_0p_ecg,
    extract_beat_retaining_waveform,
    fit_fold_imputation,
    paired_cluster_bootstrap_auroc,
    simplified_venn_abers,
)
from zerop_ecg.eval import _fast_macro_auroc
from zerop_ecg.features import _loop_svd, _multiscale_diff_geom_normalized


def _synthetic_12lead_ecg(
    duration_sec: float = 10.0,
    fs: float = 250.0,
    hr_bpm: float = 70.0,
    qrs_sigma_sec: float = 0.014,
    st_shift_mv: float = 0.0,
    pacing_spike: bool = False,
    seed: int = 0,
) -> np.ndarray:
    """Synthesize a clean physiological 12-lead ECG from a 3D dipole loop projected onto 12 leads."""
    rng = np.random.default_rng(seed)
    n_samp = int(round(duration_sec * fs))
    t = np.arange(n_samp, dtype=np.float64) / fs
    rr = 60.0 / hr_bpm
    beat_times = np.arange(0.5, duration_sec - 0.4, rr)

    vcg = np.zeros((n_samp, 3), dtype=np.float64)
    for bt in beat_times:
        dt = t - bt
        vcg[:, 0] += 0.10 * np.exp(-0.5 * ((dt + 0.16) / 0.022) ** 2)
        vcg[:, 1] += 0.14 * np.exp(-0.5 * ((dt + 0.16) / 0.022) ** 2)
        vcg[:, 0] += 1.15 * np.exp(-0.5 * (dt / qrs_sigma_sec) ** 2)
        vcg[:, 1] += 0.95 * np.exp(-0.5 * ((dt - 0.004) / qrs_sigma_sec) ** 2)
        vcg[:, 2] -= 0.45 * np.exp(-0.5 * ((dt + 0.006) / qrs_sigma_sec) ** 2)
        s_on = 1.0 / (1.0 + np.exp(np.clip(-(dt - 0.04) / 0.01, -40.0, 40.0)))
        s_off = 1.0 / (1.0 + np.exp(np.clip((dt - 0.22) / 0.02, -40.0, 40.0)))
        st_win = s_on * s_off
        vcg[:, 0] += st_shift_mv * st_win
        vcg[:, 0] += 0.32 * np.exp(-0.5 * ((dt - 0.24) / 0.048) ** 2)
        vcg[:, 1] += 0.26 * np.exp(-0.5 * ((dt - 0.24) / 0.048) ** 2)

    pinv_kors = np.linalg.pinv(KORS_MATRIX)
    l8 = vcg @ pinv_kors.T
    l8 += rng.normal(0.0, 0.008, size=l8.shape)

    if pacing_spike:
        for bt in beat_times:
            idx = int(round((bt - 0.028) * fs))
            if 2 <= idx < n_samp - 2:
                l8[idx, :] += 1.2
                l8[idx + 1, :] -= 0.9

    lead_i, lead_ii = l8[:, 0], l8[:, 1]
    ecg12 = np.zeros((n_samp, 12), dtype=np.float64)
    ecg12[:, 0] = lead_i
    ecg12[:, 1] = lead_ii
    ecg12[:, 2] = lead_ii - lead_i
    ecg12[:, 3] = -0.5 * (lead_i + lead_ii)
    ecg12[:, 4] = lead_i - 0.5 * lead_ii
    ecg12[:, 5] = lead_ii - 0.5 * lead_i
    ecg12[:, 6:] = l8[:, 2:]
    return ecg12


def test_feature_shapes_finiteness_determinism_and_subblocks():
    ecg = _synthetic_12lead_ecg(seed=7)
    out1 = extract_0p_ecg(ecg, fs=250.0)
    out2 = extract_0p_ecg(ecg, fs=250.0)
    wf_standalone = extract_beat_retaining_waveform(ecg, fs=250.0)

    assert out1["intrinsic"].shape == (364,)
    assert out1["torso"].shape == (1384,)
    assert out1["atrial"].shape == (251,)
    assert out1["rhythm"].shape == (55,)
    assert out1["track"].shape == (100, 11)
    assert out1["raw_beat"].shape == (1200,)
    assert out1["waveform_rich"].shape == (2037,)
    np.testing.assert_allclose(out1["waveform_rich"], wf_standalone, rtol=1e-6, atol=1e-6)

    # Verify torso sub-block slices partition 1,384D exactly without overlap or gaps
    covered = []
    for name in ("torso_phase_warped", "torso_spectral", "torso_clinical"):
        sl = TORSO_SUBBLOCK_SLICES[name]
        covered.extend(range(sl.start, sl.stop))
    assert covered == list(range(1384))

    for key in ALL_BLOCKS + ["raw_beat", "waveform_rich"]:
        assert np.all(np.isfinite(out1[key]))
        np.testing.assert_array_equal(out1[key], out2[key])


def test_so3_rotation_invariance_of_3d_vcg_geometry():
    rng = np.random.default_rng(42)
    t = np.linspace(0.0, 2.0 * np.pi, 120)
    loop = np.column_stack([np.sin(t), np.sin(2.0 * t), 0.35 * np.cos(3.0 * t)])

    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    assert np.isclose(np.linalg.det(q), 1.0)

    loop_rot = loop @ q.T
    s1, k1, tau1, am1 = _multiscale_diff_geom_normalized(loop, h=2)
    s2, k2, tau2, am2 = _multiscale_diff_geom_normalized(loop_rot, h=2)

    np.testing.assert_allclose(s1, s2, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(k1, k2, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(tau1, tau2, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(am1, am2, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(_loop_svd(loop), _loop_svd(loop_rot), rtol=1e-10, atol=1e-10)


def test_strict_l0_zero_corpus_statistics():
    rng = np.random.default_rng(11)
    X_g1 = rng.normal(5.0, 2.0, size=(30, 16)).astype(np.float32)
    X_g2 = np.vstack([X_g1[:1], rng.normal(-10.0, 20.0, size=(29, 16)).astype(np.float32)])
    X_q = rng.normal(0.0, 1.0, size=(4, 16)).astype(np.float32)

    # With standardize=False, gamma=0.0, csls_k=0, similarity to gallery item 0 must not
    # depend at all on the distribution of gallery items 1..29.
    idx1 = WhitenedZeroPIndex({"x": X_g1}, ["x"], gamma=0.0, csls_k=0, standardize=False)
    idx2 = WhitenedZeroPIndex({"x": X_g2}, ["x"], gamma=0.0, csls_k=0, standardize=False)
    assert idx1.r_g is None and idx2.r_g is None

    S1 = idx1.similarity({"x": X_q})
    S2 = idx2.similarity({"x": X_q})
    np.testing.assert_allclose(S1[:, 0], S2[:, 0], rtol=1e-6, atol=1e-6)


def test_single_query_online_invariance_and_ood_detection():
    gallery_feats = []
    labels = []
    for i in range(40):
        is_abn = i >= 20
        ecg = _synthetic_12lead_ecg(
            hr_bpm=125.0 if is_abn else 68.0,
            qrs_sigma_sec=0.032 if is_abn else 0.013,
            st_shift_mv=0.18 if is_abn else 0.0,
            pacing_spike=is_abn,
            seed=100 + i,
        )
        gallery_feats.append(extract_0p_ecg(ecg, fs=250.0))
        labels.append([1.0 if is_abn else 0.0])

    G_blocks = {k: np.stack([f[k] for f in gallery_feats], axis=0) for k in ALL_BLOCKS}
    Y_g = np.array(labels, dtype=np.float32)

    idx = WhitenedZeroPIndex(G_blocks, ALL_BLOCKS, gamma=0.50, reg=0.20, csls_k=10, temp=0.12)
    dual = DualZeroPECGIndex(G_blocks, csls_k=10)

    q_feats = [
        extract_0p_ecg(
            _synthetic_12lead_ecg(
                hr_bpm=125.0 if j >= 3 else 68.0,
                qrs_sigma_sec=0.032 if j >= 3 else 0.013,
                st_shift_mv=0.18 if j >= 3 else 0.0,
                pacing_spike=(j >= 3),
                seed=500 + j,
            ),
            fs=250.0,
        )
        for j in range(6)
    ]
    Q_batch = {k: np.stack([f[k] for f in q_feats], axis=0) for k in ALL_BLOCKS}

    batch_scores = idx.score_labels(Q_batch, Y_g)
    batch_ood = dual.morph.ood_diagnostics(Q_batch)

    assert np.min(batch_scores[3:, 0]) > np.max(batch_scores[:3, 0])

    for j in range(6):
        q_single = {k: Q_batch[k][j : j + 1] for k in ALL_BLOCKS}
        s_single = idx.score_labels(q_single, Y_g)
        o_single = dual.morph.ood_diagnostics(q_single)
        np.testing.assert_allclose(s_single[0], batch_scores[j], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(
            o_single["mahalanobis_radius"][0], batch_ood["mahalanobis_radius"][j], rtol=1e-5, atol=1e-5
        )

    t_grid = np.arange(2500)[:, None] / 250.0
    rail = 5.0 * np.sign(np.sin(2.0 * np.pi * 2.0 * t_grid)) * np.ones((1, 12))
    rail_f = extract_0p_ecg(rail, fs=250.0)
    rail_ood = dual.morph.ood_diagnostics({k: rail_f[k][None, :] for k in ALL_BLOCKS})
    assert rail_ood["mahalanobis_radius"][0] > 1.5 * np.max(batch_ood["mahalanobis_radius"])


def test_fold_imputation_and_paired_cluster_bootstrap():
    X_tr = np.array(
        [
            [1.0, np.nan, 5.0, np.nan],
            [3.0, 2.0, 5.0, np.nan],
            [5.0, 4.0, 5.0, np.nan],
            [7.0, 6.0, 5.0, np.nan],
        ],
        dtype=np.float64,
    )
    X_te = np.array([[np.nan, np.nan, 99.0, 1.0], [2.0, 10.0, 5.0, 2.0]], dtype=np.float64)
    tr_imp, te_imp = fit_fold_imputation(X_tr, X_te, add_missing_indicators=True, min_missing_rate_for_indicator=0.1)

    # Col 2 is constant on train, col 3 is all-NaN on train -> both dropped; col 1 gets a missingness indicator
    assert tr_imp.shape == (4, 3)
    assert te_imp.shape == (2, 3)
    assert np.all(np.isfinite(tr_imp)) and np.all(np.isfinite(te_imp))
    # Train medians: col0=4.0, col1=4.0
    np.testing.assert_allclose(te_imp[0, :2], [4.0, 4.0])
    np.testing.assert_allclose(te_imp[:, 2], [1.0, 0.0])

    # Verify fast rank AUROC matches sklearn and paired cluster bootstrap behaves properly
    rng = np.random.default_rng(123)
    y = rng.integers(0, 2, size=(120, 3)).astype(np.float32)
    sa = y * 1.2 + rng.normal(0.0, 0.8, size=(120, 3))
    sb = y * 0.4 + rng.normal(0.0, 0.8, size=(120, 3))
    np.testing.assert_allclose(_fast_macro_auroc(y, sa), roc_auc_score(y, sa, average="macro"), rtol=1e-12)

    clusters = np.repeat(np.arange(60), 2)
    res = paired_cluster_bootstrap_auroc(y, sa, sb, clusters, n_boot=200, seed=7)
    assert res["n_clusters"] == 60
    assert res["n_valid_boot"] == 200
    assert res["delta"] > 0.0 and res["ci95_lo"] > 0.0


def test_venn_abers_and_conformal_recall():
    rng = np.random.default_rng(9)
    cal_y = np.concatenate([np.zeros(120), np.ones(80)])
    cal_s = np.concatenate([rng.normal(-1.2, 0.8, 120), rng.normal(1.4, 0.8, 80)])
    test_s = np.linspace(-3.0, 3.0, 25)

    p_pt, p_lo, p_hi = simplified_venn_abers(cal_s, cal_y, test_s)
    assert np.all(p_lo >= 0.0) and np.all(p_hi <= 1.0)
    assert np.all(p_lo <= p_pt + 1e-9) and np.all(p_pt <= p_hi + 1e-9)
    assert np.all(np.diff(p_pt) >= -1e-9)

    thr = conformal_recall_threshold(cal_s, cal_y, target_fnr=0.10)
    emp_cal_recall = float(np.mean(cal_s[cal_y == 1] >= thr))
    assert emp_cal_recall >= 0.90
