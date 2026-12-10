"""Unit tests for 0p-ECG biophysical feature extraction, whitening, online retrieval, OOD, and calibration."""

import numpy as np
import pytest

from zerop_ecg import (
    ALL_BLOCKS,
    KORS_MATRIX,
    DualZeroPECGIndex,
    WhitenedZeroPIndex,
    conformal_recall_threshold,
    extract_0p_ecg,
    simplified_venn_abers,
)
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
        # P loop (-160 ms)
        vcg[:, 0] += 0.10 * np.exp(-0.5 * ((dt + 0.16) / 0.022) ** 2)
        vcg[:, 1] += 0.14 * np.exp(-0.5 * ((dt + 0.16) / 0.022) ** 2)
        # QRS loop (0 ms) with out-of-plane twist
        vcg[:, 0] += 1.15 * np.exp(-0.5 * (dt / qrs_sigma_sec) ** 2)
        vcg[:, 1] += 0.95 * np.exp(-0.5 * ((dt - 0.004) / qrs_sigma_sec) ** 2)
        vcg[:, 2] -= 0.45 * np.exp(-0.5 * ((dt + 0.006) / qrs_sigma_sec) ** 2)
        # ST shift + T loop (+240 ms)
        s_on = 1.0 / (1.0 + np.exp(np.clip(-(dt - 0.04) / 0.01, -40.0, 40.0)))
        s_off = 1.0 / (1.0 + np.exp(np.clip((dt - 0.22) / 0.02, -40.0, 40.0)))
        st_win = s_on * s_off
        vcg[:, 0] += st_shift_mv * st_win
        vcg[:, 0] += 0.32 * np.exp(-0.5 * ((dt - 0.24) / 0.048) ** 2)
        vcg[:, 1] += 0.26 * np.exp(-0.5 * ((dt - 0.24) / 0.048) ** 2)

    # Pseudo-inverse of Kors 3x8 matrix maps Frank (X, Y, Z) -> [I, II, V1..V6]
    pinv_kors = np.linalg.pinv(KORS_MATRIX)  # (8, 3)
    l8 = vcg @ pinv_kors.T
    l8 += rng.normal(0.0, 0.008, size=l8.shape)

    if pacing_spike:
        for bt in beat_times:
            idx = int(round((bt - 0.028) * fs))
            if 2 <= idx < n_samp - 2:
                l8[idx, :] += 1.2
                l8[idx + 1, :] -= 0.9

    # Assemble canonical 12 leads: [I, II, III, AVR, AVL, AVF, V1..V6]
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


def test_feature_shapes_finiteness_and_determinism():
    ecg = _synthetic_12lead_ecg(seed=7)
    out1 = extract_0p_ecg(ecg, fs=250.0)
    out2 = extract_0p_ecg(ecg, fs=250.0)

    assert out1["intrinsic"].shape == (364,)
    assert out1["torso"].shape == (1384,)
    assert out1["atrial"].shape == (251,)
    assert out1["rhythm"].shape == (55,)
    assert out1["track"].shape == (100, 11)
    assert out1["raw_beat"].shape == (1200,)

    for key in ALL_BLOCKS:
        assert np.all(np.isfinite(out1[key]))
        np.testing.assert_array_equal(out1[key], out2[key])


def test_so3_rotation_invariance_of_3d_vcg_geometry():
    rng = np.random.default_rng(42)
    t = np.linspace(0.0, 2.0 * np.pi, 120)
    loop = np.column_stack([np.sin(t), np.sin(2.0 * t), 0.35 * np.cos(3.0 * t)])

    # Generate random proper rotation R in SO(3) (det = +1)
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


def test_single_query_online_invariance_and_ood_detection():
    # Build a 40-ECG synthetic gallery (20 normal sinus, 20 wide-QRS tachycardia)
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

    # Create 6 queries (3 normal, 3 abnormal)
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

    # Abnormal queries must score strictly higher than normal queries without learned weights
    assert np.min(batch_scores[3:, 0]) > np.max(batch_scores[:3, 0])

    # Single-query online inference must match batch inference (no test-batch leakage)
    for j in range(6):
        q_single = {k: Q_batch[k][j : j + 1] for k in ALL_BLOCKS}
        s_single = idx.score_labels(q_single, Y_g)
        o_single = dual.morph.ood_diagnostics(q_single)
        np.testing.assert_allclose(s_single[0], batch_scores[j], rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(
            o_single["mahalanobis_radius"][0], batch_ood["mahalanobis_radius"][j], rtol=1e-5, atol=1e-5
        )

    # Corrupted saturation square wave must have strictly larger Mahalanobis radius than real synthetic queries
    t_grid = np.arange(2500)[:, None] / 250.0
    rail = 5.0 * np.sign(np.sin(2.0 * np.pi * 2.0 * t_grid)) * np.ones((1, 12))
    rail_f = extract_0p_ecg(rail, fs=250.0)
    rail_ood = dual.morph.ood_diagnostics({k: rail_f[k][None, :] for k in ALL_BLOCKS})
    assert rail_ood["mahalanobis_radius"][0] > 1.5 * np.max(batch_ood["mahalanobis_radius"])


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
