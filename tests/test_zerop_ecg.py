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


def test_venn_abers_query_independence_and_small_n_conformal():
    # Regression test for batch-dependent rescaling in simplified_venn_abers
    cal_s = np.array([0.15, 0.35014, 0.85, 0.90], dtype=np.float64)
    cal_y = np.array([0, 0, 1, 1], dtype=np.float64)
    one_pt, one_lo, one_hi = simplified_venn_abers(cal_s, cal_y, np.array([0.35034]))
    two_pt, two_lo, two_hi = simplified_venn_abers(cal_s, cal_y, np.array([0.35034, 1.1]))
    np.testing.assert_allclose(one_pt[0], two_pt[0], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(one_lo[0], two_lo[0], rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(one_hi[0], two_hi[0], rtol=0.0, atol=1e-12)

    # Regression test for small-n finite-sample conformal recall control
    assert conformal_recall_threshold(np.array([0.1, 0.2]), np.array([0, 0]), target_fnr=0.10) == float("-inf")
    s8 = np.linspace(-0.8, 0.8, 8)
    y8 = np.ones(8)
    assert conformal_recall_threshold(s8, y8, target_fnr=0.10) == float("-inf")
    s9 = np.linspace(-0.9, 0.9, 9)
    y9 = np.ones(9)
    assert conformal_recall_threshold(s9, y9, target_fnr=0.10) == pytest.approx(float(s9[0]))


def test_input_validation_constant_gallery_and_45hz_boundary(tmp_path):
    from zerop_ecg.engine import UnsupervisedWhitener
    from zerop_ecg.features import _whole_strip_spectral_12l
    from zerop_ecg.io import CANONICAL_LEADS, load_wfdb_ecg

    # Constant gallery must not produce NaN/Inf in ZCA whitening
    X_const = np.ones((8, 6), dtype=np.float32) * 3.0
    w = UnsupervisedWhitener(gamma=0.50, reg=0.20).fit(X_const)
    out_w = w.transform(X_const)
    assert np.all(np.isfinite(out_w))

    # Short or malformed ECG inputs must fail cleanly with ValueError
    with pytest.raises(ValueError, match="too short"):
        extract_0p_ecg(np.zeros((10, 12)), fs=250.0)
    with pytest.raises(ValueError, match="too short"):
        extract_beat_retaining_waveform(np.zeros((50, 12)), fs=250.0)
    with pytest.raises(ValueError, match="shape"):
        extract_0p_ecg(np.zeros((2500, 11)), fs=250.0)

    # 45 Hz boundary must never yield relative HF bandpower > 1.0
    t = np.arange(2500, dtype=np.float64)[:, None] / 250.0
    tone_45 = np.sin(2.0 * np.pi * 45.0 * t) * np.ones((1, 12))
    spec_feats = _whole_strip_spectral_12l(np.zeros_like(tone_45), tone_45, fs=250.0)
    hf_rel = spec_feats[-24:-12]
    assert np.all(hf_rel >= 0.0) and np.all(hf_rel <= 1.0 + 1e-9)

    # Missing lead in WFDB header raises by default and warns when allow_missing_leads=True
    n_samp = 300
    present_leads = [ln for ln in CANONICAL_LEADS if ln != "V2"]
    dat_path = tmp_path / "rec11.dat"
    np.zeros((n_samp, len(present_leads)), dtype="<i2").tofile(dat_path)
    hea_lines = [f"rec11 {len(present_leads)} 250 {n_samp}"] + [
        f"rec11.dat 16 1000.0/mV 16 0 0 0 0 {ln}" for ln in present_leads
    ]
    (tmp_path / "rec11.hea").write_text("\n".join(hea_lines) + "\n")
    with pytest.raises(ValueError, match="V2"):
        load_wfdb_ecg(tmp_path / "rec11")
    with pytest.warns(UserWarning, match="V2"):
        sig, fs = load_wfdb_ecg(tmp_path / "rec11", allow_missing_leads=True)
    assert sig.shape == (n_samp, 12) and fs == 250.0
    assert np.all(sig[:, CANONICAL_LEADS.index("V2")] == 0.0)


def test_eval_deferred_scoring_and_cache_alignment_guards(tmp_path):
    import importlib.util
    from pathlib import Path
    from zerop_ecg.eval import tune_and_score_logreg_tasks, tune_and_score_retrieval_tasks

    rng = np.random.default_rng(7)
    X_gal = rng.normal(size=(80, 12)).astype(np.float32)
    X_val = rng.normal(size=(30, 12)).astype(np.float32)
    X_test = rng.normal(size=(25, 12)).astype(np.float32)
    w_true = rng.normal(size=(12, 2)).astype(np.float32)
    Yg = ((X_gal @ w_true + rng.normal(0, 0.3, (80, 2))) > 0).astype(np.float32)
    Yv = ((X_val @ w_true + rng.normal(0, 0.3, (30, 2))) > 0).astype(np.float32)
    Yt = ((X_test @ w_true + rng.normal(0, 0.3, (25, 2))) > 0).astype(np.float32)
    tasks = {
        "t": {
            "gm": np.ones(len(X_gal), dtype=bool),
            "vm": np.ones(len(X_val), dtype=bool),
            "tm": np.ones(len(X_test), dtype=bool),
            "Yg": Yg,
            "Yv": Yv,
            "Yt": Yt,
        }
    }
    ret = tune_and_score_retrieval_tasks(X_gal, X_val, X_test, tasks, reg_grid=(0.1, 0.5), temp_grid=(0.1, 0.2), csls_k=5)
    lr = tune_and_score_logreg_tasks(X_gal, X_val, X_test, tasks, c_grid=(0.01, 0.1, 1.0), max_workers=2)
    assert ret["t"]["test_scores"].shape == (25, 2) and np.all(np.isfinite(ret["t"]["test_scores"]))
    assert lr["t"]["test_scores"].shape == (25, 2) and np.all(np.isfinite(lr["t"]["test_scores"]))

    # Verify PTB-XL cache validator rejects missing or permuted ecg_id
    root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location("run_ptbxl_benchmark", root / "scripts" / "run_ptbxl_benchmark.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    good = {"ecg_id": np.array([100, 200], dtype=np.int64), "waveform_rich": np.zeros((2, 2037), dtype=np.float32)}
    mod._validate_ptbxl_cache(good, np.array([100, 200], dtype=np.int64), tmp_path / "c.npz", ["waveform_rich"])
    with pytest.raises(ValueError, match="ecg_id"):
        mod._validate_ptbxl_cache(
            {"waveform_rich": np.zeros((2, 2037), dtype=np.float32)},
            np.array([100, 200], dtype=np.int64),
            tmp_path / "c.npz",
            ["waveform_rich"],
        )
    with pytest.raises(ValueError, match="ecg_id"):
        mod._validate_ptbxl_cache(good, np.array([200, 100], dtype=np.int64), tmp_path / "c.npz", ["waveform_rich"])

    # Verify CPSC discovery rejects partial shard directories when require_complete=True
    spec_c = importlib.util.spec_from_file_location("run_cpsc_zeroshot", root / "scripts" / "run_cpsc_zeroshot.py")
    mod_c = importlib.util.module_from_spec(spec_c)
    spec_c.loader.exec_module(mod_c)
    orig_root = mod_c.CPSC_ROOT
    try:
        mod_c.CPSC_ROOT = tmp_path
        (tmp_path / "g1").mkdir()
        (tmp_path / "g1" / "RECORDS").write_text("A0001\n")
        (tmp_path / "g1" / "A0001.hea").write_text("A0001 12 500 5000\n")
        (tmp_path / "g1" / "A0001.mat").write_bytes(b"1234")
        with pytest.raises(FileNotFoundError, match="Incomplete CPSC"):
            mod_c.discover_cpsc_records(("g1", "g2"), require_complete=True)
        partial = mod_c.discover_cpsc_records(("g1", "g2"), require_complete=False)
        assert [rid for rid, _ in partial] == ["A0001"]
    finally:
        mod_c.CPSC_ROOT = orig_root
