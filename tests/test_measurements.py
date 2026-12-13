import numpy as np

from zerop_ecg.measurements import (
    describe_beat,
    describe_qrs,
    describe_rhythm,
    measure_ecg,
)


def test_two_intervals_and_shape_refer_to_the_same_beat():
    # The final gap has no following interval, so it cannot anchor the descriptor.
    peaks = np.array([100, 300, 420, 680, 880, 980])
    trajectory = np.zeros((1100, 3))
    trajectory[peaks, 0] = 1
    trajectory[420] = [3, 4, 0]
    beat = describe_beat(peaks, trajectory)
    assert beat.peaks == (300, 420, 680)
    np.testing.assert_allclose(beat.vector(), [0.6, 1.3, 0.6])
    control = describe_beat(peaks, trajectory, typical=True)
    assert control.peaks == (100, 300, 420)
    np.testing.assert_allclose(control.vector(), [1, 0.6, 1])
    # Overall gain and a common rotation leave the three numbers unchanged.
    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    changed = describe_beat(peaks, (7 * trajectory) @ rotation)
    np.testing.assert_allclose(beat.vector(), changed.vector())


def test_unmeasurable_ecg_has_no_descriptor():
    m = measure_ecg(np.zeros((2500, 12)))
    assert m.early is None and m.typical is None
    assert np.all(np.isnan(m.rhythm))
    assert np.isnan(m.median_rr)
    assert describe_beat(np.array([30, 150]), np.zeros((250, 3))) is None
    assert describe_beat(np.array([40, 100, 200]), np.zeros((250, 3))) is None


def test_rhythm_uses_the_whole_strip_and_absolute_50_ms_threshold():
    rr = np.array([200, 212, 199, 199])
    # Adjacent changes of 48, 52 and 0 ms. Only the second exceeds 50 ms.
    rhythm = describe_rhythm(np.r_[0, np.cumsum(rr)])
    np.testing.assert_allclose(
        rhythm, [4 / 199.5, np.sqrt((12**2 + 13**2) / 3) / 199.5, 1 / 3]
    )
    slower = describe_rhythm(np.r_[0, np.cumsum(2 * rr)])
    np.testing.assert_allclose(slower[:2], rhythm[:2])
    assert slower[2] == 2 / 3
    assert np.all(describe_rhythm(np.arange(0, 1000, 200)) == 0)


def test_qrs_preserves_duration_and_lead_polarity_despite_gain_changes():
    qrs = np.zeros((36, 12))
    qrs[4, [6, 11]] = [2, -1]
    qrs[-11:-1, 6] = -1
    qrs[-11:-1, 11] = 0.25
    expected = [1.4, -0.5, 0.25]
    np.testing.assert_allclose(describe_qrs(qrs), expected)
    qrs[:, 6] *= 5
    qrs[:, 11] *= 0.1
    qrs[:, 1] = 99
    np.testing.assert_allclose(describe_qrs(qrs), expected)
    np.testing.assert_allclose(describe_qrs(-qrs), [1.4, 0.5, -0.25])


def test_missing_vectors_and_tied_scores(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    from run_early_beat import search, summarize

    # One positive is tied with a negative. Its AP contribution uses both.
    labels = np.zeros(11, dtype=bool)
    labels[0] = True
    x = np.array([1, -1, 2, 3, 4, 5, 6, 7, 8, 9, np.nan, 0, np.nan])[:, None]
    ap, top, missing = search(x, np.array([11, 12]), labels)
    np.testing.assert_allclose(ap, [0.5, 1 / 11])
    np.testing.assert_array_equal(top[0], np.arange(10))
    np.testing.assert_array_equal(missing, [False, True])
    scores = summarize({"early": (ap, top, missing)}, labels, [7, 7], "early")
    assert scores["clusters"] == 1
    assert scores["queries"] == 2
    assert scores["early"]["no_hit_in_10"] == 1
    assert scores["early"]["precision_at_10"] == 0.05


def test_public_exports_and_scaled_combined_representations(monkeypatch):
    from pathlib import Path

    import zerop_ecg

    for name in (
        "Beat",
        "Measurements",
        "describe_beat",
        "describe_qrs",
        "describe_rhythm",
        "measure_ecg",
    ):
        assert hasattr(zerop_ecg, name)

    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    from run_early_beat import representations

    rng = np.random.default_rng(0)
    ms = []
    for i in range(12):
        early = zerop_ecg.Beat(
            float(0.6 + 0.05 * i),
            float(1.2 - 0.02 * i),
            float(0.9 - 0.01 * i),
            (10, 20, 30),
        )
        typical = zerop_ecg.Beat(1.0, 1.0, 0.99, (10, 20, 30))
        ms.append(
            zerop_ecg.Measurements(
                early=None if i == 1 else early,
                typical=None if i == 1 else typical,
                rhythm=np.full(3, np.nan) if i == 1 else rng.uniform(0.05, 0.5, 3),
                qrs=rng.uniform(-0.8, 1.4, 3),
                median_rr=np.nan if i == 1 else 200.0,
                waveform=rng.normal(size=20),
            )
        )
    reps = representations(ms, n=10)
    for key in ("combined", "combined_z", "combined_white"):
        assert reps[key].shape == (12, 9)
        assert not np.all(np.isfinite(reps[key][1]))
        assert np.all(np.isfinite(reps[key][0]))
    valid_gallery = reps["combined_z"][:10][np.isfinite(reps["combined_z"][:10]).all(axis=1)]
    np.testing.assert_allclose(valid_gallery.mean(axis=0), 0.0, atol=1e-7)
    np.testing.assert_allclose(valid_gallery.std(axis=0), 1.0, atol=1e-7)
    norms = np.linalg.norm(reps["combined_white"][0])
    np.testing.assert_allclose(norms, 1.0, atol=1e-5)
