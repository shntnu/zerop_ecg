"""
Zero-learned-weights biophysical feature extraction for 12-lead ECGs (0p-ECG v2).

All operations are strictly analytical signal processing, 3D differential geometry,
electrophysiological beat delineation, and Mallat wavelet scattering (0 learned weights):
  1. Ringing-free clinical baseline wander removal (45 Hz LP + dual-window 200ms/600ms median
     baseline estimation) preserving flat ST elevation & depression + 45-115 Hz HF band
     for pacemaker spikes and fragmented QRS (fQRS).
  2. Within-ECG beat-to-median cross-correlation alignment + analytical delineation of
     QRS onset (t_on), J-point / QRS offset (t_J), P-peak/onset/offset, T-peak/end,
     and PQ-junction clinical isoelectric baseline.
  3. Anatomically phase-warped canonical sub-beats (both raw mV and amplitude-normalized
     for cross-hospital gain invariance) + shift-invariant 8-lead spectral bandpower bank.
  4. Scale-normalized 3D Kors VCG differential geometry (speed, curvature, torsion) + 5D
     non-dipolar residual + comprehensive 12-lead clinical Q/R/S/R'/VAT/fQRS/ST/T/P/territory bank.
  5. Multi-beat ectopy & beat-cluster geometry (PVC vs PAC, bigeminy/trigeminy, P coherence)
     + 45-115 Hz pre-QRS / pre-P pacing-spike detector (PACE).
  6. Atrial residual 2-layer Morlet Wavelet Scattering + spectral concentration (AFLT vs AFIB).
"""

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import butter, find_peaks, sosfiltfilt

# Fixed Kors (1990) regression matrix: [I, II, V1, V2, V3, V4, V5, V6] -> Frank [X, Y, Z]
KORS_MATRIX = np.array([
    [ 0.38, -0.07, -0.13,  0.05, -0.01,  0.14,  0.06,  0.54],  # X (left)
    [-0.07,  0.93,  0.06, -0.02, -0.05,  0.06, -0.17,  0.13],  # Y (inferior)
    [ 0.11, -0.23, -0.43, -0.06, -0.14, -0.20, -0.11,  0.31],  # Z (posterior)
], dtype=np.float64)

_KORS_PROJ = KORS_MATRIX.T @ np.linalg.inv(KORS_MATRIX @ KORS_MATRIX.T) @ KORS_MATRIX

# Independent leads in CANONICAL_LEADS: [I, II, V1, V2, V3, V4, V5, V6]
INDEP_LEAD_IDX = [0, 1, 6, 7, 8, 9, 10, 11]

# Exact sub-block slices inside the 1,384D torso feature vector
TORSO_SUBBLOCK_SLICES: dict[str, slice] = {
    "torso_phase_warped": slice(0, 848),   # 728D phase-warped 8-lead sub-beats + 120D oriented 3D VCG
    "torso_spectral": slice(848, 912),     # 64D shift-invariant 8-lead beat spectral bandpower
    "torso_clinical": slice(912, 1384),    # 472D 12-lead clinical measurements, vector axes, territories, hypertrophy
}

# Fixed analytical Butterworth SOS filters at 250 Hz (zero learned parameters)
_SOS_LP_45 = butter(4, 45.0, btype="lowpass", fs=250.0, output="sos")
_SOS_BP_R = butter(3, [1.0, 35.0], btype="bandpass", fs=250.0, output="sos")
_SOS_HF_250 = butter(4, [45.0, 115.0], btype="bandpass", fs=250.0, output="sos")
_SOS_FQRS_250 = butter(4, [20.0, 45.0], btype="bandpass", fs=250.0, output="sos")


def _morlet_bank(fs: float, freqs: list[float], n_cycles: float = 5.0):
    wavelets = []
    for f in freqs:
        sigma_t = n_cycles / (2.0 * np.pi * f)
        half = min(int(np.ceil(3.0 * sigma_t * fs)), int(2.0 * fs))
        t = np.arange(-half, half + 1) / fs
        env = np.exp(-0.5 * (t / sigma_t) ** 2)
        psi = env * np.exp(2j * np.pi * f * t)
        psi -= np.mean(psi)
        psi /= (np.linalg.norm(psi) + 1e-12)
        wavelets.append(psi)
    return wavelets


_W1_FREQS = [1.5, 2.5, 4.0, 5.5, 7.5, 10.0, 14.0, 20.0]
_W2_FREQS = [0.5, 1.0, 2.0, 3.5]
_W1_BANK = _morlet_bank(125.0, _W1_FREQS, n_cycles=5.0)
_W2_BANK = _morlet_bank(125.0, _W2_FREQS, n_cycles=4.0)


def _wavelet_scattering_1d(signal_125hz: np.ndarray) -> np.ndarray:
    """Fixed 2-layer 1D Morlet Wavelet Scattering Transform (Mallat), zero learned weights."""
    rms = np.sqrt(np.mean(signal_125hz ** 2)) + 1e-6
    x = signal_125hz / rms
    s1, s2 = [], []
    for f1, psi1 in zip(_W1_FREQS, _W1_BANK):
        u1 = np.abs(np.convolve(x, psi1, mode="same"))
        m1 = float(np.mean(u1))
        s1.append(m1)
        s1.append(float(np.std(u1)))
        for f2, psi2 in zip(_W2_FREQS, _W2_BANK):
            if f2 < f1:
                u2 = np.abs(np.convolve(u1, psi2, mode="same"))
                s2.append(float(np.mean(u2)) / (m1 + 1e-6))
    return np.array(s1 + s2, dtype=np.float64)


def _remove_baseline_dual_median(ecg_lp: np.ndarray, fs: float = 250.0) -> np.ndarray:
    """Ringing-free clinical dual-median baseline wander removal (200ms + 600ms at 50 Hz)."""
    T, _ = ecg_lp.shape
    step = max(1, int(round(fs / 50.0)))
    dec = ecg_lp[::step]
    k1 = max(3, int(round(0.20 * (fs / step))) | 1)
    k2 = max(5, int(round(0.60 * (fs / step))) | 1)
    bl_dec = median_filter(median_filter(dec, size=(k1, 1), mode="nearest"), size=(k2, 1), mode="nearest")
    t_dec = np.arange(len(dec), dtype=np.float64) * step
    t_full = np.arange(T, dtype=np.float64)
    idx_hi = np.clip(np.searchsorted(t_dec, t_full, side="right"), 1, len(dec) - 1)
    idx_lo = idx_hi - 1
    alpha = np.clip((t_full - t_dec[idx_lo]) / np.maximum(t_dec[idx_hi] - t_dec[idx_lo], 1.0), 0.0, 1.0)
    bl = bl_dec[idx_lo] * (1.0 - alpha[:, None]) + bl_dec[idx_hi] * alpha[:, None]
    return ecg_lp - bl


def _detect_r_peaks_vcg(vcg_r: np.ndarray, vcg_clean: np.ndarray, fs: float = 250.0) -> np.ndarray:
    """Rotation-invariant R-peak detector on bandpass VCG speed energy + magnitude."""
    mag = np.linalg.norm(vcg_clean, axis=1)
    step = max(1, int(round(0.012 * fs)))
    dv = np.zeros_like(vcg_r)
    dv[step:-step] = (vcg_r[2 * step:] - vcg_r[:-2 * step]) * (0.5 / step)
    vel2 = np.sum(dv ** 2, axis=1)

    win = max(5, int(round(0.08 * fs)))
    energy = np.convolve(vel2, np.ones(win) / win, mode="same")
    med = np.median(energy)
    mad = np.median(np.abs(energy - med)) + 1e-12
    prom = max(0.12 * np.percentile(energy, 98), 4.0 * mad)

    peaks, _ = find_peaks(energy, distance=int(0.24 * fs), prominence=prom)
    half = int(round(0.055 * fs))
    T = len(mag)
    refined = []
    for p in peaks:
        lo = max(0, p - half)
        hi = min(T, p + half + 1)
        refined.append(lo + int(np.argmax(mag[lo:hi])))
    return np.unique(refined)


def _align_beats_to_median(vcg_beats: np.ndarray, res_beats: np.ndarray, raw_beats: np.ndarray, pre: int = 90, max_lag: int = 5):
    """Within-ECG sub-QRS beat alignment maximizing 3D VCG QRS cross-correlation with median template."""
    B = len(vcg_beats)
    if B < 3:
        return vcg_beats, res_beats, raw_beats, np.zeros(B, dtype=np.int32)
    tmpl = np.median(vcg_beats, axis=0)
    w0, w1 = pre - 20, pre + 25
    t_seg = tmpl[w0:w1]
    t_norm = np.linalg.norm(t_seg) + 1e-8

    shifts = np.zeros(B, dtype=np.int32)
    vb_out = vcg_beats.copy()
    rb_out = res_beats.copy()
    raw_out = raw_beats.copy()

    for b in range(B):
        best_s, best_c = 0, -1e9
        for s in range(-max_lag, max_lag + 1):
            seg = vcg_beats[b, w0 + s : w1 + s]
            c = float(np.sum(seg * t_seg)) / ((np.linalg.norm(seg) + 1e-8) * t_norm)
            if c > best_c:
                best_c, best_s = c, s
        shifts[b] = best_s
        if best_s > 0:
            vb_out[b, :-best_s] = vcg_beats[b, best_s:]
            vb_out[b, -best_s:] = vcg_beats[b, -1:]
            rb_out[b, :-best_s] = res_beats[b, best_s:]
            rb_out[b, -best_s:] = res_beats[b, -1:]
            raw_out[b, :-best_s] = raw_beats[b, best_s:]
            raw_out[b, -best_s:] = raw_beats[b, -1:]
        elif best_s < 0:
            k = -best_s
            vb_out[b, k:] = vcg_beats[b, :-k]
            vb_out[b, :k] = vcg_beats[b, :1]
            rb_out[b, k:] = res_beats[b, :-k]
            rb_out[b, :k] = res_beats[b, :1]
            raw_out[b, k:] = raw_beats[b, :-k]
            raw_out[b, :k] = raw_beats[b, :1]
    return vb_out, rb_out, raw_out, shifts


def _delineate_median_beat(raw_med: np.ndarray, rr_med_samp: float, pre: int = 90):
    """Analytical zero-parameter beat delineation on 250 Hz median beat (L=220, R at idx 90)."""
    L = len(raw_med)
    l8 = raw_med[:, INDEP_LEAD_IDX]
    amp = np.sqrt(np.mean(l8 ** 2, axis=1))
    vel = np.sqrt(np.mean(np.gradient(l8, axis=0) ** 2, axis=1))
    vel_sm = np.convolve(vel, np.ones(3) / 3.0, mode="same")

    q_lo, q_hi = pre - 8, pre + 9
    q_center = q_lo + int(np.argmax(amp[q_lo:q_hi]))
    q_vel_pk = float(np.max(vel_sm[max(0, q_center - 15) : min(L, q_center + 16)])) + 1e-6
    q_amp_pk = float(np.max(amp[max(0, q_center - 15) : min(L, q_center + 16)])) + 1e-6

    # QRS Onset (t_on)
    min_on = max(30, q_center - 30)
    vel_thr_on = 0.08 * q_vel_pk
    amp_thr_on = 0.12 * q_amp_pk
    t_on = max(pre - 26, q_center - 25)
    found_on = False
    for idx in range(q_center - 4, min_on, -1):
        if vel_sm[idx] < vel_thr_on and vel_sm[idx - 1] < vel_thr_on and amp[idx] < amp_thr_on:
            t_on = idx + 1
            found_on = True
            break
    if not found_on:
        comb = vel_sm[min_on : q_center - 4] / q_vel_pk + 0.5 * amp[min_on : q_center - 4] / q_amp_pk
        t_on = min_on + int(np.argmin(comb))
    t_on = int(np.clip(t_on, pre - 30, pre - 4))

    # J-point / QRS Offset (t_J)
    max_j = min(L - 55, t_on + 52)
    min_j = max(q_center + 5, t_on + 14)
    vel_thr_j = 0.09 * q_vel_pk
    t_J = min(max_j, q_center + 14)
    found_j = False
    for idx in range(min_j, max_j - 4):
        if np.max(vel_sm[idx : idx + 4]) < vel_thr_j and amp[idx] < 0.35 * q_amp_pk:
            t_J = idx
            found_j = True
            break
    if not found_j:
        t_J = min_j + int(np.argmin(vel_sm[min_j : max_j + 1]))
    t_J = int(np.clip(t_J, t_on + 14, min(L - 50, t_on + 52)))

    # PQ-junction baseline & adaptive TP baseline
    pq0 = max(0, t_on - 6)
    pq1 = max(pq0 + 1, t_on - 1)
    pq_base = np.median(raw_med[pq0:pq1], axis=0)

    tp_start = max(0, int(round(pre - min(90.0, 0.42 * rr_med_samp))))
    tp_end = max(tp_start + 8, t_on - 15)
    if tp_end - tp_start >= 8:
        tp_v = vel_sm[tp_start:tp_end]
        k_flat = min(8, len(tp_v))
        f_idx = tp_start + np.argpartition(tp_v, k_flat - 1)[:k_flat]
        tp_base = np.median(raw_med[f_idx], axis=0)
    else:
        tp_base = pq_base.copy()

    # P-wave delineation anchored to t_on
    p_lo = max(4, t_on - 70)
    p_hi = max(p_lo + 4, t_on - 6)
    p_env = np.sqrt(np.mean((raw_med[p_lo:p_hi, INDEP_LEAD_IDX] - tp_base[INDEP_LEAD_IDX]) ** 2, axis=1))
    p_env_sm = np.convolve(p_env, np.ones(5) / 5.0, mode="same")
    p_rel = int(np.argmax(p_env_sm))
    t_P_peak = p_lo + p_rel
    p_pk_val = float(p_env_sm[p_rel]) + 1e-6
    t_P_on = max(2, t_P_peak - 12)
    for idx in range(t_P_peak, max(2, t_P_peak - 20), -1):
        if (idx - p_lo) >= 0 and p_env_sm[idx - p_lo] < 0.25 * p_pk_val:
            t_P_on = idx
            break
    t_P_off = min(t_on - 1, t_P_peak + 12)
    for idx in range(t_P_peak, min(t_on - 1, t_P_peak + 20)):
        if (idx - p_lo) < len(p_env_sm) and p_env_sm[idx - p_lo] < 0.25 * p_pk_val:
            t_P_off = idx
            break

    # T-wave delineation anchored to t_J and bounded by RR
    t_lo = min(L - 20, t_J + 10)
    max_qt_samp = int(round(min(L - 4 - t_on, max(80.0, min(145.0, 0.58 * rr_med_samp)))))
    t_hi = int(np.clip(t_on + max_qt_samp, t_lo + 12, L - 4))
    t_env = np.sqrt(np.mean((raw_med[t_lo:t_hi, INDEP_LEAD_IDX] - pq_base[INDEP_LEAD_IDX]) ** 2, axis=1))
    t_env_sm = np.convolve(t_env, np.ones(7) / 7.0, mode="same")
    t_rel = int(np.argmax(t_env_sm))
    t_T_peak = t_lo + t_rel
    t_pk_val = float(t_env_sm[t_rel]) + 1e-6

    t_end_max = min(L - 2, t_T_peak + 45)
    t_T_end = min(t_end_max, t_T_peak + 25)
    for idx in range(t_T_peak + 4, t_end_max):
        val = float(np.sqrt(np.mean((raw_med[idx, INDEP_LEAD_IDX] - pq_base[INDEP_LEAD_IDX]) ** 2)))
        if val < 0.15 * t_pk_val:
            t_T_end = idx
            break
    else:
        seg_te = np.sqrt(np.mean((raw_med[t_T_peak + 4 : t_end_max + 1, INDEP_LEAD_IDX] - pq_base[INDEP_LEAD_IDX]) ** 2, axis=1))
        if len(seg_te) > 0:
            t_T_end = t_T_peak + 4 + int(np.argmin(seg_te))
    t_T_end = int(np.clip(t_T_end, t_T_peak + 6, L - 1))

    return t_on, t_J, t_P_peak, t_P_on, t_P_off, t_T_peak, t_T_end, pq_base, tp_base


def _resample_segment(arr: np.ndarray, idx0: int, idx1: int, n_out: int) -> np.ndarray:
    L = len(arr)
    i0 = int(np.clip(idx0, 0, L - 2))
    i1 = int(np.clip(idx1, i0 + 2, L))
    seg = arr[i0:i1]
    t_src = np.linspace(0.0, 1.0, len(seg))
    t_dst = np.linspace(0.0, 1.0, n_out)
    if seg.ndim == 1:
        return np.interp(t_dst, t_src, seg)
    out = np.empty((n_out, seg.shape[1]), dtype=np.float64)
    for d in range(seg.shape[1]):
        out[:, d] = np.interp(t_dst, t_src, seg[:, d])
    return out


def _multiscale_diff_geom_normalized(v: np.ndarray, h: int):
    """Scale-invariant 3D Frenet-Serret invariants at step h samples."""
    rms = float(np.sqrt(np.mean(v ** 2))) + 1e-4
    vn = v / rms
    dt = h / 25.0
    dv = np.gradient(vn, dt, axis=0)
    ddv = np.gradient(dv, dt, axis=0)
    dddv = np.gradient(ddv, dt, axis=0)
    speed = np.linalg.norm(dv, axis=1)
    cross12 = np.cross(dv, ddv)
    c_norm = np.linalg.norm(cross12, axis=1)
    kappa = np.arcsinh(c_norm / (speed ** 3 + 0.05))
    torsion = np.arcsinh(np.sum(cross12 * dddv, axis=1) / (c_norm ** 2 + 0.05))
    ang_mom = np.log1p(np.linalg.norm(np.cross(vn, dv), axis=1))
    return np.log1p(speed), kappa, torsion, ang_mom


def _loop_svd(seg: np.ndarray):
    if len(seg) < 4:
        return 0.0, 0.0, 0.0, 0.0
    c = seg - np.mean(seg, axis=0, keepdims=True)
    s = np.linalg.svd(c, compute_uv=False)
    s1 = s[0] + 1e-6
    planarity = float(s[2] / s1)
    elongation = float(s[1] / s1)
    energy = float(np.sqrt(np.sum(s ** 2)))
    diffs = np.diff(seg, axis=0)
    perim = float(np.sum(np.linalg.norm(diffs, axis=1))) + 1e-6
    area = float(0.5 * np.linalg.norm(np.sum(np.cross(c[:-1], c[1:]), axis=0)))
    return planarity, elongation, energy, area / (perim ** 2)


def _unit3(vec: np.ndarray) -> np.ndarray:
    return vec / (np.linalg.norm(vec) + 1e-6)


def _atrial_spectral_features(sig_125hz: np.ndarray, qrs_rms: float) -> np.ndarray:
    """Zero-parameter spectral analysis of QRST-subtracted atrial residual (AFLT vs AFIB vs SR)."""
    n = len(sig_125hz)
    if n < 64:
        return np.zeros(8, dtype=np.float64)
    win = np.hanning(n)
    spec = np.abs(np.fft.rfft((sig_125hz - np.mean(sig_125hz)) * win)) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0 / 125.0)
    m_all = (freqs >= 1.0) & (freqs <= 15.0)
    p_tot = float(np.sum(spec[m_all])) + 1e-12

    def band_frac(f0, f1):
        return float(np.sum(spec[(freqs >= f0) & (freqs < f1)])) / p_tot

    m_af = (freqs >= 3.0) & (freqs <= 11.0)
    p_af = spec[m_af]
    f_af = freqs[m_af]
    if len(p_af) > 0 and np.sum(p_af) > 1e-12:
        pk_i = int(np.argmax(p_af))
        dom_f = float(f_af[pk_i])
        peakedness = float(np.log1p(p_af[pk_i] / (np.median(p_af) + 1e-12)))
        prob = p_af / (np.sum(p_af) + 1e-12)
        entropy = float(-np.sum(prob * np.log(prob + 1e-12)) / np.log(len(p_af) + 1e-12))
    else:
        dom_f, peakedness, entropy = 5.0, 0.0, 1.0

    rms_rel = float(np.sqrt(np.mean(sig_125hz ** 2)) / (qrs_rms + 0.05))
    return np.array([
        dom_f / 10.0, peakedness, entropy,
        band_frac(1.0, 3.0), band_frac(3.5, 5.5), band_frac(5.5, 9.0), band_frac(9.0, 15.0),
        np.log1p(rms_rel * 10.0),
    ], dtype=np.float64)


def _whole_strip_spectral_12l(ecg_clean: np.ndarray, ecg_raw: np.ndarray, fs: float = 250.0) -> np.ndarray:
    """Whole-strip 12-lead multi-band spectral power (8 bands x 2 x 12 leads = 192D)."""
    n = len(ecg_clean)
    if n < 32:
        return np.zeros(192, dtype=np.float64)
    win = np.hanning(n)[:, None]
    spec_lp = np.abs(np.fft.rfft((ecg_clean - np.mean(ecg_clean, axis=0, keepdims=True)) * win, axis=0)) ** 2
    spec_raw = np.abs(np.fft.rfft((ecg_raw - np.mean(ecg_raw, axis=0, keepdims=True)) * win, axis=0)) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)

    tot_lp = np.sum(spec_lp[(freqs >= 0.5) & (freqs <= 45.0)], axis=0) + 1e-8
    tot_all = tot_lp + np.sum(spec_raw[(freqs > 45.0) & (freqs <= 115.0)], axis=0)

    lp_bands = [(0.5, 2.0), (2.0, 4.0), (4.0, 6.0), (6.0, 9.0), (9.0, 14.0), (14.0, 25.0), (25.0, 45.0)]
    feats = []
    for f0, f1 in lp_bands:
        m = (freqs >= f0) & (freqs < f1)
        bp = np.sum(spec_lp[m], axis=0)
        feats.append(bp / tot_all)
        feats.append(np.log1p(bp / max(1, n)))

    m_hf = (freqs > 45.0) & (freqs <= min(115.0, 0.48 * fs))
    bp_hf = np.sum(spec_raw[m_hf], axis=0) if np.any(m_hf) else np.zeros(ecg_clean.shape[1], dtype=np.float64)
    feats.append(bp_hf / tot_all)
    feats.append(np.log1p(bp_hf / max(1, n)))
    return np.concatenate(feats)


def _compute_beat_retaining_waveform(
    ecg_raw: np.ndarray,
    ecg_clean: np.ndarray,
    raw_beats: np.ndarray,
    raw_tp: np.ndarray,
    peaks: np.ndarray,
    fs: float = 250.0,
) -> np.ndarray:
    """
    Stronger beat-retaining waveform baseline (2,037D) combining:
      - 12-lead median beat (1,200D)
      - 12-lead beat-to-beat waveform IQR dispersion (600D)
      - 12-lead beat-to-beat P90-P10 & max deviation + beat-to-median correlation quantiles (29D)
      - Whole-strip 12-lead multi-band spectral power across 0.5 to 115 Hz (192D)
      - Basic RR interval quantiles and variability (16D)
    """
    raw_beat_100 = raw_tp[:200].reshape(100, 2, 12).mean(axis=1).ravel()  # 1,200D

    if len(raw_beats) >= 3:
        rb200 = raw_beats[:, :200, :]
        iqr_200 = np.percentile(rb200, 75, axis=0) - np.percentile(rb200, 25, axis=0)
        iqr_50 = iqr_200.reshape(50, 4, 12).mean(axis=1).ravel()  # 600D

        p90_10_lead = np.mean(np.percentile(rb200, 90, axis=0) - np.percentile(rb200, 10, axis=0), axis=0)  # 12D
        med_200 = np.median(rb200, axis=0, keepdims=True)
        max_dev_lead = np.mean(np.max(np.abs(rb200 - med_200), axis=0), axis=0)  # 12D

        b_flat = raw_beats[:, 50:150, :].reshape(len(raw_beats), -1)
        m_flat = np.median(b_flat, axis=0)
        m_norm = np.linalg.norm(m_flat) + 1e-6
        b_norm = np.linalg.norm(b_flat, axis=1) + 1e-6
        corrs = (b_flat @ m_flat) / (b_norm * m_norm)
        corr_q = np.array(
            [
                float(np.min(corrs)),
                float(np.percentile(corrs, 10)),
                float(np.percentile(corrs, 25)),
                float(np.median(corrs)),
                float(np.std(corrs)),
            ],
            dtype=np.float64,
        )  # 5D
    else:
        iqr_50 = np.zeros(600, dtype=np.float64)
        p90_10_lead = np.zeros(12, dtype=np.float64)
        max_dev_lead = np.zeros(12, dtype=np.float64)
        corr_q = np.zeros(5, dtype=np.float64)

    spec_strip = _whole_strip_spectral_12l(ecg_clean, ecg_raw, fs=fs)  # 192D

    T = len(ecg_clean)
    if len(peaks) >= 3:
        rr = np.diff(peaks) / fs
        rr_med = float(np.median(rr)) + 1e-6
        rr_mean = float(np.mean(rr))
        rr_std = float(np.std(rr))
        rr_q = np.percentile(rr, [0, 10, 25, 50, 75, 90, 100])
        rr_iqr = float(rr_q[4] - rr_q[2])
        drr = np.diff(rr)
        rmssd = float(np.sqrt(np.mean(drr ** 2))) if len(drr) >= 1 else 0.0
        pnn50 = float(np.mean(np.abs(drr) > 0.05)) if len(drr) >= 1 else 0.0
        ac1 = (
            float(np.corrcoef(rr[:-1], rr[1:])[0, 1])
            if (len(rr) >= 4 and np.std(rr[:-1]) > 1e-6 and np.std(rr[1:]) > 1e-6)
            else 0.0
        )
        ac2 = (
            float(np.corrcoef(rr[:-2], rr[2:])[0, 1])
            if (len(rr) >= 5 and np.std(rr[:-2]) > 1e-6 and np.std(rr[2:]) > 1e-6)
            else 0.0
        )
        rr_basic = np.concatenate([
            np.array([float(len(peaks)) / max(T / fs, 1e-3)], dtype=np.float64),
            rr_q.astype(np.float64),
            np.array(
                [
                    rr_mean,
                    rr_std,
                    rr_iqr / rr_med,
                    rr_std / rr_med,
                    rmssd / rr_med,
                    pnn50,
                    ac1,
                    ac2,
                ],
                dtype=np.float64,
            ),
        ])  # 16D
    else:
        rr_basic = np.zeros(16, dtype=np.float64)

    vec = np.concatenate([raw_beat_100, iqr_50, p90_10_lead, max_dev_lead, corr_q, spec_strip, rr_basic])
    return np.nan_to_num(vec, 0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _validate_ecg_input(ecg_raw: np.ndarray, fs: float) -> np.ndarray:
    """Validate 12-lead ECG array shape, finiteness, sampling rate, and minimum duration."""
    if not np.isfinite(fs) or fs <= 0.0:
        raise ValueError(f"Sampling rate fs must be positive and finite; got {fs!r}.")
    arr = np.asarray(ecg_raw, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 12:
        raise ValueError(f"Expected 12-lead ECG array of shape (n_samples, 12); got {arr.shape}.")
    min_samples = max(32, int(round(fs)))
    if arr.shape[0] < min_samples:
        raise ValueError(
            f"ECG recording is too short ({arr.shape[0]} samples at {fs} Hz); "
            f"need at least {min_samples} samples (>= 1.0 s)."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("ECG recording contains NaN or infinite values.")
    return arr


def extract_beat_retaining_waveform(ecg_raw: np.ndarray, fs: float = 250.0) -> np.ndarray:
    """Fast standalone extractor for the 2,037D beat-retaining waveform baseline."""
    waveform, _, _, _ = _waveform_and_landmarks(ecg_raw, fs)
    return waveform


def _waveform_and_landmarks(ecg_raw: np.ndarray, fs: float):
    """Share the baseline's peaks, heart trajectory and median QRS with the demo."""
    ecg_raw = _validate_ecg_input(ecg_raw, fs=fs)
    T_raw = len(ecg_raw)
    if abs(fs - 250.0) < 1e-3 and T_raw > 30:
        ecg_lp = sosfiltfilt(_SOS_LP_45, ecg_raw, axis=0)
        ecg_r = sosfiltfilt(_SOS_BP_R, ecg_raw, axis=0)
    else:
        sos_lp = butter(4, min(45.0, 0.45 * fs), btype="lowpass", fs=fs, output="sos")
        sos_r = butter(3, [1.0, min(35.0, 0.40 * fs)], btype="bandpass", fs=fs, output="sos")
        ecg_lp = sosfiltfilt(sos_lp, ecg_raw, axis=0)
        ecg_r = sosfiltfilt(sos_r, ecg_raw, axis=0)

    ecg = _remove_baseline_dual_median(ecg_lp, fs=fs)
    l8 = ecg[:, INDEP_LEAD_IDX]
    vcg = l8 @ KORS_MATRIX.T
    residual = l8 - (l8 @ _KORS_PROJ)
    vcg_r = ecg_r[:, INDEP_LEAD_IDX] @ KORS_MATRIX.T

    peaks = _detect_r_peaks_vcg(vcg_r, vcg, fs=fs)
    rr_med_samp = float(np.median(np.diff(peaks))) if len(peaks) >= 3 else 0.85 * fs

    pre, post = 90, 130
    L = pre + post
    T = len(vcg)
    valid_peaks = [p for p in peaks if (p - pre >= 0 and p + post <= T)]
    if len(valid_peaks) < 2:
        p0 = int(np.clip(np.argmax(np.linalg.norm(vcg, axis=1)), pre, max(pre, T - post)))
        if p0 - pre >= 0 and p0 + post <= T:
            valid_peaks = [p0]
        else:
            pad = max(0, L - T)
            vcg = np.pad(vcg, ((0, pad), (0, 0)))
            residual = np.pad(residual, ((0, pad), (0, 0)))
            ecg = np.pad(ecg, ((0, pad), (0, 0)))
            ecg_raw = np.pad(ecg_raw, ((0, pad), (0, 0)))
            valid_peaks = [pre]

    vcg_beats = np.stack([vcg[p - pre : p + post] for p in valid_peaks], axis=0)
    res_beats = np.stack([residual[p - pre : p + post] for p in valid_peaks], axis=0)
    raw_beats = np.stack([ecg[p - pre : p + post] for p in valid_peaks], axis=0)

    tp_lo_b = max(0, int(round(pre - min(88.0, 0.42 * rr_med_samp))))
    tp_hi_b = max(tp_lo_b + 10, pre - 32)
    v_tp_vel = np.linalg.norm(np.diff(vcg_beats[:, tp_lo_b:tp_hi_b, :], axis=1), axis=2)
    k_flat = min(10, max(1, v_tp_vel.shape[1] - 1))
    flat_idx = tp_lo_b + np.argpartition(v_tp_vel, k_flat - 1, axis=1)[:, :k_flat]
    b_rows = np.arange(len(vcg_beats))[:, None]
    vcg_beats -= np.median(vcg_beats[b_rows, flat_idx, :], axis=1, keepdims=True)
    res_beats -= np.median(res_beats[b_rows, flat_idx, :], axis=1, keepdims=True)
    raw_beats -= np.median(raw_beats[b_rows, flat_idx, :], axis=1, keepdims=True)

    _, _, raw_beats, _ = _align_beats_to_median(vcg_beats, res_beats, raw_beats, pre=pre, max_lag=5)
    raw_med = np.median(raw_beats, axis=0)
    onset, offset, *_, pq_base, tp_base = _delineate_median_beat(raw_med, rr_med_samp=rr_med_samp, pre=pre)
    raw_tp = raw_med - tp_base[None, :]
    waveform = _compute_beat_retaining_waveform(ecg_raw, ecg, raw_beats, raw_tp, peaks, fs=fs)
    return waveform, peaks, vcg, raw_med[onset : offset + 1] - pq_base


def _beat_spectral_bank_8l(l8_pq: np.ndarray, fs: float = 250.0) -> np.ndarray:
    """Shift-invariant 8-lead log bandpower bank across the median beat."""
    n = len(l8_pq)
    win = np.hanning(n)[:, None]
    spec = np.abs(np.fft.rfft(l8_pq * win, axis=0)) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    tot = np.sum(spec[(freqs >= 0.5) & (freqs <= 45.0)], axis=0) + 1e-8
    bands = [(0.5, 5.0), (5.0, 14.0), (14.0, 26.0), (26.0, 45.0)]
    feats = []
    for f0, f1 in bands:
        m = (freqs >= f0) & (freqs < f1)
        bp = np.sum(spec[m], axis=0)
        feats.append(bp / tot)
        feats.append(np.log1p(bp * 10.0))
    return np.concatenate(feats)


def extract_0p_ecg(ecg_raw: np.ndarray, fs: float = 250.0) -> dict:
    """
    Extract zero-learned-weights 0p-ECG v2 biophysical representation from a 12-lead ECG at 250 Hz.

    Returns dict of float32 arrays:
      - 'intrinsic':  364D rotation-invariant 3D VCG phase-warped geometry + non-dipolar residual
      - 'torso':     1384D delineated 12-lead clinical morphology + phase-warped 8-lead sub-beats + spectral bank
      - 'atrial':     251D 2-layer Morlet wavelet scattering + atrial spectral concentration + P coherence
      - 'rhythm':      55D Poincare RR geometry + multi-beat ectopy clustering + 45-115 Hz pacing spikes
      - 'track':      (100, 11) continuous geometric track for Stage-2 alignment
      - 'raw_beat':   (100 * 12,) median 12-lead beat for raw-waveform baseline comparison
    """
    ecg_raw = _validate_ecg_input(ecg_raw, fs=fs)
    T_raw = len(ecg_raw)
    if abs(fs - 250.0) < 1e-3 and T_raw > 30:
        ecg_hf = sosfiltfilt(_SOS_HF_250, ecg_raw, axis=0)
        ecg_lp = sosfiltfilt(_SOS_LP_45, ecg_raw, axis=0)
        ecg_r = sosfiltfilt(_SOS_BP_R, ecg_raw, axis=0)
        ecg_fqrs = sosfiltfilt(_SOS_FQRS_250, ecg_raw, axis=0)
    else:
        sos_lp = butter(4, min(45.0, 0.45 * fs), btype="lowpass", fs=fs, output="sos")
        sos_r = butter(3, [1.0, min(35.0, 0.40 * fs)], btype="bandpass", fs=fs, output="sos")
        ecg_lp = sosfiltfilt(sos_lp, ecg_raw, axis=0)
        ecg_r = sosfiltfilt(sos_r, ecg_raw, axis=0)
        ecg_hf = np.zeros_like(ecg_raw)
        ecg_fqrs = np.zeros_like(ecg_raw)

    # Ringing-free clinical dual-median baseline wander removal
    ecg = _remove_baseline_dual_median(ecg_lp, fs=fs)

    l8 = ecg[:, INDEP_LEAD_IDX]
    vcg = l8 @ KORS_MATRIX.T
    residual = l8 - (l8 @ _KORS_PROJ)
    vcg_r = ecg_r[:, INDEP_LEAD_IDX] @ KORS_MATRIX.T

    peaks = _detect_r_peaks_vcg(vcg_r, vcg, fs=fs)
    rr_med_samp = float(np.median(np.diff(peaks))) if len(peaks) >= 3 else 0.85 * fs

    # Extended beat window at 250 Hz: -360 ms to +520 ms = 220 samples (R at idx 90)
    pre, post = 90, 130
    L = pre + post  # 220
    T = len(vcg)

    valid_mask = [(p - pre >= 0 and p + post <= T) for p in peaks]
    valid_peaks = [p for p, ok in zip(peaks, valid_mask) if ok]
    valid_peak_indices = [i for i, ok in enumerate(valid_mask) if ok]

    if len(valid_peaks) < 2:
        p0 = int(np.clip(np.argmax(np.linalg.norm(vcg, axis=1)), pre, max(pre, T - post)))
        if p0 - pre >= 0 and p0 + post <= T:
            valid_peaks = [p0]
            valid_peak_indices = [0]
        else:
            pad = max(0, L - T)
            vcg = np.pad(vcg, ((0, pad), (0, 0)))
            residual = np.pad(residual, ((0, pad), (0, 0)))
            ecg = np.pad(ecg, ((0, pad), (0, 0)))
            ecg_raw = np.pad(ecg_raw, ((0, pad), (0, 0)))
            ecg_hf = np.pad(ecg_hf, ((0, pad), (0, 0)))
            ecg_fqrs = np.pad(ecg_fqrs, ((0, pad), (0, 0)))
            T = len(vcg)
            valid_peaks = [pre]
            valid_peak_indices = [0]

    vcg_beats = np.stack([vcg[p - pre : p + post] for p in valid_peaks], axis=0)
    res_beats = np.stack([residual[p - pre : p + post] for p in valid_peaks], axis=0)
    raw_beats = np.stack([ecg[p - pre : p + post] for p in valid_peaks], axis=0)
    hf_beats = np.stack([ecg_hf[p - pre : p + post] for p in valid_peaks], axis=0)
    fqrs_beats = np.stack([ecg_fqrs[p - pre : p + post] for p in valid_peaks], axis=0)

    # Initial adaptive TP baseline per beat (respecting RR interval)
    tp_lo_b = max(0, int(round(pre - min(88.0, 0.42 * rr_med_samp))))
    tp_hi_b = max(tp_lo_b + 10, pre - 32)
    v_tp_vel = np.linalg.norm(np.diff(vcg_beats[:, tp_lo_b:tp_hi_b, :], axis=1), axis=2)
    k_flat = min(10, max(1, v_tp_vel.shape[1] - 1))
    flat_idx = tp_lo_b + np.argpartition(v_tp_vel, k_flat - 1, axis=1)[:, :k_flat]
    b_rows = np.arange(len(vcg_beats))[:, None]
    vcg_beats -= np.median(vcg_beats[b_rows, flat_idx, :], axis=1, keepdims=True)
    res_beats -= np.median(res_beats[b_rows, flat_idx, :], axis=1, keepdims=True)
    raw_beats -= np.median(raw_beats[b_rows, flat_idx, :], axis=1, keepdims=True)

    # Within-ECG sub-QRS alignment to crisp median beat
    vcg_beats, res_beats, raw_beats, beat_shifts = _align_beats_to_median(vcg_beats, res_beats, raw_beats, pre=pre, max_lag=5)

    raw_med = np.median(raw_beats, axis=0)
    t_on, t_J, t_P_pk, t_P_on, t_P_off, t_T_pk, t_T_end, pq_base, tp_base = _delineate_median_beat(
        raw_med, rr_med_samp=rr_med_samp, pre=pre
    )

    raw_tp = raw_med - tp_base[None, :]
    raw_pq = raw_med - pq_base[None, :]
    l8_tp = raw_tp[:, INDEP_LEAD_IDX]
    l8_pq = raw_pq[:, INDEP_LEAD_IDX]
    v = l8_tp @ KORS_MATRIX.T
    v_pq = l8_pq @ KORS_MATRIX.T
    r_med = l8_tp - (l8_tp @ _KORS_PROJ)

    if len(valid_peaks) >= 3:
        v_iqr = np.percentile(vcg_beats, 75, axis=0) - np.percentile(vcg_beats, 25, axis=0)
        beat_disp = np.linalg.norm(v_iqr, axis=1)
    else:
        beat_disp = np.zeros(L, dtype=np.float64)

    # =========================================================================
    # 1. INTRINSIC 3D VCG DIFFERENTIAL GEOMETRY (Rotation-Invariant)
    # =========================================================================
    mag = np.linalg.norm(v, axis=1)
    speed_f, kappa_f, torsion_f, ang_f = _multiscale_diff_geom_normalized(v, h=2)
    speed_c, kappa_c, torsion_c, ang_c = _multiscale_diff_geom_normalized(v, h=6)
    res_mag = np.linalg.norm(r_med, axis=1)
    res_ratio = res_mag / (mag + 0.05)

    p_v = v[t_P_on : max(t_P_on + 4, t_P_off + 1)]
    q_init_v = v[t_on : min(t_J, t_on + 10)]
    q_term_v = v[max(t_on, t_J - 10) : t_J + 1]
    qrs_v = v[t_on : t_J + 1]
    t_v = v_pq[min(L - 4, t_J + 10) : t_T_end + 1]

    qrs_plan, qrs_elong, qrs_energy, qrs_iso = _loop_svd(qrs_v)
    t_plan, t_elong, t_energy, t_iso = _loop_svd(t_v)
    p_plan, p_elong, p_energy, p_iso = _loop_svd(p_v)

    rr_sec = rr_med_samp / fs
    qrs_dur_ms = float(t_J - t_on) * 4.0
    pr_peak_ms = float(t_on - t_P_pk) * 4.0
    pr_on_ms = float(t_on - t_P_on) * 4.0
    p_dur_ms = float(max(1, t_P_off - t_P_on)) * 4.0
    qt_ms = float(t_T_end - t_on) * 4.0
    qtc_frid_ms = qt_ms / (max(rr_sec, 0.3) ** (1.0 / 3.0))
    jt_ms = float(t_T_end - t_J) * 4.0
    tpte_ms = float(t_T_end - t_T_pk) * 4.0

    qrs_mag = mag[t_on : t_J + 1]
    qrs_peak = float(np.max(qrs_mag)) + 1e-6
    qrs_w15 = float(np.sum(qrs_mag > 0.15 * qrs_peak)) / 25.0
    qrs_w40 = float(np.sum(qrs_mag > 0.40 * qrs_peak)) / 25.0
    intrins_deflect = float(int(np.argmax(qrs_mag))) / 25.0

    sp_init = float(np.mean(speed_f[t_on : min(t_J, t_on + 6)]))
    sp_mid = float(np.mean(speed_f[min(t_J - 1, t_on + 6) : min(t_J + 1, t_on + 14)])) + 0.05
    delta_slur = sp_init / sp_mid

    p_peak_vec = v[t_P_pk]
    q_init_vec = np.mean(q_init_v, axis=0)
    q_term_vec = np.mean(q_term_v, axis=0)
    qrs_axis = np.mean(qrs_v, axis=0)
    qrs_peak_vec = qrs_v[int(np.argmax(np.linalg.norm(qrs_v, axis=1)))]
    st_j20 = np.mean(v_pq[min(L - 2, t_J + 3) : min(L, t_J + 8)], axis=0)
    st_j60 = np.mean(v_pq[min(L - 2, t_J + 12) : min(L, t_J + 18)], axis=0)
    st_j80 = np.mean(v_pq[min(L - 2, t_J + 18) : min(L, t_J + 24)], axis=0)
    st_vec = np.mean(v_pq[t_J : min(L, t_J + 20)], axis=0)
    t_axis = np.mean(t_v, axis=0)
    t_peak_vec = v_pq[t_T_pk]
    vg_vec = np.mean(v_pq[t_on : t_T_end + 1], axis=0)

    cos_qrst_mean = float(np.dot(_unit3(qrs_axis), _unit3(t_axis)))
    cos_qrst_peak = float(np.dot(_unit3(qrs_peak_vec), _unit3(t_peak_vec)))
    cos_qrs_st = float(np.dot(_unit3(qrs_peak_vec), _unit3(st_vec)))
    cos_q_qrs = float(np.dot(_unit3(q_init_vec), _unit3(qrs_peak_vec)))
    cos_term_qrs = float(np.dot(_unit3(q_term_vec), _unit3(qrs_peak_vec)))

    def warp_1d(arr):
        return np.concatenate([
            _resample_segment(arr, max(0, t_on - 60), t_on, 8),
            _resample_segment(arr, t_on, t_J + 1, 12),
            _resample_segment(arr, t_J, t_T_end + 1, 12),
        ])

    intrinsic_vec = np.concatenate([
        warp_1d(mag),          # 32
        warp_1d(speed_f),      # 32
        warp_1d(speed_c),      # 32
        warp_1d(kappa_f),      # 32
        warp_1d(kappa_c),      # 32
        warp_1d(torsion_f),    # 32
        warp_1d(torsion_c),    # 32
        warp_1d(res_mag),      # 32
        warp_1d(res_ratio),    # 32
        warp_1d(beat_disp),    # 32
        np.array([
            qrs_plan, qrs_elong, np.log1p(qrs_energy), qrs_iso * 10.0,
            t_plan, t_elong, np.log1p(t_energy), t_iso * 10.0,
            p_plan, p_elong, np.log1p(p_energy), p_iso * 10.0,
            qrs_dur_ms / 100.0, qrs_w15, qrs_w40, intrins_deflect, delta_slur,
            (pr_peak_ms - 140.0) / 50.0, (pr_on_ms - 160.0) / 50.0, p_dur_ms / 100.0,
            qt_ms / 400.0, qtc_frid_ms / 400.0, jt_ms / 300.0, tpte_ms / 100.0,
            float(np.linalg.norm(p_peak_vec)) / qrs_peak,
            float(np.linalg.norm(q_init_vec)), float(np.linalg.norm(q_term_vec)),
            float(np.linalg.norm(st_j20)), float(np.linalg.norm(st_j60)), float(np.linalg.norm(st_j80)),
            float(np.linalg.norm(vg_vec)), float(np.linalg.norm(t_peak_vec)) / qrs_peak,
            cos_qrst_mean, cos_qrst_peak, cos_qrs_st, cos_q_qrs, cos_term_qrs,
            float(np.mean(res_mag[t_on : min(t_J + 1, t_on + 10)])),
            float(np.mean(res_mag[t_on : t_J + 1])),
            float(np.mean(res_mag[max(t_on, t_J - 10) : t_J + 1])),
            float(np.mean(res_mag[t_J : min(L, t_J + 20)])),
            float(np.mean(res_mag[min(L - 4, t_J + 10) : t_T_end + 1])),
            float(np.mean(ang_f[t_on : t_J + 1])),
            float(np.mean(ang_c[min(L - 4, t_J + 10) : t_T_end + 1])),
        ], dtype=np.float64),
    ])

    # =========================================================================
    # 2. TORSO-FRAME ANATOMICAL MORPHOLOGY + DELINEATED 12-LEAD CLINICAL BANK
    # =========================================================================
    qrs_raw = raw_pq[t_on : t_J + 1]
    qlen = len(qrs_raw)
    r_amp = np.maximum(np.max(qrs_raw, axis=0), 0.0)
    s_amp = np.maximum(-np.min(qrs_raw, axis=0), 0.0)
    r_idx_rel = np.argmax(qrs_raw, axis=0)
    vat_12 = r_idx_rel.astype(np.float64) * 4.0 / 100.0
    rs_ratio_12 = r_amp / (r_amp + s_amp + 0.05)
    qrs_area_12 = np.mean(qrs_raw, axis=0) * (qrs_dur_ms / 100.0)

    q_amp_12 = np.zeros(12, dtype=np.float64)
    q_dur_12 = np.zeros(12, dtype=np.float64)
    q_to_r_12 = np.zeros(12, dtype=np.float64)
    fqrs_notch_12 = np.zeros(12, dtype=np.float64)
    for l_i in range(12):
        seg = qrs_raw[:, l_i]
        q_end = min(qlen, min(12, max(4, int(r_idx_rel[l_i]) + 1)))
        q_seg = seg[:q_end]
        q_neg = float(max(0.0, -np.min(q_seg)))
        q_amp_12[l_i] = q_neg
        q_dur_12[l_i] = float(np.sum(q_seg < -0.04)) * 4.0 / 40.0
        q_to_r_12[l_i] = q_neg / (r_amp[l_i] + 0.08)
        d1 = np.diff(seg)
        s_d1 = np.sign(np.where(np.abs(d1) > 0.012, d1, 0.0))
        nz = s_d1[s_d1 != 0]
        fqrs_notch_12[l_i] = float(np.sum(nz[:-1] * nz[1:] < 0)) if len(nz) >= 2 else 0.0

    t_split = max(1, int(0.60 * qlen))
    qrs_term_mean_12 = np.mean(qrs_raw[t_split:], axis=0)
    qrs_term_pos_12 = np.maximum(np.max(qrs_raw[t_split:], axis=0), 0.0)
    qrs_term_neg_12 = np.maximum(-np.min(qrs_raw[t_split:], axis=0), 0.0)

    fqrs_med = np.median(np.abs(fqrs_beats[:, t_on : t_J + 1, :]), axis=0)
    fqrs_ratio_12 = np.mean(fqrs_med, axis=0) / (r_amp + s_amp + 0.08)

    def _st_at(off_samp):
        a = int(np.clip(t_J + off_samp - 1, 0, L - 1))
        b = int(np.clip(t_J + off_samp + 2, a + 1, L))
        return np.mean(raw_pq[a:b], axis=0)

    st_j0_12 = _st_at(0)
    st_j20_12 = _st_at(5)
    st_j40_12 = _st_at(10)
    st_j60_12 = _st_at(15)
    st_j80_12 = _st_at(20)
    st_slope_12 = st_j60_12 - st_j0_12
    st_concav_12 = st_j40_12 - 0.5 * (st_j0_12 + st_j80_12)

    t_raw = raw_pq[min(L - 4, t_J + 10) : t_T_end + 1]
    t_pos_12 = np.maximum(np.max(t_raw, axis=0), 0.0)
    t_neg_12 = np.maximum(-np.min(t_raw, axis=0), 0.0)
    t_signed_12 = np.where(t_pos_12 >= t_neg_12, t_pos_12, -t_neg_12)
    t_area_12 = np.mean(t_raw, axis=0) * (max(1, len(t_raw)) * 4.0 / 200.0)
    t_half = max(1, len(t_raw) // 2)
    t_biphasic_12 = np.mean(t_raw[:t_half], axis=0) - np.mean(t_raw[t_half:], axis=0)
    t_to_r_12 = t_signed_12 / (r_amp + s_amp + 0.10)
    qrst_conc_12 = np.tanh((qrs_area_12 * t_area_12) * 20.0)

    p_seg = raw_tp[t_P_on : max(t_P_on + 4, t_P_off + 1)]
    p_signed_12 = np.mean(p_seg, axis=0)
    p_pos_12 = np.maximum(np.max(p_seg, axis=0), 0.0)
    p_neg_12 = np.maximum(-np.min(p_seg, axis=0), 0.0)
    p_mid = max(1, len(p_seg) // 2)
    ptf_v1 = float(np.sum(np.minimum(p_seg[p_mid:, 6], 0.0))) * 4.0 / 10.0
    p_v1_pos = float(p_pos_12[6])
    p_ii_peak = float(p_pos_12[1])
    p_ii_sharp = p_ii_peak / (float(np.mean(np.abs(p_seg[:, 1]))) + 0.02)
    if len(p_seg) >= 6:
        p_ii = p_seg[:, 1]
        p_ii_bifid = float(min(np.max(p_ii[:p_mid]), np.max(p_ii[p_mid:])) - p_ii[p_mid])
    else:
        p_ii_bifid = 0.0
    p_ax_x, p_ax_y = float(p_signed_12[0]), float(p_signed_12[5])
    p_ax_n = np.hypot(p_ax_x, p_ax_y) + 1e-5
    q_ax_x, q_ax_y = float(qrs_area_12[0]), float(qrs_area_12[5])
    q_ax_n = np.hypot(q_ax_x, q_ax_y) + 1e-5

    sokolow_lyon = float(s_amp[6] + max(r_amp[10], r_amp[11]))
    cornell_volt = float(r_amp[4] + s_amp[8])
    cornell_prod = cornell_volt * (qrs_dur_ms / 100.0)
    peguero_lp = float(np.max(s_amp) + s_amp[9])
    lvh_strain = sokolow_lyon * float(-(t_signed_12[10] + t_signed_12[11]))
    rvh_idx1 = float(rs_ratio_12[6])
    rvh_idx2 = float(r_amp[6] + max(s_amp[10], s_amp[11]))
    r_prog_ant = float(r_amp[9] - r_amp[6])
    r_prog_v2v3 = float(r_amp[8] - r_amp[7])
    rs_trans = float(np.mean(rs_ratio_12[6:12]))

    territories = [[6, 7, 8, 9], [1, 2, 5], [0, 4, 10, 11], [3, 6, 7]]
    terr_feats = []
    for tleads in territories:
        terr_feats.extend([
            float(np.max(q_to_r_12[tleads])),
            float(np.max(q_dur_12[tleads])),
            float(np.mean(q_amp_12[tleads])),
            float(np.max(st_j60_12[tleads])),
            float(np.min(st_j60_12[tleads])),
            float(np.min(st_slope_12[tleads])),
            float(np.min(t_signed_12[tleads])),
            float(np.max(t_neg_12[tleads])),
            float(np.mean(fqrs_notch_12[tleads])),
            float(np.mean(r_amp[tleads])),
        ])
    non_avr = [0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11]
    n_t_inv = float(np.sum(np.tanh(np.maximum(0.0, -t_signed_12[non_avr] - 0.03) * 15.0)))
    n_std = float(np.sum(np.tanh(np.maximum(0.0, -st_j60_12[non_avr] - 0.04) * 20.0)))
    n_ste = float(np.sum(np.tanh(np.maximum(0.0, st_j60_12[non_avr] - 0.07) * 15.0)))
    n_path_q = float(np.sum(np.tanh(np.maximum(0.0, q_to_r_12[non_avr] - 0.20) * 6.0) * np.tanh(q_dur_12[non_avr] * 2.0)))
    recip_inf_lat = float(np.max(st_j60_12[[1, 2, 5]]) - np.min(st_j60_12[[0, 4, 10, 11]]))
    recip_ant_inf = float(np.max(st_j60_12[[6, 7, 8, 9]]) - np.min(st_j60_12[[1, 2, 5]]))

    qrs_rms_8l = float(np.sqrt(np.mean(l8_pq[t_on : t_J + 1] ** 2))) + 0.05
    p_8l_warp = _resample_segment(l8_tp, max(0, t_on - 60), t_on, 12).ravel()
    qrs_8l_warp = _resample_segment(l8_pq, t_on, t_J + 1, 16).ravel()
    qrs_8l_norm = qrs_8l_warp / qrs_rms_8l
    qrs_8l_fix = _resample_segment(l8_pq, t_on, min(L, t_on + 30), 15).ravel()
    stt_8l_warp = _resample_segment(l8_pq, t_J, t_T_end + 1, 16).ravel()
    stt_8l_norm = stt_8l_warp / (qrs_rms_8l + 0.05)
    vcg_warp = np.vstack([
        _resample_segment(v, max(0, t_on - 60), t_on, 8),
        _resample_segment(v_pq, t_on, t_J + 1, 16),
        _resample_segment(v_pq, t_J, t_T_end + 1, 16),
    ]).ravel()

    spec_8l = _beat_spectral_bank_8l(l8_pq[max(0, t_on - 10) : min(L, t_T_end + 10)], fs=fs)

    qrs_normal = np.mean(np.cross(qrs_v[:-1], qrs_v[1:]), axis=0) * 15.0 if len(qrs_v) >= 2 else np.zeros(3)
    t_normal = np.mean(np.cross(t_v[:-1], t_v[1:]), axis=0) * 15.0 if len(t_v) >= 2 else np.zeros(3)

    torso_vec = np.concatenate([
        p_8l_warp, qrs_8l_warp, qrs_8l_norm, qrs_8l_fix, stt_8l_warp, stt_8l_norm, vcg_warp, spec_8l,
        _unit3(p_peak_vec), _unit3(q_init_vec), _unit3(q_term_vec),
        _unit3(qrs_peak_vec), _unit3(qrs_axis), _unit3(t_peak_vec), _unit3(st_vec),
        st_j20 * 5.0, st_j60 * 5.0, st_j80 * 5.0, vg_vec * 5.0,
        qrs_normal, t_normal,
        r_amp, s_amp, rs_ratio_12, vat_12, qrs_area_12,
        q_amp_12, q_dur_12, q_to_r_12, fqrs_notch_12, fqrs_ratio_12,
        qrs_term_mean_12, qrs_term_pos_12, qrs_term_neg_12,
        st_j0_12, st_j20_12, st_j40_12, st_j60_12, st_j80_12, st_slope_12, st_concav_12,
        t_signed_12, t_pos_12, t_neg_12, t_area_12, t_biphasic_12, t_to_r_12, qrst_conc_12,
        p_signed_12, p_pos_12, p_neg_12,
        np.array(terr_feats, dtype=np.float64),
        np.array([
            np.log1p(qrs_rms_8l * 5.0),
            sokolow_lyon, cornell_volt, cornell_prod, peguero_lp, lvh_strain,
            rvh_idx1, rvh_idx2, r_prog_ant, r_prog_v2v3, rs_trans,
            ptf_v1, p_v1_pos, p_ii_peak, p_ii_sharp, p_ii_bifid,
            p_ax_x / p_ax_n, p_ax_y / p_ax_n, q_ax_x / q_ax_n, q_ax_y / q_ax_n,
            n_t_inv, n_std, n_ste, n_path_q, recip_inf_lat, recip_ant_inf,
            float(np.max(st_j60_12[non_avr])), float(np.min(st_j60_12[non_avr])),
            float(np.min(t_signed_12[non_avr])), float(np.max(q_to_r_12[non_avr])),
            (pr_on_ms - 160.0) / 50.0, qrs_dur_ms / 100.0, delta_slur,
        ], dtype=np.float64),
    ])

    # =========================================================================
    # 3. ATRIAL RESIDUAL WAVELET SCATTERING + SPECTRAL + BEAT-TO-BEAT P COHERENCE
    # =========================================================================
    qrst_s = max(0, t_on - 6)
    qrst_e = min(L, t_T_end + 8)
    atrial_vcg = vcg.copy()
    qrst_tmpl = v[qrst_s:qrst_e]
    qrst_denom = float(np.sum(qrst_tmpl ** 2)) + 1e-6
    for p, sh in zip(valid_peaks, beat_shifts):
        s_idx = p + int(sh) - pre + qrst_s
        e_idx = p + int(sh) - pre + qrst_e
        if s_idx >= 0 and e_idx <= T:
            seg = atrial_vcg[s_idx:e_idx]
            alpha = float(np.clip(np.sum(seg * qrst_tmpl) / qrst_denom, 0.5, 1.5))
            atrial_vcg[s_idx:e_idx] = seg - alpha * qrst_tmpl

    atrial_leads = []
    for lead_i in (6, 1):
        sig = ecg[:, lead_i].copy()
        tmpl = raw_tp[qrst_s:qrst_e, lead_i]
        denom = float(np.sum(tmpl ** 2)) + 1e-6
        for p, sh in zip(valid_peaks, beat_shifts):
            s_idx = p + int(sh) - pre + qrst_s
            e_idx = p + int(sh) - pre + qrst_e
            if s_idx >= 0 and e_idx <= T:
                seg = sig[s_idx:e_idx]
                alpha = float(np.clip(np.sum(seg * tmpl) / denom, 0.5, 1.5))
                sig[s_idx:e_idx] = seg - alpha * tmpl
        atrial_leads.append(sig[::2])

    p_w0, p_w1 = max(0, t_on - 62), max(4, t_on - 4)
    if len(vcg_beats) >= 3:
        p_beats_v = vcg_beats[:, p_w0:p_w1, :].reshape(len(vcg_beats), -1)
        p_med_v = np.median(p_beats_v, axis=0)
        p_med_n = np.linalg.norm(p_med_v) + 1e-6
        p_corrs = (p_beats_v @ p_med_v) / ((np.linalg.norm(p_beats_v, axis=1) + 1e-6) * p_med_n)
        p_coh_mean, p_coh_med, p_coh_std = float(np.mean(p_corrs)), float(np.median(p_corrs)), float(np.std(p_corrs))
        p_snr = float(np.sum(p_med_v ** 2) / (np.mean(np.sum(p_beats_v ** 2, axis=1)) + 1e-6))
    else:
        p_coh_mean = p_coh_med = p_coh_std = p_snr = 0.0

    p_mag = mag[p_w0:p_w1]
    p_energy_ratio = float(np.max(p_mag) / qrs_peak) if len(p_mag) > 0 else 0.0
    p_consistency = float(np.max(p_mag) / (np.mean(beat_disp[p_w0:p_w1]) + 0.02)) if len(p_mag) > 0 else 0.0
    qrs_rms_v1 = float(np.sqrt(np.mean(qrs_raw[:, 6] ** 2)))
    qrs_rms_ii = float(np.sqrt(np.mean(qrs_raw[:, 1] ** 2)))

    atrial_vec = np.concatenate([
        _wavelet_scattering_1d(atrial_vcg[::2, 0]),
        _wavelet_scattering_1d(atrial_vcg[::2, 1]),
        _wavelet_scattering_1d(atrial_vcg[::2, 2]),
        _wavelet_scattering_1d(atrial_leads[0]),
        _wavelet_scattering_1d(atrial_leads[1]),
        _atrial_spectral_features(atrial_leads[0], qrs_rms_v1),
        _atrial_spectral_features(atrial_leads[1], qrs_rms_ii),
        np.array([
            p_energy_ratio * 5.0, np.log1p(p_consistency),
            p_coh_mean, p_coh_med, p_coh_std, p_snr,
            float(np.ptp(raw_tp[p_w0:p_w1, 6])) * 4.0,
            float(np.ptp(raw_tp[p_w0:p_w1, 1])) * 4.0,
            (pr_on_ms - 160.0) / 50.0, p_dur_ms / 100.0,
        ], dtype=np.float64),
    ])

    # =========================================================================
    # 4. RHYTHM GEOMETRY + MULTI-BEAT ECTOPY CLUSTERING + 45-115 Hz PACING SPIKES
    # =========================================================================
    hf_abs = np.max(np.abs(hf_beats), axis=2)
    hf_bg = float(np.median(hf_abs[:, min(L - 25, t_J + 15) : min(L, t_T_end + 10)])) + 1e-5
    hf_mad = float(np.median(np.abs(hf_abs - np.median(hf_abs)))) + 1e-5
    hf_scale = max(hf_bg, hf_mad, 1e-4)

    vpre_lo, vpre_hi = max(0, t_on - 12), max(1, t_on - 1)
    vpre_pk = np.max(hf_abs[:, vpre_lo:vpre_hi], axis=1)
    vpre_ratio = vpre_pk / hf_scale
    vpre_sharp = vpre_pk / (np.mean(hf_abs[:, vpre_lo:vpre_hi], axis=1) + 1e-5)

    von_lo, von_hi = max(0, t_on - 3), min(L, t_on + 4)
    von_pk = np.max(hf_abs[:, von_lo:von_hi], axis=1)
    von_ratio = von_pk / hf_scale

    ap_lo, ap_hi = max(0, t_on - 65), max(4, t_on - 18)
    ap_pk = np.max(hf_abs[:, ap_lo:ap_hi], axis=1)
    ap_ratio = ap_pk / hf_scale
    ap_sharp = ap_pk / (np.mean(hf_abs[:, ap_lo:ap_hi], axis=1) + 1e-5)

    d2_raw = np.abs(np.diff(ecg_raw, n=2, axis=0))
    d2_max12 = np.max(d2_raw, axis=1)
    d2_bg = float(np.median(d2_max12)) + 1e-5
    d2_vpre = []
    for p, sh in zip(valid_peaks, beat_shifts):
        a = max(0, p + int(sh) - pre + vpre_lo)
        b = min(len(d2_max12), p + int(sh) - pre + vpre_hi)
        if b > a:
            d2_vpre.append(float(np.max(d2_max12[a:b])) / d2_bg)
    d2_vpre_med = float(np.median(d2_vpre)) if d2_vpre else 0.0

    pace_feats = np.array([
        np.log1p(float(np.median(vpre_ratio))),
        np.log1p(float(np.percentile(vpre_ratio, 75))),
        float(np.mean(vpre_ratio > 5.0)),
        float(np.median(vpre_sharp)),
        np.log1p(float(np.median(von_ratio))),
        np.log1p(float(np.median(ap_ratio))),
        float(np.mean(ap_ratio > 5.0)),
        float(np.median(ap_sharp)),
        np.log1p(d2_vpre_med),
        qrs_dur_ms / 100.0,
        float(np.mean(qrs_area_12[6:10])),
        float(rs_ratio_12[6]),
    ], dtype=np.float64)

    B = len(vcg_beats)
    q_s0, q_s1 = max(0, t_on - 4), min(L, t_J + 6)
    if B >= 3:
        qb = vcg_beats[:, q_s0:q_s1, :].reshape(B, -1)
        qm = np.median(qb, axis=0)
        qm_n = np.linalg.norm(qm) + 1e-6
        qb_n = np.linalg.norm(qb, axis=1) + 1e-6
        b_corr = (qb @ qm) / (qb_n * qm_n)
        b_l2 = np.linalg.norm(qb - qm[None, :], axis=1) / qm_n
        b_mags = np.linalg.norm(vcg_beats[:, max(0, pre - 30) : min(L, pre + 35), :], axis=2)
        b_pks = np.max(b_mags, axis=1, keepdims=True) + 1e-6
        b_widths = np.sum(b_mags > 0.20 * b_pks, axis=1).astype(np.float64)
        w_med = float(np.median(b_widths)) + 1e-4

        rr_all = np.diff(peaks) / fs if len(peaks) >= 2 else np.array([0.85])
        rr_m_s = float(np.median(rr_all)) + 1e-6
        r_pre = np.ones(B, dtype=np.float64)
        r_post = np.ones(B, dtype=np.float64)
        for bi, pi in enumerate(valid_peak_indices):
            if pi > 0 and (pi - 1) < len(rr_all):
                r_pre[bi] = rr_all[pi - 1] / rr_m_s
            if pi < len(rr_all):
                r_post[bi] = rr_all[pi] / rr_m_s

        i_disc = int(np.argmin(b_corr))
        i_prem = int(np.argmin(r_pre))
        bc_ac1 = float(np.corrcoef(b_corr[:-1], b_corr[1:])[0, 1]) if (B >= 4 and np.std(b_corr[:-1]) > 1e-5 and np.std(b_corr[1:]) > 1e-5) else 0.0
        pvc_max = float(np.max((1.0 - b_corr) * np.maximum(0.0, 1.0 - r_pre)))
        pac_max = float(np.max(np.maximum(0.0, b_corr - 0.7) * np.maximum(0.0, 0.90 - r_pre)))

        ectopy_feats = np.array([
            float(np.min(b_corr)), float(np.percentile(b_corr, 10)),
            float(np.mean(b_corr)), float(np.std(b_corr)),
            float(np.mean(b_corr < 0.85)), float(np.mean(b_corr < 0.65)),
            float(np.max(b_l2)), float(np.percentile(b_l2, 90)),
            float(b_widths[i_disc] / w_med), float(r_pre[i_disc]),
            float(r_post[i_disc]), float(0.5 * (r_pre[i_disc] + r_post[i_disc])),
            float(r_pre[i_prem]), float(b_corr[i_prem]),
            float(b_widths[i_prem] / w_med), float(r_post[i_prem]),
            bc_ac1, pvc_max, pac_max,
            float(np.mean(beat_disp[t_J : t_T_end + 1]) / qrs_peak),
        ], dtype=np.float64)
    else:
        ectopy_feats = np.zeros(20, dtype=np.float64)

    if len(peaks) >= 4:
        rr = np.diff(peaks) / fs
        rr_med = float(np.median(rr)) + 1e-6
        rr_mean = float(np.mean(rr)) + 1e-6
        rr_std = float(np.std(rr))
        rr_iqr = float(np.percentile(rr, 75) - np.percentile(rr, 25))
        drr = np.diff(rr)
        sd1 = float(np.sqrt(0.5 * np.mean(drr ** 2)))
        sd2 = float(np.sqrt(max(0.0, 2.0 * np.var(rr) - 0.5 * np.mean(drr ** 2))))
        rmssd = float(np.sqrt(np.mean(drr ** 2)))
        pnn50 = float(np.mean(np.abs(drr) > 0.05))
        pnn100 = float(np.mean(np.abs(drr) > 0.10))
        cv = rr_std / rr_med
        ac1 = float(np.corrcoef(rr[:-1], rr[1:])[0, 1]) if (len(rr) >= 4 and np.std(rr[:-1]) > 1e-6 and np.std(rr[1:]) > 1e-6) else 0.0
        ac2 = float(np.corrcoef(rr[:-2], rr[2:])[0, 1]) if (len(rr) >= 5 and np.std(rr[:-2]) > 1e-6 and np.std(rr[2:]) > 1e-6) else 0.0
        ac3 = float(np.corrcoef(rr[:-3], rr[3:])[0, 1]) if (len(rr) >= 6 and np.std(rr[:-3]) > 1e-6 and np.std(rr[3:]) > 1e-6) else 0.0
        sign_changes = float(np.mean(drr[:-1] * drr[1:] < 0)) if len(drr) >= 2 else 0.5
        short_frac = float(np.mean(rr < 0.80 * rr_med))
        long_frac = float(np.mean(rr > 1.25 * rr_med))
        bigu_ratio = float(np.mean(np.abs(drr)) / (np.mean(np.abs(rr[2:] - rr[:-2])) + 0.02)) if len(rr) >= 4 else 1.0
        hr_bpm = 60.0 / rr_med
        hr_mean = 60.0 / rr_mean
        hr_max = 60.0 / (float(np.min(rr)) + 1e-3)
        hr_min = 60.0 / (float(np.max(rr)) + 1e-3)
        rr_feats = np.array([
            np.log(rr_med / 0.85),
            (hr_bpm - 70.0) / 30.0, (hr_mean - 70.0) / 30.0,
            (hr_max - 70.0) / 40.0, (hr_min - 70.0) / 40.0,
            np.tanh((hr_bpm - 100.0) / 10.0), np.tanh((60.0 - hr_bpm) / 8.0),
            cv * 5.0, (rr_iqr / rr_med) * 5.0,
            (sd1 / rr_med) * 6.0, (sd2 / rr_med) * 6.0, sd1 / (sd2 + 0.01),
            (rmssd / rr_med) * 5.0, pnn50 * 2.0, pnn100 * 2.0,
            ac1, ac2, ac3, (sign_changes - 0.5) * 2.0,
            short_frac * 3.0, long_frac * 3.0, np.log1p(bigu_ratio),
            float(len(peaks)) / (T / fs),
        ], dtype=np.float64)
    else:
        rr_feats = np.zeros(23, dtype=np.float64)

    rhythm_vec = np.concatenate([rr_feats, ectopy_feats, pace_feats])

    v200 = v[:200]
    v2 = v200.reshape(100, 2, 3).mean(axis=1)
    track = np.column_stack([
        v2[:, 0], v2[:, 1], v2[:, 2],
        mag[:200].reshape(100, 2).mean(axis=1),
        speed_f[:200].reshape(100, 2).mean(axis=1),
        speed_c[:200].reshape(100, 2).mean(axis=1),
        kappa_f[:200].reshape(100, 2).mean(axis=1) * 0.2,
        kappa_c[:200].reshape(100, 2).mean(axis=1) * 0.2,
        torsion_c[:200].reshape(100, 2).mean(axis=1) * 0.2,
        res_mag[:200].reshape(100, 2).mean(axis=1) * 2.0,
        beat_disp[:200].reshape(100, 2).mean(axis=1) * 2.0,
    ])
    track = track / (np.linalg.norm(track) + 1e-6)

    raw_beat_100 = raw_tp[:200].reshape(100, 2, 12).mean(axis=1).ravel()
    waveform_rich = _compute_beat_retaining_waveform(ecg_raw, ecg, raw_beats, raw_tp, peaks, fs=fs)

    return {
        "intrinsic": np.nan_to_num(intrinsic_vec, 0.0, posinf=0.0, neginf=0.0).astype(np.float32),
        "torso": np.nan_to_num(torso_vec, 0.0, posinf=0.0, neginf=0.0).astype(np.float32),
        "atrial": np.nan_to_num(atrial_vec, 0.0, posinf=0.0, neginf=0.0).astype(np.float32),
        "rhythm": np.nan_to_num(rhythm_vec, 0.0, posinf=0.0, neginf=0.0).astype(np.float32),
        "track": np.nan_to_num(track, 0.0, posinf=0.0, neginf=0.0).astype(np.float32),
        "raw_beat": np.nan_to_num(raw_beat_100, 0.0, posinf=0.0, neginf=0.0).astype(np.float32),
        "waveform_rich": waveform_rich,
    }
