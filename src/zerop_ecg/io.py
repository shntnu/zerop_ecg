"""WFDB / PhysioNet 12-lead ECG reader with canonical lead ordering and resampling."""

from pathlib import Path
import warnings
import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly

CANONICAL_LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]

_LEAD_ALIASES = {
    "I": "I", "II": "II", "III": "III",
    "AVR": "AVR", "AVL": "AVL", "AVF": "AVF",
    "V1": "V1", "V2": "V2", "V3": "V3", "V4": "V4", "V5": "V5", "V6": "V6",
}


def _parse_hea(hea_path: Path):
    lines = [ln.strip() for ln in hea_path.read_text(errors="replace").splitlines() if ln.strip() and not ln.startswith("#")]
    header = lines[0].split()
    n_sig = int(header[1])
    fs = float(header[2].split("/")[0])
    n_samp = int(header[3])

    gains = np.zeros(n_sig, dtype=np.float64)
    baselines = np.zeros(n_sig, dtype=np.float64)
    lead_names = []
    data_file = None

    for i in range(n_sig):
        parts = lines[i + 1].split()
        if data_file is None:
            data_file = parts[0]
        gain_token = parts[2].split("(")[0].split("/")[0]
        g = float(gain_token) if gain_token else 1000.0
        gains[i] = g if g != 0.0 else 1000.0
        # Baseline may be in parentheses in field 2 or in field 4 (ADC zero)
        if "(" in parts[2] and ")" in parts[2]:
            baselines[i] = float(parts[2].split("(")[1].split(")")[0])
        elif len(parts) > 4:
            baselines[i] = float(parts[4])
        else:
            baselines[i] = 0.0
        lead_names.append(parts[-1].upper())

    return n_sig, fs, n_samp, gains, baselines, lead_names, data_file


def load_wfdb_ecg(
    record_prefix: Path | str,
    target_fs: float = 250.0,
    allow_missing_leads: bool = False,
) -> tuple[np.ndarray, float]:
    """
    Load a 12-lead WFDB ECG (.hea + .dat or .mat) in millivolts,
    reordered to CANONICAL_LEADS and resampled to target_fs (default 250 Hz).
    Raises ValueError if any canonical lead is absent unless allow_missing_leads=True.
    """
    prefix = Path(record_prefix)
    hea_path = prefix.with_suffix(".hea")
    n_sig, fs, n_samp, gains, baselines, lead_names, data_file = _parse_hea(hea_path)

    sig_path = hea_path.parent / data_file
    if sig_path.suffix.lower() == ".mat":
        mat = loadmat(str(sig_path))
        raw = np.asarray(mat["val"], dtype=np.float64)
        if raw.shape[0] == n_sig:
            raw = raw.T  # -> (n_samp, n_sig)
    else:
        raw = np.fromfile(sig_path, dtype="<i2").reshape(n_samp, n_sig).astype(np.float64)

    ecg_mv = (raw - baselines[None, :]) / gains[None, :]

    # Reorder leads to CANONICAL_LEADS
    name_to_idx = {}
    for idx, nm in enumerate(lead_names):
        canon = _LEAD_ALIASES.get(nm.replace("-", "").replace(" ", ""))
        if canon:
            name_to_idx[canon] = idx

    missing_leads = [lname for lname in CANONICAL_LEADS if lname not in name_to_idx]
    if missing_leads:
        msg = f"{hea_path}: missing canonical 12-lead channels {missing_leads}"
        if not allow_missing_leads:
            raise ValueError(msg)
        warnings.warn(f"{msg}; zero-filling missing channels because allow_missing_leads=True", stacklevel=2)

    ordered = np.zeros((ecg_mv.shape[0], 12), dtype=np.float64)
    for out_i, lname in enumerate(CANONICAL_LEADS):
        if lname in name_to_idx:
            ordered[:, out_i] = ecg_mv[:, name_to_idx[lname]]

    # Resample to target_fs cleanly (exact integer ratios for 500->250, 100->250, etc.)
    if abs(fs - target_fs) > 1e-3:
        from math import gcd
        up = int(round(target_fs))
        down = int(round(fs))
        g = gcd(up, down)
        ordered = resample_poly(ordered, up // g, down // g, axis=0)
        fs = target_fs

    return ordered, fs
