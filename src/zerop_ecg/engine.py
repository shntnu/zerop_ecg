"""
0p-ECG zero-learned-weights retrieval engine:
  - Strictly unsupervised (zero-label) gallery standardization and shrinkage ZCA power-whitening
  - Unified 2,054D index (ALL_BLOCKS) and separated Morphology (1,748D) / Rhythm (306D) indices
  - Pre-projection Mahalanobis radius and coordinate-outlier OOD diagnostics
  - Scale-preserving CSLS hubness reduction (unsupervised, online single-query compatible)
  - Non-parametric von Mises-Fisher kernel density Log-Likelihood Ratio (LSE-LLR) scoring
  - Simplified Venn-Abers (SVA) calibration and Conformal Risk Control
"""

import numpy as np
from sklearn.isotonic import IsotonicRegression

# Default fixed analytical block weights (legacy unwhitened composite)
DEFAULT_BLOCKS = [
    ("intrinsic", 0.30),
    ("torso", 0.35),
    ("atrial", 0.15),
    ("rhythm", 0.20),
]

# Clinical modality block lists
MORPH_BLOCKS = ["intrinsic", "torso"]
RHYTHM_BLOCKS = ["atrial", "rhythm"]
ALL_BLOCKS = ["intrinsic", "torso", "atrial", "rhythm"]


def l2_norm_rows(X: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
    return (X / norms).astype(np.float32)


def build_composite(block_arrays: dict[str, np.ndarray], blocks: list[tuple[str, float]] = DEFAULT_BLOCKS) -> np.ndarray:
    """L2-normalize each physical modality independently and combine with fixed analytical weights."""
    parts = []
    for name, w in blocks:
        parts.append(l2_norm_rows(block_arrays[name]) * np.float32(np.sqrt(w)))
    return l2_norm_rows(np.hstack(parts))


class UnsupervisedWhitener:
    """
    Strictly unsupervised (zero labels, zero gradient steps) gallery standardization
    and shrinkage ZCA power-whitening onto the unit hypersphere S^{d-1}:
      1. Winsorized gallery mean/std (clipping >8 IQR extreme outliers during moment estimation)
      2. Smooth outlier compression: clip * tanh(z / clip)
      3. Shrinkage ZCA power-whitening: (Sigma_G + reg * mean(eig) * I)^{-gamma}
      4. Row L2-normalization onto the unit hypersphere (while retaining gallery pre-L2
         Mahalanobis radii for out-of-distribution signal detection)
    """

    def __init__(
        self,
        clip: float = 6.0,
        soft_clip: bool = True,
        gamma: float = 0.50,
        reg: float = 0.20,
        standardize: bool = True,
    ):
        self.clip = clip
        self.soft_clip = soft_clip
        self.gamma = gamma
        self.reg = reg
        self.standardize = standardize
        self.keep_: np.ndarray | None = None
        self.center_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None
        self.W_: np.ndarray | None = None
        self.gallery_radii_: np.ndarray | None = None

    def fit(self, X_gallery: np.ndarray) -> "UnsupervisedWhitener":
        X = X_gallery.astype(np.float64)
        if not self.standardize:
            self.keep_ = np.ones(X.shape[1], dtype=bool)
            self.center_ = np.zeros(X.shape[1], dtype=np.float64)
            self.scale_ = np.ones(X.shape[1], dtype=np.float64)
            self.W_ = None
            self.gallery_radii_ = np.sort(np.linalg.norm(X, axis=1).astype(np.float32))
            return self

        med = np.median(X, axis=0)
        q75, q25 = np.percentile(X, [75, 25], axis=0)
        iqr_s = (q75 - q25) / 1.349
        raw_std = np.std(X, axis=0)
        self.keep_ = raw_std > 1e-6
        if not np.any(self.keep_):
            self.keep_ = np.ones(X.shape[1], dtype=bool)

        safe_s = np.where(iqr_s > 1e-4, iqr_s, np.where(raw_std > 1e-6, raw_std, 1.0))
        Xw = np.clip(X, med - 8.0 * safe_s, med + 8.0 * safe_s)
        self.center_ = np.mean(Xw, axis=0)
        w_std = np.std(Xw, axis=0)
        self.scale_ = np.where(w_std > 1e-6, w_std, np.where(raw_std > 1e-6, raw_std, 1.0))

        Z = self._scale(X)
        if self.gamma > 0.0:
            C = (Z.T @ Z) / max(1, len(Z))
            eigvals, eigvecs = np.linalg.eigh(C)
            eigvals = np.maximum(eigvals, 0.0)
            mean_eig = float(np.mean(eigvals))
            if mean_eig <= 1e-12:
                self.W_ = None
                Zw = Z
            else:
                lam = max(self.reg * mean_eig, 1e-12)
                inv_pow = (eigvals + lam) ** (-self.gamma)
                self.W_ = (eigvecs * inv_pow[None, :]) @ eigvecs.T
                Zw = Z @ self.W_
        else:
            self.W_ = None
            Zw = Z
        self.gallery_radii_ = np.sort(np.linalg.norm(Zw, axis=1).astype(np.float32))
        return self

    def raw_zscores(self, X: np.ndarray) -> np.ndarray:
        if not self.standardize:
            return X.astype(np.float64)
        return ((X.astype(np.float64) - self.center_) / self.scale_)[:, self.keep_]

    def _scale(self, X: np.ndarray) -> np.ndarray:
        if not self.standardize:
            return X.astype(np.float64)
        Z = self.raw_zscores(X)
        if self.clip is None:
            return Z
        return self.clip * np.tanh(Z / self.clip) if self.soft_clip else np.clip(Z, -self.clip, self.clip)

    def whitened_unnormalized(self, X: np.ndarray) -> np.ndarray:
        Z = self._scale(X)
        if self.W_ is not None:
            Z = Z @ self.W_
        return Z

    def transform(self, X: np.ndarray) -> np.ndarray:
        return l2_norm_rows(self.whitened_unnormalized(X))


def compute_gallery_hubness(G: np.ndarray, csls_k: int = 20, chunk: int = 1024) -> np.ndarray:
    """Unsupervised mean top-k self-similarity per gallery ECG (for CSLS hubness reduction)."""
    N = len(G)
    if N <= 1:
        return np.zeros(N, dtype=np.float32)
    k = min(csls_k, max(1, N - 1))
    r_g = np.zeros(N, dtype=np.float32)
    for i0 in range(0, N, chunk):
        i1 = min(N, i0 + chunk)
        S = G[i0:i1] @ G.T
        for r in range(i1 - i0):
            S[r, i0 + r] = -1e9
        r_g[i0:i1] = np.mean(np.partition(S, -k, axis=1)[:, -k:], axis=1)
    return r_g


def csls_similarity(S: np.ndarray, r_g: np.ndarray | None, csls_k: int = 20) -> np.ndarray:
    """Scale-preserving CSLS: S_eff(q, g) = S(q, g) - 0.5 * (r_q + r_g). Works online per single query."""
    if csls_k <= 0 or r_g is None:
        return S
    k = min(csls_k, S.shape[1])
    r_q = np.mean(np.partition(S, -k, axis=1)[:, -k:], axis=1, keepdims=True)
    return S - np.float32(0.5) * (r_q + r_g[None, :])


def lse_llr_scores(S_eff: np.ndarray, gallery_Y: np.ndarray, temp: float = 0.12) -> np.ndarray:
    """
    Exact non-parametric von Mises-Fisher kernel density Log-Likelihood Ratio (0 learned weights):
      LLR_c(q) = log( (1/N_+) sum_{i in c+} exp(S(q,g_i)/temp) )
               - log( (1/N_-) sum_{i in c-} exp(S(q,g_i)/temp) )
    Handles rare classes (n=2 to 25) and common classes identically without training.
    """
    Y = gallery_Y.astype(np.float64)
    n_pos = np.maximum(np.sum(Y, axis=0, keepdims=True), 1.0)
    n_neg = np.maximum(np.sum(1.0 - Y, axis=0, keepdims=True), 1.0)

    N_q = len(S_eff)
    C = Y.shape[1]
    out = np.empty((N_q, C), dtype=np.float64)
    chunk = 512
    inv_t = 1.0 / float(temp)
    for i0 in range(0, N_q, chunk):
        i1 = min(N_q, i0 + chunk)
        s = S_eff[i0:i1].astype(np.float64) * inv_t
        s -= np.max(s, axis=1, keepdims=True)
        ex = np.exp(s)
        pos_mean = (ex @ Y) / n_pos
        neg_mean = (ex @ (1.0 - Y)) / n_neg
        out[i0:i1] = np.log(pos_mean + 1e-30) - np.log(neg_mean + 1e-30)
    return out


def stage2_align_candidates(
    q_tracks: np.ndarray,
    g_tracks: np.ndarray,
    cand_indices: np.ndarray,
    max_shift: int = 4,
) -> np.ndarray:
    """Fast Stage-2 continuous phase-shift alignment on top-M Stage-1 candidates per query."""
    N_q, M = cand_indices.shape
    L = q_tracks.shape[1]
    out = np.full((N_q, M), -1e9, dtype=np.float32)

    chunk = 64
    for i0 in range(0, N_q, chunk):
        i1 = min(N_q, i0 + chunk)
        Q = q_tracks[i0:i1]
        G = g_tracks[cand_indices[i0:i1]]
        best = np.full((i1 - i0, M), -1e9, dtype=np.float32)
        for s in range(-max_shift, max_shift + 1):
            if s == 0:
                q_sl, g_sl = Q, G
            elif s > 0:
                q_sl, g_sl = Q[:, s:, :], G[:, :, :L - s, :]
            else:
                q_sl, g_sl = Q[:, :L + s, :], G[:, :, -s:, :]
            dots = np.einsum("bld,bmld->bm", q_sl, g_sl, optimize=True)
            np.maximum(best, dots, out=best)
        out[i0:i1] = best
    return out


class WhitenedZeroPIndex:
    """
    0p-ECG zero-learned-weights hyperspherical ZCA + CSLS + vMF LSE-LLR search index.
    All statistics (Winsorized mean/std, ZCA whitening, CSLS hubness, Mahalanobis radii)
    are strictly unsupervised on the gallery feature matrix (zero labels, zero gradient steps,
    single-query online inference).
    """

    def __init__(
        self,
        gallery_blocks: dict[str, np.ndarray],
        block_names: list[str] = ALL_BLOCKS,
        gamma: float = 0.50,
        reg: float = 0.20,
        csls_k: int = 20,
        temp: float = 0.12,
        clip: float = 6.0,
        standardize: bool = True,
    ):
        self.block_names = list(block_names)
        self.csls_k = csls_k
        self.temp = temp
        self.standardize = standardize
        X_g = self._concat(gallery_blocks)
        self.whitener = UnsupervisedWhitener(
            clip=clip, soft_clip=True, gamma=gamma, reg=reg, standardize=standardize
        ).fit(X_g)
        self.G = self.whitener.transform(X_g)
        self.r_g = compute_gallery_hubness(self.G, csls_k=csls_k) if csls_k > 0 else None

    def _concat(self, block_arrays: dict[str, np.ndarray]) -> np.ndarray:
        if len(self.block_names) == 1:
            return block_arrays[self.block_names[0]]
        return np.hstack([block_arrays[k] for k in self.block_names])

    def similarity(self, query_blocks: dict[str, np.ndarray]) -> np.ndarray:
        """Compute (N_q, N_g) CSLS-adjusted whitened cosine similarity matrix."""
        Q = self.whitener.transform(self._concat(query_blocks))
        S = Q @ self.G.T
        return csls_similarity(S, self.r_g, csls_k=self.csls_k)

    def ood_diagnostics(self, query_blocks: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """
        Out-of-distribution diagnostics computed BEFORE hyperspherical L2 projection and CSLS.
        Because L2 projection discards radial norm and CSLS subtracts 0.5 * r_q, corrupted
        non-ECG waveforms (flatline, mains hum, rail saturation, white noise) must be flagged
        via pre-projection whitened Mahalanobis radius ||z W||_2 and extreme z-score fraction.
        """
        X_q = self._concat(query_blocks)
        z_raw = self.whitener.raw_zscores(X_q)
        outlier_frac = np.mean(np.abs(z_raw) > 5.0, axis=1).astype(np.float32)

        zw = self.whitener.whitened_unnormalized(X_q)
        radii = np.linalg.norm(zw, axis=1).astype(np.float32)
        gal_r = self.whitener.gallery_radii_
        pct = (np.searchsorted(gal_r, radii, side="right") / max(1, len(gal_r))).astype(np.float32)

        q_unit = l2_norm_rows(zw)
        max_wcos = np.max(q_unit @ self.G.T, axis=1).astype(np.float32)
        return {
            "mahalanobis_radius": radii,
            "gallery_radius_quantile": pct,
            "outlier_z5_fraction": outlier_frac,
            "max_whitened_cosine": max_wcos,
        }

    def score_labels(
        self,
        query_blocks: dict[str, np.ndarray],
        gallery_Y: np.ndarray,
        temp: float | None = None,
        sim_matrix: np.ndarray | None = None,
    ) -> np.ndarray:
        """Return (N_q, C) non-parametric vMF kernel density Log-Likelihood Ratio scores."""
        Se = sim_matrix if sim_matrix is not None else self.similarity(query_blocks)
        return lse_llr_scores(Se, gallery_Y, temp=self.temp if temp is None else temp)

    def top_k_neighbors(
        self,
        query_blocks: dict[str, np.ndarray],
        top_k: int = 20,
        sim_matrix: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (indices, scores) of top-k most similar gallery ECGs per query."""
        Se = sim_matrix if sim_matrix is not None else self.similarity(query_blocks)
        K = min(top_k, Se.shape[1])
        idx = np.argpartition(Se, -K, axis=1)[:, -K:]
        rows = np.arange(len(Se))[:, None]
        sc = Se[rows, idx]
        order = np.argsort(-sc, axis=1)
        return idx[rows, order], sc[rows, order]


class DualZeroPECGIndex:
    """
    Separated clinical Morphology (intrinsic + torso, 1,748D) and Rhythm (atrial + rhythm, 306D)
    zero-learned-weights indices, alongside an optional unified 2,054D index.
    """

    def __init__(
        self,
        gallery_blocks: dict[str, np.ndarray],
        morph_reg: float = 0.20,
        rhythm_reg: float = 0.15,
        morph_temp: float = 0.12,
        rhythm_temp: float = 0.08,
        csls_k: int = 20,
    ):
        self.morph = WhitenedZeroPIndex(
            gallery_blocks, MORPH_BLOCKS, gamma=0.50, reg=morph_reg, csls_k=csls_k, temp=morph_temp
        )
        self.rhythm = WhitenedZeroPIndex(
            gallery_blocks, RHYTHM_BLOCKS, gamma=0.50, reg=rhythm_reg, csls_k=csls_k, temp=rhythm_temp
        )


class ZeroPECGIndex:
    """
    Legacy unwhitened 0p-ECG v1 search index (kept for zero-corpus-statistics ablations):
      - Stage-1 whole-ECG cosine prefiltering
      - Optional Stage-2 continuous phase-shift alignment on top-M candidates
      - Softmax-weighted k-NN multi-label retrieval
    """

    def __init__(
        self,
        gallery_blocks: dict[str, np.ndarray],
        blocks: list[tuple[str, float]] = DEFAULT_BLOCKS,
        use_stage2: bool = True,
        stage1_top_m: int = 200,
        stage2_weight: float = 0.30,
    ):
        self.blocks = blocks
        self.use_stage2 = use_stage2
        n_gal = len(gallery_blocks[blocks[0][0]])
        self.stage1_top_m = min(stage1_top_m, n_gal)
        self.stage2_weight = stage2_weight
        self.G = build_composite(gallery_blocks, blocks)
        self.g_tracks = gallery_blocks["track"].astype(np.float32) if "track" in gallery_blocks else None

    def search(self, query_blocks: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        Q = build_composite(query_blocks, self.blocks)
        sim1 = Q @ self.G.T
        M = self.stage1_top_m
        idx = np.argpartition(sim1, -M, axis=1)[:, -M:]
        rows = np.arange(len(Q))[:, None]
        s1 = sim1[rows, idx]

        if self.use_stage2 and self.g_tracks is not None:
            s2 = stage2_align_candidates(query_blocks["track"].astype(np.float32), self.g_tracks, idx)
            scores = (1.0 - self.stage2_weight) * s1 + self.stage2_weight * s2
        else:
            scores = s1

        order = np.argsort(-scores, axis=1)
        idx = idx[rows, order]
        scores = scores[rows, order]
        return idx, scores

    @staticmethod
    def score_labels(
        cand_indices: np.ndarray,
        cand_scores: np.ndarray,
        gallery_Y: np.ndarray,
        top_k: int = 50,
        temp: float = 0.06,
    ) -> np.ndarray:
        K = min(top_k, cand_indices.shape[1])
        idx_k = cand_indices[:, :K]
        s_k = cand_scores[:, :K].astype(np.float64)
        w = np.exp((s_k - np.max(s_k, axis=1, keepdims=True)) / temp)
        w /= np.sum(w, axis=1, keepdims=True)
        Y_k = gallery_Y[idx_k]
        return np.einsum("nk,nkc->nc", w, Y_k)


def simplified_venn_abers(cal_scores: np.ndarray, cal_y: np.ndarray, test_scores: np.ndarray):
    """
    Fast Inductive Venn-Abers (IVAP / SVA) calibration.
    Works on bounded [0, 1] probabilities or unbounded real LLR scores
    (monotonically mapped via logistic sigmoid onto (0, 1) before 1e-3 quantization
    when calibration scores lie outside [0, 1]; strictly independent of test batch composition).
    Returns minimax point estimate p = p1 / (1 - p0 + p1) and bounds [p_lo, p_hi].
    """
    cal_s = np.asarray(cal_scores, dtype=np.float64)
    te_s = np.asarray(test_scores, dtype=np.float64)
    if np.min(cal_s) < 0.0 or np.max(cal_s) > 1.0:
        med = float(np.median(cal_s))
        scale = float(np.std(cal_s)) + 1e-6
        cal_s = 1.0 / (1.0 + np.exp(-np.clip((cal_s - med) / scale, -20.0, 20.0)))
        te_s = 1.0 / (1.0 + np.exp(-np.clip((te_s - med) / scale, -20.0, 20.0)))

    q_test = np.round(te_s, 3)
    uniq_s, inv = np.unique(q_test, return_inverse=True)

    p_lo_u = np.zeros(len(uniq_s), dtype=np.float64)
    p_hi_u = np.zeros(len(uniq_s), dtype=np.float64)
    p_pt_u = np.zeros(len(uniq_s), dtype=np.float64)
    cal_yf = cal_y.astype(np.float64)

    for i, s in enumerate(uniq_s):
        xs = np.append(cal_s, s)
        iso0 = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(xs, np.append(cal_yf, 0.0))
        iso1 = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(xs, np.append(cal_yf, 1.0))
        p0 = float(iso0.predict([s])[0])
        p1 = float(iso1.predict([s])[0])
        p_lo_u[i] = min(p0, p1)
        p_hi_u[i] = max(p0, p1)
        p_pt_u[i] = p1 / (1.0 - p0 + p1 + 1e-12)

    return p_pt_u[inv], p_lo_u[inv], p_hi_u[inv]


def conformal_recall_threshold(cal_scores: np.ndarray, cal_y: np.ndarray, target_fnr: float = 0.10) -> float:
    """
    Finite-sample Conformal Risk Control threshold on positive calibration examples
    guaranteeing expected FNR <= target_fnr (recall >= 1 - target_fnr) on exchangeable test data.
    Returns -inf when n == 0 or floor((n + 1) * target_fnr) == 0 so finite-sample control holds.
    """
    if target_fnr <= 0.0:
        return float("-inf")
    if target_fnr >= 1.0:
        return float("inf")
    pos = np.sort(np.asarray(cal_scores, dtype=np.float64)[np.asarray(cal_y) == 1])
    n = len(pos)
    if n == 0:
        return float("-inf")
    m = int(np.floor((n + 1) * target_fnr))
    if m <= 0:
        return float("-inf")
    return float(pos[min(m - 1, n - 1)])
