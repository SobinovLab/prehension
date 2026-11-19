#!python3
# -*- coding: utf-8 -*-
"""
Generic subspace / dynamics similarity kernels shared by the alignment analysis.

Library-agnostic array transforms (numpy, with scikit-learn imported lazily for its
cross-validation splitter) that quantify how much structure two multivariate time series
X (T, N) and Y (T, M) share, plus the surrogate generators that build a null distribution for
any of them.  Three families:

  * reduced-rank regression (rrr_cv / reduced_rank_regression): cross-validated R2 as a
    function of rank and the B = A @ C factorization, run in either direction;
  * canonical correlation analysis (cca_fit / cca_cv): (ridge-regularized) canonical
    correlations, weights, loadings and a held-out cross-validated version;
  * dynamical similarity analysis (dsa_distance and its pieces delay_embed_trials / havok_dmd
    / wasserstein_eig_distance / procrustes_vector_field_distance), following Ostrow et al.
    2026 ("A metric for comparing complex systems by their dynamics") and its ``DSA`` package
    (https://github.com/mitchellostrow/DSA): a within-trial delay-embedded HAVOK DMD operator
    per system, compared by the 2-Wasserstein distance between their eigenvalues (default) or
    by Procrustes over vector fields, plus the operator diagnostics used to tune and check it
    (havok_predict, dmd_fit_stats -- AIC / MASE / ResDMD residual --, sweep_havok_dmd,
    nonnormality).  Implemented in numpy/scipy, so the package (torch, POT) is not needed.

The surrogate generators (time_shuffle, circular_shift, phase_randomize, trial_shuffle) and
effect_size turn any scalar similarity into an effect size against a null.  These operate
only on arrays (no prehension model / file IO), mirroring tools.encoding and tools.decoding,
so the prehension-specific data assembly, dict schema and file output live in
analysis.neural_kinematic_alignment.

Copyright (C) 2026 Anton Sobinov
https://github.com/SobinovLab/prehension

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
"""
import warnings

import numpy as np


# --------------------------------------------------------------------------------------
# Input validation
# --------------------------------------------------------------------------------------
def validate_matrix(X, name='X', min_samples=3):
    """Return X as a finite float (n_samples, n_features) 2-D array or raise informative errors.

    Catches the shape / NaN / degenerate-input failures early (before a linear-algebra
    routine turns them into an opaque LinAlgError): a non-2-D array, fewer than
    `min_samples` rows, zero columns, or any non-finite entry all raise a ValueError that
    names `name` and the offending property.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 2:
        raise ValueError('{} must be 2-D (n_samples, n_features); got shape {}.'.format(
            name, X.shape))
    if X.shape[0] < min_samples:
        raise ValueError('{} has too few samples ({} < {}) to fit / cross-validate.'.format(
            name, X.shape[0], min_samples))
    if X.shape[1] < 1:
        raise ValueError('{} has no columns (n_features=0).'.format(name))
    if not np.all(np.isfinite(X)):
        n_bad = int(np.sum(~np.isfinite(X)))
        raise ValueError('{} contains {} non-finite value(s) (NaN/Inf); clean or drop them '
                         'before the comparison.'.format(name, n_bad))
    return X


def validate_pair(X, Y, min_samples=3):
    """Validate X and Y and check they share the sample axis; returns (X, Y) as float arrays.

    Both are run through validate_matrix (2-D, enough samples, all finite -- hard errors),
    then their row counts must match (the two spaces are compared sample-for-sample, so a T
    mismatch is a hard error rather than a silent truncation).  Constant (zero-variance)
    columns -- a dead unit, an unmoved DOF -- make a covariance rank-deficient, so they are
    reported with a warning (the regularized defaults tolerate them; unregularized fits will
    not), naming the offending columns rather than failing silently or aborting the run.
    """
    X = validate_matrix(X, 'X', min_samples)
    Y = validate_matrix(Y, 'Y', min_samples)
    if X.shape[0] != Y.shape[0]:
        raise ValueError('X and Y must have the same number of samples (rows); got {} vs {}. '
                         'They are compared timepoint-for-timepoint.'.format(
                             X.shape[0], Y.shape[0]))
    for name, A in (('X', X), ('Y', Y)):
        const = np.flatnonzero(np.std(A, axis=0) == 0)
        if const.size:
            warnings.warn(
                '{} has {} constant (zero-variance) column(s) at indices {} -- rank deficient; '
                'the regularized (ridge) fits tolerate them, but drop them for an unregularized '
                'run.'.format(name, const.size, const.tolist()[:10]), stacklevel=2)
    return X, Y


# --------------------------------------------------------------------------------------
# Block standardization / whitening / weighting (for concatenated multi-unit Y)
# --------------------------------------------------------------------------------------
def blocks_from_sizes(sizes):
    """Contiguous (start, stop) column ranges for concatenated blocks of the given sizes."""
    edges = np.concatenate([[0], np.cumsum(sizes)])
    return [(int(edges[i]), int(edges[i + 1])) for i in range(len(sizes))]


def standardize_blocks(Y, blocks):
    """Z-score each block of columns of Y independently (mean 0, unit variance per channel).

    `blocks` is a list of (start, stop) column ranges (blocks_from_sizes).  Standardizing
    per block, rather than globally, is what lets blocks with very different units and
    variances (e.g. joint angles in degrees vs forces in newtons) enter a shared analysis
    on comparable footing.  Zero-variance columns are left unscaled.  Returns a new array.
    """
    Y = np.asarray(Y, dtype=float).copy()
    for a, b in blocks:
        seg = Y[:, a:b]
        mean = seg.mean(axis=0)
        std = seg.std(axis=0)
        std[std == 0] = 1.0
        Y[:, a:b] = (seg - mean) / std
    return Y


def whiten_block(Y, blocks, reg=1e-6):
    """ZCA-whiten each block so its channels are decorrelated with unit variance.

    After whitening, a block contributes an isotropic, unit-variance subspace: a block's
    influence then scales with its *number of channels*, not its raw variance or internal
    correlations.  `reg` is added to the eigenvalues for numerical stability.  Use with
    block_weights=1/sqrt(n_channels) (apply_block_weights) when you additionally want to
    stop a wide block from swamping a narrow one by sheer channel count.  Returns a new array.
    """
    Y = np.asarray(Y, dtype=float).copy()
    for a, b in blocks:
        seg = Y[:, a:b]
        seg = seg - seg.mean(axis=0)
        cov = seg.T @ seg / max(seg.shape[0] - 1, 1)
        evals, evecs = np.linalg.eigh(cov)
        evals = np.clip(evals, reg, None)
        whitening = evecs @ np.diag(1.0 / np.sqrt(evals)) @ evecs.T
        Y[:, a:b] = seg @ whitening
    return Y


def apply_block_weights(Y, blocks, weights):
    """Scale each block of columns by a scalar weight (per-block).

    `weights` is one scalar per block (or the string 'equal' for 1/sqrt(n_channels), which
    equalizes each block's total variance contribution regardless of how many channels it
    has -- e.g. so 30 position channels do not swamp 3 force channels).  Returns a new array.
    """
    Y = np.asarray(Y, dtype=float).copy()
    if isinstance(weights, str):
        if weights != 'equal':
            raise ValueError("block weights string must be 'equal'; got {!r}.".format(weights))
        weights = [1.0 / np.sqrt(b - a) for a, b in blocks]
    if len(weights) != len(blocks):
        raise ValueError('Expected one weight per block ({}); got {}.'.format(
            len(blocks), len(weights)))
    for (a, b), w in zip(blocks, weights):
        Y[:, a:b] *= float(w)
    return Y


# --------------------------------------------------------------------------------------
# Reduced-rank regression
# --------------------------------------------------------------------------------------
def _ridge_coef(X, Y, alpha):
    """Ridge OLS coefficient B = (X'X + alpha I)^-1 X'Y for centred X, Y (n_features, n_targets)."""
    p = X.shape[1]
    gram = X.T @ X + alpha * np.eye(p)
    return np.linalg.solve(gram, X.T @ Y)


def reduced_rank_regression(X, Y, rank, alpha=1.0):
    """Reduced-rank ridge regression of Y on X at a fixed rank; returns the B = A @ C factors.

    Fits the full ridge coefficient B_full = (X'X + alpha I)^-1 X'Y, then constrains it to
    `rank` by projecting the fitted response onto its leading `rank` singular directions
    (Reinsel & Velu): B = B_full V_r V_r', factorized as A = B_full V_r (n_features, rank)
    and C = V_r' (rank, n_targets).  X and Y are centred internally.  Returns a dict with
    'A', 'C', 'B', the intercept, and the singular values of the fitted response (so the
    rank spectrum can be inspected).  Rank is clamped to [1, min(n_features, n_targets)].
    """
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    x_mean, y_mean = X.mean(axis=0), Y.mean(axis=0)
    Xc, Yc = X - x_mean, Y - y_mean

    B_full = _ridge_coef(Xc, Yc, alpha)          # (p, q)
    Yhat = Xc @ B_full                           # (T, q)
    _, svals, Vt = np.linalg.svd(Yhat, full_matrices=False)
    r = int(np.clip(rank, 1, min(X.shape[1], Y.shape[1], Vt.shape[0])))
    Vr = Vt[:r].T                                # (q, r)
    A = B_full @ Vr                              # (p, r)
    C = Vr.T                                     # (r, q)
    intercept = y_mean - x_mean @ (A @ C)
    return {'A': A, 'C': C, 'B': A @ C, 'intercept': intercept,
            'singular_values': svals, 'rank': r}


def rrr_cv(X, Y, ranks=None, alpha=1.0, n_folds=5, seed=None, return_fit=True):
    """Cross-validated reduced-rank regression of Y on X: R2 as a function of rank.

    K-fold (shuffled) cross-validation: on each fold the RRR is fit on the training rows and
    scored on the held-out rows for every rank in `ranks` (default 1..min(p, q)).  The
    held-out squared errors are accumulated across folds so each rank gets one honest R2
    (residual sums pooled over all out-of-fold predictions -- more stable than averaging
    noisy per-fold R2s, and without materializing a prediction matrix per rank).  Held-out
    R2 is scored against the *training* mean (the baseline a predictor that never saw the
    test fold actually beats).  A final RRR is then fit on all the data at the selected
    (R2-maximizing) rank to return the B = A @ C factorization.  Returns a dict:
      'ranks', 'cv_r2' (per rank), 'selected_rank', 'cv_r2_selected',
      'per_target_r2' (held-out, at the selected rank), 'A', 'C', 'B', 'intercept',
      'singular_values', 'n_samples', 'n_features', 'n_targets', 'alpha'.
    R2 is the fraction of Y's variance the rank-constrained neural->behaviour (or reverse)
    map predicts out of sample; it is the reduced-rank analogue of the encoding pseudo-R2.
    """
    from sklearn.model_selection import KFold

    X, Y = np.asarray(X, dtype=float), np.asarray(Y, dtype=float)
    T, p = X.shape
    q = Y.shape[1]
    max_rank = min(p, q)
    if ranks is None:
        ranks = list(range(1, max_rank + 1))
    ranks = [int(r) for r in ranks if 1 <= int(r) <= max_rank]
    if not ranks:
        raise ValueError('No valid ranks in [1, {}] for X ({}, {}) -> Y (*, {}).'.format(
            max_rank, T, p, q))
    folds = int(min(n_folds, T))
    if folds < 2:
        raise ValueError('Need at least 2 samples per fold; got T={} for {} folds.'.format(
            T, n_folds))

    # accumulate held-out squared errors per rank (and the reference total) across folds,
    # so R2 is pooled over all out-of-fold predictions without storing a (T, q) matrix per rank
    n_ranks = len(ranks)
    ss_res_total = np.zeros(n_ranks)
    ss_res_target = np.zeros((n_ranks, q))
    ss_tot_total = 0.0
    ss_tot_target = np.zeros(q)
    for train, test in KFold(n_splits=folds, shuffle=True, random_state=seed).split(X):
        x_mean, y_mean = X[train].mean(axis=0), Y[train].mean(axis=0)
        B_full = _ridge_coef(X[train] - x_mean, Y[train] - y_mean, alpha)
        _, _, Vt = np.linalg.svd((X[train] - x_mean) @ B_full, full_matrices=False)
        Xte, Yte = X[test] - x_mean, Y[test]
        ref = Yte - y_mean
        ss_tot_total += float(np.sum(ref ** 2))
        ss_tot_target += np.sum(ref ** 2, axis=0)
        for ri, r in enumerate(ranks):
            Vr = Vt[:min(r, Vt.shape[0])].T
            diff = Yte - (Xte @ (B_full @ Vr @ Vr.T) + y_mean)
            ss_res_total[ri] += float(np.sum(diff ** 2))
            ss_res_target[ri] += np.sum(diff ** 2, axis=0)

    cv_r2 = (1.0 - ss_res_total / ss_tot_total) if ss_tot_total > 0 else np.full(n_ranks, np.nan)
    best = int(np.nanargmax(cv_r2))
    selected_rank = ranks[best]
    with np.errstate(invalid='ignore', divide='ignore'):
        per_target = np.where(ss_tot_target > 0, 1.0 - ss_res_target[best] / ss_tot_target, np.nan)

    # the final full-data factorization is skipped in the null loop (return_fit=False), where
    # only cv_r2_selected is read -- it would otherwise be refit once per surrogate draw
    fit = (reduced_rank_regression(X, Y, selected_rank, alpha=alpha) if return_fit else
           {'A': None, 'C': None, 'B': None, 'intercept': None, 'singular_values': None})
    return {'ranks': ranks, 'cv_r2': np.asarray(cv_r2), 'selected_rank': selected_rank,
            'cv_r2_selected': float(cv_r2[best]), 'per_target_r2': per_target,
            'A': fit['A'], 'C': fit['C'], 'B': fit['B'], 'intercept': fit['intercept'],
            'singular_values': fit['singular_values'],
            'n_samples': int(T), 'n_features': int(p), 'n_targets': int(q), 'alpha': float(alpha)}


# --------------------------------------------------------------------------------------
# Canonical correlation analysis
# --------------------------------------------------------------------------------------
def _inv_sqrt_cov(A, alpha):
    """Regularized inverse square root of a covariance: (A'A/(n-1) + alpha I)^{-1/2}.

    Symmetric eigendecomposition with the ridge `alpha` added to the eigenvalues, so it stays
    well conditioned when the feature count approaches the sample count (the classic CCA
    over-fit regime).  A is a centred (n_samples, n_features) matrix.
    """
    n = A.shape[0]
    cov = A.T @ A / max(n - 1, 1) + alpha * np.eye(A.shape[1])
    evals, evecs = np.linalg.eigh(cov)
    evals = np.clip(evals, 1e-12, None)
    return evecs @ np.diag(evals ** -0.5) @ evecs.T


def cca_fit(X, Y, alpha_x=0.0, alpha_y=0.0, n_components=None):
    """(Ridge-regularized) canonical correlation analysis of X and Y.

    Whitens each view with a regularized inverse-sqrt covariance (alpha_x / alpha_y; a
    positive ridge is essential when n_features approaches n_samples, e.g. many neural
    channels), then takes the SVD of the whitened cross-covariance.  Returns a dict:
      'correlations' (in-sample canonical correlations, descending),
      'x_weights' / 'y_weights' (columns map the views to canonical variates),
      'x_loadings' / 'y_loadings' (structure correlations: corr of each original channel
        with each canonical variate -- what the components actually represent),
      'x_scores' / 'y_scores' (the canonical variates), 'n_components'.
    """
    X, Y = np.asarray(X, dtype=float), np.asarray(Y, dtype=float)
    Xc, Yc = X - X.mean(axis=0), Y - Y.mean(axis=0)
    k = min(X.shape[1], Y.shape[1])
    if n_components:
        k = min(k, int(n_components))

    Kx = _inv_sqrt_cov(Xc, alpha_x)
    Ky = _inv_sqrt_cov(Yc, alpha_y)
    n = Xc.shape[0]
    cross = Kx @ (Xc.T @ Yc / max(n - 1, 1)) @ Ky
    U, svals, Vt = np.linalg.svd(cross, full_matrices=False)

    x_weights = Kx @ U[:, :k]
    y_weights = Ky @ Vt[:k].T
    x_scores = Xc @ x_weights
    y_scores = Yc @ y_weights
    correlations = np.clip(svals[:k], 0.0, 1.0)

    return {'correlations': correlations, 'x_weights': x_weights, 'y_weights': y_weights,
            'x_loadings': _loadings(Xc, x_scores), 'y_loadings': _loadings(Yc, y_scores),
            'x_scores': x_scores, 'y_scores': y_scores, 'n_components': int(k)}


def _loadings(data_c, scores):
    """Structure correlations: Pearson corr of every centred channel with every variate.

    Returns (n_channels, n_components).  A canonical variate's loadings say which original
    channels it is built from -- e.g. whether a shared component lives in the position block
    or the force block.
    """
    n_ch = data_c.shape[1]
    n_comp = scores.shape[1]
    out = np.full((n_ch, n_comp), np.nan)
    s_std = scores.std(axis=0)
    d_std = data_c.std(axis=0)
    for j in range(n_comp):
        if s_std[j] == 0:
            continue
        for i in range(n_ch):
            if d_std[i] == 0:
                continue
            out[i, j] = np.corrcoef(data_c[:, i], scores[:, j])[0, 1]
    return out


def cca_cv(X, Y, alpha_x=0.0, alpha_y=0.0, n_components=None, n_folds=5, seed=None,
           n_perm=100, sig_percentile=95.0, return_fit=True):
    """Cross-validated CCA: canonical correlations measured on held-out folds, not in sample.

    In-sample canonical correlations are upward biased (badly so when n_features approaches
    n_samples): the weights are fit to maximize them.  Here the weights are fit on the
    training fold and the correlation of the projected canonical variates is measured on the
    held-out fold, pooled across folds -- the honest number.  A component is counted
    significant if its held-out correlation exceeds the `sig_percentile` of a row-permutation
    null (pairing destroyed) built from the same held-out projections.  Returns a dict:
      'cv_correlations' (held-out, per component), 'n_significant', 'sig_threshold',
      plus the full-data 'fit' (cca_fit) for the weights / loadings.
    """
    from sklearn.model_selection import KFold

    X, Y = np.asarray(X, dtype=float), np.asarray(Y, dtype=float)
    T = X.shape[0]
    k = min(X.shape[1], Y.shape[1])
    if n_components:
        k = min(k, int(n_components))
    folds = int(min(n_folds, T))
    if folds < 2:
        raise ValueError('Need at least 2 folds for cross-validated CCA; T={}.'.format(T))

    # held-out canonical variates per fold; the correlation is measured PER FOLD and averaged,
    # which is invariant to the SVD sign ambiguity of the per-fold canonical weights (pooling
    # the projections across folds and correlating once is not -- the arbitrary per-fold sign
    # would partially cancel).
    xs_folds, ys_folds = [], []
    for train, test in KFold(n_splits=folds, shuffle=True, random_state=seed).split(X):
        fit = cca_fit(X[train], Y[train], alpha_x, alpha_y, n_components=k)
        xs_folds.append((X[test] - X[train].mean(axis=0)) @ fit['x_weights'])
        ys_folds.append((Y[test] - Y[train].mean(axis=0)) @ fit['y_weights'])

    def _fold_mean_corr(perm_rng=None):
        vals = np.full((len(xs_folds), k), np.nan)
        for f, (xt, yt) in enumerate(zip(xs_folds, ys_folds)):
            yy = yt[perm_rng.permutation(yt.shape[0])] if perm_rng is not None else yt
            for j in range(k):
                vals[f, j] = _safe_corr(xt[:, j], yy[:, j])
        return np.nanmean(vals, axis=0)

    cv_corr = _fold_mean_corr()

    # significance: break the neural<->behaviour pairing within each fold and take the
    # sig_percentile of the resulting (chance) |correlation| over permutations and components
    rng = np.random.RandomState(seed)
    perm = []
    for _ in range(int(n_perm)):
        perm.extend(np.abs(_fold_mean_corr(perm_rng=rng)).tolist())
    perm = [v for v in perm if np.isfinite(v)]
    sig_threshold = float(np.nanpercentile(perm, sig_percentile)) if perm else np.nan
    n_significant = int(np.sum(np.abs(cv_corr) > sig_threshold)) if np.isfinite(sig_threshold) \
        else int(np.sum(cv_corr > 0))

    # the full-data fit (weights / loadings) is skipped in the null loop (return_fit=False),
    # where only the leading cross-validated correlation is read
    return {'cv_correlations': cv_corr, 'n_significant': n_significant,
            'sig_threshold': sig_threshold, 'n_components': int(k),
            'fit': cca_fit(X, Y, alpha_x, alpha_y, n_components=k) if return_fit else None}


def _safe_corr(a, b):
    """Pearson correlation of two vectors, or NaN when either is constant."""
    if np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    return float(np.corrcoef(a, b)[0, 1])


# --------------------------------------------------------------------------------------
# Dynamical Similarity Analysis (DSA)
# --------------------------------------------------------------------------------------
# The operator comparison: 'wasserstein' (the paper's default -- 2-Wasserstein distance between
# the eigenvalue spectra) or 'pavf' (Procrustes Analysis over Vector Fields, the original DSA).
DSA_METRICS = ('wasserstein', 'pavf')

# Reseed interval of the predictions scored by dmd_fit_stats (the DSA sweeps' prediction mode):
# every DMD_RESEED bins the prediction restarts from the true state.
DMD_RESEED = 5

# sweep_havok_dmd excludes (n_delays, rank) combinations whose mean ResDMD residual exceeds this
# multiple of the grid's smallest (noise modes entering the operator) before taking the AIC minimum.
RESIDUAL_TOL = 10.0


def delay_embed(X, n_delays, delay=1):
    """Hankel delay embedding: stack `n_delays` lagged copies of X (spacing `delay`).

    X is (T, d); returns (T - (n_delays - 1) * delay, d * n_delays) where row t is
    [x_t, x_{t-delay}, ..., x_{t-(n_delays-1) delay}].  Delay embedding lifts the observed
    signal into a space where its (possibly nonlinear) dynamics are approximately linear --
    the state on which DSA fits a linear operator (Takens / HAVOK).
    """
    X = np.asarray(X, dtype=float)
    span = (n_delays - 1) * delay
    if span >= X.shape[0]:
        raise ValueError('Delay embedding span {} >= T {}; reduce n_delays ({}) or delay '
                         '({}).'.format(span, X.shape[0], n_delays, delay))
    cols = [X[span - i * delay: X.shape[0] - i * delay] for i in range(n_delays)]
    return np.concatenate(cols, axis=1)


def delay_embed_trials(X, n_delays, delay=1, trials=None):
    """Per-trial delay embeddings of the rows of X: one delay_embed array per trial.

    The rows of X are concatenated trials (`trials` = per-trial row counts; None -> a single
    trial), so each trial is embedded on its own and no delay vector straddles a trial
    boundary.  A trial too short to embed (rows <= the embedding span) is returned as None, so
    the list stays index-aligned with `trials`.
    """
    X = np.asarray(X, dtype=float)
    span = (n_delays - 1) * delay
    slices = _trial_slices(X.shape[0], trials) if trials else [(0, X.shape[0])]
    return [delay_embed(X[a:b], n_delays, delay) if b - a > span else None for a, b in slices]


def _havok_svd(X, n_delays, delay, trials, steps_ahead):
    """SVD of the stacked per-trial Hankel matrix and its within-trial time-shifted pairs.

    H (rows = embedded samples of every trial) = V S U'; returns (U, S, V_minus, V_plus) where
    V_minus / V_plus are the rows of V `steps_ahead` bins apart *within* a trial (the pairs the
    operator is fit on).  Numerically zero singular values are dropped.  Shared by every rank,
    so a rank sweep needs one SVD per embedding (havok_dmd, sweep_havok_dmd).
    """
    s = int(steps_ahead)
    H_trials = [h for h in delay_embed_trials(X, n_delays, delay, trials)
                if h is not None and h.shape[0] > s]
    if not H_trials:
        raise ValueError('No trial is long enough for n_delays={}, delay={}, steps_ahead={}.'
                         .format(n_delays, delay, s))
    U, S, Vh = np.linalg.svd(np.vstack(H_trials).T, full_matrices=False)
    keep = S > (S[0] * 1e-10 if S.size else 0)
    if not np.any(keep):
        raise ValueError('The delay-embedded data have no variance (all-zero Hankel matrix).')
    U, S, V = U[:, keep], S[keep], Vh[keep].T
    edges = blocks_from_sizes([h.shape[0] for h in H_trials])
    V_minus = np.vstack([V[a:b - s] for a, b in edges])
    V_plus = np.vstack([V[a + s:b] for a, b in edges])
    return U, S, V_minus, V_plus


def _havok_model(svd, rank, lamb, n_delays, delay, steps_ahead):
    """Ridge least-squares operator on the leading `rank` whitened coordinates of a _havok_svd."""
    U, S, V_minus, V_plus = svd
    r = S.size if rank is None else int(np.clip(rank, 1, S.size))
    Vm, Vp = V_minus[:, :r], V_plus[:, :r]
    A = np.linalg.solve(Vm.T @ Vm + lamb * np.eye(r), Vm.T @ Vp).T
    return {'A': A, 'U': U[:, :r], 'S': S[:r], 'rank': r,
            'explained_variance': float(np.sum(S[:r] ** 2) / np.sum(S ** 2)),
            'n_delays': int(n_delays), 'delay': int(delay), 'steps_ahead': int(steps_ahead),
            'lamb': float(lamb)}


def havok_dmd(X, n_delays=10, delay=1, rank=None, trials=None, steps_ahead=1, lamb=1e-8):
    """HAVOK (delay-embedded) DMD operator of X, fit within trials -- the DSA package's DMD.

    Each trial is delay-embedded on its own, the embeddings are stacked into one Hankel matrix
    H = V S U', and the operator is the ridge (`lamb`) least-squares map between the leading
    `rank` right singular vectors (the whitened eigen-time-delay coordinates) `steps_ahead`
    bins apart, v_{t+s} ~ A v_t, using only pairs within a trial (Ostrow et al. 2023, 2026;
    ``DSA.DMD``).  Fitting in the whitened V coordinates, rather than the unscaled projected
    state, matches the package: it changes A only by a (non-orthogonal) similarity, so the
    eigenvalues -- the Wasserstein metric -- are unaffected but PAVF scores are.  steps_ahead
    is the prediction horizon (larger -> slower timescales, the paper's multi-timescale DSA).
    rank None -> every non-zero mode.  Returns a dict: 'A' (rank, rank), 'U' / 'S' (the
    leading Hankel singular vectors / values, for projecting and predicting), 'rank',
    'explained_variance' (of H by the kept modes), 'n_delays', 'delay', 'steps_ahead', 'lamb'.
    """
    svd = _havok_svd(X, n_delays, delay, trials, steps_ahead)
    return _havok_model(svd, rank, lamb, n_delays, delay, steps_ahead)


def _whitened_trials(model, X, trials):
    """[(row slice, whitened coordinates (n_embedded, rank) or None), ...] per trial of X."""
    to_v = model['U'] / model['S']                 # embedded row -> whitened coordinates
    slices = _trial_slices(X.shape[0], trials) if trials else [(0, X.shape[0])]
    H_trials = delay_embed_trials(X, model['n_delays'], model['delay'], trials)
    return [(sl, None if H is None or H.shape[0] <= model['steps_ahead'] else H @ to_v)
            for sl, H in zip(slices, H_trials)]


def havok_predict(model, X, trials=None, reseed=None):
    """Predict X with a fitted havok_dmd model, trial by trial (the package's DMD.predict).

    Within each trial the first delay window (span + steps_ahead rows) is copied from the data;
    every later embedded state is the operator applied to the state steps_ahead bins earlier --
    the true state when t % reseed == 0, the model's own prediction otherwise.  reseed=1 is the
    one-step-ahead prediction; None (default) never reseeds, i.e. each trial's autonomous
    rollout from its first window (the generative check of the paper's Fig. 4d,i).  The
    operator is iterated in the whitened coordinates, which is identical to iterating the full
    U S A S^-1 U' embedded-space operator.  Trials too short to embed are NaN.  Returns an
    array shaped like X (a diverging rollout may hold inf).
    """
    X = np.asarray(X, dtype=float)
    n, s = X.shape[1], model['steps_ahead']
    start = (model['n_delays'] - 1) * model['delay'] + s
    to_x = (model['S'][:, None] * model['U'].T)[:, :n]   # whitened -> current sample (lag 0)
    A_t = model['A'].T                                   # row form: v_{t+s} = v_t A'
    out = np.full_like(X, np.nan)
    with np.errstate(over='ignore', invalid='ignore'):
        for (a, b), V in _whitened_trials(model, X, trials):
            if V is None:
                continue
            P = V.copy()
            for t in range(s, V.shape[0]):
                P[t] = (V[t - s] if reseed and t % reseed == 0 else P[t - s]) @ A_t
            out[a:b] = np.vstack([X[a:a + start], P[s:] @ to_x])
    return out


def dmd_residuals(model, X, trials=None):
    """ResDMD residual of every eigenpair of a havok_dmd operator on X (Colbrook et al. 2023).

    With the within-trial whitened pairs (Xw, Yw) = (v_t, v_{t+s}) and each eigenpair (l, g) of
    A' (row convention Yw ~ Xw A'), the residual is ||Yw g - l Xw g||^2 / ||Xw g||^2 -- how far
    the mode is from evolving linearly on these data (the paper's Eq. 45; DSA.resdmd).  Returns
    (eigenvalues, residuals); the mean residual rises steeply once noise enters the operator.
    """
    s = model['steps_ahead']
    pairs = [(V[:-s], V[s:]) for _, V in _whitened_trials(model, np.asarray(X, float), trials)
             if V is not None]
    if not pairs:                                  # no trial long enough on these data
        lam = np.linalg.eigvals(model['A'])
        return lam, np.full(lam.size, np.nan)
    Xw, Yw = np.vstack([p[0] for p in pairs]), np.vstack([p[1] for p in pairs])
    XtX, XtY, YtY = Xw.T @ Xw, Xw.T @ Yw, Yw.T @ Yw
    lam, G = np.linalg.eig(model['A'].T)
    res = np.empty(lam.size)
    for i, (l, g) in enumerate(zip(lam, G.T)):
        num = g.conj() @ (YtY - np.conj(l) * XtY - l * XtY.T + abs(l) ** 2 * XtX) @ g
        res[i] = abs(num / (g.conj() @ XtX @ g))
    return lam, res


def dmd_fit_stats(model, X, trials=None, reseed=DMD_RESEED):
    """Predictivity of a fitted havok_dmd model on X: the DSA tuning metrics (lower = better).

    X is predicted with havok_predict(reseed) and only the rows the model actually predicted
    are scored (the copied initial windows are left out, so a longer embedding is not rewarded
    for copying more data): 'aic' -- log(mean squared error) + 2 (rank^2 + 1) / N, the
    normalized Akaike criterion (paper Eq. 43, DSA.stats.aic); 'mase' -- mean absolute error
    over that of the within-trial persistence baseline x_t -> x_{t+1} (Eq. 44); 'residual' --
    the mean ResDMD residual (dmd_residuals).  A diverging prediction scores inf.
    """
    X = np.asarray(X, dtype=float)
    start = (model['n_delays'] - 1) * model['delay'] + model['steps_ahead']
    slices = _trial_slices(X.shape[0], trials) if trials else [(0, X.shape[0])]
    rows = np.concatenate([np.arange(a + start, b) for a, b in slices] + [np.zeros(0, int)])
    steps = np.concatenate([np.arange(a + 1, b) for a, b in slices] + [np.zeros(0, int)])
    err = havok_predict(model, X, trials, reseed=reseed)[rows] - X[rows]
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        if err.size and np.all(np.isfinite(err)):
            aic = np.log(np.sum(err ** 2) / err.size) + 2 * (model['rank'] ** 2 + 1) / err.size
            mase = np.mean(np.abs(err)) / np.mean(np.abs(X[steps] - X[steps - 1]))
        else:
            aic = mase = np.inf
    return {'aic': float(aic), 'mase': float(mase),
            'residual': float(np.mean(dmd_residuals(model, X, trials)[1]))}


def sweep_havok_dmd(X, n_delays_values, rank_values, trials=None, delay=1, steps_ahead=1,
                    lamb=1e-8, train_frac=0.8, reseed=DMD_RESEED, residual_tol=RESIDUAL_TOL):
    """Tune the embedding (n_delays) and rank on held-out trials, as the paper does (SI F.3).

    The first train_frac of the trials (of the rows, for a single trial) fit a havok_dmd per
    (n_delays, rank) and the rest are scored with dmd_fit_stats; a rank above the embedded
    dimension (n_delays * channels) is skipped, as in the DSA sweeps.  The paper picks the
    hyperparameters at the minima of both the AIC and the ResDMD tuning curves: the AIC keeps
    improving as modes are added even after they are noise, and the mean residual is what jumps
    when noise enters the operator.  So combinations whose mean residual exceeds residual_tol x
    the grid's smallest are excluded, then the AIC minimum is taken.  Returns a dict:
    'n_delays', 'ranks', the (n_delays x ranks) grids 'aic', 'mase', 'residual' (NaN where
    skipped / failed), and 'selected' = the chosen (n_delays, rank).
    """
    X = np.asarray(X, dtype=float)
    lengths = list(trials) if trials else [X.shape[0]]
    if len(lengths) > 1:
        n_train = int(np.clip(int(train_frac * len(lengths)), 1, len(lengths) - 1))
        cut = int(sum(lengths[:n_train]))
        train_trials, test_trials = lengths[:n_train], lengths[n_train:]
    else:
        cut, train_trials, test_trials = int(train_frac * X.shape[0]), None, None
    shape = (len(n_delays_values), len(rank_values))
    grids = {k: np.full(shape, np.nan) for k in ('aic', 'mase', 'residual')}
    for i, d in enumerate(n_delays_values):
        try:
            svd = _havok_svd(X[:cut], d, delay, train_trials, steps_ahead)
        except ValueError as e:
            warnings.warn('DMD sweep n_delays={} skipped: {}'.format(d, e), stacklevel=2)
            continue
        for j, r in enumerate(rank_values):
            if r > d * X.shape[1]:
                continue
            model = _havok_model(svd, r, lamb, d, delay, steps_ahead)
            for k, v in dmd_fit_stats(model, X[cut:], test_trials, reseed).items():
                grids[k][i, j] = v
    aic = np.where(np.isfinite(grids['aic']), grids['aic'], np.nan)
    if np.all(np.isnan(aic)):
        raise ValueError('No (n_delays, rank) combination could be fit and scored.')
    residual = grids['residual']
    if np.any(np.isfinite(residual)):
        noisy = np.isfinite(residual) & (residual > residual_tol * np.nanmin(residual))
        if not np.all(noisy | np.isnan(aic)):
            aic[noisy] = np.nan
    i, j = np.unravel_index(np.nanargmin(aic), shape)
    return {'n_delays': [int(d) for d in n_delays_values], 'ranks': [int(r) for r in rank_values],
            **grids, 'selected': (int(n_delays_values[i]), int(rank_values[j]))}


def wasserstein_eig_distance(A1, A2):
    """2-Wasserstein distance between two operators' eigenvalue spectra (the default DSA metric).

    Each operator's eigenvalues are points in the complex plane with uniform mass; the smaller
    set is zero-padded to the larger's size (as in the DSA package), so the optimal transport
    plan is a permutation and the distance is sqrt(min over permutations of the mean
    |l_i - m_perm(i)|^2), solved exactly with the Hungarian algorithm (equivalent to the
    package's POT emd2).  Eigenvalues are invariant to any invertible change of basis, so it
    compares the systems' timescales and frequencies: a metric for normal operators, a
    pseudometric otherwise (paper Eq. 46).
    """
    from scipy.optimize import linear_sum_assignment

    l1, l2 = np.linalg.eigvals(A1), np.linalg.eigvals(A2)
    n = max(l1.size, l2.size)
    l1, l2 = np.pad(l1, (0, n - l1.size)), np.pad(l2, (0, n - l2.size))
    cost = np.abs(l1[:, None] - l2[None, :]) ** 2
    rows, cols = linear_sum_assignment(cost)
    return float(np.sqrt(cost[rows, cols].mean()))


def procrustes_vector_field_distance(A1, A2, score='angular', n_restarts=5, n_iter=200, lr=0.05,
                                     seed=None):
    """Procrustes Analysis over Vector Fields (PAVF; Ostrow et al. 2023) between two operators.

    As in the DSA package, both operators are zero-padded to a common size and scaled to unit
    Frobenius norm, then ||A1 - C A2 C'||_F is minimized over the orthogonal group O(k) by
    projected gradient descent (retracting to the nearest orthogonal matrix each step) from the
    identity, a reflection (the other connected component of O(k), which the package reaches
    by permuting two coordinates) and random starts.  score='angular' (the package default)
    returns arccos(<A1, C A2 C'>) in [0, pi]; 'euclidean' the residual norm, in [0, 2].  Unlike
    the eigenvalue metric it also sees non-normal (transient) structure (SI F.4.5).  Returns
    (distance, C_best).
    """
    k = max(np.shape(A1)[0], np.shape(A2)[0])
    A1, A2 = [np.pad(np.asarray(A, dtype=float), ((0, k - len(A)), (0, k - len(A))))
              for A in (A1, A2)]
    A1, A2 = A1 / (np.linalg.norm(A1) or 1.0), A2 / (np.linalg.norm(A2) or 1.0)
    rng = np.random.RandomState(seed)
    reflection = np.diag([-1.0] + [1.0] * (k - 1))

    best_f, best_C = np.inf, np.eye(k)
    for r in range(max(2, n_restarts)):
        C = (np.eye(k) if r == 0 else reflection if r == 1
             else _nearest_orthogonal(rng.standard_normal((k, k))))
        for _ in range(n_iter):
            R = A1 @ C - C @ A2                 # ||A1 C - C A2|| = ||A1 - C A2 C'|| (C orthogonal)
            C = _nearest_orthogonal(C - lr * (A1.T @ R - R @ A2.T))
        f = np.linalg.norm(A1 @ C - C @ A2)
        if f < best_f:
            best_f, best_C = f, C
    if score == 'angular':
        return float(np.arccos(np.clip(np.trace(A1.T @ best_C @ A2 @ best_C.T), -1, 1))), best_C
    return float(best_f), best_C


def _nearest_orthogonal(M):
    """Nearest orthogonal matrix to M (polar factor via SVD): U V' from M = U S V'."""
    U, _, Vt = np.linalg.svd(M, full_matrices=False)
    return U @ Vt


def nonnormality(A):
    """Commutator non-normality ||A'A - AA'||_F / ||A||_F^2 (paper Eq. 58; DSA.stats).

    ~0 for a normal operator, where the eigenvalue (Wasserstein) metric is a sufficient summary
    and PAVF reduces to it; larger values flag transient structure only PAVF sees (SI F.4.5).
    """
    A = np.asarray(A, dtype=float)
    norm = np.linalg.norm(A) ** 2
    return float(np.linalg.norm(A.T @ A - A @ A.T) / norm) if norm > 0 else 0.0


def operator_distance(A1, A2, metric='wasserstein', n_restarts=5, seed=None):
    """DSA distance between two fitted operators with the given metric (DSA_METRICS)."""
    if metric == 'wasserstein':
        return wasserstein_eig_distance(A1, A2)
    if metric == 'pavf':
        return procrustes_vector_field_distance(A1, A2, n_restarts=n_restarts, seed=seed)[0]
    raise ValueError('Unknown DSA metric {!r}; expected one of {}.'.format(metric, DSA_METRICS))


def dsa_distance(X, Y, n_delays=10, delay=1, rank=10, trials=None, steps_ahead=1, lamb=1e-8,
                 metric='wasserstein', n_restarts=5, seed=None):
    """Dynamical Similarity Analysis distance between two systems' delay-embedded dynamics.

    Fits a within-trial HAVOK DMD operator to each system (havok_dmd; `trials` = per-trial row
    counts shared by X and Y) and compares the operators (operator_distance): by default the
    2-Wasserstein distance between their eigenvalues (Ostrow et al. 2026), or PAVF
    (metric='pavf', Ostrow et al. 2023).  Lower distance = more similar dynamics; X and Y need
    comparable dynamics, not a shared state space.  n_delays / rank are one value for both
    systems or an (x, y) pair (the paper tunes them per system).  Returns a dict: 'distance',
    'metric', 'model_x', 'model_y' (the havok_dmd fits).
    """
    (dx, dy), (rx, ry) = _pair(n_delays), _pair(rank)
    model_x = havok_dmd(X, dx, delay, rx, trials, steps_ahead, lamb)
    model_y = havok_dmd(Y, dy, delay, ry, trials, steps_ahead, lamb)
    return {'distance': operator_distance(model_x['A'], model_y['A'], metric, n_restarts, seed),
            'metric': metric, 'model_x': model_x, 'model_y': model_y}


def _pair(value):
    """(x, y) from one value shared by both systems or an explicit (x, y) pair."""
    return tuple(value) if isinstance(value, (list, tuple)) else (value, value)


# --------------------------------------------------------------------------------------
# Surrogates / null distributions
# --------------------------------------------------------------------------------------
def _trial_slices(n_rows, trials):
    """(start, stop) row ranges for concatenated trials of the given lengths; validates sum."""
    if sum(trials) != n_rows:
        raise ValueError('Trial lengths sum to {} but the data has {} rows.'.format(
            sum(trials), n_rows))
    return blocks_from_sizes(trials)


def time_shuffle(Y, rng, trials=None):
    """Randomly permute the time (row) order of Y -- destroys all temporal structure.

    The most aggressive null: it breaks both Y's autocorrelation and its alignment to X, so
    any similarity metric collapses to its floor.  Useful as a sanity check that the metric
    reads ~0 on unrelated data; the temporally-structured nulls (circular_shift,
    phase_randomize) are the more honest comparison.  `trials` is ignored (kept for a uniform
    surrogate signature).
    """
    Y = np.asarray(Y, dtype=float)
    return Y[rng.permutation(Y.shape[0])]


def circular_shift(Y, rng, trials=None, min_shift=1):
    """Circularly shift Y in time by a random offset -- preserves each channel's autocorrelation.

    Rolling Y relative to X keeps Y's own temporal structure (autocorrelation, spectra,
    within-Y cross-correlations) intact while destroying its timepoint alignment to X, so the
    null captures "two signals with this much temporal smoothness, but unrelated".  This is
    the recommended default null for continuous neural/behaviour traces.  With `trials`
    (per-trial row counts) each trial is shifted independently, so the shift never mixes
    across trial boundaries.
    """
    Y = np.asarray(Y, dtype=float)
    if trials is None:
        s = rng.randint(min_shift, max(min_shift + 1, Y.shape[0]))
        return np.roll(Y, s, axis=0)
    out = np.empty_like(Y)
    for a, b in _trial_slices(Y.shape[0], trials):
        n = b - a
        s = rng.randint(min_shift, max(min_shift + 1, n)) if n > 1 else 0
        out[a:b] = np.roll(Y[a:b], s, axis=0)
    return out


def phase_randomize(Y, rng, trials=None, independent=True):
    """Phase-randomized surrogate: keep each channel's power spectrum, randomize its phases.

    FFT each channel and rotate its phases by random amounts (with DC / Nyquist kept real so
    the inverse transform is real), then invert.  By construction the surrogate has the same
    power spectrum -- hence the same autocorrelation -- as the original channel, but no phase
    relationship to X.  With independent=True (default) each channel is given independent
    random phases (the classic univariate spectrum-preserving surrogate -- scrambles both the
    coupling to X and Y's internal cross-structure); independent=False rotates every channel
    by the *same* random phase (Prichard & Theiler 1994), which additionally preserves Y's
    cross-spectrum / inter-channel covariance and only destroys the coupling to X.  For DSA
    prefer the independent form: the multivariate one preserves Y's dynamics almost entirely
    (the operator is set by the cross-spectrum), making it a weak null for a dynamics metric.
    `trials` is ignored (the spectrum is defined over the whole record).
    """
    Y = np.asarray(Y, dtype=float)
    T = Y.shape[0]
    fft = np.fft.rfft(Y, axis=0)
    n_freq = fft.shape[0]

    def _phases():
        ph = rng.uniform(0, 2 * np.pi, size=n_freq)
        ph[0] = 0.0                                   # DC stays real
        if T % 2 == 0:
            ph[-1] = 0.0                              # Nyquist stays real
        return ph

    if independent:
        # rotate each channel's original spectrum by its own random phase (keeps |FFT| per
        # channel, i.e. the per-channel power spectrum; destroys the cross-structure)
        rot = np.stack([np.exp(1j * _phases()) for _ in range(Y.shape[1])], axis=1)
        new = fft * rot
    else:
        # one shared rotation applied to the original spectra -> preserves the cross-spectrum
        new = fft * np.exp(1j * _phases())[:, None]
    return np.fft.irfft(new, n=T, axis=0)


def trial_shuffle(Y, rng, trials=None):
    """Permute whole trials of Y -- breaks the trial-to-trial correspondence with X.

    Requires `trials` (per-trial row counts).  Reorders Y's trial blocks so trial i of Y is
    paired with a different trial of X, preserving each trial's internal structure while
    destroying the across-trial pairing.  The natural null for a trialized design: it holds
    the within-trial dynamics fixed and asks whether the *matching* of neural and behavioural
    trials carries the similarity.  Falls back to a whole-record time_shuffle-free identity
    when there is only one trial (nothing to permute) -- the caller should prefer another
    surrogate then.
    """
    Y = np.asarray(Y, dtype=float)
    if not trials:
        raise ValueError("trial_shuffle needs per-trial row counts ('trials'); none given.")
    slices = _trial_slices(Y.shape[0], trials)
    if len(slices) < 2:
        return Y.copy()
    order = rng.permutation(len(slices))
    return np.vstack([Y[slices[i][0]:slices[i][1]] for i in order])


SURROGATES = {
    'time_shuffle': time_shuffle,
    'circular_shift': circular_shift,
    'phase_randomize': phase_randomize,
    'trial_shuffle': trial_shuffle,
}


def effect_size(observed, null_values, higher_is_more_similar=True):
    """Summarize an observed similarity against its null distribution as an effect size.

    Reports the standardized distance from the null (the headline effect size, in null SDs),
    a robust variant (median / MAD), the empirical percentile of the observed value within
    the null, and a permutation p-value -- all oriented by `higher_is_more_similar` (True for
    R2 / correlation, False for the DSA distance).  The p-value uses the (n_null + 1)
    correction so it can never be exactly 0.  Returns a dict; effect sizes are NaN when the
    null has zero spread.
    """
    null = np.asarray(null_values, dtype=float)
    null = null[np.isfinite(null)]
    n = null.size
    if n == 0:
        return {'z': np.nan, 'robust_z': np.nan, 'percentile': np.nan, 'p_value': np.nan,
                'null_mean': np.nan, 'null_std': np.nan, 'null_median': np.nan, 'n_null': 0,
                'higher_is_more_similar': bool(higher_is_more_similar)}
    mean, std = float(np.mean(null)), float(np.std(null))
    median = float(np.median(null))
    mad = float(np.median(np.abs(null - median))) * 1.4826
    z = (observed - mean) / std if std > 0 else np.nan
    rz = (observed - median) / mad if mad > 0 else np.nan
    percentile = float(np.mean(null <= observed) * 100.0)
    if higher_is_more_similar:
        p = (1 + int(np.sum(null >= observed))) / (n + 1)
    else:
        z = -z if np.isfinite(z) else z         # orient so positive z = more similar
        rz = -rz if np.isfinite(rz) else rz
        p = (1 + int(np.sum(null <= observed))) / (n + 1)
    return {'z': float(z) if np.isfinite(z) else np.nan,
            'robust_z': float(rz) if np.isfinite(rz) else np.nan,
            'percentile': percentile, 'p_value': float(p),
            'null_mean': mean, 'null_std': std, 'null_median': median, 'n_null': int(n),
            'higher_is_more_similar': bool(higher_is_more_similar)}
