#!python3
# -*- coding: utf-8 -*-
"""
Population-dynamics kernels: rotational (jPCA) and linear dynamics fits and the tangling metric.

Array-only numerics (numpy) for the analyses of Suresh, Goodman, Okorokova, Kaufman,
Hatsopoulos & Bensmaia 2020, "Neural population dynamics in motor cortex are different for
reach and grasp" (eLife 9:e58848), applied to condition-averaged trajectories X of shape
(n_conditions, n_times, n_channels):

  * preprocessing as in Churchland et al. 2012 (Nature 487:51, jPCA): soft normalization of
    each channel by its range plus a constant (soft_normalize), subtraction of the
    cross-condition mean (subtract_condition_mean) and PCA over conditions x times
    (fit_pca / project);
  * the linear dynamical system dx/dt = x M fit by least squares (fit_linear_dynamics), either
    unconstrained or constrained to be skew-symmetric (purely rotational), scored by the
    fraction of variance of dx/dt it explains (fve -- the paper's eq. 1) and cross-validated
    ACROSS conditions (condition_folds / dynamics_cv: M is fit on the training conditions'
    transitions and scored on the held-out conditions');
  * jPCA (jpca, jpca_planes): the planes spanned by the skew-symmetric M's eigenvector pairs,
    ordered by rotation speed, each oriented so the flow rotates counter-clockwise and jPC1
    lies along the largest spread of the initial states -- the conventions of Churchland et
    al. 2012 and its Python port (https://github.com/bantin/jPCA);
  * tangling Q (tangling, tangling_by_dimension; Russo et al. 2018, Neuron 97:953): for every
    state, the maximum over all states of ||dx_t - dx_t'||^2 / (||x_t - x_t'||^2 + eps), with
    eps = 0.1 x the total variance of the states, across subspace dimensionalities.

Derivatives are forward differences / dt paired with the earlier state (the jPCA code's
convention; states_and_derivatives), taken within each condition so no difference spans two
conditions, and are in units of 1/s (M's eigenvalues are angular frequencies, rad/s).  These
operate only on arrays (no prehension model / file IO), mirroring tools.space_similarity; the
prehension-specific assembly (trial alignment, condition averaging, kinematics), file output
and plotting live in analysis.neural_dynamics.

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
import numpy as np

SOFT_NORM = 5.0          # Hz added to each unit's range (the jPCA soft normalization)
TANGLING_ALPHA = 0.1     # tangling eps = TANGLING_ALPHA x total state variance (Russo et al. 2018)


# --------------------------------------------------------------------------------------
# Input validation / condition averaging
# --------------------------------------------------------------------------------------
def validate_trajectories(X, name='X', min_conditions=1, min_times=3):
    """Return X as a finite float (n_conditions, n_times, n_channels) array or raise.

    A non-3-D array, fewer than `min_conditions` conditions or `min_times` time bins, no
    channels, or any non-finite entry raise a ValueError naming `name`.
    """
    X = np.asarray(X, dtype=float)
    if X.ndim != 3:
        raise ValueError('{} must be 3-D (n_conditions, n_times, n_channels); got shape '
                         '{}.'.format(name, X.shape))
    if X.shape[0] < min_conditions:
        raise ValueError('{} has {} condition(s); at least {} needed.'.format(
            name, X.shape[0], min_conditions))
    if X.shape[1] < min_times:
        raise ValueError('{} has {} time bin(s); at least {} needed.'.format(
            name, X.shape[1], min_times))
    if X.shape[2] < 1:
        raise ValueError('{} has no channels.'.format(name))
    if not np.all(np.isfinite(X)):
        raise ValueError('{} contains {} non-finite value(s).'.format(
            name, int(np.sum(~np.isfinite(X)))))
    return X


def condition_average(trials, labels, min_trials=1):
    """Average single trials (n_trials, n_times, n_channels) within each condition label.

    Conditions (sorted unique `labels`) with fewer than `min_trials` trials are dropped.
    Returns (conditions (C,), averages (C, n_times, n_channels), counts (C,)); C may be 0.
    """
    trials = np.asarray(trials, dtype=float)
    labels = np.asarray(labels)
    conditions, averages, counts = [], [], []
    for c in np.unique(labels):
        idx = np.flatnonzero(labels == c)
        if idx.size >= min_trials:
            conditions.append(c)
            averages.append(trials[idx].mean(axis=0))
            counts.append(idx.size)
    shape = (0,) + trials.shape[1:]
    return (np.array(conditions), np.array(averages) if averages else np.zeros(shape),
            np.array(counts, dtype=int))


# --------------------------------------------------------------------------------------
# Preprocessing (Churchland et al. 2012)
# --------------------------------------------------------------------------------------
def soft_normalize(X, soft_norm=SOFT_NORM):
    """Divide each channel of X (C, T, N) by its range over conditions x times + soft_norm.

    The jPCA soft normalization: a unit's response is scaled to ~unit range unless it is weak
    (range << soft_norm, e.g. 5 Hz), so low-rate units are not inflated.  soft_norm=0 is plain
    range normalization (used for the kinematics, whose channels have different units).
    Channels with a zero denominator are left unscaled.  Returns (X_normalized, factors (N,)).
    """
    X = validate_trajectories(X, min_times=1)
    factors = np.ptp(X.reshape(-1, X.shape[2]), axis=0) + float(soft_norm)
    factors[factors <= 0] = 1.0
    return X / factors, factors


def subtract_condition_mean(X):
    """Subtract the cross-condition mean trajectory (each time bin's mean over conditions)."""
    X = np.asarray(X, dtype=float)
    return X - X.mean(axis=0, keepdims=True)


def fit_pca(X, n_pcs):
    """PCA over all conditions x times of X (C, T, N), centred, via SVD.

    Returns {'basis': (N, k) orthonormal principal axes, 'mean': (N,), 'explained_variance_ratio':
    (k,)} with k = min(n_pcs, numerical rank) (at least 1).
    """
    flat = np.asarray(X, dtype=float).reshape(-1, X.shape[2])
    mean = flat.mean(axis=0)
    _, svals, Vt = np.linalg.svd(flat - mean, full_matrices=False)
    tol = (svals.max() * max(flat.shape) * np.finfo(float).eps) if svals.size else 0.0
    rank = int(np.sum(svals > tol))
    k = int(max(1, min(int(n_pcs), rank)))
    total = float(np.sum(svals ** 2))
    evr = svals[:k] ** 2 / total if total > 0 else np.zeros(k)
    return {'basis': Vt[:k].T, 'mean': mean, 'explained_variance_ratio': evr}


def project(X, pca):
    """Project X (..., N) onto a fit_pca basis -> (..., k)."""
    return (np.asarray(X, dtype=float) - pca['mean']) @ pca['basis']


# --------------------------------------------------------------------------------------
# Linear / rotational dynamics
# --------------------------------------------------------------------------------------
def states_and_derivatives(X, dt, conditions=None):
    """(states, derivatives) of trajectories X (C, T, k), each (C' * (T - 1), k).

    Forward differences / dt within each condition, paired with the earlier state (the jPCA
    convention), conditions stacked in order; `conditions` (indices) selects a subset.
    """
    X = np.asarray(X, dtype=float)
    if conditions is not None:
        X = X[np.asarray(conditions, dtype=int)]
    k = X.shape[2]
    dX = np.diff(X, axis=1) / float(dt)
    return X[:, :-1].reshape(-1, k), dX.reshape(-1, k)


def fit_linear_dynamics(states, derivatives, skew=False):
    """Least-squares M of dx/dt = x M (rows are samples; no intercept, as in jPCA).

    Unconstrained: M = argmin ||dX - X M||_F (np.linalg.lstsq).  skew=True constrains M to be
    skew-symmetric (M' = -M: a purely rotational flow, eigenvalues +/- i omega) and solves the
    same least squares in closed form over its n(n-1)/2 free parameters (M = sum_ij m_ij
    (E_ij - E_ji), i < j; vec(X M) is linear in m), as the jPCA skew-symmetric regression.
    Returns M (k, k).
    """
    X = np.asarray(states, dtype=float)
    dX = np.asarray(derivatives, dtype=float)
    n = X.shape[1]
    if not skew:
        return np.linalg.lstsq(X, dX, rcond=None)[0]
    M = np.zeros((n, n))
    if n < 2:
        return M
    iu, ju = np.triu_indices(n, k=1)
    design = np.empty((dX.size, iu.size))
    for p, (i, j) in enumerate(zip(iu, ju)):
        G = np.zeros_like(dX)               # X @ (E_ij - E_ji)
        G[:, j] = X[:, i]
        G[:, i] = -X[:, j]
        design[:, p] = G.ravel()
    m = np.linalg.lstsq(design, dX.ravel(), rcond=None)[0]
    M[iu, ju] = m
    M[ju, iu] = -m
    return M


def fve(states, derivatives, M):
    """Fraction of variance of dx/dt explained by x M (the paper's eq. 1).

    FVE = 1 - ||dX - X M||_F^2 / ||dX - <dX>||_F^2, with <dX> the mean of dX over samples
    (not dimensions).  NaN when dX has no variance.
    """
    dX = np.asarray(derivatives, dtype=float)
    resid = dX - np.asarray(states, dtype=float) @ M
    denom = float(np.sum((dX - dX.mean(axis=0)) ** 2))
    return 1.0 - float(np.sum(resid ** 2)) / denom if denom > 0 else np.nan


def condition_folds(n_conditions, n_folds=5, seed=None):
    """Test-condition index arrays of a k-fold split ACROSS conditions.

    The conditions are shuffled (RandomState(seed)) and split into min(n_folds, n_conditions)
    folds (at least 2), so with few conditions this is leave-one-condition-out.  Every fold
    keeps at least one training condition.
    """
    if n_conditions < 2:
        raise ValueError('Cross-validation across conditions needs >= 2 conditions; got '
                         '{}.'.format(n_conditions))
    k = int(np.clip(n_folds, 2, n_conditions))
    order = np.random.RandomState(seed).permutation(n_conditions)
    return [np.sort(f) for f in np.array_split(order, k)]


def dynamics_cv(Z, dt, n_folds=5, seed=None):
    """Cross-validated FVE of the rotational and the unconstrained linear fits, across conditions.

    Z (C, T, k) are the (preprocessed) state trajectories.  For every fold (condition_folds) M
    is fit on the training conditions' transitions and the FVE is computed on the held-out
    conditions' transitions (its own <dX>).  Returns {'folds': [test indices, ...],
    'cv_fve_skew': (n_folds,), 'cv_fve_linear': (n_folds,)}.
    """
    Z = np.asarray(Z, dtype=float)
    folds = condition_folds(Z.shape[0], n_folds, seed)
    out = {'folds': folds, 'cv_fve_skew': [], 'cv_fve_linear': []}
    for test in folds:
        train = np.setdiff1d(np.arange(Z.shape[0]), test)
        X_tr, dX_tr = states_and_derivatives(Z, dt, train)
        X_te, dX_te = states_and_derivatives(Z, dt, test)
        for key, skew in (('cv_fve_skew', True), ('cv_fve_linear', False)):
            out[key].append(fve(X_te, dX_te, fit_linear_dynamics(X_tr, dX_tr, skew)))
    out['cv_fve_skew'] = np.array(out['cv_fve_skew'])
    out['cv_fve_linear'] = np.array(out['cv_fve_linear'])
    return out


# --------------------------------------------------------------------------------------
# jPCA
# --------------------------------------------------------------------------------------
def jpca_planes(M_skew, initial_states=None, n_planes=None):
    """Orthonormal jPCA planes (in the state coordinates) of a skew-symmetric M.

    With the row convention dx = x M the flow is x_dot = A x, A = M'.  A's eigenvalues come in
    pairs +/- i omega; they are ordered by omega (fastest rotation first) and each pair's
    eigenvector v = a + i b spans a plane (b, a) -- Gram-Schmidt orthonormalized, keeping its
    handedness -- in which the flow rotates; the second axis is flipped if needed so the
    rotation within the plane is counter-clockwise.  When `initial_states` (C, k) are given,
    each plane is then rotated (a proper rotation, so the direction of rotation is kept) to
    put jPC1 along the largest spread of the initial states projected onto it, with the sign
    making the largest projection positive -- Churchland et al. 2012's orientation.
    Returns (planes (k, 2 * n_planes) with columns jPC1, jPC2, jPC3, ..., frequencies (n_planes,)
    in Hz = omega / 2 pi).
    """
    A = np.asarray(M_skew, dtype=float).T
    vals, vecs = np.linalg.eig(A)
    tol = 1e-12 * max(1.0, float(np.max(np.abs(vals)))) if vals.size else 0.0
    positive = np.flatnonzero(vals.imag > tol)
    order = positive[np.argsort(-vals.imag[positive])]
    if n_planes is not None:
        order = order[:int(n_planes)]
    planes, freqs = [], []
    for idx in order:
        a, b = vecs[:, idx].real, vecs[:, idx].imag
        u1 = b / np.linalg.norm(b)
        u2 = a - (a @ u1) * u1
        u2 = u2 / np.linalg.norm(u2)
        U = np.column_stack([u1, u2])
        if (U.T @ A @ U)[1, 0] < 0:          # x2_dot = +omega x1 -> counter-clockwise
            U[:, 1] = -U[:, 1]
        if initial_states is not None and np.asarray(initial_states).shape[0] > 1:
            P = np.asarray(initial_states, dtype=float) @ U
            evals, evecs = np.linalg.eigh(np.cov(P, rowvar=False))
            d = evecs[:, np.argmax(evals)]
            proj = P @ d
            if np.max(proj) < -np.min(proj):
                d = -d
            U = U @ np.array([[d[0], -d[1]], [d[1], d[0]]])
        planes.append(U)
        freqs.append(float(vals[idx].imag) / (2 * np.pi))
    k = A.shape[0]
    return (np.hstack(planes) if planes else np.zeros((k, 0))), np.array(freqs)


def jpca(X, dt, n_pcs=10, soft_norm=SOFT_NORM, subtract_cc_mean=True, n_folds=5, seed=None,
         n_planes=None):
    """jPCA + unconstrained linear dynamics of condition-averaged trajectories X (C, T, N).

    The Suresh et al. 2020 / Churchland et al. 2012 pipeline over the analysis window X: soft
    normalization (soft_norm; None skips it), cross-condition mean subtraction
    (subtract_cc_mean), PCA to n_pcs over conditions x times, then the skew-symmetric
    (rotational) and the unconstrained least-squares dynamics dx/dt = x M on the PC
    trajectories, each scored by its in-sample FVE and its FVE cross-validated across
    conditions (dynamics_cv; the preprocessing / PCA are unsupervised and use every
    condition, only M is cross-validated).  The jPCA planes of the rotational M (jpca_planes,
    oriented by each condition's first state) and the trajectories projected onto them are
    returned too, with each plane's rotation frequency and share of the PC variance.

    Returns a dict: 'pca' (fit_pca), 'norm_factors' (N,), 'scores' (C, T, k), 'M_skew',
    'M_linear' (k, k), 'fve_skew', 'fve_linear' (in-sample), 'cv' (dynamics_cv), 'planes'
    (k, 2p), 'plane_frequency_hz' (p,), 'plane_variance' (p,), 'projection' (C, T, 2p).
    """
    X = validate_trajectories(X, min_conditions=2)
    if soft_norm is None:
        Xn, factors = X, np.ones(X.shape[2])
    else:
        Xn, factors = soft_normalize(X, soft_norm)
    if subtract_cc_mean:
        Xn = subtract_condition_mean(Xn)
    pca = fit_pca(Xn, n_pcs)
    Z = project(Xn, pca)
    S, dS = states_and_derivatives(Z, dt)
    M_skew = fit_linear_dynamics(S, dS, skew=True)
    M_linear = fit_linear_dynamics(S, dS, skew=False)
    planes, freqs = jpca_planes(M_skew, Z[:, 0], n_planes)
    projection = Z @ planes
    k = Z.shape[2]
    total = float(np.sum(np.var(Z.reshape(-1, k), axis=0)))
    plane_var = np.array([
        float(np.sum(np.var(projection[..., 2 * i:2 * i + 2].reshape(-1, 2), axis=0))) / total
        if total > 0 else np.nan for i in range(freqs.size)])
    return {'pca': pca, 'norm_factors': factors, 'scores': Z, 'M_skew': M_skew,
            'M_linear': M_linear, 'fve_skew': fve(S, dS, M_skew),
            'fve_linear': fve(S, dS, M_linear), 'cv': dynamics_cv(Z, dt, n_folds, seed),
            'planes': planes, 'plane_frequency_hz': freqs, 'plane_variance': plane_var,
            'projection': projection}


# --------------------------------------------------------------------------------------
# Tangling (Russo et al. 2018)
# --------------------------------------------------------------------------------------
def _squared_distances(A):
    """Pairwise squared Euclidean distances between the rows of A (n, k) -> (n, n)."""
    sq = np.sum(A ** 2, axis=1)
    return np.clip(sq[:, None] + sq[None, :] - 2.0 * A @ A.T, 0.0, None)


def tangling(X, dt, alpha=TANGLING_ALPHA, epsilon=None):
    """Tangling Q of every state of trajectories X (C, T, k) -> (Q (C, T - 1), epsilon).

    Q(t) = max_t' ||x_dot_t - x_dot_t'||^2 / (||x_t - x_t'||^2 + eps) over all states t' of
    all conditions (Russo et al. 2018; Suresh et al. 2020 eq. 2), derivatives from
    states_and_derivatives.  eps defaults to alpha x the total variance of the states (the sum
    of the per-dimension variances), which makes Q invariant to the overall scale of X, so
    neural and kinematic Q are directly comparable.  Low Q = consistent with a smooth
    autonomous flow; high Q = similar states with different derivatives (input-driven).
    """
    X = validate_trajectories(X, min_times=2)
    C, T, _ = X.shape
    S, dS = states_and_derivatives(X, dt)
    if epsilon is None:
        epsilon = float(alpha) * float(np.sum(np.var(S, axis=0)))
    epsilon = max(float(epsilon), np.finfo(float).tiny)
    Q = np.max(_squared_distances(dS) / (_squared_distances(S) + epsilon), axis=1)
    return Q.reshape(C, T - 1), epsilon


def tangling_by_dimension(X, dt, dims, soft_norm=0.0, alpha=TANGLING_ALPHA):
    """Tangling Q in the top-d principal subspace of X (C, T, N), for each d in `dims`.

    X is normalized per channel (soft_normalize with `soft_norm`: ~5 Hz for firing rates, 0 --
    plain range normalization -- for kinematics with mixed units; None skips it), NOT
    cross-condition-mean subtracted (the paper's tangling preprocessing), PCA'd over
    conditions x times, and Q computed on the leading d PCs (tangling).  `dims` are clipped to
    the PCA rank and de-duplicated.  Returns {'dims': (n_d,), 'Q': (n_d, C, T - 1),
    'epsilon': (n_d,), 'explained_variance_ratio': (k,)}.
    """
    X = validate_trajectories(X, min_times=2)
    Xn = X if soft_norm is None else soft_normalize(X, soft_norm)[0]
    pca = fit_pca(Xn, max(int(d) for d in dims))
    Z = project(Xn, pca)
    k = Z.shape[2]
    use = sorted({int(min(max(int(d), 1), k)) for d in dims})
    Qs, eps = [], []
    for d in use:
        Q, e = tangling(Z[..., :d], dt, alpha)
        Qs.append(Q)
        eps.append(e)
    return {'dims': np.array(use), 'Q': np.array(Qs), 'epsilon': np.array(eps),
            'explained_variance_ratio': pca['explained_variance_ratio']}
