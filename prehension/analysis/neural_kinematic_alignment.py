#!python3
# -*- coding: utf-8 -*-
"""
Neural <-> kinematic/dynamic space alignment: how much structure the neural population shares
with several biomechanical descriptions of the same movement, per session.

For a session this assembles a continuous, shared-bin design across the trials -- every unit's
binned, smoothed firing rate as the neural space X (T, N), and one or more behavioural blocks
resampled onto the same bins as the behavioural space Y (T, M) -- and quantifies the shared
structure with three complementary methods through a single entry point:

    compare_spaces(X, Y, method="rrr", ...) -> dict

  * "rrr"  reduced-rank regression: cross-validated R2 as a function of rank, the selected
           rank, per-target R2, and the B = A @ C factorization, run in BOTH directions
           (X->Y and Y->X) with the asymmetry reported explicitly;
  * "cca"  canonical correlation analysis: canonical correlations, the number of significant
           components, weights and loadings, and a cross-validated (held-out) version, with
           ridge regularization for the N >> M / N ~ T regime;
  * "dsa"  Dynamical Similarity Analysis (Ostrow et al. 2023, 2026): per-trial delay embedding
           -> HAVOK DMD operator per system (fit within trials) -> 2-Wasserstein distance
           between the operators' eigenvalues (default) or Procrustes over vector fields, as in
           the ``DSA`` package, with AIC tuning of the embedding / rank and a trial-dynamics
           figure (data vs operator rollout, average or individual trials).

Every method returns the same schema -- a scalar headline 'similarity', a 'diagnostics' dict,
the fitted 'fit' objects, and a 'null' field (a surrogate null distribution with an effect
size, since all three metrics read comfortably non-zero on unrelated data, so the null is the
actual result).  The numerical kernels live in tools.space_similarity; this module is the
prehension-specific assembly, the three named comparisons, the file output and the plotting,
mirroring analysis.encoding.

Results are written per session to ``space_similarity/`` (a compact, human-readable JSON with
the headline / diagnostics / null summary, plus a companion .npz holding the heavy arrays --
fitted operators, per-target R2, loadings and the raw null values -- for inspection), in the
same style as ``encoding/``.  When the outputs are already present and --overwrite was not
given, the plotting reads straight from them instead of recomputing.

The three comparisons (thin configs over the same machinery; see COMPARISONS):
  A. neural activity  vs  joint angles
  B. neural activity  vs  joint angles + per-segment forces
  C. neural activity  vs  joint angles + joint torques
For B and C the behavioural space Y concatenates blocks with different units and very
different variances.  This is handled explicitly: per-block standardization by default, an
option to whiten each block and/or weight blocks (block_weights='equal' -> 1/sqrt(channels))
so a wide block (e.g. 30 position channels) does not swamp a narrow one (e.g. 3 force
channels), and a block-wise variance-explained breakdown (RRR per-block R2 / CCA per-block
loadings) so you can see whether the neural space tracks kinematics, dynamics, or both.
Block structure changes the interpretation of every headline number -- see compare_spaces.


================================  PARAMETER RECOMMENDATIONS  ================================

These matter more than the defaults suggest; the defaults below are conservative starting
points for T ~ 1e3-1e4 bins (a session of trials at 1/fps) and N ~ 50-300 units.  A companion
write-up is in documentation/neural_kinematic_alignment.md.

Shared preprocessing (matters a lot):
  * Bin width: the session kinematic/video period 1/fps (as in encoding/decoding).  Wider bins
    -> fewer, less autocorrelated samples; narrower -> more samples but heavier smoothing
    dependence.  This is the single biggest lever on every method's numbers.
  * n_pcs (reduce X to its top PCs before RRR/CCA): STRONGLY recommended for CCA when N
    approaches T.  20-40 neural PCs usually retain the population structure while removing the
    directions that let CCA overfit.  For RRR it matters less (the rank constraint already
    regularizes).  DSA ignores it and n_pcs_y in the script (its own --dsa_n_pcs /
    --dsa_n_pcs_y, off by default).

RRR (reduced-rank regression):
  * Rank range: scan 1..min(N, M).  The selected rank is where held-out R2 plateaus; report
    the whole curve, not just the argmax (the plateau location is the interpretable quantity).
    Rank barely matters past the plateau -- extra ranks neither help nor hurt much with ridge.
  * Regularization alpha: matters a lot when T is small relative to N.  Start at alpha=1.0 on
    standardized inputs; increase (10-100) if the rank-1 held-out R2 is already negative
    (overfitting) and decrease (1e-2) if even full rank underfits.  Choose it by the held-out
    R2, never in-sample.
  * CV folds: 5 is fine; use fold splits that respect trials (whole trials held out) when
    trials are strongly autocorrelated -- otherwise adjacent bins leak across folds and inflate
    R2.  Fold count barely matters (5 vs 10).
  * T small relative to N: raise alpha, cap the rank scan (e.g. 1..20), and/or pre-reduce X
    with n_pcs.  With T < ~5N, trust the rank-1/2 numbers and the null far more than full rank.

CCA (canonical correlation analysis):
  * Ridge (alpha_x, alpha_y): the parameter that matters most.  Unregularized CCA with N ~ T
    reports canonical correlations near 1 that are pure overfitting.  Use alpha_x ~ 1e-1 to 1e1
    (times the mean covariance eigenvalue scale of standardized data); the honest check is that
    the CROSS-VALIDATED correlations stay high, not the in-sample ones.
  * Number of components: read it off the cross-validated correlations + n_significant (a
    permutation threshold on held-out folds), not the in-sample spectrum.  Typically only the
    first 1-3 components survive cross-validation for neural<->behaviour.
  * Overfitting failure mode when N ~ T: in-sample correlations ~ 1, cross-validated ~ 0.  Guard
    with ridge AND n_pcs AND the cross-validated numbers; if cv corr collapses while in-sample
    is high, you do not have enough data.
  * Sample size: as a rule of thumb you want T >> N + M (ideally T > ~5-10 x (N + M) after
    pre-reduction) for stable canonical correlations; below that, ridge + n_pcs are mandatory
    and only the leading component is trustworthy.

DSA (dynamical similarity analysis; Ostrow et al. 2026 and the DSA package):
  * Delay-embedding dimension (n_delays) and rank: the parameters DSA is MOST sensitive to.
    Pass several values of either (lists) and each space's pair is tuned on held-out trials at
    the AIC minimum among the combinations whose mean ResDMD residual has not jumped (> 10x the
    grid's smallest: noise modes in the operator) -- the paper's AIC + ResDMD selection; the
    AIC / MASE / residual grids are saved in the diagnostics.  The paper used
    10-16 delays with ranks 18-38 (neural, 10 PCs) / 8-28 (kinematics) at 10 ms bins; rank must
    not exceed n_delays * channels.  Report the range, not a single (n_delays, rank).
  * Metric: 'wasserstein' (default) compares the operators' eigenvalues -- timescales and
    frequencies, invariant to any change of basis, cheap and deterministic; 'pavf' (Procrustes
    over vector fields) also sees non-normal / transient structure.  The saved nonnormality_x/y
    say whether that matters (near 0 -> the two agree).
  * steps_ahead (prediction horizon): 1 compares the fastest dynamics; larger horizons weight
    slower timescales (the paper's multi-timescale DSA).
  * Preprocessing: by default DSA runs on every (normalized) unit and every (block-
    standardized) behavioural channel, without PCA of either space -- the HAVOK SVD already
    reduces each delay embedding to `rank` dimensions.  The paper soft-normalized units
    (soft_norm ~ 5) and reduced them to ~10 PCs first; the script's --dsa_n_pcs does that, and
    --dsa_n_pcs_y reduces Y (cheaper SVDs, but low-variance dynamics are dropped before the
    fit).  The shared --n_pcs / --n_pcs_y apply to RRR/CCA only.
  * Data per condition: the operator is fit on within-trial transitions only (each trial is
    embedded on its own), so each trial needs more bins than (n_delays - 1) * delay + 1.
  * Note: unlike RRR/CCA, DSA compares DYNAMICS, so a time-shift of Y barely changes it, and
    the operator pools the within-trial transitions -- so circular_shift and trial_shuffle leave
    it essentially unchanged (uninformative).  Use phase_randomize (independent phases) or
    time_shuffle as the DSA null.

Nulls (the actual result):
  * Prefer circular_shift (RRR/CCA) and phase_randomize (DSA) as the primary null -- both
    preserve each channel's autocorrelation/spectrum, so the null is "signals this smooth but
    unrelated", not "white noise".  time_shuffle is a floor check; trial_shuffle is the natural
    null for a trialized design (needs trial boundaries).
  * n_null: 200 for a stable z / percentile; 1000 for a publishable p-value.  Report the effect
    size (z against the null), not just the p-value.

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
import os
import warnings

import numpy as np
import scipy.ndimage

from .. import meta_session
from ..tools import io, plotting
from ..tools.logs import rs, ws
from ..tools.stats import run_pca
from ..tools import space_similarity as ss
from ..neural_processing.common.spikes import (
    FILTER_SIGMA, ALIGN_TIMEPOINT, fit_session_drift, drift_offset)
from ..neural_plotting.common.behaviour import get_timepoint
from ..neural_plotting.common.pooling import load_session_trials
from .encoding import (
    _load_predictor, _component_exists, _trial_period_windows, _suffix, _joint_group_suffix,
    JOINT_GROUPS, DEFAULT_JOINT_GROUP, PERIOD_ALL, PERIOD_ACTIVE_MOVEMENT, MOVEMENT_ONSET_KEYS)

SPACE_SIMILARITY_SUBDIR = 'space_similarity'

METHODS = ('rrr', 'cca', 'dsa')

# Behavioural signals a comparison block can be built from -- all reuse the encoding loaders
# (right-arm independent DOFs for the per-DOF ones: joint angles, velocities, torques).
ALIGNMENT_SIGNALS = ('joint_angles', 'joint_velocity', 'torques', 'digit_forces',
                     'segment_forces')

# The three named comparisons (A/B/C).  'signals' lists the behavioural blocks concatenated
# into Y, one block per signal (block structure drives the standardization / weighting and the
# per-block variance breakdown).  'period' is the trial sub-period each is evaluated on; all
# three default to the reach-grasp-retreat movement, matching the encoding models.
COMPARISONS = {
    'joint_angles': {
        'alias': 'A', 'signals': ('joint_angles',), 'period': PERIOD_ACTIVE_MOVEMENT,
        'label': 'neural vs joint angles'},
    'joint_angles_segment_forces': {
        'alias': 'B', 'signals': ('joint_angles', 'segment_forces'),
        'period': PERIOD_ACTIVE_MOVEMENT,
        'label': 'neural vs joint angles + segment forces'},
    'joint_angles_torques': {
        'alias': 'C', 'signals': ('joint_angles', 'torques'), 'period': PERIOD_ACTIVE_MOVEMENT,
        'label': 'neural vs joint angles + joint torques'},
}

# CLI alias -> comparison key (so 'A'/'B'/'C' can be passed as well as the descriptive names)
COMPARISON_ALIASES = {c['alias'].lower(): k for k, c in COMPARISONS.items()}

# Per-method primary null surrogate.  circular_shift preserves each channel's autocorrelation
# while destroying the timepoint alignment (right for the regression/correlation metrics);
# DSA compares dynamics, which a time shift barely perturbs, so it defaults to phase_randomize
# (same power spectrum, scrambled temporal structure).  Override with null=... in compare_spaces.
DEFAULT_NULL = {'rrr': 'circular_shift', 'cca': 'circular_shift', 'dsa': 'phase_randomize'}

# Trial-dynamics figure (_draw_dsa_dynamics): the PCs drawn per DSA space, how trials are shown
# and lined up in time, and the events a trial can be aligned to (their seconds-since-TTL times
# are saved per trial segment with every DSA result, so any of them can be chosen when plotting).
DYNAMICS_N_PCS = 3
DYNAMICS_N_NORM = 100                       # samples of normalized time (0..1) per trial
DYNAMICS_TRIALS = ('average', 'individual')
DYNAMICS_ALIGNMENTS = ('normalized', 'aligned')
MOVEMENT_ONSET = 'movement_onset'           # the earliest limb-movement onset (MOVEMENT_ONSET_KEYS)
DYNAMICS_EVENTS = (MOVEMENT_ONSET, 'first_grasp_start', 'release', 'hand_retreat_time')


# ======================================================================================
# Primary entry point
# ======================================================================================
def compare_spaces(X, Y, method='rrr', blocks=None, block_standardize=True, block_whiten=False,
                   block_weights=None, standardize_x=True, n_pcs=None, n_pcs_y=None,
                   soft_norm=None, null='auto', n_null=200, trials=None, seed=None, **kwargs):
    """Quantify the shared structure between neural activity X and behaviour Y.

    X is (T, N) neural activity (timepoints x channels); Y is (T, M) behavioural / biomechanical
    variables on the same T bins.  `method` dispatches to reduced-rank regression ('rrr'),
    canonical correlation analysis ('cca') or dynamical similarity analysis ('dsa').

    Block handling (matters for the interpretation): `blocks` is a list of per-block channel
    counts summing to M (e.g. [30, 3] for 30 position + 3 force channels); None treats Y as a
    single block.  With block_standardize (default True) each block is z-scored independently
    so blocks with different units/variances enter comparably; block_whiten additionally ZCA-
    whitens each block; block_weights scales blocks ('equal' -> 1/sqrt(channels), so a wide
    block does not swamp a narrow one).  standardize_x z-scores the neural columns; n_pcs first
    reduces X to its top n_pcs principal components (recommended for CCA/DSA when N approaches
    T).  soft_norm (a rate constant c, e.g. 5 Hz) divides each centred unit by (std + c) instead
    of z-scoring it (and z-scores the PCs when n_pcs is set) -- the soft normalization of the
    DSA motor-cortex analysis, which keeps low-rate units from being inflated to unit variance.
    These transforms change every headline number -- e.g. whitening a block makes its
    contribution scale with channel count, not variance.

    n_pcs_y reduces the (block-standardized) behavioural space Y to its top n_pcs_y principal
    components before the comparison.  Its main use is to make the number of behavioural
    predictors EQUAL across comparisons whose Y has different widths (e.g. joint angles alone vs
    joint angles + forces): set the same n_pcs_y (<= the smallest comparison's channel count) for
    all of them and every comparison enters with exactly n_pcs_y behavioural dimensions, so a
    difference in the headline is not just a difference in dimensionality.  It mixes the blocks,
    so the per-block variance breakdown is not meaningful when n_pcs_y is set.

    Null (the actual result): `null` selects the surrogate(s) that build the null distribution
    by recomputing the headline on a transformed Y with X fixed -- 'auto' (the method default,
    see DEFAULT_NULL), a name from tools.space_similarity.SURROGATES, a list of names, or 'all'.
    `n_null` draws per surrogate; `trials` (per-trial row counts) enables the trial-aware
    surrogates (trial_shuffle, per-trial circular_shift) and makes DSA fit its operators within
    trials.  The effect size (z against the null) is reported, not just a p-value.

    Method parameters are passed through **kwargs (see the module PARAMETER RECOMMENDATIONS):
      rrr: ranks, alpha (default 1.0), n_folds (5);
      cca: alpha_x, alpha_y (default 1.0 each), n_components, n_folds (5), n_perm (100);
      dsa: n_delays (10), rank (10) -- each a value or a list (lists -> per-space AIC tuning) --,
           delay (1), steps_ahead (1), lamb (1e-8), metric ('wasserstein' or 'pavf'),
           dsa_n_restarts (3; pavf only).

    Returns a dict with a consistent schema across methods:
      'method', 'metric', 'higher_is_more_similar', 'similarity' (scalar headline),
      'diagnostics' (method-specific), 'fit' (fitted arrays/objects), 'null' (the primary
      surrogate null + effect size), 'nulls' (every surrogate computed), 'extra_nulls' (nulls for
      any secondary headline -- for RRR the combined X<->Y mean ('symmetric') and the reverse Y->X
      ('y_to_x'); empty otherwise), and 'params'.
    """
    if method not in METHODS:
        raise ValueError('Unknown method {!r}; expected one of {}.'.format(method, METHODS))
    X, Y = ss.validate_pair(X, Y)

    block_ranges = _resolve_blocks(Y.shape[1], blocks)
    Xp = _preprocess_x(X, standardize_x, n_pcs, soft_norm)
    Yp = _preprocess_y(Y, block_ranges, block_standardize, block_whiten, block_weights)
    if n_pcs_y and n_pcs_y < Yp.shape[1]:
        # reduce Y to a fixed number of components (equalizes the behavioural predictor count
        # across comparisons); PCA mixes the blocks, so Y becomes a single block downstream
        Yp, _ = run_pca(Yp, n_pcs_y)
        block_ranges = [(0, Yp.shape[1])]

    if method == 'rrr':
        similarity, metric, higher, diagnostics, fit, headline, extra = _compare_rrr(
            Xp, Yp, block_ranges, seed=seed, **kwargs)
    elif method == 'cca':
        similarity, metric, higher, diagnostics, fit, headline, extra = _compare_cca(
            Xp, Yp, block_ranges, seed=seed, **kwargs)
    else:
        similarity, metric, higher, diagnostics, fit, headline, extra = _compare_dsa(
            Xp, Yp, trials=trials, seed=seed, **kwargs)

    nulls = _run_nulls(headline, Xp, Yp, method, null, n_null, trials, higher, seed,
                       observed=similarity)
    primary = DEFAULT_NULL[method] if null in ('auto', 'all', None) else (
        null[0] if isinstance(null, (list, tuple)) else null)
    primary = primary if primary in nulls else next(iter(nulls), None)

    # extra direction(s) -- e.g. RRR's reverse Y->X -- each get their own null the same way, so
    # both directions can be shown against their nulls (see _draw_null_grid)
    extra_nulls = {}
    for e in extra:
        e_nulls = _run_nulls(e['headline'], Xp, Yp, method, null, n_null, trials, e['higher'],
                             seed, observed=e['observed'])
        e_primary = primary if primary in e_nulls else next(iter(e_nulls), None)
        extra_nulls[e['label']] = {
            'observed': float(e['observed']), 'metric': e['metric'],
            'higher_is_more_similar': e['higher'], 'null': e_nulls.get(e_primary),
            'nulls': e_nulls}

    return {
        'method': method, 'metric': metric, 'higher_is_more_similar': higher,
        'similarity': float(similarity), 'diagnostics': diagnostics, 'fit': fit,
        'null': nulls.get(primary), 'nulls': nulls, 'extra_nulls': extra_nulls,
        'params': {'block_ranges': block_ranges, 'block_standardize': block_standardize,
                   'block_whiten': block_whiten, 'block_weights': block_weights,
                   'standardize_x': standardize_x, 'n_pcs': n_pcs, 'n_pcs_y': n_pcs_y,
                   'soft_norm': soft_norm,
                   'n_null': int(n_null), 'seed': seed, 'n_samples': int(Xp.shape[0]),
                   'n_neural': int(Xp.shape[1]), 'n_behaviour': int(Yp.shape[1]),
                   'method_kwargs': _jsonify(kwargs)},
    }


# --------------------------------------------------------------------------------------
# Preprocessing
# --------------------------------------------------------------------------------------
def _resolve_blocks(n_cols, blocks):
    """Validate the per-block channel counts against Y's width; None -> a single block."""
    if blocks is None:
        return [(0, n_cols)]
    if sum(blocks) != n_cols:
        raise ValueError('Block sizes {} sum to {} but Y has {} columns.'.format(
            list(blocks), sum(blocks), n_cols))
    return ss.blocks_from_sizes(blocks)


def _preprocess_x(X, standardize_x, n_pcs, soft_norm=None):
    """Normalize the neural columns and optionally reduce to the top n_pcs principal components.

    Default: z-score (run_pca z-scores internally).  With soft_norm = c, each centred unit is
    divided by (std + c) and, when reducing, the PCs of that are z-scored (as in the DSA
    motor-cortex preprocessing).
    """
    if soft_norm is not None:
        Xs = X - X.mean(axis=0)
        Xs = Xs / (Xs.std(axis=0) + float(soft_norm))
        if n_pcs and n_pcs < X.shape[1]:
            U, S, _ = np.linalg.svd(Xs, full_matrices=False)
            return _zscore(U[:, :n_pcs] * S[:n_pcs])
        return Xs
    if n_pcs and n_pcs < X.shape[1]:
        scores, _ = run_pca(X, n_pcs)          # run_pca z-scores internally
        return scores
    return _zscore(X) if standardize_x else X


def _zscore(X):
    """Z-score the columns of X (zero-variance columns left unscaled)."""
    mean, std = X.mean(axis=0), X.std(axis=0)
    std[std == 0] = 1.0
    return (X - mean) / std


def _preprocess_y(Y, block_ranges, standardize, whiten, weights):
    """Apply per-block standardization / whitening / weighting to the behavioural space Y."""
    if standardize:
        Y = ss.standardize_blocks(Y, block_ranges)
    if whiten:
        Y = ss.whiten_block(Y, block_ranges)
    if weights is not None:
        Y = ss.apply_block_weights(Y, block_ranges, weights)
    return Y


# --------------------------------------------------------------------------------------
# Per-method comparisons -- each returns (similarity, metric, higher, diagnostics, fit, headline)
# where headline(Xp, Yp_surrogate) recomputes just the scalar headline for the null.
# --------------------------------------------------------------------------------------
def _compare_rrr(X, Y, block_ranges, ranks=None, alpha=1.0, n_folds=5, seed=None):
    """Reduced-rank regression in both directions, with the asymmetry and per-block R2."""
    fwd = ss.rrr_cv(X, Y, ranks=ranks, alpha=alpha, n_folds=n_folds, seed=seed)   # X -> Y
    rev = ss.rrr_cv(Y, X, ranks=ranks, alpha=alpha, n_folds=n_folds, seed=seed)   # Y -> X
    r2_xy, r2_yx = fwd['cv_r2_selected'], rev['cv_r2_selected']

    block_r2 = [float(np.nanmean(fwd['per_target_r2'][a:b])) for a, b in block_ranges]
    diagnostics = {
        'cv_r2_x_to_y': r2_xy, 'cv_r2_y_to_x': r2_yx,
        'asymmetry': float(r2_xy - r2_yx),
        'asymmetry_ratio': float(r2_xy / r2_yx) if np.isfinite(r2_yx) and r2_yx != 0 else np.nan,
        'selected_rank_x_to_y': fwd['selected_rank'], 'selected_rank_y_to_x': rev['selected_rank'],
        'ranks': fwd['ranks'], 'cv_r2_curve_x_to_y': fwd['cv_r2'].tolist(),
        'cv_r2_curve_y_to_x': rev['cv_r2'].tolist(),
        'block_r2_x_to_y': block_r2, 'block_ranges': block_ranges,
        'direction_note': 'X->Y predicts behaviour from neural (decoding-like); '
                          'Y->X predicts neural from behaviour (encoding-like); '
                          'asymmetry = R2(X->Y) - R2(Y->X).'}
    fit = {'A_x_to_y': fwd['A'], 'C_x_to_y': fwd['C'], 'B_x_to_y': fwd['B'],
           'intercept_x_to_y': fwd['intercept'], 'per_target_r2_x_to_y': fwd['per_target_r2'],
           'A_y_to_x': rev['A'], 'C_y_to_x': rev['C'], 'B_y_to_x': rev['B']}

    selected_fwd, selected_rev = fwd['selected_rank'], rev['selected_rank']

    def headline(Xp, Yp):                     # X -> Y (decode behaviour from neural)
        return ss.rrr_cv(Xp, Yp, ranks=[selected_fwd], alpha=alpha, n_folds=n_folds,
                         seed=seed, return_fit=False)['cv_r2_selected']

    def headline_rev(Xp, Yp):                 # Y -> X (encode neural from behaviour; Y predicts X)
        return ss.rrr_cv(Yp, Xp, ranks=[selected_rev], alpha=alpha, n_folds=n_folds,
                         seed=seed, return_fit=False)['cv_r2_selected']

    def headline_sym(Xp, Yp):                 # X <-> Y (both directions, mean of the two R2s)
        return 0.5 * (headline(Xp, Yp) + headline_rev(Xp, Yp))

    # the combined X<->Y panel (symmetric mean) plus each single direction, each with its own null
    extra = [
        {'label': 'symmetric', 'headline': headline_sym, 'observed': 0.5 * (r2_xy + r2_yx),
         'metric': 'cv_r2', 'higher': True},
        {'label': 'y_to_x', 'headline': headline_rev, 'observed': r2_yx, 'metric': 'cv_r2',
         'higher': True}]
    return r2_xy, 'cv_r2', True, diagnostics, fit, headline, extra


def _compare_cca(X, Y, block_ranges, alpha_x=1.0, alpha_y=1.0, n_components=None, n_folds=5,
                 n_perm=100, seed=None):
    """Canonical correlation analysis: cross-validated correlations, significance, block loadings."""
    cv = ss.cca_cv(X, Y, alpha_x=alpha_x, alpha_y=alpha_y, n_components=n_components,
                   n_folds=n_folds, n_perm=n_perm, seed=seed)
    fit = cv['fit']
    headline_val = float(cv['cv_correlations'][0]) if cv['cv_correlations'].size else np.nan

    # per-block mean |loading| on the leading canonical variate -- which blocks the shared
    # component lives in (kinematics vs dynamics)
    lead = 0
    block_loading = [float(np.nanmean(np.abs(fit['y_loadings'][a:b, lead])))
                     for a, b in block_ranges]
    diagnostics = {
        'canonical_correlations_in_sample': fit['correlations'].tolist(),
        'cv_correlations': cv['cv_correlations'].tolist(),
        'n_significant': cv['n_significant'], 'sig_threshold': cv['sig_threshold'],
        'n_components': cv['n_components'],
        'block_loadings_leading': block_loading, 'block_ranges': block_ranges,
        'overfit_note': 'compare in-sample vs cv correlations: a large gap (in-sample ~ 1, '
                        'cv ~ 0) means CCA is overfitting -- raise alpha / n_pcs or get more data.'}
    fitted = {'x_weights': fit['x_weights'], 'y_weights': fit['y_weights'],
              'x_loadings': fit['x_loadings'], 'y_loadings': fit['y_loadings'],
              'correlations': fit['correlations']}

    k = cv['n_components']

    def headline(Xp, Yp):
        res = ss.cca_cv(Xp, Yp, alpha_x=alpha_x, alpha_y=alpha_y, n_components=k,
                        n_folds=n_folds, n_perm=0, seed=seed, return_fit=False)
        return float(res['cv_correlations'][0]) if res['cv_correlations'].size else np.nan

    return headline_val, 'canonical_correlation', True, diagnostics, fitted, headline, []


def _compare_dsa(X, Y, n_delays=10, delay=1, rank=10, steps_ahead=1, lamb=1e-8,
                 metric='wasserstein', dsa_n_restarts=3, trials=None, seed=None):
    """Dynamical Similarity Analysis (Ostrow et al. 2026): within-trial HAVOK DMD -> distance.

    Each space gets a delay-embedded DMD operator fit within trials (`trials` = per-trial row
    counts, so no transition crosses a trial boundary), and the operators are compared by
    `metric` ('wasserstein' between eigenvalues, the paper's default, or 'pavf').  n_delays /
    rank are a value or a list: with more than one combination each space's (n_delays, rank)
    is tuned on held-out trials at the AIC minimum without a ResDMD-residual jump
    (tools.space_similarity.sweep_havok_dmd, the paper's selection) and the sweep grids are reported; otherwise both spaces share them.  The
    diagnostics carry each operator's in-sample fit (AIC / MASE / ResDMD residual) and
    non-normality, and the fit its eigenvalues plus the top-PC trajectories of each space and of
    its operator's autonomous rollout (for _draw_dsa_dynamics).
    """
    n_delays, rank = _as_list(n_delays), _as_list(rank)
    sweeps, chosen = {}, {}
    for name, Z in (('x', X), ('y', Y)):
        if len(n_delays) * len(rank) > 1:
            sweeps[name] = ss.sweep_havok_dmd(Z, n_delays, rank, trials=trials, delay=delay,
                                              steps_ahead=steps_ahead, lamb=lamb)
            chosen[name] = sweeps[name]['selected']
        else:
            chosen[name] = (n_delays[0], rank[0])
    res = ss.dsa_distance(X, Y, n_delays=(chosen['x'][0], chosen['y'][0]), delay=delay,
                          rank=(chosen['x'][1], chosen['y'][1]), trials=trials,
                          steps_ahead=steps_ahead, lamb=lamb, metric=metric,
                          n_restarts=dsa_n_restarts, seed=seed)
    models = {'x': res['model_x'], 'y': res['model_y']}

    diagnostics = {'distance': res['distance'], 'metric': metric, 'delay': delay,
                   'steps_ahead': steps_ahead, 'lamb': lamb}
    fit = {'trial_lengths': np.asarray(trials or [X.shape[0]])}
    for name, Z in (('x', X), ('y', Y)):
        m = models[name]
        diagnostics.update({
            'n_delays_' + name: m['n_delays'], 'rank_' + name: m['rank'],
            'explained_variance_' + name: m['explained_variance'],
            'dmd_fit_' + name: ss.dmd_fit_stats(m, Z, trials),
            'nonnormality_' + name: ss.nonnormality(m['A'])})
        if name in sweeps:
            diagnostics['sweep_' + name] = sweeps[name]
        fit.update({'A_' + name: m['A'], 'eig_' + name: np.linalg.eigvals(m['A'])})
        fit.update(_dsa_trajectories(Z, m, trials, name))
    diagnostics['distance_note'] = (
        'DSA distance ({}): LOWER = more similar dynamics (higher_is_more_similar is False). '
        'Operators are fit within trials, so circular_shift and trial_shuffle barely change '
        'them; use phase_randomize (independent) or time_shuffle as the null. A large '
        'nonnormality means transient structure only pavf sees.'.format(metric))

    # X is fixed across the null, so its operator is fit once and only Y's is refit (at Y's
    # chosen n_delays / rank) per surrogate -- the neural embedding + SVD dominates the runtime
    A_x, my = models['x']['A'], models['y']

    def headline(Xp, Yp):
        A_y = ss.havok_dmd(Yp, my['n_delays'], delay, my['rank'], trials, steps_ahead, lamb)['A']
        return ss.operator_distance(A_x, A_y, metric, dsa_n_restarts, seed)

    return res['distance'], 'dsa_' + metric, False, diagnostics, fit, headline, []


def _as_list(value):
    """A scalar parameter as a one-element list; lists / tuples as lists."""
    return list(value) if isinstance(value, (list, tuple)) else [value]


def _dsa_trajectories(Z, model, trials, name):
    """Top-PC trajectories of one DSA space and of its operator's rollout (_draw_dsa_dynamics).

    The data and havok_predict's autonomous rollout (each trial evolved by the operator from its
    first delay window, the paper's generative check) are projected onto the data's leading
    DYNAMICS_N_PCS principal axes, so the saved trajectories show the space DSA compared and how
    much of it the linear dynamics reproduce.
    """
    mean = Z.mean(axis=0)
    _, _, Vt = np.linalg.svd(Z - mean, full_matrices=False)
    basis = Vt[:DYNAMICS_N_PCS].T
    with np.errstate(over='ignore', invalid='ignore'):
        rollout = (ss.havok_predict(model, Z, trials) - mean) @ basis
    return {'traj_' + name: (Z - mean) @ basis, 'traj_pred_' + name: rollout}


# --------------------------------------------------------------------------------------
# Null distributions
# --------------------------------------------------------------------------------------
def _resolve_null_names(method, null):
    """Which surrogate name(s) to run: 'auto' -> the method default, 'all' -> every surrogate."""
    if null in ('auto', None):
        return [DEFAULT_NULL[method]]
    if null == 'all':
        return list(ss.SURROGATES)
    names = [null] if isinstance(null, str) else list(null)
    bad = [n for n in names if n not in ss.SURROGATES]
    if bad:
        raise ValueError('Unknown surrogate(s) {}; expected from {}.'.format(
            bad, sorted(ss.SURROGATES)))
    return names


def _run_nulls(headline, Xp, Yp, method, null, n_null, trials, higher, seed, observed):
    """Build the null distribution(s) by recomputing the headline on surrogate Y (X fixed).

    For each requested surrogate, n_null transformed copies of Y are generated and the scalar
    headline recomputed; the resulting null values and an effect size (tools.space_similarity.
    effect_size of the `observed` headline against them, oriented by `higher`) are stored.  The
    `observed` value is the headline already computed on the real data, so it is measured
    exactly the way the null is (apples-to-apples).  Surrogates that need trial boundaries are
    skipped with a warning when `trials` is not given.
    """
    names = _resolve_null_names(method, null)
    rng = np.random.RandomState(seed)
    out = {}
    for name in names:
        if name == 'trial_shuffle' and not trials:
            ws('Null {!r} needs per-trial boundaries (trials=...); skipping it.'.format(name))
            continue
        surrogate = ss.SURROGATES[name]
        values = np.full(int(n_null), np.nan)
        for i in range(int(n_null)):
            try:
                Ys = surrogate(Yp, rng, trials=trials)
                values[i] = headline(Xp, Ys)
            except Exception as e:  # noqa: BLE001 - a degenerate surrogate should not abort the run
                ws('Null {} draw {} failed ({}); recorded as NaN.'.format(name, i, e))
        es = ss.effect_size(observed, values, higher)
        es.update({'surrogate': name, 'values': values, 'n': int(np.sum(np.isfinite(values)))})
        out[name] = es
    return out


# ======================================================================================
# Session data assembly (neural X + concatenated behavioural blocks Y on shared bins)
# ======================================================================================
def _signal_exists(trial, signal):
    """Whether a trial has the file(s) for one behavioural signal."""
    return _component_exists(trial, signal)


def _load_alignment_signal(trial, signal, joint_group='all'):
    """Load one behavioural signal as (times, channel_names, values (n_channels, n_times)).

    All signals reuse the encoding loader (joint angles / velocity / torques restricted to the
    right-arm independent DOFs and the requested `joint_group`; digit / segment forces as-is).
    """
    return _load_predictor(trial, signal, joint_group)


def pool_alignment_trials(server, processed_server, session, signals, bin_width=None,
                          filter_sigma=FILTER_SIGMA, use_threshold_crossings=False,
                          period=PERIOD_ALL, drift_correct=False, joint_group='all'):
    """Per-trial (neural rate X, concatenated behaviour Y) segments for a session, shared bins.

    Mirrors analysis.encoding._pool_encoding_trials / analysis.decoding.pool_decoding_trials:
    reads the neural source, pairs TTL pulses to trials positionally (meta_neural skip_ttl /
    skip_ttl_last / skip_ttl_intermediate and meta_structure skip_trials), and for every
    successful trial that has ALL the requested `signals`, bins +
    Gaussian-smooths each unit's rate (subtracting the linear session drift when drift_correct)
    and resamples every behavioural signal's channels onto the same bin centres, over the
    signals' overlapping time range (seconds-since-TTL frame).  The signals are concatenated in
    order into one behavioural design, one block per signal.  `period` optionally crops each
    trial to a sub-period (_trial_period_windows; one segment per window).  Returns
    (trials_X, trials_Y, unit_ids, block_names, block_sizes, bin_width, fps, segments): per-trial
    lists of (n_bins_i, n_units) and (n_bins_i, sum_channels); block_names is a list of (signal,
    channel names) and block_sizes the per-signal channel counts (the block structure of Y);
    segments holds, per segment, its bin centres ('times', seconds since TTL) and the trial's
    DYNAMICS_EVENTS times (NaN when missing), for aligning trials in _draw_dsa_dynamics.
    """
    # the session's successful trials with their spikes (seconds since TTL), positionally
    # paired to the TTL pulses; per-trial timepoints are only needed to crop to a sub-period
    sdata = load_session_trials(
        server, processed_server, session, load_timepoints=period != PERIOD_ALL,
        use_threshold_crossings=use_threshold_crossings)
    unit_ids = sdata['unit_ids']
    n_units = len(unit_ids)

    fps = float(sdata['mstruct'].get('fps') or 0) or None
    if bin_width is None:
        if not fps:
            raise ValueError("bin_width not given and no 'fps' in meta_structure for {}.".format(
                session))
        bin_width = 1.0 / fps

    slopes, t_ref = (fit_session_drift(sdata['spikes'], sdata['events_time'])
                     if drift_correct else (None, 0.0))

    freq = 1.0 / bin_width
    sigma_bins = filter_sigma / bin_width

    trials_X, trials_Y, segments, block_names, block_sizes = [], [], [], None, None
    for trial in sdata['trials']:
        if not all(_signal_exists(trial, s) for s in signals):
            continue
        try:
            loaded = [_load_alignment_signal(trial, s, joint_group) for s in signals]
        except Exception as e:  # noqa: BLE001
            ws('Session {} trial {}: could not read {} ({}); skipping.'.format(
                session, trial.trial_number, signals, e))
            continue
        if any(np.asarray(t).size < 2 for t, _, _ in loaded):
            continue

        # one bin grid over the signals' overlapping time range
        t_lo = max(float(t[0]) for t, _, _ in loaded)
        t_hi = min(float(t[-1]) for t, _, _ in loaded)
        bins = np.arange(t_lo, t_hi + bin_width, bin_width)
        if bins.size < 3:
            continue
        centers = bins[:-1] + bin_width / 2

        rate = np.zeros((centers.size, n_units))
        for i_n in range(n_units):
            counts, _ = np.histogram(trial.spikes[i_n], bins=bins)
            rate[:, i_n] = (scipy.ndimage.gaussian_filter1d(counts * freq, sigma_bins)
                            - drift_offset(slopes, t_ref, i_n, trial.ttl_start))

        cols, names_this, sizes_this = [], [], []
        for (t_sig, names_sig, vals_sig), sig in zip(loaded, signals):
            for name, channel in zip(names_sig, vals_sig):
                cols.append(np.interp(centers, np.asarray(t_sig, dtype=float),
                                      np.asarray(channel, dtype=float)))
            names_this.append((sig, list(names_sig)))
            sizes_this.append(len(names_sig))
        design = np.column_stack(cols)
        if block_sizes is None:
            block_names, block_sizes = names_this, sizes_this
        elif sizes_this != block_sizes:
            # a trial with a different channel count would break the block structure -- skip it
            ws('Session {} trial {}: {} channel counts {} != {}; skipping.'.format(
                session, trial.trial_number, signals, sizes_this, block_sizes))
            continue

        # crop to the requested sub-period (whole trial for PERIOD_ALL), one segment per window
        events = {e: _trial_event_time(trial, e) for e in DYNAMICS_EVENTS}
        for t0, t1 in _trial_period_windows(trial, period):
            keep = (centers >= t0) & (centers <= t1)
            if np.any(keep):
                trials_X.append(rate[keep])
                trials_Y.append(design[keep])
                segments.append(dict(events, times=centers[keep]))

    if not trials_X:
        raise ValueError('No usable trials for signals {} in session {}.'.format(signals, session))
    return (trials_X, trials_Y, list(unit_ids), block_names, block_sizes, bin_width, fps,
            segments)


def _trial_event_time(trial, event):
    """Seconds-since-TTL time of a DYNAMICS_EVENTS event in a trial (NaN when missing)."""
    if event == MOVEMENT_ONSET:
        onsets = [t for t in (get_timepoint(trial, k) for k in MOVEMENT_ONSET_KEYS)
                  if t is not None]
        return min(onsets) if onsets else np.nan
    t = get_timepoint(trial, event)
    return np.nan if t is None else t


def _segment_arrays(segments):
    """Flatten pool_alignment_trials segments to the arrays saved with a result (save_alignment)."""
    out = {'times': np.concatenate([s['times'] for s in segments])}
    out.update({'event_' + e: np.array([s[e] for s in segments], dtype=float)
                for e in DYNAMICS_EVENTS})
    return out


# ======================================================================================
# File output / reading (space_similarity/)
# ======================================================================================
def space_similarity_dir(processed_server, session):
    """Path to a session's space_similarity/ output folder."""
    return os.path.join(processed_server, session, SPACE_SIMILARITY_SUBDIR)


def alignment_paths(processed_server, session, comparison, method, use_threshold_crossings=False,
                    joint_group='all'):
    """(json_path, npz_path) for one comparison x method result of a session (and joint group)."""
    base = 'alignment_{}_{}{}{}'.format(comparison, method, _joint_group_suffix(joint_group),
                                        _suffix(use_threshold_crossings))
    directory = space_similarity_dir(processed_server, session)
    return os.path.join(directory, base + '.json'), os.path.join(directory, base + '.npz')


def _jsonify(obj):
    """Recursively convert numpy types / arrays to JSON-friendly python (arrays -> lists)."""
    if isinstance(obj, dict):
        return {k: _jsonify(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonify(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _jsonify(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not np.isfinite(v) else round(v, 6)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def _null_summary(null):
    """Compact, JSON-friendly summary of one null (drops the raw values, kept in the .npz)."""
    if null is None:
        return None
    return {k: _jsonify(v) for k, v in null.items() if k != 'values'}


def save_alignment(processed_server, session, comparison, method, result, block_names,
                   bin_width, fps, period, use_threshold_crossings=False, joint_group='all',
                   segments=None):
    """Write one comparison x method result to space_similarity/: JSON summary + companion .npz.

    The JSON holds the headline similarity, diagnostics, per-null summaries and the run
    parameters (human-readable, like encoding/); the .npz holds the heavy arrays -- the fitted
    operators / factors, per-target R2, loadings, the raw null values and (with `segments`, a
    _segment_arrays dict) the per-trial bin times and event times -- so they can be inspected
    and the figures redrawn without recomputing.
    """
    json_path, npz_path = alignment_paths(processed_server, session, comparison, method,
                                          use_threshold_crossings, joint_group)
    os.makedirs(os.path.dirname(json_path), exist_ok=True)

    payload = {
        'session': session, 'comparison': comparison, 'alias': COMPARISONS[comparison]['alias'],
        'label': COMPARISONS[comparison]['label'], 'method': method,
        'source': 'threshold_crossings' if use_threshold_crossings else 'sorted',
        'period': period, 'joint_group': joint_group, 'bin_width_s': bin_width, 'fps': fps,
        'metric': result['metric'], 'higher_is_more_similar': result['higher_is_more_similar'],
        'similarity': _jsonify(result['similarity']),
        'signals': [s for s, _ in block_names], 'block_sizes': [len(c) for _, c in block_names],
        'diagnostics': _jsonify(result['diagnostics']),
        'null': _null_summary(result['null']),
        'nulls': {k: _null_summary(v) for k, v in result['nulls'].items()},
        'extra_nulls': {label: {'observed': _jsonify(ex['observed']), 'metric': ex['metric'],
                                'higher_is_more_similar': ex['higher_is_more_similar'],
                                'null': _null_summary(ex['null']),
                                'nulls': {k: _null_summary(v) for k, v in ex['nulls'].items()}}
                        for label, ex in result.get('extra_nulls', {}).items()},
        'params': _jsonify(result['params']),
        'npz': os.path.basename(npz_path),
    }
    io.save_json(payload, json_path)

    arrays = {}
    for key, val in result['fit'].items():
        arrays['fit_' + key] = np.asarray(val)          # preserve shape/dtype for inspection
    for name, null in result['nulls'].items():
        arrays['null_' + name] = np.asarray(null['values'], dtype=float)
    for label, ex in result.get('extra_nulls', {}).items():
        for name, null in ex['nulls'].items():
            arrays['extra_null_{}_{}'.format(label, name)] = np.asarray(null['values'], dtype=float)
    for key, val in (segments or {}).items():
        arrays['segment_' + key] = np.asarray(val)
    np.savez_compressed(npz_path, **arrays)
    rs('Wrote space similarity {} / {} [{}] -> {}'.format(
        comparison, method, period, os.path.basename(json_path)))
    return json_path


def load_alignment(processed_server, session, comparison, method, use_threshold_crossings=False,
                   with_arrays=False, joint_group='all'):
    """Read a saved comparison x method JSON (and, when with_arrays, its .npz), or None if absent."""
    json_path, npz_path = alignment_paths(processed_server, session, comparison, method,
                                          use_threshold_crossings, joint_group)
    if not os.path.exists(json_path):
        return None
    data = io.load_json(json_path)
    if with_arrays and os.path.exists(npz_path):
        with np.load(npz_path) as npz:
            data['arrays'] = {k: npz[k] for k in npz.files}
    return data


# ======================================================================================
# Orchestration: compute + save, then plot from the saved files
# ======================================================================================
def _resolve_comparisons(comparisons):
    """Normalize a list of comparison keys / aliases (A/B/C) to canonical keys.

    None, an empty list, or a list containing 'all' -> every comparison (COMPARISONS), which is
    the default; otherwise the given keys / aliases in order, de-duplicated.
    """
    if not comparisons or any(str(c).lower() == 'all' for c in comparisons):
        return list(COMPARISONS)
    out = []
    for c in comparisons:
        key = c if c in COMPARISONS else COMPARISON_ALIASES.get(str(c).lower())
        if key is None:
            raise ValueError("Unknown comparison {!r}; expected 'all', keys {} or aliases "
                             "{}.".format(c, list(COMPARISONS), sorted(COMPARISON_ALIASES)))
        if key not in out:
            out.append(key)
    return out


def run_alignment(server, processed_server, sessions, comparisons=None, methods=METHODS,
                  bin_width=None, use_threshold_crossings=False, drift_correct=False,
                  block_standardize=True, block_whiten=False, block_weights=None, n_pcs=None,
                  n_pcs_y=None, soft_norm=None, null='auto', n_null=200, seed=None,
                  overwrite=False, method_kwargs=None, joint_group=DEFAULT_JOINT_GROUP):
    """Compute and save the space-similarity results for each session, comparison and method.

    For every session (empty `sessions` -> all under processed_server), comparison (COMPARISONS;
    keys or A/B/C aliases) and method (rrr/cca/dsa), assembles the neural + concatenated
    behavioural design (pool_alignment_trials) on the comparison's trial sub-period, runs
    compare_spaces with the given block handling / null settings, and writes the result to
    space_similarity/ (save_alignment).  Existing outputs are skipped unless `overwrite`.
    `method_kwargs` is an optional {method: {kwarg: value}} of per-method parameters (ranks,
    alpha, n_delays, ...); an 'n_pcs' / 'n_pcs_y' entry replaces the shared n_pcs / n_pcs_y for
    that method (so DSA can run on every unit and behavioural channel while RRR/CCA use PCs).
    Returns the list of written JSON paths.
    """
    found = sessions if sessions else meta_session.find_session_dirs(processed_server)
    comps = _resolve_comparisons(comparisons)
    mkw = method_kwargs or {}
    written = []
    for session in found:
        for comparison in comps:
            cfg = COMPARISONS[comparison]
            # assemble once per comparison, reused across methods (skip when all methods exist)
            todo = [m for m in methods if overwrite or load_alignment(
                processed_server, session, comparison, m, use_threshold_crossings,
                joint_group=joint_group) is None]
            if not todo:
                rs('  {} / {} {{{}}}: all methods exist; skipping (use --overwrite).'.format(
                    session, comparison, joint_group))
                continue
            try:
                trials_X, trials_Y, unit_ids, block_names, block_sizes, bw, fps, segments = \
                    pool_alignment_trials(
                        server, processed_server, session, cfg['signals'], bin_width=bin_width,
                        use_threshold_crossings=use_threshold_crossings, period=cfg['period'],
                        drift_correct=drift_correct, joint_group=joint_group)
            except Exception as e:  # noqa: BLE001
                ws('Skipping {} / {} {{{}}}: {}'.format(session, comparison, joint_group, e))
                continue
            X = np.vstack(trials_X)
            Y = np.vstack(trials_Y)
            trials = [xi.shape[0] for xi in trials_X]
            rs('Aligning {} / {} [{}] {{{}}}: {} samples, {} neural, {} behaviour ({} block(s)), '
               '{} trial(s).'.format(session, comparison, cfg['period'], joint_group, X.shape[0],
                                     X.shape[1], Y.shape[1], len(block_sizes), len(trials)))
            for method in todo:
                # a method's own 'n_pcs' / 'n_pcs_y' (DSA: None by default) override the shared
                kw = dict(mkw.get(method, {}))
                try:
                    result = compare_spaces(
                        X, Y, method=method, blocks=block_sizes,
                        block_standardize=block_standardize, block_whiten=block_whiten,
                        block_weights=block_weights, n_pcs=kw.pop('n_pcs', n_pcs),
                        n_pcs_y=kw.pop('n_pcs_y', n_pcs_y), soft_norm=soft_norm, null=null,
                        n_null=n_null, trials=trials, seed=seed, **kw)
                except Exception as e:  # noqa: BLE001
                    ws('Skipping {} / {} / {}: {}'.format(session, comparison, method, e))
                    continue
                written.append(save_alignment(
                    processed_server, session, comparison, method, result, block_names, bw, fps,
                    cfg['period'], use_threshold_crossings, joint_group,
                    _segment_arrays(segments)))
                _log_result(session, comparison, method, result)
    return written


def _log_result(session, comparison, method, result):
    """One-line log of a result's headline and primary-null effect size."""
    null = result['null'] or {}
    rs('  {} / {} / {}: {}={:.3f}, null {} z={}, {}.'.format(
        session, comparison, method, result['metric'], result['similarity'],
        null.get('surrogate', '-'),
        '{:.2f}'.format(null['z']) if null.get('z') is not None and np.isfinite(null.get('z'))
        else 'nan',
        _p_text(null.get('p_value'))))


def _p_text(p):
    """Compact p-value text (None -> 'p=n/a')."""
    if p is None or not np.isfinite(p):
        return 'p=n/a'
    return 'p<0.001' if p < 0.001 else 'p={:.3f}'.format(p)


def alignment_analysis(server, processed_server, sessions, comparisons=None, methods=METHODS,
                       overwrite=False, save=True, plot_dynamics=False, dynamics_trials='average',
                       dynamics_alignment='normalized', dynamics_event=ALIGN_TIMEPOINT, **kwargs):
    """Compute + save (unless present and not overwrite), then plot from the saved files.

    The convenience top-level the driver script calls: runs run_alignment (which skips existing
    outputs unless `overwrite`) and then plot_alignment, which reads back the saved
    space_similarity/ files (plot_dynamics / dynamics_* select the DSA trial-dynamics figure,
    see _draw_dsa_dynamics).  `kwargs` are forwarded to run_alignment (block handling, null
    settings, method_kwargs, ...).  Returns the list of figures.
    """
    run_alignment(server, processed_server, sessions, comparisons=comparisons, methods=methods,
                  overwrite=overwrite, **kwargs)
    return plot_alignment(processed_server, sessions, comparisons=comparisons, methods=methods,
                          use_threshold_crossings=kwargs.get('use_threshold_crossings', False),
                          save=save, joint_group=kwargs.get('joint_group', DEFAULT_JOINT_GROUP),
                          plot_dynamics=plot_dynamics, dynamics_trials=dynamics_trials,
                          dynamics_alignment=dynamics_alignment, dynamics_event=dynamics_event)


# ======================================================================================
# Plotting from the saved files
# ======================================================================================
def plot_alignment(processed_server, sessions, comparisons=None, methods=METHODS,
                   use_threshold_crossings=False, save=True, joint_group=DEFAULT_JOINT_GROUP,
                   plot_dynamics=False, dynamics_trials='average',
                   dynamics_alignment='normalized', dynamics_event=ALIGN_TIMEPOINT):
    """Draw the saved space-similarity results per session, reading straight from the files.

    For each session with saved results, produces a null-vs-observed figure (a grid of
    comparison x method panels: the surrogate null distribution with the observed headline
    marked and the effect size annotated) and, when the data are present, an RRR rank-curve
    figure and a per-block variance-breakdown figure.  With plot_dynamics, also the DSA
    trial-dynamics figure (_draw_dsa_dynamics: `dynamics_trials` 'average' / 'individual',
    `dynamics_alignment` 'normalized' / 'aligned' to `dynamics_event`).  Figures are saved to
    <session>/prehension_plots/ unless save is False.  With DSA results for several sessions,
    also the across-session figures (_draw_dsa_sessions: actual distances vs null medians per
    comparison, and actual minus null median), saved to pooled_figures/space_similarity/.
    Returns the list of figures.
    """
    found = sessions if sessions else meta_session.find_session_dirs(processed_server)
    comps = _resolve_comparisons(comparisons)
    figures = []
    dsa_by_session = {}     # session -> {comparison: DSA result}, for the across-session figure
    for session in found:
        loaded = {}
        for comparison in comps:
            for method in methods:
                data = load_alignment(processed_server, session, comparison, method,
                                      use_threshold_crossings, with_arrays=True,
                                      joint_group=joint_group)
                if data is not None:
                    loaded[(comparison, method)] = data
        if not loaded:
            ws('No saved space-similarity files for session {} (joint group {!r}); run the '
               'analysis first.'.format(session, joint_group))
            continue
        dsa = {c: _dsa_session_point(loaded[(c, 'dsa')]) for c in comps if (c, 'dsa') in loaded}
        if dsa:
            dsa_by_session[session] = dsa
        save_dir = os.path.join(processed_server, session, 'prehension_plots')
        # the combined 'together on one plot' view across comparisons, then the per-comparison
        # detail (null histograms, per-block breakdown)
        figures.append(_draw_comparison_overlay(session, comps, methods, loaded, save_dir,
                                                use_threshold_crossings, save, joint_group))
        figures.append(_draw_null_grid(session, comps, methods, loaded, save_dir,
                                       use_threshold_crossings, save, joint_group))
        rrr_fig = _draw_rrr_overlay(session, comps, loaded, save_dir, use_threshold_crossings,
                                    save, joint_group)
        if rrr_fig is not None:
            figures.append(rrr_fig)
        block_fig = _draw_block_breakdown(session, comps, loaded, save_dir,
                                          use_threshold_crossings, save, joint_group)
        if block_fig is not None:
            figures.append(block_fig)
        if plot_dynamics and 'dsa' in methods:
            dyn_fig = _draw_dsa_dynamics(session, comps, loaded, save_dir, use_threshold_crossings,
                                         save, joint_group, trials=dynamics_trials,
                                         alignment=dynamics_alignment, event=dynamics_event)
            if dyn_fig is not None:
                figures.append(dyn_fig)
    if len(dsa_by_session) > 1:
        for relative in (False, True):
            figures.append(_draw_dsa_sessions(processed_server, sessions, comps, dsa_by_session,
                                              use_threshold_crossings, save, joint_group,
                                              relative=relative))
    return figures


def _null_columns(methods):
    """(title, method, direction) per subplot; RRR gets the combined X<->Y and both directions."""
    columns = []
    for method in methods:
        if method == 'rrr':
            columns.append(('RRR  X$\\leftrightarrow$Y  (both directions, mean)', 'rrr',
                            'symmetric'))
            columns.append(('RRR  X$\\to$Y  (decode behaviour from neural)', 'rrr', 'x_to_y'))
            columns.append(('RRR  Y$\\to$X  (encode neural from behaviour)', 'rrr', 'y_to_x'))
        else:
            columns.append((method.upper(), method, 'x_to_y'))
    return columns


def _draw_null_grid(session, comps, methods, loaded, save_dir, use_threshold_crossings, save,
                    joint_group='all'):
    """Space similarity vs null: one subplot per method (RRR split into -> and <-), nulls overlaid.

    Metrics differ across methods, so each method keeps its own subplot / x-axis; RRR gets two
    subplots -- one per direction (X->Y decode behaviour from neural, Y->X encode neural from
    behaviour), each against its own null.  Within a subplot every comparison's surrogate-null
    distribution is drawn together (a filled histogram coloured per comparison) with that
    comparison's observed headline as a vertical line of the same colour and the effect size (z)
    in the legend -- all distributions on the same plot, which is the point of the 'all' run.
    """
    import matplotlib.pyplot as plt

    colors = _comparison_colors(comps)
    columns = _null_columns(methods)
    n = len(columns)
    fig, axs = plt.subplots(nrows=1, ncols=n, squeeze=False, figsize=(1.0 + 4.0 * n, 4.6))
    for ax, (title, method, direction) in zip(axs[0], columns):
        ax.set_title(title, fontsize=9)
        if not _draw_null_method_panel(ax, method, comps, loaded, colors, direction):
            ax.axis('off')
    fig.suptitle('Neural <-> behaviour space similarity vs null -- {}{}'.format(
        session, ' (threshold crossings)' if use_threshold_crossings else ''))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    if save:
        plotting.savefig(save_dir, 'alignment_null{}{}'.format(
            _joint_group_suffix(joint_group), _suffix(use_threshold_crossings)), fig=fig)
        rs('Saved space-similarity null overlay for session {}.'.format(session))
    return fig


def _direction_series(data, direction):
    """(observed, null_summary, null_values) for one method-direction, or None if unavailable.

    'x_to_y' is the stored primary headline (result['null'] / 'similarity'); 'y_to_x' is the
    RRR reverse direction from the 'extra_nulls' block written alongside it.
    """
    if direction == 'x_to_y':
        null = data.get('null') or {}
        values = data.get('arrays', {}).get('null_{}'.format(null.get('surrogate', '-')))
        return data.get('similarity'), null, values
    ex = (data.get('extra_nulls') or {}).get(direction)
    if not ex:
        return None
    null = ex.get('null') or {}
    values = data.get('arrays', {}).get('extra_null_{}_{}'.format(
        direction, null.get('surrogate', '-')))
    return ex.get('observed'), null, values


def _draw_null_method_panel(ax, method, comps, loaded, colors, direction='x_to_y'):
    """Overlay every comparison's null distribution + observed value for one method-direction on `ax`.

    Each comparison is drawn in its own colour (filled null histogram, matching observed line),
    with its observed value and effect size (z) in the legend label.  Returns True when at least
    one comparison was drawn (else the caller turns the subplot off) -- so an RRR reverse subplot
    is turned off when no comparison saved a reverse null.
    """
    drew, metric = False, 'similarity'
    for comparison in comps:
        data = loaded.get((comparison, method))
        if data is None:
            continue
        series = _direction_series(data, direction)
        if series is None:
            continue
        observed, null, values = series
        metric = data.get('metric', metric)
        z = null.get('z')
        color = colors[comparison]
        label = '{} [{}]  obs={}, z={}'.format(
            COMPARISONS[comparison]['alias'], comparison,
            '{:.3f}'.format(observed) if observed is not None else 'n/a',
            '{:+.1f}'.format(z) if z is not None and np.isfinite(z) else 'n/a')
        if values is not None and np.any(np.isfinite(values)):
            ax.hist(values[np.isfinite(values)], bins=30, density=True, histtype='stepfilled',
                    color=color, alpha=0.35, edgecolor=color, linewidth=0.9, label=label)
            drew = True
        if observed is not None:
            ax.axvline(observed, color=color, linewidth=1.8, label=None if drew else label)
            drew = True
    if drew:
        ax.set_xlabel(metric, fontsize=8)
        ax.set_ylabel('null density', fontsize=8)
        ax.tick_params(labelsize=6)
        ax.legend(fontsize=6, loc='best')
    return drew


def _comparison_colors(comps):
    """Stable {comparison: colour} map so a comparison keeps its colour across the overlay figures."""
    import matplotlib.pyplot as plt

    cmap = plt.get_cmap('tab10')
    return {c: cmap(i % 10) for i, c in enumerate(comps)}


def _draw_comparison_overlay(session, comps, methods, loaded, save_dir, use_threshold_crossings,
                             save, joint_group='all'):
    """All comparisons together on one axis per method: observed headline vs its null + effect size.

    One panel per method (metrics differ across methods, so they cannot share a y-axis): the
    comparisons run along x, each drawn as an observed-similarity bar with its surrogate null
    overlaid as a black mean +/- sd marker and the effect size (z) annotated.  This is the
    'plot them together' view -- it answers, for each method, which behavioural description the
    neural space aligns with best.
    """
    import matplotlib.pyplot as plt

    colors = _comparison_colors(comps)
    n = len(methods)
    fig, axs = plt.subplots(nrows=1, ncols=n, squeeze=False, figsize=(1.0 + 4.6 * n, 4.8))
    axs = axs[0]
    for ax, method in zip(axs, methods):
        present = [(c, loaded[(c, method)]) for c in comps if (c, method) in loaded]
        if not present:
            ax.set_title(method.upper(), fontsize=11)
            ax.axis('off')
            continue
        higher = present[0][1].get('higher_is_more_similar', True)
        metric = present[0][1].get('metric', 'similarity')
        for k, (comparison, data) in enumerate(present):
            obs = data.get('similarity')
            ax.bar(k, obs if obs is not None else np.nan, width=0.62, color=colors[comparison],
                   label='observed' if k == 0 else None)
            null = data.get('null') or {}
            nm, nsd = null.get('null_mean'), null.get('null_std') or 0.0
            if nm is not None and np.isfinite(nm):
                ax.errorbar(k, nm, yerr=nsd, fmt='o', color='k', markersize=4, capsize=4,
                            label='null (mean$\\pm$sd)' if k == 0 else None)
            z = null.get('z')
            ax.annotate('z={:+.1f}'.format(z) if z is not None and np.isfinite(z) else 'z=n/a',
                        (k, obs if obs is not None else 0.0), textcoords='offset points',
                        xytext=(0, 3), ha='center', fontsize=7)
        ax.set_xticks(range(len(present)))
        ax.set_xticklabels(['{} [{}]'.format(COMPARISONS[c]['alias'], c) for c, _ in present],
                           rotation=25, ha='right', fontsize=7)
        ax.axhline(0.0, color='0.6', linewidth=0.8, linestyle=':')
        ax.set_ylabel(metric + ('  (lower = more similar)' if not higher else ''), fontsize=8)
        ax.set_title(method.upper(), fontsize=11)
        ax.tick_params(labelsize=6)
        ax.legend(fontsize=6, loc='best')
    fig.suptitle('Neural <-> behaviour space similarity across comparisons -- {}{}'.format(
        session, ' (threshold crossings)' if use_threshold_crossings else ''))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    if save:
        plotting.savefig(save_dir, 'alignment_comparisons{}{}'.format(
            _joint_group_suffix(joint_group), _suffix(use_threshold_crossings)), fig=fig)
        rs('Saved combined comparison figure for session {}.'.format(session))
    return fig


def _draw_rrr_overlay(session, comps, loaded, save_dir, use_threshold_crossings, save,
                      joint_group='all'):
    """RRR held-out R2 vs rank with every comparison overlaid on the same axes, per direction.

    Two panels (X->Y decode behaviour from neural; Y->X encode neural from behaviour); each
    comparison is one line, so the rank spectra are compared directly.  Returns None when no
    comparison has an RRR result.
    """
    import matplotlib.pyplot as plt

    present = [c for c in comps if (c, 'rrr') in loaded]
    if not present:
        return None
    colors = _comparison_colors(comps)
    fig, axs = plt.subplots(nrows=1, ncols=2, squeeze=False, figsize=(13, 4.8))
    axs = axs[0]
    directions = (('cv_r2_curve_x_to_y', 'selected_rank_x_to_y', '-o',
                   'X->Y (decode behaviour from neural)'),
                  ('cv_r2_curve_y_to_x', 'selected_rank_y_to_x', '-s',
                   'Y->X (encode neural from behaviour)'))
    for ax, (curve_key, rank_key, style, title) in zip(axs, directions):
        for comparison in present:
            diag = loaded[(comparison, 'rrr')]['diagnostics']
            ax.plot(diag['ranks'], diag[curve_key], style, color=colors[comparison], markersize=3,
                    label='{} [{}]'.format(COMPARISONS[comparison]['alias'], comparison))
            ax.axvline(diag[rank_key], color=colors[comparison], linestyle='--', linewidth=0.6)
        ax.axhline(0.0, color='0.6', linewidth=0.8, linestyle=':')
        ax.set_xlabel('rank', fontsize=8)
        ax.set_ylabel('held-out R$^2$', fontsize=8)
        ax.set_title(title, fontsize=9)
        ax.tick_params(labelsize=6)
        ax.legend(fontsize=7)
    fig.suptitle('Reduced-rank regression: held-out R$^2$ vs rank across comparisons -- {}'.format(
        session))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    if save:
        plotting.savefig(save_dir, 'alignment_rrr_overlay{}{}'.format(
            _joint_group_suffix(joint_group), _suffix(use_threshold_crossings)), fig=fig)
        rs('Saved RRR rank overlay for session {}.'.format(session))
    return fig


def _draw_block_breakdown(session, comps, loaded, save_dir, use_threshold_crossings, save,
                          joint_group='all'):
    """Per-block variance breakdown for multi-block comparisons (RRR block R2 / CCA loadings)."""
    import matplotlib.pyplot as plt

    panels = []
    for comparison in comps:
        for method in ('rrr', 'cca'):
            data = loaded.get((comparison, method))
            signals = data.get('signals', []) if data else []
            if data is None or len(signals) < 2:
                continue
            diag = data['diagnostics']
            vals = (diag.get('block_r2_x_to_y') if method == 'rrr'
                    else diag.get('block_loadings_leading'))
            # a per-block vector shorter than the signal list means the blocks were mixed
            # (n_pcs_y reduced Y to PCs) -- the per-block breakdown is then not meaningful
            if not vals or len(vals) != len(signals):
                continue
            panels.append((comparison, method, signals, vals))
    if not panels:
        return None
    xn, yn = plotting.xy_numsubplots(len(panels))
    fig, axs = plt.subplots(nrows=yn, ncols=xn, squeeze=False, figsize=(1.0 + 4.2 * xn,
                                                                        1.0 + 3.5 * yn))
    axs = axs.flatten()
    for ax, (comparison, method, signals, vals) in zip(axs, panels):
        ylabel = ('per-block held-out R$^2$ (X->Y)' if method == 'rrr'
                  else 'leading CCA |loading| per block')
        ax.bar(range(len(signals)), vals, color='0.5', edgecolor='white')
        ax.set_xticks(range(len(signals)))
        ax.set_xticklabels(signals, rotation=20, ha='right', fontsize=7)
        ax.set_ylabel(ylabel, fontsize=8)
        ax.axhline(0.0, color='0.6', linewidth=0.8, linestyle=':')
        ax.set_title('{} [{}] -- {}'.format(COMPARISONS[comparison]['alias'],
                                            COMPARISONS[comparison]['label'], method.upper()),
                     fontsize=8)
        ax.tick_params(labelsize=6)
    for ax in axs[len(panels):]:
        ax.axis('off')
    fig.suptitle('Does the neural space track kinematics, dynamics, or both? '
                 '(per-block breakdown) -- {}'.format(session))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    if save:
        plotting.savefig(save_dir, 'alignment_blocks{}{}'.format(
            _joint_group_suffix(joint_group), _suffix(use_threshold_crossings)), fig=fig)
        rs('Saved per-block breakdown for session {}.'.format(session))
    return fig


def _draw_dsa_sessions(processed_server, sessions, comps, dsa_by_session,
                       use_threshold_crossings, save, joint_group='all', relative=False):
    """DSA across sessions: the observed distances beside the per-session null medians.

    One column per comparison (behavioural space), sharing the distance axis: a swarm of every
    session's observed DSA distance and, beside it, a swarm of each session's median surrogate-
    null distance, with the group medians marked.  Lower is more similar, so the actual swarm
    sitting below the null swarm means the neural dynamics match that behaviour better than its
    surrogates across sessions.  With `relative`, a single swarm per comparison of each session's
    observed distance minus its null median, in the metric's own units (below 0 -> closer than
    the null).  `dsa_by_session` is {session: {comparison: _dsa_session_point}}.  Saved to
    pooled_figures/space_similarity/<sessions>_alignment_dsa_sessions[_vs_null].  Returns the
    figure.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns
    from ..tools.cmd_args import sessions_name_stub
    from ..neural_plotting.common.traces import resolve_pooled_save_dir

    groups = ('actual - null median',) if relative else ('actual', 'null median')
    colors = _comparison_colors(comps)
    fig, axs = plt.subplots(nrows=1, ncols=len(comps), squeeze=False, sharey=True,
                            figsize=(1.0 + 3.6 * len(comps), 4.8))
    points = [p for dsa in dsa_by_session.values() for p in dsa.values()]
    metric = points[0]['metric'] if points else 'distance'
    surrogates = sorted({p['surrogate'] for p in points})
    for ax, comparison in zip(axs[0], comps):
        rows = [dsa[comparison] for dsa in dsa_by_session.values() if comparison in dsa]
        series = [np.array([r[key] for r in rows], dtype=float)
                  for key in ('observed', 'null_median')]
        if relative:
            series = [series[0] - series[1]]
        series = [v[np.isfinite(v)] for v in series]
        for i, (vals, color) in enumerate(zip(series, (colors[comparison], '0.6'))):
            if not vals.size:
                continue
            sns.swarmplot(x=[groups[i]] * vals.size, y=vals, order=groups, ax=ax, color=color,
                          size=5, alpha=0.8)
            med = float(np.median(vals))
            ax.plot([i - 0.3, i + 0.3], [med, med], color='k', linewidth=2.0)
            ax.annotate('med {:.3f}'.format(med), (i, med), textcoords='offset points',
                        xytext=(6, 2), fontsize=7)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels(['{}\n(n={})'.format(g, v.size) for g, v in zip(groups, series)],
                           fontsize=8)
        ax.set_xlim(-0.6, len(groups) - 0.4)
        ax.set_xlabel('')
        if relative:
            ax.axhline(0.0, color='0.6', linewidth=0.8, linestyle=':')
        ax.set_title('{} [{}]'.format(COMPARISONS[comparison]['alias'],
                                      COMPARISONS[comparison]['label']), fontsize=9)
        ax.tick_params(labelsize=6)
    axs[0][0].set_ylabel('{}{}  (lower = more similar)'.format(
        metric, ' - null median' if relative else ''), fontsize=8)
    fig.suptitle('DSA across {} sessions: actual distance {} median {} null{}'.format(
        len(dsa_by_session), 'minus' if relative else 'vs', '/'.join(surrogates),
        ' (threshold crossings)' if use_threshold_crossings else ''))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    if save:
        save_dir = resolve_pooled_save_dir(processed_server, SPACE_SIMILARITY_SUBDIR, True)
        plotting.savefig(save_dir, '{}_alignment_dsa_sessions{}{}{}'.format(
            sessions_name_stub(sessions), '_vs_null' if relative else '',
            _joint_group_suffix(joint_group), _suffix(use_threshold_crossings)), fig=fig)
        rs('Saved DSA across-session figure of {} session(s) -> {}.'.format(
            len(dsa_by_session), save_dir))
    return fig


def _dsa_session_point(data):
    """One session's DSA headline for _draw_dsa_sessions: observed distance + null median.

    The null median is taken from the saved .npz draws, else from the JSON summary; missing
    values are NaN (dropped when drawn).
    """
    observed, null, values = _direction_series(data, 'x_to_y')
    if values is not None and np.any(np.isfinite(values)):
        median = float(np.nanmedian(values))
    else:
        median = null.get('null_median')
    return {'observed': np.nan if observed is None else float(observed),
            'null_median': np.nan if median is None else float(median),
            'metric': data.get('metric', 'distance'), 'surrogate': null.get('surrogate', '-')}


def _draw_dsa_dynamics(session, comps, loaded, save_dir, use_threshold_crossings, save,
                       joint_group='all', trials='average', alignment='normalized',
                       event=ALIGN_TIMEPOINT):
    """The neural and behavioural dynamics DSA compared, through time and in state space.

    One row per comparison with a saved DSA result: the top DYNAMICS_N_PCS PCs of the neural (X)
    and behavioural (Y) DSA spaces through time, PC1 vs PC2 of each (o = start, s = end), and
    both operators' eigenvalues on the complex plane (the spectra the Wasserstein metric
    compares; on the unit circle a mode neither grows nor decays).  Solid lines are the data,
    dashed the operator's autonomous rollout from each trial's first delay window -- how much of
    the dynamics the fitted linear model reproduces (axes are scaled to the data, so a diverging
    rollout leaves the frame).  `trials`: 'average' (default) the across-trial mean, or
    'individual' every trial (thin).  `alignment`: 'normalized' (default) resamples each trial
    onto normalized time 0..1; 'aligned' lines the trials up in seconds relative to `event`
    (DYNAMICS_EVENTS), averaging each bin over the trials reaching it (bins reached by fewer
    than half of them are dropped).  This mirrors the trial views of the DSA examples / paper
    (condition-averaged trajectories over faint single trials; operator rollouts, Fig. 4b,d,e,i).
    Returns None when no comparison has the saved trajectories (re-run with --overwrite).
    """
    import matplotlib.pyplot as plt

    rows = [c for c in comps if 'fit_traj_x' in (loaded.get((c, 'dsa')) or {}).get('arrays', {})]
    if not rows:
        if any((c, 'dsa') in loaded for c in comps):
            ws('Saved DSA results for session {} hold no trial trajectories; re-run with '
               '--overwrite to plot the dynamics.'.format(session))
        return None
    individual = trials == 'individual'
    fig, axs = plt.subplots(nrows=len(rows), ncols=5, squeeze=False,
                            figsize=(23, 3.8 * len(rows)))
    for ax_row, comparison in zip(axs, rows):
        data = loaded[(comparison, 'dsa')]
        arrays = data['arrays']
        name = '{} [{}]'.format(COMPARISONS[comparison]['alias'], comparison)
        for i_s, (space, label) in enumerate((('x', 'neural'), ('y', 'behaviour'))):
            try:
                stacks = []
                for key in ('fit_traj_', 'fit_traj_pred_'):
                    axis, stack = _segment_time_courses(
                        arrays[key + space], arrays['fit_trial_lengths'], alignment,
                        arrays.get('segment_times'), arrays.get('segment_event_' + event),
                        data.get('bin_width_s'))
                    stacks.append(stack)
            except (ValueError, TypeError) as e:
                ws('{} / {}: cannot line up the {} trials ({}); skipping.'.format(
                    session, comparison, label, e))
                ax_row[i_s].axis('off')
                ax_row[2 + i_s].axis('off')
                continue
            lines, rollout = _dynamics_lines(stacks[0], stacks[1], individual)
            _draw_time_courses(ax_row[i_s], axis, lines, rollout, individual)
            ax_row[i_s].set_xlabel('normalized time' if alignment == 'normalized'
                                   else 's from {}'.format(event), fontsize=8)
            ax_row[i_s].set_title('{} -- {} PCs through time'.format(name, label), fontsize=8)
            _draw_state_space(ax_row[2 + i_s], lines, rollout, individual, 'C{}'.format(i_s))
            ax_row[2 + i_s].set_title('{} -- {} PC1 vs PC2'.format(name, label), fontsize=8)
        _draw_eigenvalues(ax_row[4], data)
    aligned_to = ', ' + event if alignment == 'aligned' else ''
    fig.suptitle('DSA dynamics ({} trials, {} time{}; solid = data, dashed = DMD rollout) -- '
                 '{}{}'.format(trials, alignment, aligned_to, session,
                               ' (threshold crossings)' if use_threshold_crossings else ''))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    if save:
        plotting.savefig(save_dir, 'alignment_dsa_dynamics_{}_{}{}{}{}'.format(
            trials, alignment, aligned_to.replace(', ', '_'), _joint_group_suffix(joint_group),
            _suffix(use_threshold_crossings)), fig=fig)
        rs('Saved DSA dynamics figure for session {}.'.format(session))
    return fig


def _segment_time_courses(values, lengths, alignment='normalized', times=None, events=None,
                          bin_width=None):
    """Per-trial rows of `values` on a shared time axis: (axis, stack (n_trials, n_time, k)).

    `values` holds the concatenated trials (`lengths` rows each).  'normalized' resamples every
    trial of >= 2 bins onto DYNAMICS_N_NORM points of normalized time 0..1; 'aligned' places each
    trial's bins, by their `times` relative to the trial's `events` entry, on a common grid of
    `bin_width` steps (NaN where a trial does not reach; trials without the event are left out).
    Non-finite values (a diverging rollout) become NaN.
    """
    values = np.where(np.isfinite(values), values, np.nan)
    slices = ss.blocks_from_sizes([int(n) for n in lengths])
    if alignment == 'normalized':
        axis = np.linspace(0.0, 1.0, DYNAMICS_N_NORM)
        stack = [np.column_stack([np.interp(axis, np.linspace(0.0, 1.0, b - a), values[a:b, j])
                                  for j in range(values.shape[1])])
                 for a, b in slices if b - a >= 2]
        if not stack:
            raise ValueError('no trial has 2 or more bins')
        return axis, np.array(stack)
    keep = [i for i, ev in enumerate(events) if np.isfinite(ev)]
    if not keep:
        raise ValueError('no trial has the alignment event')
    rel = {i: times[slices[i][0]:slices[i][1]] - events[i] for i in keep}
    lo = min(r[0] for r in rel.values())
    n_bins = int(np.rint((max(r[-1] for r in rel.values()) - lo) / bin_width)) + 1
    axis = lo + bin_width * np.arange(n_bins)
    stack = np.full((len(keep), n_bins, values.shape[1]), np.nan)
    for row, i in enumerate(keep):
        idx = np.clip(np.rint((rel[i] - lo) / bin_width).astype(int), 0, n_bins - 1)
        stack[row, idx] = values[slices[i][0]:slices[i][1]]
    return axis, stack


def _dynamics_lines(data_stack, rollout_stack, individual):
    """(data, rollout) lines to draw: every trial, or the across-trial mean as a single line.

    The mean is kept only over time bins at least half the trials reach (always all of them in
    normalized time); the rollout mean ignores diverged (NaN) trials.
    """
    if individual:
        return data_stack, rollout_stack
    reached = np.sum(np.isfinite(data_stack[:, :, 0]), axis=0) >= max(1.0, data_stack.shape[0] / 2)
    out = []
    for stack in (data_stack, rollout_stack):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)     # all-NaN bins -> NaN
            mean = np.nanmean(stack, axis=0)
        mean[~reached] = np.nan
        out.append(mean[None])
    return out


def _data_limits(values, pad=0.05):
    """(lo, hi) axis range of the finite values, padded; (0, 1) when there are none."""
    values = np.asarray(values)
    finite = values[np.isfinite(values)]
    if not finite.size:
        return 0.0, 1.0
    lo, hi = float(finite.min()), float(finite.max())
    margin = pad * (hi - lo) or 1.0
    return lo - margin, hi + margin


def _draw_time_courses(ax, axis, lines, rollout, individual):
    """Each PC through time (one colour per PC): data solid, operator rollout dashed."""
    import matplotlib.pyplot as plt

    cmap = plt.get_cmap('tab10')
    lw, alpha = (0.6, 0.3) if individual else (1.6, 1.0)
    for j in range(lines.shape[2]):
        for i, (d, p) in enumerate(zip(lines, rollout)):
            ax.plot(axis, d[:, j], color=cmap(j), linewidth=lw, alpha=alpha,
                    label='PC{}'.format(j + 1) if i == 0 else None)
            ax.plot(axis, p[:, j], color=cmap(j), linewidth=lw, alpha=alpha, linestyle='--')
    ax.plot([], [], 'k--', linewidth=1.0, label='DMD rollout')
    ax.set_ylim(*_data_limits(lines))
    if axis[0] < 0 < axis[-1]:
        ax.axvline(0.0, color='k', linewidth=0.8, linestyle=':')
    ax.tick_params(labelsize=6)
    ax.legend(fontsize=6, loc='best')


def _draw_state_space(ax, lines, rollout, individual, color):
    """PC1 vs PC2 trajectories: data solid (o = start, s = end), operator rollout dashed."""
    if lines.shape[2] < 2:
        ax.axis('off')
        return
    lw, alpha = (0.6, 0.3) if individual else (1.6, 1.0)
    for d, p in zip(lines, rollout):
        ax.plot(d[:, 0], d[:, 1], color=color, linewidth=lw, alpha=alpha)
        ax.plot(p[:, 0], p[:, 1], color=color, linewidth=lw, alpha=alpha, linestyle='--')
        finite = np.flatnonzero(np.isfinite(d[:, 0]) & np.isfinite(d[:, 1]))
        if finite.size and not individual:
            ax.plot(*d[finite[0], :2], 'o', color=color, markersize=5)
            ax.plot(*d[finite[-1], :2], 's', color=color, markersize=5)
    ax.set_xlim(*_data_limits(lines[:, :, 0]))
    ax.set_ylim(*_data_limits(lines[:, :, 1]))
    ax.set_xlabel('PC1', fontsize=8)
    ax.set_ylabel('PC2', fontsize=8)
    ax.tick_params(labelsize=6)


def _draw_eigenvalues(ax, data):
    """Both DSA operators' eigenvalues on the complex plane, with the unit circle."""
    theta = np.linspace(0.0, 2 * np.pi, 200)
    ax.plot(np.cos(theta), np.sin(theta), color='0.6', linewidth=0.8, linestyle=':')
    diag = data.get('diagnostics', {})
    for i_s, (space, label, marker) in enumerate((('x', 'neural', 'o'), ('y', 'behaviour', 'x'))):
        eig = np.asarray(data['arrays']['fit_eig_' + space])
        ax.scatter(eig.real, eig.imag, marker=marker, s=18, color='C{}'.format(i_s),
                   label='{} (n_delays={}, rank={})'.format(
                       label, diag.get('n_delays_' + space), diag.get('rank_' + space)))
    ax.set_aspect('equal')
    ax.set_xlabel('Re', fontsize=8)
    ax.set_ylabel('Im', fontsize=8)
    similarity = data.get('similarity')
    ax.set_title('DMD eigenvalues -- {} = {}'.format(
        data.get('metric'), 'n/a' if similarity is None else '{:.3f}'.format(similarity)),
        fontsize=8)
    ax.tick_params(labelsize=6)
    ax.legend(fontsize=6, loc='best')
