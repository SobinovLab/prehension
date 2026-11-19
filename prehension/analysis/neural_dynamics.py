#!python3
# -*- coding: utf-8 -*-
"""
Neural population dynamics around the grasp, per session: rotational (jPCA) and linear
dynamics of the condition-averaged population response, and neural vs kinematic tangling.

Follows Suresh, Goodman, Okorokova, Kaufman, Hatsopoulos & Bensmaia 2020, "Neural population
dynamics in motor cortex are different for reach and grasp" (eLife 9:e58848), which found
strong rotational / linear dynamics in M1 during reaching but weak or absent ones during
grasping, and grasp-related M1 activity as tangled as the hand kinematics.  For a session this
assembles, per condition (the object property GROUP_COLUMN, e.g. the target force -- the
analogue of the paper's object groups), the trial-averaged firing rate of every unit aligned
to an event (default MGA_time, the maximum grip aperture, the paper's grasp alignment; any
timepoints.csv / meta_session column or 'movement_onset' can be chosen) and the trial-averaged
joint angles of the same trials with their velocity and acceleration, then runs the kernels of
tools.population_dynamics:

  1. jPCA (Churchland et al. 2012): soft-normalized (range + 5 Hz) rates, cross-condition
     mean subtracted, 10 PCs over a 700 ms window centred on the event; the fraction of
     variance of dx/dt explained (FVE) by the best skew-symmetric (rotational) M, and the
     jPCA-plane trajectories (paper Fig. 1C-E);
  2. the FVE of dx/dt by the best unconstrained linear M on the same 10 PCs (Fig. 1F), both
     cross-validated across conditions (k-fold over conditions, 5 by default), plus the
     paper's window-shift control (the 700 ms window slid -350..+350 ms; Fig. 1-S2);
  3. tangling Q (Russo et al. 2018) of the soft-normalized neural PCs vs the range-normalized
     joint-angle position / velocity / acceleration PCs, -200..+100 ms around the event, per
     state, across subspace dimensionalities (reported at 20; Fig. 3A,B,D and 3-S1).

Results are written per session to ``neural_dynamics/`` (a human-readable JSON summary + a
companion .npz holding the condition-averaged data, PC / jPC trajectories, fitted dynamics
matrices and per-state Q values), in the same style as ``space_similarity/``
(analysis.neural_kinematic_alignment); existing outputs are skipped unless overwrite, and the
figures are drawn from the saved files into ``<session>/prehension_plots/``.

Left out: the LFADS + Kalman-filter decoding (needs a deep-learning stack), the M1 vs
somatosensory comparison (one area per session here), and the object clustering (the
conditions are the GROUP_COLUMN values).  See documentation/neural_dynamics.md.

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
import re

import numpy as np
import scipy.ndimage

from .. import meta_session
from ..tools import io, plotting
from ..tools import population_dynamics as popdyn
from ..tools.cmd_args import resolve_meta_arg
from ..tools.logs import rs, ws
from ..neural_processing.common.spikes import GROUP_COLUMN, fit_session_drift, drift_offset
from ..neural_processing.common.population import MIN_RATE_HZ
from ..neural_plotting.common.behaviour import get_target_force
from ..neural_plotting.common.pooling import load_session_trials
from .encoding import (
    _load_predictor, _component_exists, _suffix, _joint_group_suffix, JOINT_GROUPS,
    DEFAULT_JOINT_GROUP)
from .neural_kinematic_alignment import _trial_event_time, _jsonify, MOVEMENT_ONSET

NEURAL_DYNAMICS_SUBDIR = 'neural_dynamics'

# Alignment event: the maximum grip aperture (timepoints.csv 'MGA_time', within 0.5 s before
# the first grasp) is the closest match to the paper's grasp alignment (maximum aperture).
# Any timepoints.csv / meta_session 'ttl_to_*' column, or MOVEMENT_ONSET, may be used instead;
# ALIGN_EVENTS are the suggested alternatives (the paper's alignment control, Fig. 1-S2B).
ALIGN_EVENT = 'MGA_time'
ALIGN_EVENTS = (ALIGN_EVENT, MOVEMENT_ONSET, 'first_grasp_start')

# Preprocessing (paper: 10 ms bins, trial average, then a 25 ms SD Gaussian)
FILTER_SIGMA = 0.025        # s, Gaussian smoothing of the condition-averaged rates
MIN_TRIALS = 3              # a condition needs at least this many trials
MIN_CONDITIONS = 3          # cross-condition mean subtraction + CV need >= 3 conditions

# jPCA / linear dynamics (paper: 10 PCs, 700 ms window centred on the event, 5-fold CV)
N_PCS = 10
JPCA_WINDOW = (-0.35, 0.35)
WINDOW_SHIFT_MAX = 0.35     # s, the window-shift control slides the window by +/- this
WINDOW_SHIFT_STEP = 0.05    # s; 0 disables the sweep
N_FOLDS = 5
N_PLANES_PLOT = 2           # jPCA planes drawn

# Tangling (paper: -200..+100 ms around the event, reported at 20 PCs for grasp)
TANGLING_WINDOW = (-0.2, 0.1)
N_PCS_TANGLING = 20
TANGLING_DIMS = (1, 2, 3, 4, 6, 8, 10, 12, 15, 20)

# Kinematics: the joint angles of the joint group (velocity / acceleration derived)
KINEMATIC_SIGNAL = 'joint_angles'
KINEMATIC_DERIVATIVES = ('position', 'velocity', 'acceleration')


# ======================================================================================
# Session data assembly: condition-averaged rates + kinematics aligned to an event
# ======================================================================================
def _pooled_window(jpca_window, shifts, tangling_window, filter_sigma):
    """(lo, hi) s around the event covering every analysis window, plus a smoothing margin.

    The jPCA window slid by every window shift and the tangling window, widened by 3 SD of the
    rate smoothing (at least 50 ms), so neither the smoothing nor the one-sided kinematic
    derivatives at the pooled edges (np.gradient) reach an analysed bin.
    """
    margin = max(3.0 * (filter_sigma or 0.0), 0.05)
    lo = min(jpca_window[0] + float(np.min(shifts)), tangling_window[0]) - margin
    hi = max(jpca_window[1] + float(np.max(shifts)), tangling_window[1]) + margin
    return lo, hi


def _trial_kinematics(trial, tp, times, joint_group):
    """(channel names, joint angles (n_times, n_channels)) at tp + times, or None.

    None when the trial has no joint-angle file, it cannot be read, or it does not cover the
    whole window (no extrapolation).
    """
    if not _component_exists(trial, KINEMATIC_SIGNAL):
        return None
    try:
        t, names, values = _load_predictor(trial, KINEMATIC_SIGNAL, joint_group)
    except Exception as e:  # noqa: BLE001
        ws('Trial {}: could not read {} ({}); no kinematics.'.format(
            trial.trial_number, KINEMATIC_SIGNAL, e))
        return None
    t = np.asarray(t, dtype=float)
    at = tp + times
    if t.size < 2 or t[0] > at[0] or t[-1] < at[-1]:
        return None
    return list(names), np.column_stack([np.interp(at, t, v) for v in values])


def pool_dynamics_conditions(server, processed_server, session, align_event=ALIGN_EVENT,
                             group_column=GROUP_COLUMN, window=(-1.0, 1.0), bin_width=None,
                             filter_sigma=FILTER_SIGMA, joint_group=DEFAULT_JOINT_GROUP,
                             min_trials=MIN_TRIALS, min_rate=None, use_threshold_crossings=False,
                             drift_correct=False):
    """Condition-averaged firing rates and joint kinematics of a session, aligned to an event.

    Loads the session's successful trials (load_session_trials: positional TTL pairing with the
    meta_neural / meta_structure skips), keeps those with a valid `align_event` time
    (_trial_event_time), and bins every unit's spikes on a grid of `bin_width` (default the
    kinematic period 1/fps) spanning `window` (s) around the event (a bin centred on the event;
    the linear session drift subtracted when drift_correct).  The joint angles of the
    `joint_group` are sampled on the same grid; when any trial has them, only the trials with
    kinematics covering the window are used, so the neural and kinematic averages come from the
    same trials (otherwise the kinematics are None and tangling is skipped).  Trials are grouped
    by the object property `group_column`, conditions with fewer than `min_trials` trials are
    dropped, and each condition is averaged; the averaged rates are then Gaussian-smoothed
    (`filter_sigma` s; the paper averages, then smooths) and units whose mean rate is at or below
    `min_rate` Hz (None -> meta_neural 'min_rate', else MIN_RATE_HZ) are dropped.  The
    kinematics are the averaged angles with their velocity and acceleration (np.gradient).

    Returns a dict: 'times' (T,) s from the event, 'conditions' (C,), 'counts' (C,), 'rates'
    (C, T, N) Hz, 'unit_ids', 'kinematics' (C, T, 3M) or None, 'kinematic_names', 'bin_width',
    'fps', 'n_trials', 'min_rate'.  Raises ValueError when fewer than MIN_CONDITIONS
    conditions or no unit survive.
    """
    sdata = load_session_trials(server, processed_server, session,
                                use_threshold_crossings=use_threshold_crossings)
    fps = float(sdata['mstruct'].get('fps') or 0) or None
    if bin_width is None:
        if not fps:
            raise ValueError("bin_width not given and no 'fps' in meta_structure for {}.".format(
                session))
        bin_width = 1.0 / fps
    min_rate = resolve_meta_arg(min_rate, sdata['meta_neural'], 'min_rate', MIN_RATE_HZ)

    times = np.arange(int(np.floor(window[0] / bin_width)),
                      int(np.ceil(window[1] / bin_width)) + 1) * bin_width
    edges = np.append(times - bin_width / 2, times[-1] + bin_width / 2)
    slopes, t_ref = (fit_session_drift(sdata['spikes'], sdata['events_time'])
                     if drift_correct else (None, 0.0))
    selection = sdata['neuron_selection']

    rows, kin_names = [], None
    for trial in sdata['trials']:
        tp = _trial_event_time(trial, align_event)
        if not np.isfinite(tp):
            continue
        label = get_target_force(sdata['mobject'], trial.object_id, group_column)
        rate = np.column_stack([
            np.histogram(np.asarray(trial.spikes[sel]) - tp, bins=edges)[0] / bin_width
            - drift_offset(slopes, t_ref, sel, trial.ttl_start) for sel in selection])
        kin = _trial_kinematics(trial, tp, times, joint_group)
        if kin is not None:
            kin_names = kin[0] if kin_names is None else kin_names
            kin = kin[1] if kin[0] == kin_names else None
        rows.append((label, rate, kin))
    if not rows:
        raise ValueError("No successful trial with a '{}' time.".format(align_event))

    with_kin = [r for r in rows if r[2] is not None]
    if with_kin:
        if len(with_kin) < len(rows):
            rs('{}: {} / {} trial(s) have kinematics covering the window; using those.'.format(
                session, len(with_kin), len(rows)))
        rows = with_kin
    else:
        ws('{}: no trial has {} covering the window; tangling vs kinematics is skipped.'.format(
            session, KINEMATIC_SIGNAL))
    labels = [r[0] for r in rows]
    conditions, rates, counts = popdyn.condition_average([r[1] for r in rows], labels,
                                                         min_trials)
    if conditions.size < MIN_CONDITIONS:
        raise ValueError('{} condition(s) of {!r} with >= {} trials; jPCA needs >= {} (try '
                         'another --group_column).'.format(conditions.size, group_column,
                                                           min_trials, MIN_CONDITIONS))
    if filter_sigma and filter_sigma > 0:
        rates = scipy.ndimage.gaussian_filter1d(rates, filter_sigma / bin_width, axis=1)
    keep = np.flatnonzero(rates.mean(axis=(0, 1)) > float(min_rate))
    if keep.size == 0:
        raise ValueError('No unit with a mean rate above {} Hz.'.format(min_rate))
    rs('{}: {} trial(s), conditions {} ({} trials each), {} / {} unit(s) above {} Hz.'.format(
        session, int(counts.sum()), conditions.tolist(), counts.tolist(), keep.size,
        rates.shape[2], min_rate))

    kinematics, kinematic_names = None, []
    if with_kin:
        _, angles, _ = popdyn.condition_average([r[2] for r in rows], labels, min_trials)
        velocity = np.gradient(angles, bin_width, axis=1)
        kinematics = np.concatenate(
            [angles, velocity, np.gradient(velocity, bin_width, axis=1)], axis=2)
        kinematic_names = ['{}:{}'.format(n, d) for d in KINEMATIC_DERIVATIVES
                           for n in kin_names]
    return {'times': times, 'conditions': conditions, 'counts': counts,
            'rates': rates[:, :, keep], 'unit_ids': [sdata['neuron_labels'][i] for i in keep],
            'kinematics': kinematics, 'kinematic_names': kinematic_names,
            'bin_width': float(bin_width), 'fps': fps, 'n_trials': int(counts.sum()),
            'min_rate': float(min_rate)}


# ======================================================================================
# The analyses on the pooled condition averages
# ======================================================================================
def _crop(X, times, window):
    """X (C, T, ...) and times restricted to window (s, inclusive, bin-tolerant)."""
    tol = 1e-6
    keep = (times >= window[0] - tol) & (times <= window[1] + tol)
    return X[:, keep], times[keep]


def _mean_sem(values):
    """(mean, standard error) of the finite values (SEM NaN with fewer than two)."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if not v.size:
        return np.nan, np.nan
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else np.nan


def window_shifts(shift_max=WINDOW_SHIFT_MAX, shift_step=WINDOW_SHIFT_STEP):
    """The window-shift control's offsets (s): -shift_max..+shift_max by shift_step (or [0])."""
    if not shift_step or shift_step <= 0 or not shift_max:
        return np.array([0.0])
    n = int(np.floor(shift_max / shift_step + 1e-9))
    return np.arange(-n, n + 1) * float(shift_step)


def compute_dynamics(pooled, jpca_window=JPCA_WINDOW, shift_max=WINDOW_SHIFT_MAX,
                     shift_step=WINDOW_SHIFT_STEP, tangling_window=TANGLING_WINDOW,
                     n_pcs=N_PCS, n_pcs_tangling=N_PCS_TANGLING, tangling_dims=TANGLING_DIMS,
                     soft_norm=popdyn.SOFT_NORM, n_folds=N_FOLDS,
                     tangling_alpha=popdyn.TANGLING_ALPHA, seed=None):
    """Run jPCA, the linear-dynamics fit, the window-shift control and tangling on `pooled`.

    `pooled` is a pool_dynamics_conditions dict.  jPCA / linear dynamics (popdyn.jpca) run on
    the rates within `jpca_window` (s from the event) with `n_pcs` PCs, soft_norm and n_folds
    across conditions; the window-shift control reruns them with the window slid by
    window_shifts(shift_max, shift_step).  Tangling (popdyn.tangling_by_dimension) compares the
    neural PCs (soft-normalized) with the kinematic PCs (range-normalized) within
    `tangling_window` for every dimension in tangling_dims + n_pcs_tangling, and the per-state
    neural / kinematic Q at the largest common dimension <= n_pcs_tangling are compared by
    log(Q_neural / Q_kinematic) (negative = neural less tangled, the reach signature).
    Returns {'jpca': popdyn.jpca dict + 'times', 'sweep': {...}, 'tangling': {...} or None}.
    """
    times, dt, rates = pooled['times'], pooled['bin_width'], pooled['rates']
    X, t_jpca = _crop(rates, times, jpca_window)
    jp = popdyn.jpca(X, dt, n_pcs, soft_norm, True, n_folds, seed)
    jp['times'] = t_jpca

    shifts = window_shifts(shift_max, shift_step)
    sweep = {'shifts': shifts, 'cv_fve_skew': [], 'cv_fve_linear': []}
    for s in shifts:
        Xs, _ = _crop(rates, times, (jpca_window[0] + s, jpca_window[1] + s))
        cv = popdyn.jpca(Xs, dt, n_pcs, soft_norm, True, n_folds, seed)['cv']
        sweep['cv_fve_skew'].append(cv['cv_fve_skew'])
        sweep['cv_fve_linear'].append(cv['cv_fve_linear'])
    sweep = {k: np.array(v) for k, v in sweep.items()}   # (n_shifts, n_folds) per FVE

    tang = None
    if pooled.get('kinematics') is not None:
        Xn, t_tang = _crop(rates, times, tangling_window)
        Xk, _ = _crop(pooled['kinematics'], times, tangling_window)
        dims = sorted(set(int(d) for d in tangling_dims) | {int(n_pcs_tangling)})
        neural = popdyn.tangling_by_dimension(Xn, dt, dims, soft_norm, tangling_alpha)
        kinem = popdyn.tangling_by_dimension(Xk, dt, dims, 0.0, tangling_alpha)
        common = [int(d) for d in neural['dims'] if d in set(kinem['dims'].tolist())]
        if not common:
            ws('Tangling: no subspace dimension shared by the neural {} and kinematic {} '
               'sweeps; skipped.'.format(neural['dims'].tolist(), kinem['dims'].tolist()))
            return {'jpca': jp, 'sweep': sweep, 'tangling': None}
        reported = max([d for d in common if d <= n_pcs_tangling] or common[:1])
        q_n = neural['Q'][list(neural['dims']).index(reported)]
        q_k = kinem['Q'][list(kinem['dims']).index(reported)]
        with np.errstate(divide='ignore', invalid='ignore'):
            log_ratio = np.log(q_n / q_k)
        tang = {'times': t_tang[:-1], 'neural': neural, 'kinematic': kinem,
                'reported_dim': int(reported), 'q_neural': q_n, 'q_kinematic': q_k,
                'log_ratio': log_ratio}
    return {'jpca': jp, 'sweep': sweep, 'tangling': tang}


# ======================================================================================
# File output / reading (neural_dynamics/)
# ======================================================================================
def neural_dynamics_dir(processed_server, session):
    """Path to a session's neural_dynamics/ output folder."""
    return os.path.join(processed_server, session, NEURAL_DYNAMICS_SUBDIR)


def _group_suffix(group_column):
    """Filename suffix for a non-default condition column ('' for GROUP_COLUMN)."""
    if not group_column or group_column == GROUP_COLUMN:
        return ''
    return '_' + re.sub(r'[^0-9A-Za-z_]+', '', group_column)


def dynamics_paths(processed_server, session, align_event=ALIGN_EVENT, group_column=GROUP_COLUMN,
                   use_threshold_crossings=False, joint_group=DEFAULT_JOINT_GROUP):
    """(json_path, npz_path) of a session's result for an alignment event / conditions / group."""
    base = 'dynamics_{}{}{}{}'.format(align_event, _group_suffix(group_column),
                                      _joint_group_suffix(joint_group),
                                      _suffix(use_threshold_crossings))
    directory = neural_dynamics_dir(processed_server, session)
    return os.path.join(directory, base + '.json'), os.path.join(directory, base + '.npz')


def _fve_summary(values):
    """JSON block of per-fold FVE values: the folds, their mean and SEM."""
    mean, sem = _mean_sem(values)
    return {'folds': _jsonify(np.asarray(values)), 'mean': _jsonify(mean), 'sem': _jsonify(sem)}


def save_dynamics(processed_server, session, pooled, result, params, align_event=ALIGN_EVENT,
                  group_column=GROUP_COLUMN, use_threshold_crossings=False,
                  joint_group=DEFAULT_JOINT_GROUP):
    """Write one session's result to neural_dynamics/: JSON summary + companion .npz.

    The JSON holds the headline numbers (in-sample and cross-validated FVE of the rotational and
    linear fits, jPCA plane frequencies / variance, the window-shift curves, the tangling
    summary per dimension and the neural vs kinematic log-ratio) and the run parameters; the
    .npz holds the arrays the figures are drawn from -- the condition-averaged rates and
    kinematics, the PC / jPC trajectories, the dynamics matrices, the per-fold sweep FVEs and
    the per-state Q values.
    """
    json_path, npz_path = dynamics_paths(processed_server, session, align_event, group_column,
                                         use_threshold_crossings, joint_group)
    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    jp, sweep, tang = result['jpca'], result['sweep'], result['tangling']
    folds = [pooled['conditions'][f].tolist() for f in jp['cv']['folds']]
    payload = {
        'session': session, 'align_event': align_event, 'group_column': group_column,
        'source': 'threshold_crossings' if use_threshold_crossings else 'sorted',
        'joint_group': joint_group, 'bin_width_s': pooled['bin_width'], 'fps': pooled['fps'],
        'n_trials': pooled['n_trials'], 'conditions': _jsonify(pooled['conditions']),
        'trials_per_condition': _jsonify(pooled['counts']), 'n_units': len(pooled['unit_ids']),
        'min_rate_hz': pooled['min_rate'],
        'jpca': {
            'window_s': list(params['jpca_window']), 'n_pcs': int(jp['scores'].shape[2]),
            'explained_variance_ratio': _jsonify(jp['pca']['explained_variance_ratio']),
            'fve_rotational_in_sample': _jsonify(jp['fve_skew']),
            'fve_linear_in_sample': _jsonify(jp['fve_linear']),
            'cv_fve_rotational': _fve_summary(jp['cv']['cv_fve_skew']),
            'cv_fve_linear': _fve_summary(jp['cv']['cv_fve_linear']),
            'cv_test_conditions': _jsonify(folds),
            'plane_frequency_hz': _jsonify(jp['plane_frequency_hz']),
            'plane_variance_fraction': _jsonify(jp['plane_variance'])},
        'window_sweep': {
            'shifts_s': _jsonify(sweep['shifts']),
            'cv_fve_rotational_mean': _jsonify([_mean_sem(v)[0] for v in sweep['cv_fve_skew']]),
            'cv_fve_linear_mean': _jsonify([_mean_sem(v)[0] for v in sweep['cv_fve_linear']])},
        'tangling': None,
        'params': _jsonify(params),
        'npz': os.path.basename(npz_path),
    }
    arrays = {
        'times': pooled['times'], 'conditions': pooled['conditions'],
        'counts': pooled['counts'], 'rates': pooled['rates'],
        'unit_ids': np.array([str(u) for u in pooled['unit_ids']]),
        'jpca_times': jp['times'], 'jpca_scores': jp['scores'],
        'jpca_projection': jp['projection'], 'jpca_planes': jp['planes'],
        'jpca_pca_basis': jp['pca']['basis'], 'jpca_norm_factors': jp['norm_factors'],
        'jpca_evr': jp['pca']['explained_variance_ratio'], 'jpca_M_skew': jp['M_skew'],
        'jpca_M_linear': jp['M_linear'], 'jpca_cv_fve_skew': jp['cv']['cv_fve_skew'],
        'jpca_cv_fve_linear': jp['cv']['cv_fve_linear'],
        'jpca_plane_frequency_hz': jp['plane_frequency_hz'],
        'jpca_plane_variance': jp['plane_variance'], 'sweep_shifts': sweep['shifts'],
        'sweep_cv_fve_skew': sweep['cv_fve_skew'],
        'sweep_cv_fve_linear': sweep['cv_fve_linear']}
    if pooled.get('kinematics') is not None:
        arrays['kinematics'] = pooled['kinematics']
        arrays['kinematic_names'] = np.array(pooled['kinematic_names'])
    if tang is not None:
        lr = tang['log_ratio'][np.isfinite(tang['log_ratio'])]
        payload['tangling'] = {
            'window_s': list(params['tangling_window']), 'alpha': params['tangling_alpha'],
            'kinematics': '{} {} ({})'.format(KINEMATIC_SIGNAL, '/'.join(KINEMATIC_DERIVATIVES),
                                             joint_group),
            'n_kinematic_channels': int(pooled['kinematics'].shape[2]),
            'reported_dim': tang['reported_dim'],
            'dims_neural': _jsonify(tang['neural']['dims']),
            'dims_kinematic': _jsonify(tang['kinematic']['dims']),
            'median_q_neural': _jsonify(np.median(tang['neural']['Q'], axis=(1, 2))),
            'median_q_kinematic': _jsonify(np.median(tang['kinematic']['Q'], axis=(1, 2))),
            'mean_log_ratio': _jsonify(lr.mean() if lr.size else np.nan),
            'median_log_ratio': _jsonify(np.median(lr) if lr.size else np.nan),
            'fraction_neural_less_tangled': _jsonify(
                np.mean(tang['q_neural'] < tang['q_kinematic'])),
            'log_ratio_note': 'log(Q_neural / Q_kinematic) per state at reported_dim: < 0 -> '
                              'neural less tangled than the kinematics (autonomous-dynamics '
                              'signature, as in reach); >= 0 -> as tangled or more (grasp).'}
        arrays.update({
            'tangling_times': tang['times'], 'tangling_dims_neural': tang['neural']['dims'],
            'tangling_dims_kinematic': tang['kinematic']['dims'],
            'tangling_q_neural': tang['neural']['Q'],
            'tangling_q_kinematic': tang['kinematic']['Q'],
            'tangling_reported_q_neural': tang['q_neural'],
            'tangling_reported_q_kinematic': tang['q_kinematic'],
            'tangling_log_ratio': tang['log_ratio']})
    io.save_json(payload, json_path)
    np.savez_compressed(npz_path, **{k: np.asarray(v) for k, v in arrays.items()})
    rs('Wrote neural dynamics [{}] -> {}'.format(align_event, os.path.basename(json_path)))
    return json_path


def load_dynamics(processed_server, session, align_event=ALIGN_EVENT, group_column=GROUP_COLUMN,
                  use_threshold_crossings=False, joint_group=DEFAULT_JOINT_GROUP,
                  with_arrays=False):
    """Read a saved session result (JSON, plus its .npz as 'arrays' when with_arrays), or None."""
    json_path, npz_path = dynamics_paths(processed_server, session, align_event, group_column,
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
def run_dynamics(server, processed_server, sessions, align_event=ALIGN_EVENT,
                 group_column=GROUP_COLUMN, bin_width=None, filter_sigma=FILTER_SIGMA,
                 jpca_window=JPCA_WINDOW, shift_max=WINDOW_SHIFT_MAX,
                 shift_step=WINDOW_SHIFT_STEP, tangling_window=TANGLING_WINDOW, n_pcs=N_PCS,
                 n_pcs_tangling=N_PCS_TANGLING, tangling_dims=TANGLING_DIMS,
                 soft_norm=popdyn.SOFT_NORM, n_folds=N_FOLDS,
                 tangling_alpha=popdyn.TANGLING_ALPHA, min_trials=MIN_TRIALS,
                 joint_group=DEFAULT_JOINT_GROUP, use_threshold_crossings=False,
                 drift_correct=False, seed=None, overwrite=False):
    """Compute and save the population-dynamics results for each session.

    For every session (empty `sessions` -> all under processed_server) whose result is absent
    (or with `overwrite`): pool_dynamics_conditions over a window covering every analysis window
    (plus a smoothing margin), compute_dynamics, save_dynamics.  Sessions that cannot be used are
    skipped with a warning.  Returns the list of written JSON paths.
    """
    if joint_group not in JOINT_GROUPS:
        raise ValueError('Unknown joint_group {!r}; expected one of {}.'.format(
            joint_group, sorted(JOINT_GROUPS)))
    found = sessions if sessions else meta_session.find_session_dirs(processed_server)
    params = {'jpca_window': tuple(jpca_window), 'shift_max': shift_max,
              'shift_step': shift_step, 'tangling_window': tuple(tangling_window),
              'n_pcs': n_pcs, 'n_pcs_tangling': n_pcs_tangling,
              'tangling_dims': list(tangling_dims), 'soft_norm': soft_norm, 'n_folds': n_folds,
              'tangling_alpha': tangling_alpha, 'min_trials': min_trials,
              'filter_sigma': filter_sigma, 'bin_width': bin_width,
              'drift_correct': drift_correct, 'seed': seed}
    window = _pooled_window(jpca_window, window_shifts(shift_max, shift_step), tangling_window,
                            filter_sigma)
    written = []
    for session in found:
        if not overwrite and load_dynamics(processed_server, session, align_event, group_column,
                                           use_threshold_crossings, joint_group) is not None:
            rs('  {} [{}]: result exists; skipping (use --overwrite).'.format(
                session, align_event))
            continue
        try:
            pooled = pool_dynamics_conditions(
                server, processed_server, session, align_event, group_column, window,
                bin_width, filter_sigma, joint_group, min_trials,
                use_threshold_crossings=use_threshold_crossings, drift_correct=drift_correct)
            result = compute_dynamics(
                pooled, jpca_window, shift_max, shift_step, tangling_window, n_pcs,
                n_pcs_tangling, tangling_dims, soft_norm, n_folds, tangling_alpha, seed)
        except Exception as e:  # noqa: BLE001
            ws('Skipping {} [{}]: {}'.format(session, align_event, e))
            continue
        written.append(save_dynamics(processed_server, session, pooled, result, params,
                                     align_event, group_column, use_threshold_crossings,
                                     joint_group))
        _log_result(session, result)
    return written


def _log_result(session, result):
    """One-line log of the cross-validated FVEs and the tangling log-ratio."""
    cv = result['jpca']['cv']
    tang = result['tangling']
    lr = None if tang is None else tang['log_ratio'][np.isfinite(tang['log_ratio'])]
    rs('  {}: cv FVE rotational {:.3f}, linear {:.3f}; tangling log(Qn/Qk) {}.'.format(
        session, _mean_sem(cv['cv_fve_skew'])[0], _mean_sem(cv['cv_fve_linear'])[0],
        'n/a' if lr is None or not lr.size else '{:+.2f} (dim {})'.format(
            lr.mean(), tang['reported_dim'])))


def dynamics_analysis(server, processed_server, sessions, overwrite=False, save=True, **kwargs):
    """Compute + save (unless present and not overwrite), then plot from the saved files.

    The top level the driver script calls: run_dynamics then plot_dynamics.  `kwargs` go to
    run_dynamics (the alignment event, condition column, joint group and neural source also
    select the files plot_dynamics reads).  Returns the list of figures.
    """
    run_dynamics(server, processed_server, sessions, overwrite=overwrite, **kwargs)
    return plot_dynamics(
        processed_server, sessions, align_event=kwargs.get('align_event', ALIGN_EVENT),
        group_column=kwargs.get('group_column', GROUP_COLUMN),
        use_threshold_crossings=kwargs.get('use_threshold_crossings', False),
        joint_group=kwargs.get('joint_group', DEFAULT_JOINT_GROUP), save=save)


# ======================================================================================
# Plotting from the saved files
# ======================================================================================
def plot_dynamics(processed_server, sessions, align_event=ALIGN_EVENT, group_column=GROUP_COLUMN,
                  use_threshold_crossings=False, joint_group=DEFAULT_JOINT_GROUP, save=True):
    """Draw each session's saved result, reading straight from neural_dynamics/.

    Per session: the jPCA-plane trajectories per condition (_draw_jpca_planes), the jPCA PCs
    through time (neural_plotting.common.traces.plot_pcs_through_time), the FVE of the
    rotational vs linear fits with the window-shift control (_draw_fve) and, when kinematics
    were available, the tangling comparison (_draw_tangling).  Figures go to
    <session>/prehension_plots/ unless save is False.  Returns the list of figures.
    """
    from ..neural_plotting.common.traces import plot_pcs_through_time

    found = sessions if sessions else meta_session.find_session_dirs(processed_server)
    figures = []
    for session in found:
        data = load_dynamics(processed_server, session, align_event, group_column,
                             use_threshold_crossings, joint_group, with_arrays=True)
        if data is None or 'arrays' not in data:
            ws('No saved neural-dynamics files for session {} [{}]; run the analysis '
               'first.'.format(session, align_event))
            continue
        save_dir = os.path.join(processed_server, session, 'prehension_plots') if save else None
        name = os.path.splitext(data['npz'])[0]
        arrays = data['arrays']
        figures.append(_draw_jpca_planes(session, data, save_dir, name))
        figures.append(plot_pcs_through_time(
            arrays['jpca_scores'], arrays['jpca_times'], arrays['conditions'].tolist(),
            float(np.max(arrays['conditions'])), arrays['jpca_evr'], align_event, name,
            save_dir, group_column))
        figures.append(_draw_fve(session, data, save_dir, name))
        if 'tangling_q_neural' in arrays:
            figures.append(_draw_tangling(session, data, save_dir, name))
    return figures


def _condition_colors(conditions):
    """(cmap, norm, per-condition colours) on the shared condition colour scale (traces)."""
    from ..neural_plotting.common.traces import _condition_cmap

    conditions = [float(c) for c in conditions]
    return _condition_cmap(conditions, max(conditions))


def _save_figure(fig, save_dir, name, tag, session):
    """Save fig as <name>_<tag> (PNG + PDF) into save_dir; no-op when save_dir is None."""
    if save_dir is not None:
        plotting.savefig(save_dir, '{}_{}'.format(name, tag), fig=fig)
        rs('Saved neural-dynamics {} figure for session {}.'.format(tag, session))


def _draw_jpca_planes(session, data, save_dir, name):
    """Trajectories of every condition in the first N_PLANES_PLOT jPCA planes (paper Fig. 1C,D).

    One panel per plane: each condition's trajectory over the jPCA window (o = start, arrow =
    direction at the end), coloured by condition; axes labelled with the plane's rotation
    frequency and share of the PC variance.  Rotational dynamics show as condition trajectories
    rotating consistently (counter-clockwise by construction) about the origin.
    """
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    arrays, jp = data['arrays'], data['jpca']
    proj = arrays['jpca_projection']
    n = min(N_PLANES_PLOT, proj.shape[2] // 2)
    cmap, norm, colors = _condition_colors(arrays['conditions'])
    fig, axs = plt.subplots(1, max(n, 1), squeeze=False, figsize=(6.2 * max(n, 1), 5.6))
    axs = axs[0]
    for i, ax in enumerate(axs[:n]):
        for c, color in enumerate(colors):
            x, y = proj[c, :, 2 * i], proj[c, :, 2 * i + 1]
            ax.plot(x, y, color=color, linewidth=1.5)
            ax.plot(x[0], y[0], 'o', color=color, markersize=5)
            ax.annotate('', xy=(x[-1], y[-1]), xytext=(x[-2], y[-2]),
                        arrowprops={'arrowstyle': '-|>', 'color': color, 'lw': 1.5})
        freq = arrays['jpca_plane_frequency_hz'][i]
        var = arrays['jpca_plane_variance'][i]
        ax.set_xlabel('jPC{}'.format(2 * i + 1), fontsize=9)
        ax.set_ylabel('jPC{}'.format(2 * i + 2), fontsize=9)
        ax.set_title('jPCA plane {}: {:.2f} Hz, {:.0f}% of PC variance'.format(
            i + 1, freq, 100 * var), fontsize=9)
        ax.set_aspect('equal', adjustable='datalim')
        ax.axhline(0.0, color='0.8', linewidth=0.6)
        ax.axvline(0.0, color='0.8', linewidth=0.6)
        ax.tick_params(labelsize=6)
    if n == 0:
        axs[0].axis('off')
    rot, lin = jp['cv_fve_rotational'], jp['cv_fve_linear']
    fig.suptitle('jPCA ({} PCs, {:+.2f}..{:+.2f} s from {}): cv FVE rotational {}, linear {} '
                 '-- {}'.format(jp['n_pcs'], jp['window_s'][0], jp['window_s'][1],
                                data['align_event'], _fmt(rot['mean']), _fmt(lin['mean']),
                                session), fontsize=10)
    fig.tight_layout(rect=(0, 0, 0.92, 0.94))
    fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), ax=list(axs), fraction=0.03,
                 pad=0.02).set_label(data['group_column'])
    _save_figure(fig, save_dir, name, 'jpca', session)
    return fig


def _fmt(value, spec='{:.3f}'):
    """Format a possibly-missing (None / NaN) number."""
    return 'n/a' if value is None or not np.isfinite(value) else spec.format(value)


def _draw_fve(session, data, save_dir, name):
    """FVE of dx/dt: rotational vs unconstrained linear fit, and vs the window shift (Fig. 1E,F).

    Left: cross-validated FVE (bars = mean +/- SEM over the condition folds, dots = folds, open
    diamonds = in-sample).  Right: the window-shift control -- the cross-validated FVE of both
    fits with the 700 ms window slid around the alignment event (mean +/- SEM over folds).
    """
    import matplotlib.pyplot as plt

    arrays, jp = data['arrays'], data['jpca']
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={'width_ratios': (1, 1.6)})
    series = (('rotational', 'jpca_cv_fve_skew', 'fve_rotational_in_sample', 'C0'),
              ('linear', 'jpca_cv_fve_linear', 'fve_linear_in_sample', 'C1'))
    for k, (label, key, key_in, color) in enumerate(series):
        folds = arrays[key]
        mean, sem = _mean_sem(folds)
        axs[0].bar(k, mean, yerr=0.0 if not np.isfinite(sem) else sem, width=0.6, color=color,
                   alpha=0.6, capsize=4)
        axs[0].plot(np.full(folds.size, k) + np.linspace(-0.12, 0.12, folds.size), folds, 'k.',
                    markersize=5)
        if jp.get(key_in) is not None:
            axs[0].plot(k, jp[key_in], 'D', mfc='none', mec='k', markersize=7,
                        label='in-sample' if k == 0 else None)
    axs[0].set_xticks([0, 1])
    axs[0].set_xticklabels(['rotational\n(skew-symmetric M)', 'linear\n(unconstrained M)'],
                           fontsize=8)
    axs[0].set_ylabel('FVE of dx/dt (cv across conditions)', fontsize=8)
    axs[0].axhline(0.0, color='0.6', linewidth=0.8, linestyle=':')
    axs[0].legend(fontsize=7)
    axs[0].set_title('{} PCs, {} fold(s)'.format(jp['n_pcs'], arrays['jpca_cv_fve_skew'].size),
                     fontsize=9)

    shifts = arrays['sweep_shifts']
    for key, label, color in (('sweep_cv_fve_skew', 'rotational', 'C0'),
                              ('sweep_cv_fve_linear', 'linear', 'C1')):
        stats = np.array([_mean_sem(row) for row in arrays[key]])
        axs[1].plot(shifts, stats[:, 0], '-o', color=color, markersize=3, label=label)
        sem = np.nan_to_num(stats[:, 1])
        axs[1].fill_between(shifts, stats[:, 0] - sem, stats[:, 0] + sem, color=color,
                            alpha=0.2, linewidth=0)
    axs[1].axvline(0.0, color='k', linewidth=0.8, linestyle='--')
    axs[1].axhline(0.0, color='0.6', linewidth=0.8, linestyle=':')
    axs[1].set_xlabel('window centre (s from {})'.format(data['align_event']), fontsize=8)
    axs[1].set_ylabel('cv FVE of dx/dt', fontsize=8)
    axs[1].set_title('window-shift control ({:.0f} ms window)'.format(
        1000 * (jp['window_s'][1] - jp['window_s'][0])), fontsize=9)
    axs[1].legend(fontsize=7)
    for ax in axs:
        ax.tick_params(labelsize=6)
    fig.suptitle('Linear vs rotational dynamics of the population response -- {}'.format(
        session), fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    _save_figure(fig, save_dir, name, 'fve', session)
    return fig


def _draw_tangling(session, data, save_dir, name):
    """Neural vs kinematic tangling (paper Fig. 3A,B,D and Fig. 3-S1).

    Left: Q of each state (condition x time) for the neural vs the kinematic trajectories at the
    reported dimension, coloured by condition, with the unity line (points above it: neural more
    tangled).  Middle: median Q (with the interquartile range) vs subspace dimension for both.
    Right: the distribution of log(Q_neural / Q_kinematic) with its mean (< 0: neural less
    tangled -- the autonomous pattern-generator signature reported for reach).
    """
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    arrays, tang = data['arrays'], data['tangling']
    q_n, q_k = arrays['tangling_reported_q_neural'], arrays['tangling_reported_q_kinematic']
    cmap, norm, colors = _condition_colors(arrays['conditions'])
    fig, axs = plt.subplots(1, 3, figsize=(17, 5.0))

    ax = axs[0]
    for c, color in enumerate(colors):
        ax.scatter(q_k[c], q_n[c], s=10, color=color, alpha=0.8)
    finite = np.concatenate([q_n.ravel(), q_k.ravel()])
    finite = finite[np.isfinite(finite) & (finite > 0)]
    if finite.size:
        lims = (finite.min() / 1.5, finite.max() * 1.5)
        ax.plot(lims, lims, 'k--', linewidth=0.8)
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlim(*lims)
        ax.set_ylim(*lims)
    ax.set_xlabel('Q kinematics (joint angle pos / vel / acc)', fontsize=8)
    ax.set_ylabel('Q neural', fontsize=8)
    ax.set_title('per state, {} dims ({:+.2f}..{:+.2f} s)'.format(
        tang['reported_dim'], tang['window_s'][0], tang['window_s'][1]), fontsize=9)
    fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, fraction=0.04,
                 pad=0.02).set_label(data['group_column'])

    ax = axs[1]
    for key, label, color in (('neural', 'neural', 'C3'), ('kinematic', 'kinematics', 'C2')):
        dims, Q = arrays['tangling_dims_' + key], arrays['tangling_q_' + key]
        flat = Q.reshape(Q.shape[0], -1)
        lo, med, hi = np.percentile(flat, [25, 50, 75], axis=1)
        ax.plot(dims, med, '-o', color=color, markersize=3, label=label)
        ax.fill_between(dims, lo, hi, color=color, alpha=0.2, linewidth=0)
    ax.axvline(tang['reported_dim'], color='k', linewidth=0.8, linestyle='--')
    ax.set_yscale('log')
    ax.set_xlabel('subspace dimension (PCs)', fontsize=8)
    ax.set_ylabel('Q (median, IQR over states)', fontsize=8)
    ax.set_title('tangling vs dimensionality', fontsize=9)
    ax.legend(fontsize=7)

    ax = axs[2]
    lr = arrays['tangling_log_ratio']
    lr = lr[np.isfinite(lr)]
    if lr.size:
        ax.hist(lr, bins=30, color='0.5', edgecolor='white')
        ax.axvline(float(lr.mean()), color='k', linewidth=1.6,
                   label='mean {:+.2f}'.format(float(lr.mean())))
    ax.axvline(0.0, color='0.6', linewidth=0.8, linestyle=':')
    ax.set_xlabel('log(Q neural / Q kinematics)', fontsize=8)
    ax.set_ylabel('states', fontsize=8)
    fraction = tang.get('fraction_neural_less_tangled')
    ax.set_title('{} of states neural less tangled'.format(
        'n/a' if fraction is None else '{:.0f}%'.format(100 * fraction)), fontsize=9)
    ax.legend(fontsize=7)
    for ax in axs:
        ax.tick_params(labelsize=6)
    fig.suptitle('Tangling: neural population vs {} -- {} (aligned to {})'.format(
        tang['kinematics'], session, data['align_event']), fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    _save_figure(fig, save_dir, name, 'tangling', session)
    return fig
