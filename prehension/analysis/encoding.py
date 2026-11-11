#!python3
# -*- coding: utf-8 -*-
"""
Poisson GLM encoding models of individual neurons / channels, per session.

For a session, assembles a continuous design across the session's trials -- each unit's
binned firing rate as the response (unsmoothed by default; FILTER_SIGMA), and a behavioural
signal (joint angles, joint velocity, digit or segment forces, torques) resampled onto the
same bins as the covariates -- and fits a cross-validated Poisson GLM per unit
(tools.encoding), scoring each with the deviance-based pseudo-R2 and its
predictor-count-adjusted variant.  The
per-unit performance and the full fit specification are written, human-readably, to the
session's ``encoding/`` folder, one file per predictor (and per neural source).

Predictors are the base signals plus combined groups (PREDICTOR_GROUPS -- position+velocity,
position+torque and position+segment_forces -- whose channels are concatenated into one
design).  The per-DOF predictors (position, velocity, torques) use only the right-arm
independent joint DOFs (channel names starting ``ra_`` and not ending ``_d``); see
_filter_ra_dofs.

optimal_lag sweeps the input<->output lag (as in the manuscript), picks each unit's
pR2-maximizing lag, and saves the per-unit lags and their session mode; when that file is
present, encoding_models applies the session mode lag for that predictor.

Each fit can be restricted to a sub-period of every trial (PERIODS): the whole trial
('all'), the reach-grasp-retreat movement ('active_movement'), the grasp itself
('active_grasp') or the movement without the grasp ('active_movement_no_grasp': the reach and
the retreat, kept as two separate segments per trial), with the windows read per trial from
timepoints.csv (create_timepoints).
The period is recorded in each output file and appended to its name ('all' stays
unsuffixed); when no period is requested each predictor uses its DEFAULT_PERIODS entry.

Bins default to the session's kinematic/video rate (1/mstruct['fps']); lags are anti-causal
(positive = the covariate follows the firing rate).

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

import numpy as np
import scipy.signal

from ..tools import io, filters
from ..tools.logs import rs, ws
from ..tools.stats import run_pca
from ..tools.encoding import fit_glms_over_units
from ..neural_processing.common.spikes import smooth_rate, resolve_neuron_selection, ALL_UNITS
from ..neural_plotting.common.behaviour import get_timepoint
from ..neural_plotting.common.pooling import (
    load_session_trials, load_session_meta_neural, expand_unit_keywords, has_unit_keyword)
from . import behavior_pooling
from .encoding_predictor_sets import (
    unit_predictor_sets, saved_predictor_sets, compare_modality_predictors, MIN_PR2)

# Predictor signals the GLM supports.  joint_velocity is derived from the joint angles
# (tools.filters.joint_velocity); the rest load a per-trial signal CSV via SIGNAL_SPECS.
PREDICTORS = ('joint_angles', 'joint_velocity', 'digit_forces', 'segment_forces', 'torques')

# Combined-signal predictors: a group name -> the base predictors whose channels are
# concatenated into a single design and fit jointly (position == joint angles).
PREDICTOR_GROUPS = {
    'position_velocity': ('joint_angles', 'joint_velocity'),
    'position_torques': ('joint_angles', 'torques'),
    'position_segment_forces': ('joint_angles', 'segment_forces'),
}

# Everything selectable / fit by default: the base signals followed by the combined groups.
ALL_PREDICTORS = PREDICTORS + tuple(PREDICTOR_GROUPS)

# Per-DOF predictors restricted to the right-arm independent joint DOFs -- channel names starting
# 'ra_' and not ending '_d' -- dropping the model's thorax and object (ps_) columns and the
# dependent/coupled '_d' coordinates (see _filter_ra_dofs).  Positions, velocities and torques all
# live on the same joint DOFs, so all three are restricted the same way.
RA_DOF_PREDICTORS = ('joint_angles', 'joint_velocity', 'torques')

# Joint-group selection for the per-DOF predictors (positions, velocities, torques): each group
# is an explicit list of DOF names from tools.constants, applied identically to all three.
#   'hand'     -- the distal DOFs (wrist + thumb + fingers; constants.DISTAL_DOFS)
#   'proximal' -- the shoulder + elbow DOFs (constants.PROXIMAL_DOFS)
#   'digits'   -- the digit DOFs only (thumb + fingers, no wrist; constants.DIGIT_DOFS)
#   'all'      -- every independent right-arm DOF (constants.ALL_DOFS); i.e. the previous
#                 behaviour, still ignoring the dependent '_d' and thorax / object columns.
# The 'all' group keeps the historic ra_* (non-_d) pattern filter, so its output is unchanged and
# its files stay unsuffixed (_joint_group_suffix); 'hand' is the default (JOINT_GROUPS order aside).
# The map itself lives in tools.filters (shared with the figures); re-exported here so the
# analysis modules and CLIs keep importing it from analysis.encoding.
JOINT_GROUPS = filters.JOINT_GROUPS
DEFAULT_JOINT_GROUP = filters.DEFAULT_JOINT_GROUP

ENCODING_SUBDIR = 'encoding'

# pooled_figures/<this> subfolder of the figures drawn for several sessions together
POOLED_FIGURE_NAME = 'encoding'

# SD (s) of the Gaussian smoothing of the binned rate before fitting; 0 -> unsmoothed counts
# (the Poisson GLM models the binned spike rate directly).
FILTER_SIGMA = 0.0

# Welch segment (= FFT) length (s) of the --psd spectra; shorter trials are zero-padded to it.
PSD_SEGMENT = 2.0

# lag sweep (seconds); the step defaults to the bin width (1/fps) so lags fall on bins.
LAG_MIN = -1.0
LAG_MAX = 1.0
LAG_MIN_RATE_HZ = 0.5   # skip the lag search for units below this mean firing rate (Hz)
MIN_ADJ_R2 = 0.025      # skip units whose adjusted pseudo-R2 falls below this (lag mode / scatter)

# Trial sub-periods a fit can be restricted to.  Every non-'all' period is bounded by a pair
# of timepoints.csv columns (seconds since the trial's TTL pulse -- the same frame as the
# binned rate and the covariates); 'all' spans the whole trial and is saved unsuffixed.  See
# create_timepoints / find_event_onsets for how the columns are computed.
PERIOD_ALL = 'all'
PERIOD_ACTIVE_MOVEMENT = 'active_movement'   # earliest limb-movement onset -> hand back at rest
PERIOD_ACTIVE_GRASP = 'active_grasp'         # first grasp (force on) -> release (force off)
# active_movement with active_grasp cut out: the reach and the retreat, two windows per trial
PERIOD_MOVEMENT_NO_GRASP = 'active_movement_no_grasp'
PERIODS = (PERIOD_ALL, PERIOD_ACTIVE_MOVEMENT, PERIOD_ACTIVE_GRASP, PERIOD_MOVEMENT_NO_GRASP)

# active_movement starts at the earliest available onset (the reach begins with whichever
# joint moves first); these are the movement-onset columns, proximal to distal.
MOVEMENT_ONSET_KEYS = ('shoulder_onset', 'elbow_onset', 'wrist_onset', 'finger_onset')

# Per-predictor default period when none is requested on the command line: joint angles and
# velocities over the movement without the grasp (reach + retreat, when the hand moves), torques
# throughout the movement, forces only while the object is grasped.
DEFAULT_PERIODS = {
    'joint_angles': PERIOD_MOVEMENT_NO_GRASP,
    'joint_velocity': PERIOD_MOVEMENT_NO_GRASP,
    'torques': PERIOD_ACTIVE_MOVEMENT,
    'digit_forces': PERIOD_ACTIVE_GRASP,
    'segment_forces': PERIOD_ACTIVE_GRASP,
    # combined groups all default to the movement window: position paired with velocity, torque
    # or the segment forces is evaluated over the whole reach-grasp-retreat movement
    'position_velocity': PERIOD_ACTIVE_MOVEMENT,
    'position_torques': PERIOD_ACTIVE_MOVEMENT,
    'position_segment_forces': PERIOD_ACTIVE_MOVEMENT,
}


def encoding_dir(processed_server, session):
    """Path to a session's encoding/ output folder."""
    return os.path.join(processed_server, session, ENCODING_SUBDIR)


def _suffix(use_threshold_crossings):
    return '_tx' if use_threshold_crossings else ''


def _period_suffix(period):
    """Filename suffix identifying a trial sub-period; PERIOD_ALL -> '' (unsuffixed file)."""
    return '' if not period or period == PERIOD_ALL else '_{}'.format(period)


def _joint_group_suffix(joint_group):
    """Filename suffix identifying the joint group; the default 'all' group -> '' (unsuffixed).

    Keeping 'all' unsuffixed means the previous (all-DOF) outputs keep their names, and only the
    restricted groups ('hand', 'proximal', 'digits') get a distinguishing suffix so groups never
    clobber.
    """
    return '' if not joint_group or joint_group == 'all' else '_{}'.format(joint_group)


def resolve_period(predictor, period):
    """Effective period for a predictor: the requested `period`, or -- when it is falsy --
    the predictor's default from DEFAULT_PERIODS (PERIOD_ALL if the predictor has none)."""
    return period or DEFAULT_PERIODS.get(predictor, PERIOD_ALL)


def encoding_json_path(processed_server, session, predictor, use_threshold_crossings=False,
                       period=PERIOD_ALL, joint_group='all'):
    """Path to the saved encoding performance for one predictor (neural source, period, group).

    The period and joint-group suffixes precede the '_tx' neural-source suffix so the '_tx' tag
    stays last (downstream readers detect the source with a trailing '_tx.json' check).
    """
    return os.path.join(encoding_dir(processed_server, session),
                        'encoding_{}{}{}{}.json'.format(
                            predictor, _period_suffix(period), _joint_group_suffix(joint_group),
                            _suffix(use_threshold_crossings)))


def lag_json_path(processed_server, session, predictor, use_threshold_crossings=False,
                  period=PERIOD_ALL, joint_group='all'):
    """Path to the saved optimal-lag analysis for one predictor (neural source, period, group)."""
    return os.path.join(encoding_dir(processed_server, session),
                        '{}_lag{}{}{}.json'.format(
                            predictor, _period_suffix(period), _joint_group_suffix(joint_group),
                            _suffix(use_threshold_crossings)))


def _group_components(predictor):
    """Base predictor(s) that make up `predictor`: a group's members, or the predictor itself."""
    return PREDICTOR_GROUPS.get(predictor, (predictor,))


def _component_exists(trial, predictor):
    """Whether a trial has the file(s) needed for one base predictor."""
    if predictor == 'joint_velocity':
        return trial.does_post_kin_file_exist()
    _, exists = behavior_pooling.SIGNAL_SPECS[predictor]
    return getattr(trial, exists)()


def _predictor_exists(trial, predictor):
    """Whether a trial has the file(s) for `predictor` -- every base of a group must be present."""
    return all(_component_exists(trial, c) for c in _group_components(predictor))


def _filter_ra_dofs(predictor, names, values, joint_group='all'):
    """Restrict a per-DOF predictor to the right-arm independent joint DOFs (and a joint group).

    joint_angles / joint_velocity / torques carry the model's thorax and object (ps_) columns and
    the dependent (coupled) coordinates; the encoding uses only the independent right-arm joint
    coordinates -- channel names starting 'ra_' and not ending '_d'.  `joint_group` further
    restricts those to a group from JOINT_GROUPS ('hand' -> the distal DOFs, 'proximal' -> the
    shoulder + elbow DOFs, 'digits' -> thumb + fingers without the wrist); 'all' keeps every
    independent ra_ DOF (the historic behaviour).  The same group is applied to positions,
    velocities and torques (they share these DOFs).  `values` is (n_channels, n_times).  Predictors not in RA_DOF_PREDICTORS are returned unchanged.
    """
    if predictor not in RA_DOF_PREDICTORS:
        return names, values
    if joint_group not in JOINT_GROUPS:
        raise ValueError('Unknown joint_group {!r}; expected one of {}.'.format(
            joint_group, sorted(JOINT_GROUPS)))
    keep = [i for i, n in enumerate(names) if n.startswith('ra_') and not n.endswith('_d')]
    if joint_group != 'all':
        allowed = set(JOINT_GROUPS[joint_group])
        keep = [i for i in keep if names[i] in allowed]
    if not keep:
        raise ValueError('No ra_* (non-_d) DOFs in group {!r} among the {} {} channels.'.format(
            joint_group, len(names), predictor))
    return [names[i] for i in keep], np.asarray(values)[keep]


def _load_predictor(trial, predictor, joint_group='all'):
    """Load one trial's base predictor as (times, channel_names, values (n_channels, n_times)).

    joint_velocity is the time derivative of the joint angles (tools.filters.joint_velocity,
    unfiltered); the other predictors load their signal CSV directly.  Per-DOF predictors
    (positions, velocities, torques) are restricted to the right-arm independent joint DOFs and
    the requested `joint_group` (_filter_ra_dofs; 'all' by default -- no group restriction).
    Times are seconds since the trial's TTL pulse (the same frame as the zeroed spikes).
    """
    if predictor == 'joint_velocity':
        times, names, values = io.import_timed_csv(trial.post_kinematic_filename_csv)
        times = np.asarray(times, dtype=float)
        values = filters.joint_velocity(np.asarray(values, dtype=float), times)
    else:
        attr, _ = behavior_pooling.SIGNAL_SPECS[predictor]
        times, names, values = io.import_timed_csv(getattr(trial, attr))
        times = np.asarray(times, dtype=float)
        values = np.asarray(values, dtype=float)
    names, values = _filter_ra_dofs(predictor, names, values, joint_group)
    return times, names, values


def _trial_period_windows(trial, period):
    """[(t_start, t_end), ...] seconds-since-TTL windows making up `period` within a trial.

    PERIOD_ALL spans the whole trial ([(-inf, inf)]; no masking).  PERIOD_ACTIVE_MOVEMENT runs
    from the earliest available limb-movement onset (MOVEMENT_ONSET_KEYS) to hand_retreat_time;
    PERIOD_ACTIVE_GRASP from first_grasp_start to release; PERIOD_MOVEMENT_NO_GRASP is the
    movement with the grasp cut out, as two windows: the reach (movement onset ->
    first_grasp_start) and the retreat (release -> hand_retreat_time).  The timepoints come
    from load_timepoints_into_msession (via get_timepoint); a window with a missing / non-finite
    bound or a non-positive length is left out, so an empty list means the caller drops the
    trial.  Callers keep each window as its own segment, so nothing spans a cut.
    """
    if period == PERIOD_ALL:
        return [(-np.inf, np.inf)]
    if period not in PERIODS:
        raise ValueError('Unknown period {!r} (expected one of {}).'.format(period, PERIODS))
    onsets = [t for t in (get_timepoint(trial, k) for k in MOVEMENT_ONSET_KEYS) if t is not None]
    move_start = min(onsets) if onsets else None
    move_end = get_timepoint(trial, 'hand_retreat_time')
    grasp_start = get_timepoint(trial, 'first_grasp_start')
    grasp_end = get_timepoint(trial, 'release')
    bounds = {
        PERIOD_ACTIVE_MOVEMENT: [(move_start, move_end)],
        PERIOD_ACTIVE_GRASP: [(grasp_start, grasp_end)],
        PERIOD_MOVEMENT_NO_GRASP: [(move_start, grasp_start), (grasp_end, move_end)],
    }[period]
    return [(float(s), float(e)) for s, e in bounds
            if s is not None and e is not None and e > s]


def _lag_pair(X, Y, lag_bins):
    """Pair each response row Y[t] with covariate row X[t + lag_bins] (trimming edges).

    Positive lag_bins => the covariate follows the firing rate (anti-causal encoding);
    negative => it leads.  Returns the aligned (X, Y) for one trial.
    """
    if lag_bins > 0:
        return X[lag_bins:], Y[:-lag_bins]
    if lag_bins < 0:
        k = -lag_bins
        return X[:-k], Y[k:]
    return X, Y


def _pool_encoding_trials(server, processed_server, session, predictor, bin_width=None,
                          filter_sigma=FILTER_SIGMA, use_threshold_crossings=False,
                          period=PERIOD_ALL, joint_group='all'):
    """Per-trial (design, response) segments for a session, on a shared bin grid.

    Reads the neural source (sorted neural.nwb by default, threshold crossings when
    requested / when the sorted file is missing), pairs TTL pulses to trials positionally
    (meta_neural skip_ttl / skip_ttl_last / skip_ttl_intermediate and meta_structure
    skip_trials), and for every successful trial that has the predictor: bins each unit's
    rate -- Gaussian-smoothed with SD `filter_sigma` (s) only when it is positive, within the
    trial so it never spans trials; the default FILTER_SIGMA = 0 leaves it unsmoothed -- and
    resamples every predictor channel onto the same bin centres (seconds-since-TTL frame).
    A combined-group predictor (PREDICTOR_GROUPS) concatenates its base predictors' channels,
    over their overlapping time range, into one design.  When `period` is not PERIOD_ALL each
    trial is then cropped to that sub-period's windows (_trial_period_windows, from
    timepoints.csv), each window kept as its own segment (PERIOD_MOVEMENT_NO_GRASP gives two,
    the reach and the retreat); any smoothing runs on the whole trial first, so the crop adds
    no edge artefact, and trials without a valid window are dropped.  Returns
    (trials_X, trials_Y, unit_ids, channel_names, bin_width, fps), where trials_X[i] is
    (n_bins_i, n_channels) and trials_Y[i] is (n_bins_i, n_units) for segment i; the caller
    applies the lag per segment and concatenates.  bin_width defaults to 1/mstruct['fps'].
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

    freq = 1.0 / bin_width

    components = _group_components(predictor)
    trials_X, trials_Y, names = [], [], None
    for trial in sdata['trials']:
        if not _predictor_exists(trial, predictor):
            continue
        try:
            loaded = [_load_predictor(trial, c, joint_group) for c in components]
        except Exception as e:  # noqa: BLE001
            ws('Session {} trial {}: could not read {} ({}); skipping.'.format(
                session, trial.trial_number, predictor, e))
            continue
        if any(times_c.size < 2 for times_c, _, _ in loaded):
            continue

        # one bin grid over the components' overlapping time range (identical to the single
        # component's own range when the predictor is not a group)
        t_lo = max(float(times_c[0]) for times_c, _, _ in loaded)
        t_hi = min(float(times_c[-1]) for times_c, _, _ in loaded)
        bins = np.arange(t_lo, t_hi + bin_width, bin_width)
        if bins.size < 3:
            continue
        centers = bins[:-1] + bin_width / 2

        # bin and smooth each trial on its own, so the smoothing never spans two trials
        rate = np.zeros((centers.size, n_units))
        for i_n in range(n_units):
            counts, _ = np.histogram(trial.spikes[i_n], bins=bins)
            rate[:, i_n] = smooth_rate(counts * freq, filter_sigma, bin_width)

        # concatenate every component's channels, each interpolated onto the shared centres;
        # a group's channels are prefixed by their base predictor to keep the names distinct
        cols, ch_names = [], []
        for (times_c, names_c, values_c), comp in zip(loaded, components):
            for name, channel in zip(names_c, values_c):
                cols.append(np.interp(centers, times_c, channel))
                ch_names.append('{}:{}'.format(comp, name) if len(components) > 1 else name)
        design = np.column_stack(cols)
        names = ch_names if names is None else names

        # crop to the requested sub-period (whole trial for PERIOD_ALL), one segment per period
        # window; windows that are undefined (missing timepoints) or outside the bins are dropped
        for t0, t1 in _trial_period_windows(trial, period):
            keep = (centers >= t0) & (centers <= t1)
            if np.any(keep):
                trials_X.append(design[keep])
                trials_Y.append(rate[keep])

    if not trials_X:
        raise ValueError('No usable trials for predictor {} in session {}.'.format(
            predictor, session))
    return trials_X, trials_Y, list(unit_ids), names, bin_width, fps


def _assemble(trials_X, trials_Y, lag_bins):
    """Concatenate the per-trial segments into (X, Y) after applying `lag_bins` per trial.

    Returns (None, None) when the lag trims every trial to nothing (a lag wider than the
    trials), so the caller can skip that lag rather than fail.
    """
    Xs, Ys = [], []
    for Xd, Yd in zip(trials_X, trials_Y):
        Xl, Yl = _lag_pair(Xd, Yd, lag_bins)
        if Yl.shape[0] >= 1:
            Xs.append(Xl)
            Ys.append(Yl)
    if not Xs:
        return None, None
    return np.vstack(Xs), np.vstack(Ys)


def _maybe_pca(X, names, n_pcs):
    """Optionally replace X with its top n_pcs principal components (tools.stats.run_pca)."""
    if not n_pcs or n_pcs >= X.shape[1]:
        return X, names, None
    scores, _ = run_pca(X, n_pcs)
    k = scores.shape[1]
    return scores, ['PC{}'.format(i + 1) for i in range(k)], k


def pool_encoding(server, processed_server, session, predictor, bin_width=None,
                  filter_sigma=FILTER_SIGMA, lag=0.0, use_threshold_crossings=False,
                  period=PERIOD_ALL, joint_group='all'):
    """Continuous (X, Y) encoding design for a session at a given input->output lag.

    Returns (X (n_samples, n_channels), Y (n_samples, n_units), unit_ids, channel_names,
    bin_width, fps, trial_lengths), with trial_lengths the number of rows each concatenated
    trial contributes (in order).  See _pool_encoding_trials for the assembly (and `period`,
    the trial sub-period the segments are cropped to, and `joint_group`, the DOF group the
    per-DOF predictors are restricted to); `lag` (s) is applied as round(lag / bin_width) bins
    (positive = covariate follows firing rate).
    """
    trials_X, trials_Y, unit_ids, names, bw, fps = _pool_encoding_trials(
        server, processed_server, session, predictor, bin_width=bin_width,
        filter_sigma=filter_sigma, use_threshold_crossings=use_threshold_crossings,
        period=period, joint_group=joint_group)
    lag_bins = int(round(lag / bw))
    X, Y = _assemble(trials_X, trials_Y, lag_bins)
    if X is None:
        raise ValueError('No samples after applying lag {}s to {} / {}.'.format(
            lag, session, predictor))
    trial_lengths = [n for n in (_lag_pair(Xd, Yd, lag_bins)[1].shape[0]
                                 for Xd, Yd in zip(trials_X, trials_Y)) if n >= 1]
    return X, Y, unit_ids, names, bw, fps, trial_lengths


def read_optimal_lag(processed_server, session, predictor, use_threshold_crossings=False,
                     period=PERIOD_ALL, joint_group='all'):
    """Session mode optimal lag (s) for a predictor (period, joint group) from encoding/, or 0.0."""
    path = lag_json_path(processed_server, session, predictor, use_threshold_crossings, period,
                         joint_group)
    if not os.path.exists(path):
        return 0.0
    lag = io.load_json(path).get('mode_lag_s', 0.0)
    rs('Using optimal lag {:.3f}s for {} [{}] {{{}}} ({}).'.format(
        lag, predictor, period, joint_group, session))
    return float(lag)


def _save_encoding(path, session, predictor, use_threshold_crossings, period, bin_width, fps,
                   lag, n_folds, alpha, max_predictors, n_pcs, names, unit_ids, results,
                   joint_group='all', filter_sigma=FILTER_SIGMA):
    """Write the per-unit encoding performance + full fit spec as human-readable JSON.

    With `max_predictors`, each unit also records its lasso-selected channels as
    'selected_predictors' {channel: number of CV folds that kept it} (_selected_counts), so the
    predictor-set comparison can be redrawn from the file (plot_saved_encoding).
    """
    units = [{'unit_id': str(uid), 'pr2': _round(r[0]), 'adj_pr2': _round(r[1])}
             for uid, r in zip(unit_ids, results)]
    if max_predictors:
        for u, r in zip(units, results):
            u['selected_predictors'] = _selected_counts(r, names)
    n_predictors = int(results[0][3]['n_predictors']) if results else 0
    n_samples = int(results[0][3]['n_samples']) if results else 0
    io.save_json({
        'session': session,
        'predictor': predictor,
        'period': period,
        'joint_group': joint_group,
        'source': 'threshold_crossings' if use_threshold_crossings else 'sorted',
        'bin_width_s': bin_width,
        'fps': fps,
        'filter_sigma_s': filter_sigma,
        'lag_s': lag,
        'model': 'poisson_glm',
        'regularization': 'l2',
        'alpha': alpha,
        'max_predictors': max_predictors,
        'n_pcs': n_pcs,
        'n_folds': n_folds,
        'n_samples': n_samples,
        'n_predictors': n_predictors,
        'predictor_channels': list(names),
        'metric': 'deviance_pseudo_r2',
        'units': units,
    }, path)
    rs('Wrote encoding performance -> {}'.format(path))


def _round(x, nd=4):
    """Round for compact, human-readable JSON; NaN -> None (valid JSON)."""
    x = float(x)
    return None if not np.isfinite(x) else round(x, nd)


def _mode(values):
    """Most frequent value (the manuscript's per-unit lag mode); ties -> smallest value."""
    vals, counts = np.unique(np.asarray(values, dtype=float), return_counts=True)
    return float(vals[int(np.argmax(counts))])


def encoding_models(server, processed_server, sessions, predictors=ALL_PREDICTORS, n_folds=5,
                    alpha=1e-4, max_predictors=None, n_pcs=None, bin_width=None,
                    units=None, plot_units=None, use_threshold_crossings=False, processes=1,
                    overwrite=False, period=None, joint_group=DEFAULT_JOINT_GROUP,
                    filter_sigma=FILTER_SIGMA, lag=None, psd=False, plot_traces=False,
                    min_pr2=MIN_PR2, name=None):
    """Fit and save Poisson GLM encoding models for each session and predictor.

    For every session and predictor, applies `lag` (s; positive = covariate follows the firing
    rate, as in optimal_lag) when given, else the session optimal lag if the matching
    <predictor>_lag[...] .json is present (else 0), assembles the design (pool_encoding),
    fits a cross-validated Poisson GLM per unit (tools.encoding.fit_glms_over_units) and
    saves the per-unit pR2 / adjusted-pR2 and the full fit specification to
    encoding/encoding_<predictor>[_<period>][_<joint_group>][_tx].json.  When plot_units is
    given, a swarm of the fitted units' pR2 for every predictor fit is plotted
    (plot_encoding_pr2_swarm), and, only when `plot_traces` is also set, the actual vs
    predicted firing-rate traces of those units, titled with their pR2 / adjusted pR2 (see
    plot_encoding_traces; one figure per session and predictor).  A predictor with no usable
    data in a session is skipped with a warning; existing outputs are skipped unless
    overwrite.

    The pR2 swarm and the predictor-set figures below are drawn once, after every session is
    fit: for a single session as before, saved to <session>/prehension_plots; for several,
    together with one column of subplots per session, saved to
    <processed_server>/pooled_figures/encoding with their names prefixed by `name` (the
    --sessions string; defaults to a stub built from the sessions plotted).  Several sessions
    also get pooled summaries there: every session's units in one pR2 swarm per predictor,
    coloured by session (plot_encoding_pr2_pooled), the digit distances computed on the
    pooled units with the null shuffled across them (encoding_digit_distance_pooled), and,
    per predictor, a swarm of every session's percent of encoded units with a lasso-selected
    predictor on each digit, one dot per session (encoding_digit_percent).

    When `psd`, the power spectral density of every unit's rate and every covariate channel is
    computed on exactly the traces the GLM is fit on (filtered, lagged, period-cropped, after
    any PCA), per trial (trials_psd), and plotted as one figure per session and predictor, units
    and covariates in side-by-side panels with their medians (plot_encoding_psd).  The PSD is
    plotted even when the output already exists (the fit is then still skipped unless
    overwrite).

    `period` restricts every trial to a sub-period before fitting (see PERIODS): pass one of
    PERIODS to force it for all predictors, or None (default) to use each predictor's
    DEFAULT_PERIODS entry (resolve_period).  The effective period is recorded in each output
    file and, unless PERIOD_ALL, appended to its name; the lag applied is the one saved for
    the same period.

    `filter_sigma` is the SD (s) of the Gaussian smoothing of each unit's binned rate before
    fitting; the default FILTER_SIGMA = 0 leaves it unsmoothed.  The value is recorded in each
    output file (not in its name).  So is the applied lag: a fixed `lag` overrides the saved
    optimal lag of every predictor but does not change the output name.

    `joint_group` restricts the per-DOF predictors (positions, velocities, torques) to a joint
    group (JOINT_GROUPS): 'hand' (the default; distal DOFs), 'proximal' (shoulder + elbow),
    'digits' (thumb + fingers, no wrist) or 'all' (every independent right-arm DOF -- the
    previous behaviour).  The group is recorded in each output file and, unless 'all', appended
    to its name, so groups never clobber; the lag
    read is the one saved for the same group.  Force predictors are unaffected by the group.

    When `units` and/or `plot_units` are given, only those unit ids are fit (the union of the
    two, so every requested / plotted unit has its fit) and the result is reported to the log
    but NOT saved: the encoding JSON is neither checked for existence nor written, so a subset
    of units can be (re)computed, inspected and plotted without regenerating or clobbering the
    full-session file.  The keywords 'good' and 'modulated' in `units` / `plot_units` stand
    for each session's meta_neural.json 'good_neurons' / 'modulated_neurons', and 'all'
    (ALL_UNITS) for every unit (so plot_units=['all'] fits and plots every unit, still without
    saving).

    When more than one predictor is given with `max_predictors`, each unit's lasso-selected
    predictor sets are also compared across the predictors fit in the session, by digit
    (encoding_predictor_sets.compare_modality_predictors): a histogram of the number of units
    with each digit among their predictors, per predictor, and, for every pair of predictors,
    swarms of the per-unit minimum and Hausdorff digit distances against a unit-shuffled null.
    Only units whose cross-validated pR2 for a predictor is at least `min_pr2` (MIN_PR2 by
    default; None keeps every unit) enter that predictor's digit mapping, so a pair of
    predictors is compared on the units that pass in both.  Predictors skipped because their
    output exists are left out (use overwrite).  Not done with `n_pcs` (principal components
    have no digit).
    """
    if plot_traces and not plot_units:
        ws('plot_traces needs plot_units (the units to plot); no traces are plotted.')
    compare_sets = len(predictors) > 1 and bool(max_predictors)
    if len(predictors) > 1 and not max_predictors:
        ws('The predictor-set comparison across modalities needs max_predictors; not done.')
    if compare_sets and n_pcs:
        ws('Principal-component predictors have no digit; the predictor-set comparison is '
           'not done with n_pcs.')
        compare_sets = False
    # per-session results of the figures drawn once after the loop (one column per session)
    pr2_by_session = {}     # session -> {predictor: per-unit pR2}
    sets_by_session = {}    # session -> {predictor: per-unit lasso-selected predictor sets}
    for session in sessions:
        # the 'good' / 'modulated' keywords expand to this session's meta_neural unit lists
        try:
            s_units = _session_units(server, processed_server, session, units)
            s_plot_units = _session_units(server, processed_server, session, plot_units)
        except Exception as e:  # noqa: BLE001
            ws('Skipping session {}: {}'.format(session, e))
            continue
        # plot_units needs those units fit, so treat units and/or plot_units as an inspect-only
        # subset: fit just the union of them and neither check nor overwrite the saved file.
        subset = list(dict.fromkeys((s_units or []) + (s_plot_units or []))) or None
        if not subset:
            os.makedirs(encoding_dir(processed_server, session), exist_ok=True)
        pr2_by_predictor = {}   # per-unit pR2 of each predictor fit, for the plot_units swarm
        predictor_sets = {}     # per-unit lasso-selected predictors, for the digit comparison
        for predictor in predictors:
            eff_period = resolve_period(predictor, period)
            out = encoding_json_path(processed_server, session, predictor,
                                     use_threshold_crossings, eff_period, joint_group)
            # With an inspect-only unit subset the saved JSON is left untouched (no existence
            # check, no write); otherwise skip predictors whose output already exists (still
            # assembling the design for the PSD when psd).
            exists = not subset and os.path.exists(out) and not overwrite
            if exists and not psd:
                rs('  {} / {} [{}] {{{}}}: {} exists; skipping (use --overwrite).'.format(
                    session, predictor, eff_period, joint_group, os.path.basename(out)))
                continue
            p_lag = lag if lag is not None else read_optimal_lag(
                processed_server, session, predictor, use_threshold_crossings, eff_period,
                joint_group)
            try:
                X, Y, unit_ids, names, bin_width_used, fps, trial_lengths = pool_encoding(
                    server, processed_server, session, predictor, bin_width=bin_width,
                    filter_sigma=filter_sigma, lag=p_lag,
                    use_threshold_crossings=use_threshold_crossings, period=eff_period,
                    joint_group=joint_group)
                if subset:
                    sel, unit_ids = resolve_neuron_selection(unit_ids, subset)
                    Y = Y[:, sel]
            except Exception as e:  # noqa: BLE001
                ws('Skipping {} / {} [{}] {{{}}}: {}'.format(
                    session, predictor, eff_period, joint_group, e))
                continue
            X, names, n_pcs_used = _maybe_pca(X, names, n_pcs)
            rs('Encoding {} / {} [{}] {{{}}}: {} samples, {} predictors, {} units '
               '(lag {:.3f}s).'.format(session, predictor, eff_period, joint_group, X.shape[0],
                                       X.shape[1], Y.shape[1], p_lag))
            _report_fit_spec(bin_width, bin_width_used, fps, filter_sigma, p_lag, lag,
                             use_threshold_crossings, n_folds, alpha, max_predictors, n_pcs_used)
            if psd:
                # spectra of exactly the traces the GLM is fit on (filtered, lagged, cropped)
                freqs, psd_units = trials_psd(Y, trial_lengths, bin_width_used)
                _, psd_covariates = trials_psd(X, trial_lengths, bin_width_used)
                plot_encoding_psd(processed_server, session, predictor, freqs, psd_units,
                                  psd_covariates, eff_period, joint_group,
                                  use_threshold_crossings)
            if exists:
                rs('  {} / {} [{}] {{{}}}: {} exists; not refitting (use --overwrite).'.format(
                    session, predictor, eff_period, joint_group, os.path.basename(out)))
                continue
            results = fit_glms_over_units(X, Y, n_folds=n_folds, alpha=alpha,
                                          max_predictors=max_predictors, processes=processes)
            # per-unit scores (and, with max_predictors, the lasso-selected predictors)
            if subset or max_predictors:
                for uid, r in zip(unit_ids, results):
                    rs('  {} / {} unit {}: pR2={}, adj_pR2={}{}.'.format(
                        session, predictor, uid, _round(r[0]), _round(r[1]),
                        '; predictors: ' + _selected_predictors(r, names) if max_predictors
                        else ''))
            if compare_sets:
                predictor_sets[predictor] = unit_predictor_sets(unit_ids, names, results,
                                                                min_pr2)
                rs('  {} / {}: {} / {} unit(s) with pR2 >= {} enter the predictor-set '
                   'comparison.'.format(session, predictor, len(predictor_sets[predictor]),
                                        len(unit_ids), min_pr2))
            if not subset:
                _save_encoding(out, session, predictor, use_threshold_crossings, eff_period,
                               bin_width_used, fps, p_lag, n_folds, alpha, max_predictors,
                               n_pcs_used, names, unit_ids, results, joint_group, filter_sigma)
            if s_plot_units:
                if plot_traces:
                    plot_encoding_traces(processed_server, session, predictor, X, Y, unit_ids,
                                         names, s_plot_units, bin_width_used, alpha,
                                         use_threshold_crossings, results=results,
                                         trial_lengths=trial_lengths)
                pr2_by_predictor[predictor] = [r[0] for r in results]
        if pr2_by_predictor:
            pr2_by_session[session] = pr2_by_predictor
        if len(predictor_sets) > 1:
            sets_by_session[session] = predictor_sets
    _plot_summaries(processed_server, pr2_by_session, sets_by_session, period, joint_group,
                    use_threshold_crossings, name)


def _plot_summaries(processed_server, pr2_by_session, sets_by_session, period, joint_group,
                    use_threshold_crossings, name=None):
    """Draw the figures summarizing every session at once (one column per session).

    `processed_server` {str} --- the processed data root (for the save folders).
    `pr2_by_session` {dict} --- session -> {predictor: per-unit pR2}; empty -> no pR2 figure.
    `sets_by_session` {dict} --- session -> {predictor: unit_predictor_sets output}, only
    sessions with at least two predictors; empty -> no predictor-set comparison.
    `period` {str} --- the requested period (None -> per-predictor defaults), for file names.
    `joint_group` {str} --- the joint group, for file names.
    `use_threshold_crossings` {bool} --- the neural source, for the '_tx' file suffix.
    `name` {str} --- file-name stub of several-session figures (_figure_target).
    Draws the pR2 swarm (plot_encoding_pr2_swarm), with several sessions also its pooled
    version (plot_encoding_pr2_pooled), and the predictor-set comparison
    (compare_modality_predictors).
    """
    if pr2_by_session:
        plot_encoding_pr2_swarm(processed_server, pr2_by_session, use_threshold_crossings,
                                name=name)
        if len(pr2_by_session) > 1:
            plot_encoding_pr2_pooled(processed_server, pr2_by_session,
                                     use_threshold_crossings, name=name)
    if sets_by_session:
        save_dir, prefix = _figure_target(processed_server, list(sets_by_session), name)
        compare_modality_predictors(
            save_dir, sets_by_session, '{}{}{}'.format(_period_suffix(period),
                                                       _joint_group_suffix(joint_group),
                                                       _suffix(use_threshold_crossings)),
            prefix=prefix)


def plot_saved_encoding(server, processed_server, sessions, predictors=ALL_PREDICTORS,
                        units=None, use_threshold_crossings=False, period=None,
                        joint_group=DEFAULT_JOINT_GROUP, min_pr2=MIN_PR2, name=None):
    """Redraw the encoding summary figures from the saved encoding JSONs, without fitting.

    `server` {str} --- the raw data root (to read meta_neural for the unit keywords).
    `processed_server` {str} --- the processed data root holding <session>/encoding/.
    `sessions` {list} --- the sessions to plot.
    `predictors` {list} --- the predictors whose files are read.
    `units` {list} --- unit ids to restrict to (the 'good' / 'modulated' / 'all' keywords
    as in encoding_models); None -> every unit in the file.
    `use_threshold_crossings` {bool} --- read the threshold-crossing ('_tx') files.
    `period` {str} --- the period of the files (None -> each predictor's DEFAULT_PERIODS).
    `joint_group` {str} --- the joint group of the files.
    `min_pr2` {float} --- pR2 a unit needs to enter the predictor-set comparison.
    `name` {str} --- file-name stub of several-session figures (_figure_target).
    Reads encoding/encoding_<predictor>[...].json of every session and predictor (missing
    files are skipped with a warning) and draws the same figures encoding_models does after
    fitting (_plot_summaries): the per-unit pR2 swarm of every unit read and, for sessions
    with at least two predictors whose files hold the lasso-selected predictors (fit with
    max_predictors, saved since 'selected_predictors' was added; not with n_pcs), the
    predictor-set comparison by digit.  Several sessions are drawn together, one column per
    session, plus the pooled summaries.
    """
    pr2_by_session, sets_by_session = {}, {}
    for session in sessions:
        try:
            s_units = _session_units(server, processed_server, session, units)
        except Exception as e:  # noqa: BLE001
            ws('Skipping session {}: {}'.format(session, e))
            continue
        keep = None if not s_units or ALL_UNITS in s_units else {str(u) for u in s_units}
        pr2_by_predictor, predictor_sets = {}, {}
        for predictor in predictors:
            eff_period = resolve_period(predictor, period)
            path = encoding_json_path(processed_server, session, predictor,
                                      use_threshold_crossings, eff_period, joint_group)
            if not os.path.exists(path):
                ws('  {} / {} [{}] {{{}}}: no {}; not plotted.'.format(
                    session, predictor, eff_period, joint_group, os.path.basename(path)))
                continue
            saved = io.load_json(path)
            saved_units = [u for u in saved['units'] if keep is None or u['unit_id'] in keep]
            pr2_by_predictor[predictor] = [np.nan if u['pr2'] is None else u['pr2']
                                           for u in saved_units]
            rs('  {} / {} [{}] {{{}}}: read {} unit(s) from {}.'.format(
                session, predictor, eff_period, joint_group, len(saved_units),
                os.path.basename(path)))
            if saved.get('n_pcs') or not all('selected_predictors' in u for u in saved_units):
                continue
            predictor_sets[predictor] = saved_predictor_sets(saved_units, saved['n_folds'],
                                                             min_pr2)
            rs('  {} / {}: {} / {} unit(s) with pR2 >= {} enter the predictor-set '
               'comparison.'.format(session, predictor, len(predictor_sets[predictor]),
                                    len(saved_units), min_pr2))
        if pr2_by_predictor:
            pr2_by_session[session] = pr2_by_predictor
        if len(predictor_sets) > 1:
            sets_by_session[session] = predictor_sets
        elif len(predictors) > 1 and len(pr2_by_predictor) > 1:
            ws('  {}: fewer than two predictors have saved lasso-selected predictors (refit '
               'with --max_predictors); no predictor-set comparison.'.format(session))
    if not pr2_by_session:
        ws('No saved encoding found for the requested sessions / predictors; nothing plotted.')
        return
    _plot_summaries(processed_server, pr2_by_session, sets_by_session, period, joint_group,
                    use_threshold_crossings, name)


def _figure_target(processed_server, sessions, name=None):
    """Folder and file-name prefix of an encoding figure drawn for `sessions` together.

    `processed_server` {str} --- the processed data root.
    `sessions` {list} --- the sessions plotted in the figure.
    `name` {str} --- the pooled file-name stub (the --sessions string); None -> built from
    `sessions` (cmd_args.sessions_name_stub).
    One session -> (<session>/prehension_plots, ''), its files named as before; several ->
    (<processed_server>/pooled_figures/encoding, '<name>_'), as the other pooled figures
    (resolve_pooled_save_dir).
    """
    from ..tools.cmd_args import sessions_name_stub
    from ..neural_plotting.common.traces import resolve_session_save_dir, resolve_pooled_save_dir

    if len(sessions) == 1:
        return resolve_session_save_dir(processed_server, sessions[0], True), ''
    return (resolve_pooled_save_dir(processed_server, POOLED_FIGURE_NAME, True),
            '{}_'.format(name or sessions_name_stub(sessions)))


def _report_fit_spec(bin_width_arg, bin_width, fps, filter_sigma, lag, lag_arg,
                     use_threshold_crossings, n_folds, alpha, max_predictors, n_pcs):
    """Log the binning, filtering, lag and GLM parameters an encoding fit uses.

    `bin_width_arg` is the requested bin width (None -> the 1/fps default) and `bin_width`
    the one actually used; likewise `lag_arg` is the requested lag (None -> the saved
    session optimal lag, else 0) and `lag` the one applied; `filter_sigma` the rate smoothing
    SD (s; <= 0 -> none); `n_pcs` the number of principal components the design was reduced
    to (None -> the raw covariates).
    """
    smoothing = ('Gaussian, SD {} s ({:.2f} bins)'.format(filter_sigma, filter_sigma / bin_width)
                 if filter_sigma and filter_sigma > 0 else 'none (binned spike rate)')
    rs('  bin width: {:.4f} s ({}; fps {})'.format(
        bin_width, 'given' if bin_width_arg else 'default 1/fps', fps))
    rs('  neural: {} units, rate smoothing {}'.format(
        'threshold-crossing' if use_threshold_crossings else 'sorted', smoothing))
    rs('  covariates: linearly interpolated onto the bin centres (joint velocity: '
       'unfiltered derivative of the joint angles); PCA: {}'.format(
           '{} PCs'.format(n_pcs) if n_pcs else 'off'))
    rs('  lag: {:.4f} s = {} bin(s) ({}; positive = covariate follows the rate)'.format(
        lag, int(round(lag / bin_width)),
        'given' if lag_arg is not None else 'saved optimal lag, else 0'))
    rs('  GLM: Poisson, L2 alpha {}, {}-fold shuffled CV, predictors: {}'.format(
        alpha, n_folds, 'lasso-selected <= {}'.format(max_predictors) if max_predictors
        else 'all'))


def _selected_predictors(result, names):
    """The predictor channels the lasso selector kept for one unit (--max_predictors), as text.

    `result` is the unit's fit_glms_over_units entry.  The selection is refit on every CV fold,
    so each channel is listed with the number of folds that kept it (most often kept first,
    then in design order).
    """
    n_folds = len(result[3]['selected_columns'])
    return ', '.join('{} ({}/{})'.format(name, count, n_folds)
                     for name, count in _selected_counts(result, names).items())


def _selected_counts(result, names):
    """{channel: number of CV folds whose lasso selector kept it} for one unit, as saved.

    `result` {tuple} --- the unit's fit_glms_over_units entry (fit with max_predictors).
    `names` {list} --- the design's channel names, indexed by its 'selected_columns'.
    Ordered most often kept first, then in design order; channels never kept are left out.
    """
    folds = result[3]['selected_columns']
    counts = np.bincount(np.concatenate(folds).astype(int), minlength=len(names))
    order = sorted(np.nonzero(counts)[0], key=lambda c: (-counts[c], c))
    return {names[c]: int(counts[c]) for c in order}


def _session_units(server, processed_server, session, units):
    """`units` with the 'good' / 'modulated' keywords expanded to the session's meta_neural
    good_neurons / modulated_neurons.

    meta_neural is read only when a keyword is present; other lists are returned unchanged.
    """
    if not has_unit_keyword(units):
        return units
    return expand_unit_keywords(
        units, load_session_meta_neural(server, processed_server, session), session)


def _mean_rates(trials_Y):
    """Mean firing rate (Hz) per unit over all concatenated samples of trials_Y."""
    total = sum(Yi.shape[0] for Yi in trials_Y)
    if not total:
        return np.zeros(trials_Y[0].shape[1] if trials_Y else 0)
    return sum(Yi.sum(axis=0) for Yi in trials_Y) / total


def _lag_surrogate_r2(trials_X, trials_Y, unit_idx, lags, bw):
    """Cheap OLS-on-sqrt-rate R2 surrogate over all lags -- the lag locator (B2/B3).

    For each lag, assembles the lag-aligned design and, in one multi-output ordinary
    least-squares solve over the selected units, computes the R2 of each unit's variance-
    stabilized rate (sqrt) on the covariates.  This is far cheaper than a Poisson GLM, so it
    can be scanned across every lag to LOCATE each unit's best lag; the exact cross-validated
    Poisson pR2 is then computed only at that lag (see optimal_lag).  The OLS is solved from
    the real per-trial-aligned cross-products (np.linalg.lstsq), so it is exact per lag.
    Returns R2 of shape (len(unit_idx), len(lags)); columns with no usable overlap are NaN.
    """
    r2 = np.full((len(unit_idx), len(lags)), np.nan)
    for j, lag in enumerate(lags):
        X, Y = _assemble(trials_X, trials_Y, int(round(lag / bw)))
        if X is None or X.shape[0] <= X.shape[1] + 1:
            continue
        Xc = X - X.mean(axis=0)                            # centring handles the intercept
        S = np.sqrt(np.clip(Y[:, unit_idx], 0.0, None))    # variance-stabilized rate
        Sc = S - S.mean(axis=0)
        beta, _, _, _ = np.linalg.lstsq(Xc, Sc, rcond=None)
        rss = np.sum((Sc - Xc @ beta) ** 2, axis=0)
        tss = np.sum(Sc ** 2, axis=0)
        with np.errstate(invalid='ignore', divide='ignore'):
            r2[:, j] = np.where(tss > 0, 1.0 - rss / tss, np.nan)
    return r2


def optimal_lag(server, processed_server, sessions, predictors=ALL_PREDICTORS, lag_min=LAG_MIN,
                lag_max=LAG_MAX, lag_step=None, n_folds=5, alpha=1e-4, max_predictors=None,
                n_pcs=None, min_rate=LAG_MIN_RATE_HZ, min_adj_r2=MIN_ADJ_R2, bin_width=None,
                use_threshold_crossings=False, processes=1, overwrite=False, period=None,
                write_encoding=True, joint_group=DEFAULT_JOINT_GROUP, units=None):
    """Find and save the pR2-maximizing input->output lag per unit (and its session mode).

    For each session and predictor the per-trial segments are assembled once, then:
      * (C1) only units whose mean firing rate exceeds `min_rate` Hz are searched -- low-rate
        units give a flat, noisy lag profile and only add noise to the mode;
      * (B2/B3) each kept unit's lag is LOCATED with a cheap all-lags OLS-on-sqrt-rate R2
        surrogate (_lag_surrogate_r2), searching only the interior lags (the +/- window edges
        are ignored, since an argmax pinned at the sweep boundary is an unreliable, clipped
        optimum), and the exact cross-validated Poisson pR2 is computed only at that selected
        lag (units that chose the same lag are fit together), so the Poisson GLM is not fit at
        every lag.
    A unit is dropped from the session mode when its confirming adjusted pR2 is below
    `min_adj_r2` (poorly-encoded units carry no meaningful lag).  Each kept unit's optimal
    lag is the surrogate argmax; its saved best_pr2 is the confirming Poisson pR2; the session
    lag is the mode across the kept units.  `n_pcs` / `max_predictors` shape the confirming
    Poisson fit only (the surrogate uses the raw covariates).  `period` restricts every trial
    to a sub-period before the search (see PERIODS / resolve_period; None -> each predictor's
    DEFAULT_PERIODS entry), so the saved lag matches the period encoding_models will fit on.
    Saved to encoding/<predictor>_lag[_<period>][_tx].json.  Unless `write_encoding` is False it
    then also fits and writes the encoding file at the session mode lag from the same pooled
    segments (encoding/encoding_<predictor>[...] .json -- the identical output encoding_models
    would produce), so a single lag run yields both files without a separate encoding pass.
    Existing lag / encoding outputs are skipped unless overwrite (a run can back-fill just the
    missing one -- e.g. write the encoding for a period whose lag already exists).  `joint_group`
    restricts the per-DOF predictors to a JOINT_GROUPS group ('hand' default; see encoding_models);
    it is recorded / appended to the file names so the lag matches the group encoding_models fits.

    `units` restricts the lag search, and so the session mode, to those unit ids (the keyword
    'good' / 'modulated' stand for each session's meta_neural.json 'good_neurons' /
    'modulated_neurons', and 'all' for every unit, the same as None); the subset is recorded
    in the saved lag file ('unit_selection'), and the encoding file is still fit on every unit
    at that mode lag.  Existing outputs are skipped unless overwrite, as above.
    """
    import tqdm

    for session in sessions:
        try:
            subset = _session_units(server, processed_server, session, units)
        except Exception as e:  # noqa: BLE001
            ws('Skipping session {}: {}'.format(session, e))
            continue
        if subset and ALL_UNITS in subset:
            subset = None   # every unit, the default (recorded as 'all')
        os.makedirs(encoding_dir(processed_server, session), exist_ok=True)
        for predictor in predictors:
            eff_period = resolve_period(predictor, period)
            lag_out = lag_json_path(processed_server, session, predictor,
                                    use_threshold_crossings, eff_period, joint_group)
            enc_out = encoding_json_path(processed_server, session, predictor,
                                         use_threshold_crossings, eff_period, joint_group)
            need_lag = overwrite or not os.path.exists(lag_out)
            need_enc = write_encoding and (overwrite or not os.path.exists(enc_out))
            if not need_lag and not need_enc:
                rs('  {} / {} [{}] {{{}}}: lag and encoding exist; skipping (use '
                   '--overwrite).'.format(session, predictor, eff_period, joint_group))
                continue
            try:
                trials_X, trials_Y, unit_ids, names, bw, fps = _pool_encoding_trials(
                    server, processed_server, session, predictor, bin_width=bin_width,
                    use_threshold_crossings=use_threshold_crossings, period=eff_period,
                    joint_group=joint_group)
                # the lag is searched over the `units` subset only; the encoding fits every unit
                lag_unit_ids, lag_Y = unit_ids, trials_Y
                if subset:
                    sel, lag_unit_ids = resolve_neuron_selection(unit_ids, subset)
                    lag_Y = [Yd[:, sel] for Yd in trials_Y]
            except Exception as e:  # noqa: BLE001
                ws('Skipping {} / {} [{}] {{{}}}: {}'.format(
                    session, predictor, eff_period, joint_group, e))
                continue

            if need_lag:
                step = lag_step or bw
                lags = np.arange(lag_min, lag_max + step / 2, step)

                # C1: only search sufficiently active units
                kept = np.nonzero(_mean_rates(lag_Y) > min_rate)[0]
                rs('Optimal lag {} / {} [{}]: {} lags; {} / {} units above {} Hz.'.format(
                    session, predictor, eff_period, len(lags), kept.size, len(lag_unit_ids),
                    min_rate))
                if kept.size == 0:
                    ws('Skipping {} / {}: no unit above {} Hz.'.format(
                        session, predictor, min_rate))
                    continue

                # B2/B3: locate each kept unit's lag with the cheap OLS surrogate over all lags,
                # ignoring the +/- window edges (a peak pinned at the sweep boundary is clipped /
                # unreliable) by masking the first and last lag before the argmax.
                surrogate = _lag_surrogate_r2(trials_X, lag_Y, kept, lags, bw)
                if surrogate.shape[1] > 2:
                    surrogate[:, 0] = np.nan
                    surrogate[:, -1] = np.nan
                best_j = np.array([int(np.nanargmax(row)) if not np.all(np.isnan(row)) else -1
                                   for row in surrogate])

                # B2: confirm with the exact CV Poisson pR2 only at each unit's selected lag,
                # fitting together the units that chose the same lag (one assemble+fit per lag).
                best_lag = np.full(len(lag_unit_ids), np.nan)
                best_pr2 = np.full(len(lag_unit_ids), np.nan)
                distinct = sorted(set(best_j[best_j >= 0].tolist()))
                for j in tqdm.tqdm(distinct, desc='lag confirm {}/{}'.format(session, predictor),
                                   ncols=100):
                    members = kept[best_j == j]                # global unit indices at lag j
                    X, Y = _assemble(trials_X, lag_Y, int(round(lags[j] / bw)))
                    if X is None:
                        continue
                    if n_pcs:
                        X, _, _ = _maybe_pca(X, None, n_pcs)
                    results = fit_glms_over_units(X, Y[:, members], n_folds=n_folds, alpha=alpha,
                                                  max_predictors=max_predictors,
                                                  processes=processes, progress=False)
                    for gidx, r in zip(members, results):
                        # drop poorly-encoded units (adjusted pR2 below threshold) from the mode
                        if np.isfinite(r[1]) and r[1] >= min_adj_r2:
                            best_lag[gidx] = float(lags[j])
                            best_pr2[gidx] = r[0]

                mode_lag = _save_lag(lag_out, session, predictor, use_threshold_crossings,
                                     eff_period, bw, fps, lags, lag_unit_ids, best_lag, best_pr2,
                                     min_rate, min_adj_r2, joint_group, subset)
            else:
                # lag already computed; reuse its session mode to back-fill the encoding file
                mode_lag = read_optimal_lag(processed_server, session, predictor,
                                            use_threshold_crossings, eff_period, joint_group)

            # populate the encoding file at the session mode lag from the same pooled segments,
            # so a lag run yields the encoding too, without a separate encoding pass
            if need_enc:
                _encode_at_lag_and_save(
                    enc_out, trials_X, trials_Y, unit_ids, names, session, predictor,
                    use_threshold_crossings, eff_period, bw, fps, mode_lag, n_folds, alpha,
                    max_predictors, n_pcs, processes, joint_group)


def _save_lag(path, session, predictor, use_threshold_crossings, period, bin_width, fps, lags,
              unit_ids, best_lag, best_pr2, min_rate, min_adj_r2, joint_group='all',
              unit_selection=None):
    """Write per-unit optimal lags + the session mode lag as human-readable JSON.

    best_lag / best_pr2 are per-unit arrays (NaN for units left out of the search -- below
    the min_rate threshold, with an edge/empty surrogate, or with a confirming adjusted pR2
    below min_adj_r2); those are written as null and excluded from the mode, which is taken
    over the kept units.  `unit_selection` is the requested unit-id subset the search was
    restricted to (recorded as 'all' when None).
    """
    per_unit, kept_lags = [], []
    for uid, bl, bp in zip(unit_ids, best_lag, best_pr2):
        if bl is None or not np.isfinite(bl):
            per_unit.append({'unit_id': str(uid), 'best_lag_s': None, 'best_pr2': None})
        else:
            kept_lags.append(float(bl))
            per_unit.append({'unit_id': str(uid), 'best_lag_s': _round(bl, 4),
                             'best_pr2': _round(bp)})
    mode_lag = _mode(kept_lags) if kept_lags else 0.0
    io.save_json({
        'session': session,
        'predictor': predictor,
        'period': period,
        'joint_group': joint_group,
        'source': 'threshold_crossings' if use_threshold_crossings else 'sorted',
        'bin_width_s': bin_width,
        'fps': fps,
        'lag_grid_s': [round(float(l), 4) for l in lags],
        'mode_lag_s': round(mode_lag, 4),
        'min_rate_hz': min_rate,
        'min_adj_r2': min_adj_r2,
        'unit_selection': [str(u) for u in unit_selection] if unit_selection else 'all',
        'n_units': len(unit_ids),
        'n_units_kept': len(kept_lags),
        'lag_method': 'interior_ols_sqrt_rate_surrogate_argmax + cv_poisson_pr2_confirm',
        'metric': 'deviance_pseudo_r2',
        'units': per_unit,
    }, path)
    rs('Wrote optimal lag (mode {:.3f}s from {} unit(s)) -> {}'.format(
        mode_lag, len(kept_lags), path))
    # return the rounded value stored / read back, so a downstream encoding fit at this lag
    # matches whether it was just computed or later read via read_optimal_lag
    return round(mode_lag, 4)


def _encode_at_lag_and_save(path, trials_X, trials_Y, unit_ids, names, session, predictor,
                            use_threshold_crossings, period, bin_width, fps, lag,
                            n_folds, alpha, max_predictors, n_pcs, processes, joint_group='all'):
    """Fit a per-unit Poisson GLM at `lag` on already-pooled trials and save the encoding JSON.

    Lets optimal_lag populate the encoding file at the session mode lag from the segments it
    already pooled -- the identical fit + output as encoding_models -- without a separate
    encoding pass or re-pooling.  Writes nothing and returns False when the lag trims every
    trial away (see _assemble); otherwise returns True.
    """
    X, Y = _assemble(trials_X, trials_Y, int(round(lag / bin_width)))
    if X is None:
        ws('{} / {} [{}]: lag {}s leaves no samples; encoding not written.'.format(
            session, predictor, period, lag))
        return False
    X, names, n_pcs_used = _maybe_pca(X, names, n_pcs)
    results = fit_glms_over_units(X, Y, n_folds=n_folds, alpha=alpha,
                                  max_predictors=max_predictors, processes=processes)
    _save_encoding(path, session, predictor, use_threshold_crossings, period, bin_width, fps,
                   lag, n_folds, alpha, max_predictors, n_pcs_used, names, unit_ids, results,
                   joint_group)
    return True


def plot_encoding_traces(processed_server, session, predictor, X, Y, unit_ids, names,
                         requested, bin_width, alpha, use_threshold_crossings=False,
                         n_samples=600, save=True, results=None, trial_lengths=None):
    """Plot actual vs GLM-predicted firing-rate traces for requested units.

    For each requested unit id, refits a Poisson GLM on the full (X, Y) design and plots
    the actual (grey) and predicted (coloured) rate over the first `n_samples` bins, one
    panel per unit.  When `results` (fit_glms_over_units output aligned to unit_ids) is
    given, each panel title gives the unit's cross-validated pR2 and adjusted pR2.  When
    `trial_lengths` (rows per concatenated trial, from pool_encoding) is given, dashed lines
    mark the boundaries between trials.  Saved as
    <session>/prehension_plots/encoding_traces_<predictor>[_tx].png.  Returns the figure.
    """
    import warnings
    import matplotlib.pyplot as plt
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import PoissonRegressor
    from ..tools import plotting

    sel, labels = resolve_neuron_selection(unit_ids, requested)
    t = np.arange(min(n_samples, X.shape[0])) * bin_width
    # trial boundaries, halfway between the last bin of one trial and the first of the next
    starts = np.cumsum(trial_lengths)[:-1] if trial_lengths else np.array([], dtype=int)
    t_bounds = (starts[starts < t.size] - 0.5) * bin_width
    xn, yn = plotting.xy_numsubplots(len(sel))
    fig, axs = plt.subplots(nrows=yn, ncols=xn, figsize=(16, 9), squeeze=False)
    axs = axs.flatten()
    for ax, i_u, uid in zip(axs, sel, labels):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', ConvergenceWarning)
            model = PoissonRegressor(alpha=alpha, max_iter=300).fit(X, Y[:, i_u])
        pred = model.predict(X)
        for tb in t_bounds:
            ax.axvline(tb, color='k', linestyle='--', linewidth=0.6, alpha=0.5)
        ax.plot(t, Y[:t.size, i_u], color='0.6', linewidth=0.8, label='actual')
        ax.plot(t, pred[:t.size], color='tab:red', linewidth=1.0, label='predicted')
        title = 'unit {}'.format(uid)
        if results is not None:
            title += ': pR$^2$ {:.3f}, adj pR$^2$ {:.3f}'.format(results[i_u][0], results[i_u][1])
        ax.set_title(title, fontsize=8)
        ax.set_xlabel('Time, s', fontsize=7)
        ax.set_ylabel('Rate, Hz', fontsize=7)
        ax.tick_params(labelsize=6)
    for ax in axs[len(sel):]:
        ax.axis('off')
    axs[0].legend(fontsize=7)
    fig.suptitle('{} {} encoding: actual vs predicted firing rate'.format(session, predictor))
    fig.tight_layout(rect=(0, 0, 1, 0.96))

    if save:
        save_dir = os.path.join(processed_server, session, 'prehension_plots')
        plotting.savefig(save_dir, 'encoding_traces_{}{}'.format(
            predictor, _suffix(use_threshold_crossings)), fig=fig)
        rs('Saved encoding traces for {} unit(s).'.format(len(sel)))
    return fig


def _draw_pr2_swarm(ax, pr2_by_predictor):
    """Swarm on `ax` of the per-unit pR2 of every predictor, with each predictor's median.

    `pr2_by_predictor` {dict} --- predictor (x position, in insertion order) -> its fitted
    units' pR2; non-finite values are dropped.
    """
    import seaborn as sns

    shown = list(pr2_by_predictor)
    vals = {p: [float(v) for v in pr2_by_predictor[p] if np.isfinite(v)] for p in shown}
    cat = [p for p in shown for _ in vals[p]]
    val = [v for p in shown for v in vals[p]]
    if val:
        sns.swarmplot(x=cat, y=val, order=shown, ax=ax, color='k', size=4, alpha=0.7)
    for i, p in enumerate(shown):
        if vals[p]:
            med = float(np.median(vals[p]))
            ax.plot([i - 0.4, i + 0.4], [med] * 2, color='tab:blue', lw=2.0)
            ax.annotate('med {:.3f}'.format(med), (i, med), textcoords='offset points',
                        xytext=(6, 2), fontsize=7, color='tab:blue')
    ax.axhline(0.0, color='0.6', lw=0.8, ls=':')
    ax.set_xticks(np.arange(len(shown)))
    ax.set_xticklabels(['{}\nn={}'.format(p, len(vals[p])) for p in shown], fontsize=8)
    ax.set_xlim(-0.6, len(shown) - 0.4)


def plot_encoding_pr2_swarm(processed_server, pr2_by_session, use_threshold_crossings=False,
                            save=True, name=None):
    """Swarm of the per-unit cross-validated pR2 of every predictor fit, per session.

    `processed_server` {str} --- the processed data root (for the save folder).
    `pr2_by_session` {dict} --- session -> {predictor: its fitted units' pR2}, in order.
    `use_threshold_crossings` {bool} --- the neural source, for the '_tx' file suffix.
    `save` {bool} --- whether to save the figure.
    `name` {str} --- file-name stub of a several-session figure (see _figure_target).
    Each panel is drawn by _draw_pr2_swarm.  One session -> a single panel, saved as
    <session>/prehension_plots/encoding_pr2_swarm[_tx].png; several -> one column per
    session sharing the pR2 axis, saved as pooled_figures/encoding/
    <name>_encoding_pr2_swarm[_tx].png.  Returns the figure.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns
    from ..tools import plotting

    sessions = list(pr2_by_session)
    widths = [1.8 * len(pr2_by_session[s]) for s in sessions]
    if len(sessions) == 1:
        fig, ax = plt.subplots(figsize=(max(6, widths[0]), 5))
        axs = [ax]
    else:
        fig, axs = plt.subplots(ncols=len(sessions), sharey=True, squeeze=False,
                                figsize=(sum(max(4, w) for w in widths), 5),
                                gridspec_kw={'width_ratios': [max(1, w) for w in widths]})
        axs = axs[0]
    for ax, session in zip(axs, sessions):
        _draw_pr2_swarm(ax, pr2_by_session[session])
    axs[0].set_ylabel('Cross-validated pseudo-R$^2$')
    if len(sessions) == 1:
        axs[0].set_title('{} encoding: per-unit pR$^2$ across predictors'.format(sessions[0]))
    else:
        for ax, session in zip(axs, sessions):
            ax.set_title(session, fontsize=9)
        fig.suptitle('{} sessions encoding: per-unit pR$^2$ across predictors'.format(
            len(sessions)))
    sns.despine(fig=fig)
    fig.tight_layout(rect=(0, 0, 1, 1) if len(sessions) == 1 else (0, 0, 1, 0.94))

    if save:
        save_dir, prefix = _figure_target(processed_server, sessions, name)
        plotting.savefig(save_dir, '{}encoding_pr2_swarm{}'.format(
            prefix, _suffix(use_threshold_crossings)), fig=fig)
        rs('Saved encoding pR2 swarm for {} session(s) -> {}.'.format(len(sessions), save_dir))
    return fig


def plot_encoding_pr2_pooled(processed_server, pr2_by_session, use_threshold_crossings=False,
                             save=True, name=None):
    """Swarm of the per-unit cross-validated pR2 of every predictor, pooled over sessions.

    `processed_server` {str} --- the processed data root (for the save folder).
    `pr2_by_session` {dict} --- session -> {predictor: its fitted units' pR2}, in order.
    `use_threshold_crossings` {bool} --- the neural source, for the '_tx' file suffix.
    `save` {bool} --- whether to save the figure.
    `name` {str} --- file-name stub of the pooled figure (see _figure_target).
    One swarm per predictor (in order of first appearance) of every session's units, coloured
    by session, with the median of the pooled units marked.  Non-finite values are dropped.
    Saved as pooled_figures/encoding/<name>_encoding_pr2_swarm_pooled[_tx].png.  Returns the
    figure.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns
    from ..tools import plotting

    sessions = list(pr2_by_session)
    shown = list(dict.fromkeys(p for s in sessions for p in pr2_by_session[s]))
    rows = [(p, s, float(v)) for p in shown for s in sessions
            for v in pr2_by_session[s].get(p, ()) if np.isfinite(v)]
    pooled = {p: [v for q, _, v in rows if q == p] for p in shown}

    fig, ax = plt.subplots(figsize=(max(6, 1.8 * len(shown)) + 2, 5))
    if rows:
        sns.swarmplot(x=[r[0] for r in rows], y=[r[2] for r in rows],
                      hue=[r[1] for r in rows], hue_order=sessions, order=shown, ax=ax,
                      palette=sns.color_palette('tab10', len(sessions)), size=3, alpha=0.8)
        ax.legend(title='session', fontsize=7, title_fontsize=8, loc='upper left',
                  bbox_to_anchor=(1.01, 1.0))
    for i, p in enumerate(shown):
        if pooled[p]:
            med = float(np.median(pooled[p]))
            ax.plot([i - 0.4, i + 0.4], [med] * 2, color='k', lw=2.0)
            ax.annotate('med {:.3f}'.format(med), (i, med), textcoords='offset points',
                        xytext=(6, 2), fontsize=7, color='k')
    ax.axhline(0.0, color='0.6', lw=0.8, ls=':')
    ax.set_xticks(np.arange(len(shown)))
    ax.set_xticklabels(['{}\nn={}'.format(p, len(pooled[p])) for p in shown], fontsize=8)
    ax.set_xlim(-0.6, len(shown) - 0.4)
    ax.set_ylabel('Cross-validated pseudo-R$^2$')
    ax.set_title('{} sessions pooled encoding: per-unit pR$^2$ across predictors'.format(
        len(sessions)))
    sns.despine(fig=fig)
    fig.tight_layout()

    if save:
        save_dir, prefix = _figure_target(processed_server, sessions, name)
        plotting.savefig(save_dir, '{}encoding_pr2_swarm_pooled{}'.format(
            prefix, _suffix(use_threshold_crossings)), fig=fig)
        rs('Saved pooled encoding pR2 swarm of {} session(s) -> {}.'.format(
            len(sessions), save_dir))
    return fig


def trials_psd(Z, trial_lengths, bin_width, segment=PSD_SEGMENT):
    """Welch power spectral density of each column of concatenated per-trial traces.

    Z (n_samples, n_channels) is split back into its trials by `trial_lengths` (pool_encoding),
    so no spectrum spans two trials.  Each trial's PSD uses mean-detrended Hann segments of
    `segment` s, zero-padded to that length when the trial is shorter so every trial shares one
    frequency grid; the trials are then averaged weighted by their length.  Returns
    (freqs (n_freqs,), psd (n_freqs, n_channels)).
    """
    nfft = max(int(round(segment / bin_width)), 2)
    psd_sum, n_sum, freqs = 0.0, 0, None
    for seg in np.split(Z, np.cumsum(trial_lengths)[:-1]):
        n = seg.shape[0]
        if n < 2:
            continue
        freqs, p = scipy.signal.welch(seg, fs=1.0 / bin_width, nperseg=min(nfft, n),
                                      nfft=nfft, axis=0)
        psd_sum = psd_sum + p * n
        n_sum += n
    if not n_sum:
        raise ValueError('No trial is long enough for a PSD.')
    return freqs, psd_sum / n_sum


def plot_encoding_psd(processed_server, session, predictor, freqs, psd_units, psd_covariates,
                      period, joint_group='all', use_threshold_crossings=False, save=True):
    """Plot the PSDs of a predictor's unit rates and covariates side by side, with medians.

    `psd_units` / `psd_covariates` (n_freqs, n_channels) are from trials_psd on the same
    `freqs` grid; the left panel shows the units, the right the covariates.  Channels are thin
    grey lines and their median a thick red one, on a log power axis (the 0 Hz bin, removed by
    the detrending, is not shown).  Saved as <session>/prehension_plots/
    encoding_psd_<predictor>[_<period>][_<joint_group>][_tx].png.  Returns the figure.
    """
    import matplotlib.pyplot as plt
    from ..tools import plotting

    f = freqs[1:]
    fig, axs = plt.subplots(ncols=2, figsize=(12, 5), sharex=True)
    for ax, kind, psd in zip(axs, ('units', 'covariates'), (psd_units, psd_covariates)):
        p = psd[1:]
        ax.semilogy(f, p, color='0.6', linewidth=0.5, alpha=0.6)
        ax.semilogy(f, np.median(p, axis=1), color='tab:red', linewidth=2.0, label='median')
        ax.set_xlabel('Frequency, Hz')
        ax.set_ylabel('Power spectral density')
        ax.set_title('{} (n={})'.format(kind, p.shape[1]))
    axs[0].legend(fontsize=8)
    fig.suptitle('{} {} [{}] {{{}}}: PSD of the fitted traces'.format(
        session, predictor, period, joint_group))
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    if save:
        save_dir = os.path.join(processed_server, session, 'prehension_plots')
        plotting.savefig(save_dir, 'encoding_psd_{}{}{}{}'.format(
            predictor, _period_suffix(period), _joint_group_suffix(joint_group),
            _suffix(use_threshold_crossings)), fig=fig)
        rs('Saved encoding PSD for {} / {}.'.format(session, predictor))
    return fig
