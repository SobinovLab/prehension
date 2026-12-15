#!python3
# -*- coding: utf-8 -*-
"""
Cross-session pooling of neural activity for the pooled figure modules.

load_session_trials --- one session's spikes paired to its trials (the shared loader).
pool_neurons  --- per-neuron force-group PETH averages (mean +/- SEM), pooled.
pool_trials   --- per-trial causally-smoothed sqrt-rate activity tensors, pooled.
pool_cross_correlations --- per-neuron rate vs grasp-force cross-correlations.
session_unit_rates --- one session's per-unit trial-averaged aligned firing rate.

Every per-session read goes through load_session_trials: it loads the session's NWB +
behavioural meta, applies the meta_neural skip_ttl, pairs TTL pulses to trials
positionally (pair_pulses_to_trials, including the meta_neural 'skip_ttl_intermediate' /
meta_structure 'skip_trials' drops), keeps the (successful, optionally alignable) trials
and selects neurons.  It reads the session meta and uses the prehension behavioural
helpers, so it lives in neural_plotting rather than the reusable neural_processing.common
layer; the pure downstream aggregation lives in neural_processing.common.population.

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
import multiprocessing

import numpy as np
import scipy.ndimage
import tqdm

from ... import meta_session
from ...tools import filters, forces, stats, io
from ...tools.cmd_args import resolve_meta_arg
from ...tools.logs import rs, ws
from ...neural_processing import config
from ...neural_processing.common import probe
from ...neural_processing.import_kilosorted import resolve_neural_nwb_path
from ...neural_processing.common.spikes import (
    ALIGN_TIMEPOINT, GROUP_COLUMN, BEFORE, AFTER, BIN_WIDTH, FILTER_SIGMA,
    read_nwb_spikes_and_ttl, read_nwb_unit_depths, get_trial_data_spike, aligned_rate,
    smooth_rate, resolve_neuron_selection, fit_session_drift, drift_offset)
from ...neural_processing.common.population import MIN_RATE_HZ
from .behaviour import load_timepoints_into_msession, get_timepoint, get_target_force

CAUSAL_SIGMA = 0.05        # s, SD of the causal half-gaussian rate filter (pool_trials default)

# pool_cross_correlations defaults
PRE_LAG = 1              # s, cross-correlation lag explored before zero
POST_LAG = 1             # s, cross-correlation lag explored after zero
XCORR_FILTER_SIGMA = 0.0   # s, SD of the Gaussian rate smoothing; 0 -> unsmoothed binned rate
FORCE_ACTIVE_FRACTION = 0.05   # active-grasp threshold, fraction of the trial's peak force
MIN_CORE_BINS = 3          # skip a trial whose active-force period spans fewer bins

# Keywords in a unit-id list (e.g. --units good) standing for a meta_neural.json unit list.
GOOD_UNITS = 'good'
MODULATED_UNITS = 'modulated'
UNIT_KEYWORDS = {GOOD_UNITS: 'good_neurons', MODULATED_UNITS: 'modulated_neurons'}


def session_neural_context(server, processed_server, session, use_threshold_crossings=False):
    """Resolve a session's neural source NWB + meta_neural, tolerant of non-probe sessions.

    The neural source is the sorted neural.nwb by default, or the threshold-crossing
    product when use_threshold_crossings is set (or when only that product exists) --
    resolve_neural_nwb_path.  When the probe type is known (V-probe / Neuropixels),
    meta_neural.json is required (config.load_meta_neural -- the same dict a NeuralConfig
    holds, without its scan of the raw Open Ephys folders); for Utah-array sessions (no
    probe meta) it is read when present, or {} when absent, so those sessions still pool.
    Returns (nwb_path, meta_neural, rserv, pserv); raises for a probe session whose meta
    cannot be resolved, so the caller skips it exactly as before.
    """
    nwb_path = resolve_neural_nwb_path(processed_server, session, use_threshold_crossings)
    rserv = os.path.join(server, session)
    pserv = os.path.join(processed_server, session)
    return nwb_path, load_session_meta_neural(server, processed_server, session), rserv, pserv


def load_session_meta_neural(server, processed_server, session):
    """A session's meta_neural, tolerant of non-probe sessions (see session_neural_context)."""
    try:
        probe_type = probe.probe_type_from_meta(server, processed_server, session)
    except ValueError:
        probe_type = None
    if probe_type is not None:
        return config.load_meta_neural(processed_server, session)
    meta_path = config.meta_neural_path(processed_server, session)
    return io.load_json(meta_path) if os.path.exists(meta_path) else {}


def has_unit_keyword(neuron_ids):
    """Whether a unit-id list holds any UNIT_KEYWORDS keyword ('good', 'modulated')."""
    return bool(neuron_ids) and any(k in neuron_ids for k in UNIT_KEYWORDS)


def expand_unit_keywords(neuron_ids, meta_neural, session):
    """Replace the UNIT_KEYWORDS in a unit-id list with their meta_neural.json unit lists.

    'good' (GOOD_UNITS) stands for 'good_neurons' and 'modulated' (MODULATED_UNITS) for
    'modulated_neurons'.  Any other ids in the list are kept (order-preserving, de-duplicated
    by their string form, as CLI ids are strings and JSON ids may be ints), so keywords can be
    combined with each other and with explicit ids.  A list without a keyword (or None/empty)
    is returned unchanged.  Raises ValueError when a keyword is used but its meta_neural list
    is absent or empty.
    """
    if not has_unit_keyword(neuron_ids):
        return neuron_ids
    expanded, seen = [], set()
    for uid in neuron_ids:
        ids = [uid]
        if uid in UNIT_KEYWORDS:
            ids = meta_neural.get(UNIT_KEYWORDS[uid]) or []
            if not ids:
                raise ValueError("Unit keyword '{}' used but meta_neural.json '{}' is absent or "
                                 "empty for session {}.".format(uid, UNIT_KEYWORDS[uid], session))
        for u in ids:
            if str(u) not in seen:
                seen.add(str(u))
                expanded.append(u)
    return expanded


def pair_pulses_to_trials(events_time, msession, skip_ttl=0, skip_ttl_last=0,
                          skip_ttl_intermediate=None, skip_trials=None):
    """Positionally trim TTL pulses / trials so pulse i pairs to trial i.

    The neural TTL pulses (``events_time``) and behavioural trials (``msession``) carry no
    shared id, so they are paired strictly by position; this drops the spurious pulses / trials
    that would otherwise misalign the correspondence, from the session's two meta files:

      * skip_ttl_intermediate {list} --- spurious intermediate TTL pulses to drop, by their
        original 0-based index in ``events_time`` (meta_neural 'skip_ttl_intermediate'); the
        indices match the pulse numbering drawn by figure_ttl_alignment.
      * skip_trials {list} --- behavioural trials to drop, by trial_number (meta_structure
        'skip_trials'), e.g. a trial logged without a neural pulse.
      * skip_ttl {int} --- leading offset: > 0 drops that many leading pulses, < 0 that many
        leading trials.
      * skip_ttl_last {int} --- trailing offset: > 0 drops that many trailing pulses, < 0 that
        many trailing trials.

    The intermediate-pulse / skip_trials drops are applied first, so skip_ttl_intermediate keeps
    its original-index meaning, then the leading/trailing offset.  Returns the trimmed
    (events_time, msession); the caller checks that the two counts now match.
    """
    if skip_ttl_intermediate:
        drop = {int(i) for i in skip_ttl_intermediate}
        events_time = [e for i, e in enumerate(events_time) if i not in drop]
    if skip_trials:
        drop_trials = {int(t) for t in skip_trials}
        msession = [t for t in msession if t.trial_number not in drop_trials]
    if skip_ttl and skip_ttl > 0:
        events_time = events_time[skip_ttl:]
    elif skip_ttl and skip_ttl < 0:
        msession = msession[-skip_ttl:]
    if skip_ttl_last and skip_ttl_last > 0:
        events_time = events_time[:-skip_ttl_last]
    elif skip_ttl_last and skip_ttl_last < 0:
        msession = msession[:skip_ttl_last]
    return events_time, msession


def load_session_trials(server, processed_server, session, align_key=None,
                        successful_only=True, neuron_ids=None, only_good=False,
                        skip_ttl=None, skip_ttl_last=None, load_timepoints=True, meta=None,
                        use_threshold_crossings=False):
    """Load one session's spikes paired to its trials: the shared per-session loader.

    Resolves the neural source + meta_neural (session_neural_context), reads the spikes and
    TTL windows from the NWB and the behavioural meta, pairs pulse i to trial i
    (pair_pulses_to_trials: skip_ttl / skip_ttl_last offsets, meta_neural
    'skip_ttl_intermediate' pulse drops, meta_structure 'skip_trials' trial drops), and
    attaches to each kept trial its spikes per unit in seconds since its TTL pulse (the
    frame of the timepoints) as ``trial.spikes`` and its pulse time as ``trial.ttl_start``.

    Arguments:
        align_key {str} --- When given, keep only the trials with a valid timepoint for it
            (get_timepoint) and return those timepoints as 'tps'. None keeps every paired
            trial ('tps' is None).
        successful_only {bool} --- Keep only the trials flagged successful (default True).
        neuron_ids {list} --- Unit ids to select; None/empty -> all units, or the
            meta_neural 'good_neurons' with only_good.  The keywords 'good' and 'modulated'
            in the list stand for meta_neural 'good_neurons' / 'modulated_neurons'
            (expand_unit_keywords), and ALL_UNITS ('all') for every unit
            (resolve_neuron_selection).
        only_good {bool} --- When neuron_ids is empty, select meta_neural 'good_neurons'.
        skip_ttl, skip_ttl_last {int} --- Leading / trailing pairing offsets. None ->
            meta_neural.json, then 0.
        load_timepoints {bool} --- Attach timepoints.csv to the trials (default True); not
            needed when neither align_key nor a sub-period comes from that file.  Ignored
            when `meta` is given.
        meta {tuple} --- Pre-loaded (mstruct, mobject, msession), so a caller that already
            read the behavioural meta does not read it again. None -> read here.
        use_threshold_crossings {bool} --- Read the threshold-crossing product instead of the
            sorted neural.nwb.

    Returns {'trials': [trial, ...], 'tps': [timepoint, ...] or None, 'spikes': per-unit
    spike times (whole session), 'unit_ids': [unit id, ...], 'events_time': the paired TTL
    windows, 'neuron_selection': [unit index, ...], 'neuron_labels': [unit id, ...],
    'mstruct', 'mobject', 'meta_neural': dicts, 'nwb_path': str}.  'spikes' / 'events_time'
    are what fit_session_drift needs.  Raises ValueError when the session cannot be used
    (the poolers catch it and skip the session).
    """
    nwb_path, meta_neural, rserv, pserv = session_neural_context(
        server, processed_server, session, use_threshold_crossings)

    if only_good and not neuron_ids:
        neuron_ids = [GOOD_UNITS]
    neuron_ids = expand_unit_keywords(neuron_ids, meta_neural, session)

    skip_ttl = resolve_meta_arg(skip_ttl, meta_neural, 'skip_ttl', 0)
    skip_ttl_last = resolve_meta_arg(skip_ttl_last, meta_neural, 'skip_ttl_last', 0)
    skip_ttl_intermediate = resolve_meta_arg(None, meta_neural, 'skip_ttl_intermediate', None)

    if meta is None:
        mstruct, _, mobject, msession = meta_session.load_meta_information(rserv, pserv)
        if load_timepoints:
            load_timepoints_into_msession(msession, mstruct)
    else:
        mstruct, mobject, msession = meta
    spikes, unit_ids, events_time = read_nwb_spikes_and_ttl(nwb_path)

    events_time, msession = pair_pulses_to_trials(
        events_time, msession, skip_ttl, skip_ttl_last,
        skip_ttl_intermediate=skip_ttl_intermediate,
        skip_trials=mstruct.get('skip_trials', []))
    if len(events_time) != len(msession):
        raise ValueError('{} TTL pulses vs {} trials (after skip_ttl={}, skip_ttl_last={}); '
                         'inspect with figure_ttl_alignment.'.format(
                             len(events_time), len(msession), skip_ttl, skip_ttl_last))

    trial_spikes = get_trial_data_spike(spikes, events_time, relative_to_start=True)
    for trial, tspk, ev in zip(msession, trial_spikes, events_time):
        trial.spikes = tspk
        trial.ttl_start = float(ev[0])

    trials = [t for t in msession if t.success or not successful_only]
    tps = None
    if align_key is not None:
        timed = [(t, get_timepoint(t, align_key)) for t in trials]
        timed = [(t, tp) for t, tp in timed if tp is not None]
        if not timed:
            raise ValueError("No trials with a valid '{}' timepoint.".format(align_key))
        trials, tps = [t for t, _ in timed], [tp for _, tp in timed]

    neuron_selection, neuron_labels = resolve_neuron_selection(unit_ids, neuron_ids)
    return {'trials': trials, 'tps': tps, 'spikes': spikes, 'unit_ids': list(unit_ids),
            'events_time': events_time, 'neuron_selection': neuron_selection,
            'neuron_labels': neuron_labels, 'mstruct': mstruct, 'mobject': mobject,
            'meta_neural': meta_neural, 'nwb_path': nwb_path}


def pool_neurons(server, processed_server, sessions, align_key=ALIGN_TIMEPOINT,
                 group_column=GROUP_COLUMN, before=BEFORE, after=AFTER,
                 bin_width=BIN_WIDTH, filter_sigma=FILTER_SIGMA, only_good=False,
                 use_threshold_crossings=False, drift_correct=False):
    """Pool selected neurons across sessions into one joint structure.

    For each session: load its neural NWB + behavioural meta, apply the session's
    meta_neural skip_ttl / recording, window+align spikes to align_key, and compute
    per-neuron force-group PETH averages (mean +/- SEM).  Selection is all units,
    or -- with only_good -- the session's meta_neural 'good_neurons'.  When
    drift_correct (default False), a per-unit linear session drift (fit_session_drift)
    is subtracted from every trial's rate first.  Sessions that lack neural data /
    meta / a matching pulse count are skipped with a warning.  With
    use_threshold_crossings the threshold-crossing product is read instead of the sorted
    neural.nwb (also used automatically, with a warning, when the sorted file is missing).

    Returns (entries, bin_centers, max_force) where each entry is
    {'label': '<session>: <unit id>', 'frs_avg': (n_groups, numbins),
    'frs_sem': (n_groups, numbins), 'group_ids': [force, ...]}, and max_force is the
    largest group value across all sessions (for a shared colour scale).
    """
    found = ([s for s in sessions if os.path.isdir(os.path.join(server, s))]
             if sessions else meta_session.find_session_dirs(server))

    # shared bin grid (identical for every session)
    bins = np.arange(-before - bin_width / 2, after + bin_width / 2, bin_width)
    bin_centers = bins[:-1] + bin_width / 2
    freq = 1.0 / bin_width
    sigma_bins = filter_sigma / bin_width

    entries = []
    max_force = 0.0
    for session in found:
        try:
            sdata = load_session_trials(
                server, processed_server, session, align_key=align_key, only_good=only_good,
                use_threshold_crossings=use_threshold_crossings)
        except Exception as e:  # noqa: BLE001
            ws('Skipping session {}: {}'.format(session, e))
            continue
        used, tps = sdata['trials'], sdata['tps']
        neuron_selection, neuron_labels = sdata['neuron_selection'], sdata['neuron_labels']

        # per-unit linear session drift (subtracted from each trial's rate below)
        slopes, t_ref = (fit_session_drift(sdata['spikes'], sdata['events_time'])
                         if drift_correct else (None, 0.0))

        group = [get_target_force(sdata['mobject'], t.object_id, group_column) for t in used]
        group_ids = sorted(set(group))
        if group:
            max_force = max(max_force, max(group))

        for sel_idx, label_uid in zip(neuron_selection, neuron_labels):
            frs = np.zeros((len(used), len(bin_centers)))
            for i_t, (trial, tp) in enumerate(zip(used, tps)):
                s = np.asarray(trial.spikes[sel_idx])
                s = s[(s > tp - before) & (s < tp + after)] - tp
                counts, _ = np.histogram(s, bins=bins)
                frs[i_t, :] = (scipy.ndimage.gaussian_filter1d(counts * freq, sigma_bins)
                               - drift_offset(slopes, t_ref, sel_idx, trial.ttl_start))
            frs_avg = np.zeros((len(group_ids), len(bin_centers)))
            frs_sem = np.zeros((len(group_ids), len(bin_centers)))
            for i_g, gid in enumerate(group_ids):
                ingroup = [i for i, g in enumerate(group) if g == gid]
                frs_avg[i_g, :] = np.mean(frs[ingroup, :], axis=0)
                frs_sem[i_g, :] = (np.std(frs[ingroup, :], axis=0)
                                   / np.sqrt(len(ingroup)))
            entries.append({'label': '{}: {}'.format(session, label_uid),
                            'frs_avg': frs_avg, 'frs_sem': frs_sem,
                            'group_ids': group_ids})
        rs('Pooled {} unit(s) from session {}.'.format(len(neuron_selection), session))

    return entries, bin_centers, max_force


def sqrt_causal_rate(counts, bin_width, kernel, offset=0.0, history=0):
    """Square-rooted, causally smoothed firing rate of one trial's binned spike counts.

    The counts are turned into a rate (Hz) and filtered with the causal `kernel`; the first
    `history` bins (filter warm-up only) are dropped, `offset` (Hz, e.g. drift_offset) is
    subtracted, and the rate is clipped at 0 before the square root.
    """
    rate = filters.apply_causal_filter(np.asarray(counts) / bin_width, kernel)[history:]
    return np.sqrt(np.clip(rate - offset, 0.0, None))


def pool_trials(server, processed_server, sessions, align_key=ALIGN_TIMEPOINT,
                group_column=GROUP_COLUMN, before=BEFORE, after=AFTER, bin_width=BIN_WIDTH,
                causal_sigma=CAUSAL_SIGMA, avg_window=None, only_good=False,
                min_rate=MIN_RATE_HZ, use_threshold_crossings=False, drift_correct=False,
                with_depths=False):
    """Build the per-session, per-trial activity tensors used for classification.

    Mirrors pool_neurons' session-handling (probe type, skip_ttl, positional
    pulse<->trial pairing, successful-trial selection) but, instead of per-condition
    averages, keeps the single-trial activity.  For every kept neuron and successful
    trial, the spikes in [tp - before, tp + after] are binned, turned into a firing
    rate, smoothed with a causal half-gaussian (SD `causal_sigma`) and square-rooted.
    When drift_correct (default False), a per-unit linear session drift
    (fit_session_drift) is subtracted from each trial's rate before the square root.
    When `avg_window` (s) is given, the activity is additionally averaged over a centred
    moving window of that width at each time bin.  Neurons are then kept if their mean
    firing rate over the window exceeds `min_rate` Hz.

    Returns (sessions_data, bin_centers) where each entry of sessions_data is
    {'session': str, 'X': (n_trials, n_neurons, n_time) sqrt-rate activity,
    'labels': (n_trials,) condition per trial, 'neuron_labels': [unit id, ...]}; with
    with_depths each entry also carries 'depths': (n_neurons,) unit depth along the probe
    (um, NaN where the NWB has none).  Sessions lacking neural data / meta / a matching
    pulse count / active neurons / a valid alignment timepoint are skipped with a warning.
    With use_threshold_crossings the threshold-crossing product is read instead of the
    sorted neural.nwb (also used automatically, with a warning, when the sorted file is
    missing).
    """
    found = ([s for s in sessions if os.path.isdir(os.path.join(server, s))]
             if sessions else meta_session.find_session_dirs(server))

    # shared bin grid + filters (identical for every session so tensors align)
    bins = np.arange(-before - bin_width / 2, after + bin_width / 2, bin_width)
    bin_centers = bins[:-1] + bin_width / 2
    numbins = len(bin_centers)
    duration = float(before + after)
    kernel = filters.causal_halfgaussian_kernel(causal_sigma, bin_width)
    win_bins = max(1, int(round(avg_window / bin_width))) if avg_window else None

    sessions_data = []
    for session in found:
        try:
            sdata = load_session_trials(
                server, processed_server, session, align_key=align_key, only_good=only_good,
                use_threshold_crossings=use_threshold_crossings)
        except Exception as e:  # noqa: BLE001
            ws('Skipping session {}: {}'.format(session, e))
            continue
        used, tps = sdata['trials'], sdata['tps']
        neuron_selection, neuron_labels = sdata['neuron_selection'], sdata['neuron_labels']

        # per-unit linear session drift (subtracted from each trial's rate below)
        slopes, t_ref = (fit_session_drift(sdata['spikes'], sdata['events_time'])
                         if drift_correct else (None, 0.0))

        labels = np.array([get_target_force(sdata['mobject'], t.object_id, group_column)
                           for t in used])

        # per-trial, per-neuron sqrt(causal-smoothed rate); mean rate kept for selection
        n_trials, n_sel = len(used), len(neuron_selection)
        activity = np.zeros((n_trials, n_sel, numbins))
        mean_rate = np.zeros(n_sel)
        for i_t, (trial, tp) in enumerate(zip(used, tps)):
            for j, sel in enumerate(neuron_selection):
                s = np.asarray(trial.spikes[sel])
                s = s[(s > tp - before) & (s < tp + after)] - tp
                counts, _ = np.histogram(s, bins=bins)
                mean_rate[j] += len(s) / duration
                activity[i_t, j, :] = sqrt_causal_rate(
                    counts, bin_width, kernel, drift_offset(slopes, t_ref, sel, trial.ttl_start))
        mean_rate /= max(n_trials, 1)

        if win_bins:
            activity = scipy.ndimage.uniform_filter1d(
                activity, size=win_bins, axis=2, mode='nearest')

        keep = np.nonzero(mean_rate > min_rate)[0]
        rs('Session {}: activity filter kept {} / {} unit(s) with mean rate > {} Hz.'.format(
            session, len(keep), n_sel, min_rate))
        if keep.size == 0:
            ws('Skipping session {}: no unit exceeds the {} Hz activity threshold.'.format(
                session, min_rate))
            continue

        kept_labels = [neuron_labels[j] for j in keep]
        entry = {
            'session': session,
            'X': activity[:, keep, :],
            'labels': labels,
            'neuron_labels': kept_labels,
        }
        if with_depths:
            unit_depths = read_nwb_unit_depths(sdata['nwb_path'])
            entry['depths'] = np.array([unit_depths.get(lbl, np.nan) for lbl in kept_labels],
                                       dtype=float)
        sessions_data.append(entry)
        rs('Session {}: {} trials, {} neurons, conditions {}.'.format(
            session, n_trials, len(keep), sorted(set(labels.tolist()))))

    return sessions_data, bin_centers


def session_unit_rates(session_data, before=BEFORE, after=AFTER, bin_width=BIN_WIDTH,
                       filter_sigma=FILTER_SIGMA, drift_correct=False):
    """Trial-averaged aligned firing rate of every selected unit in one session.

    ``session_data`` is load_session_trials' output with an align_key (so it has 'tps').
    For each unit and trial, the spikes around the trial's timepoint are turned into a
    Gaussian-smoothed rate (spikes.aligned_rate) on the shared [-before, after] grid; when
    drift_correct (default False) the unit's linear session drift (fit_session_drift) is
    subtracted.  The rates are then averaged over trials.  Returns (rates (n_units, n_bins) Hz,
    bin_centers (n_bins,) s).
    """
    bins = np.arange(-before - bin_width / 2, after + bin_width / 2, bin_width)
    bin_centers = bins[:-1] + bin_width / 2
    slopes, t_ref = (fit_session_drift(session_data['spikes'], session_data['events_time'])
                     if drift_correct else (None, 0.0))

    trials_tps = list(zip(session_data['trials'], session_data['tps']))
    rates = np.zeros((len(session_data['neuron_selection']), len(bin_centers)))
    for i_n, sel in enumerate(session_data['neuron_selection']):
        rates[i_n] = np.mean(
            [aligned_rate(t.spikes[sel], tp, bins, filter_sigma)
             - drift_offset(slopes, t_ref, sel, t.ttl_start) for t, tp in trials_tps], axis=0)
    return rates, bin_centers


# Neuron-independent per-trial cross-correlation context, shared with the worker
# processes through a pool initializer (set once per worker, not pickled per neuron).
_XCORR_CTX = None


def _xcorr_pool_init(ctx):
    """multiprocessing.Pool initializer: stash the shared per-trial context."""
    global _XCORR_CTX
    _XCORR_CTX = ctx


def _xcorr_neuron_worker(neuron_trial_spikes):
    """Cross-correlate one neuron's rate with the force over every trial's active span.

    `neuron_trial_spikes` is the neuron's spike-time array per usable trial (already
    windowed to the trial's extended grid).  Using the shared context, bins each
    trial's spikes into a firing rate, symmetrically smooths it when filter_sigma > 0
    (smooth_rate; unsmoothed by default), cross-correlates it with that trial's force
    over the active span, and averages the per-trial correlation curves (nanmean).
    Returns (xcorr_row (n_lags,), spike_count) with spike_count the neuron's total spikes
    inside the active spans (for the mean-rate activity filter).  Top-level and picklable
    so it runs under spawn (Windows).
    """
    (trial_edges, trial_force_core, trial_t0, trial_ncore,
     n_pre, n_post, freq, filter_sigma, dt) = _XCORR_CTX
    n_lags = n_pre + n_post + 1
    xcorr_sum = np.zeros(n_lags)
    xcorr_count = np.zeros(n_lags)
    spike_count = 0
    for s, edges, force_core, t0, n_core in zip(
            neuron_trial_spikes, trial_edges, trial_force_core, trial_t0, trial_ncore):
        s = np.asarray(s)
        spike_count += int(np.sum((s >= t0) & (s < t0 + n_core * dt)))
        counts, _ = np.histogram(s, bins=edges)
        rate = smooth_rate(counts * freq, filter_sigma, dt)
        xc = stats.lagged_crosscorrelation(rate, force_core, n_pre, n_post)
        valid = np.isfinite(xc)
        xcorr_sum[valid] += xc[valid]
        xcorr_count[valid] += 1
    with np.errstate(invalid='ignore'):
        row = np.where(xcorr_count > 0, xcorr_sum / xcorr_count, np.nan)
    return row, spike_count


def pool_cross_correlations(server, processed_server, sessions, bin_width=BIN_WIDTH,
                            filter_sigma=XCORR_FILTER_SIGMA, pre_lag=PRE_LAG, post_lag=POST_LAG,
                            force_fraction=FORCE_ACTIVE_FRACTION, only_good=False,
                            min_rate=MIN_RATE_HZ, use_threshold_crossings=False,
                            processes=1, drift_correct=False):
    """Cross-correlate each neuron's rate with the summed grasp force, per session.

    Mirrors pool_neurons / pool_trials for the session handling (probe type, skip_ttl,
    positional pulse<->trial pairing, successful-trial selection, neuron selection),
    but instead of aligning to a timepoint it works within each trial's active-force
    period.  For every successful trial the summed pressure-sensor force is read (in
    seconds since the TTL pulse, the same frame as the spikes) with
    forces.load_summed_force_trace, and its continuous active-grasp span is found with
    forces.active_period_bounds (the stable-grasp threshold of
    matching.process_and_align_data).  Each neuron's spike train is binned into a firing
    rate, symmetrically Gaussian-smoothed (SD ``filter_sigma`` s) only when filter_sigma > 0
    (the default XCORR_FILTER_SIGMA = 0 leaves it unsmoothed); the rate is then
    cross-correlated with the force over that active span for integer-bin lags in
    [-pre_lag, +post_lag] (stats.lagged_crosscorrelation).  The neuron's rate window is
    widened by the lag range so every lag is evaluated over the full active-grasp span
    (the lags adjust the edges, not the correlation window).  Per neuron the per-trial
    correlation curves are averaged (nanmean).

    Within a session the per-neuron cross-correlations are independent, so they are
    farmed out to a multiprocessing.Pool of ``processes`` workers (one neuron per
    process; serial when processes <= 1) and reported with a tqdm progress bar as each
    neuron finishes.  The neuron-independent per-trial context (grid edges, force over
    the active span) is built once and shared with the workers through a pool
    initializer.

    Selection is all units, or -- with only_good -- the session's meta_neural
    'good_neurons'; neurons whose mean rate over the active periods is at or below
    ``min_rate`` Hz are dropped.  Sessions lacking neural data / meta / a matching
    pulse count / any usable trial / active neurons are skipped with a warning.  With
    use_threshold_crossings the threshold-crossing product is read instead of the sorted
    neural.nwb (also used automatically, with a warning, when the sorted file is missing).

    ``drift_correct`` is accepted for a uniform interface with the other pooling
    functions but has no effect here: the linear session drift is a constant offset
    within any one trial, and the per-trial cross-correlation is Pearson (each window
    is mean-subtracted, see stats.lagged_crosscorrelation), so that constant cancels.
    The mean-rate activity filter uses spike counts, which a mean-preserving drift
    correction also leaves essentially unchanged.

    Returns (sessions_results, lag_times) where each entry of sessions_results is
    {'session': str, 'region': str, 'burr_hole': str, 'xcorr': (n_neurons, n_lags)
    mean Pearson cross-correlation curves, 'neuron_labels': [unit id, ...],
    'depths': (n_neurons,) unit depth along the probe (um, NaN when the NWB carries
    no depth), 'n_trials': int}, and lag_times is the shared lag axis (s, negative =
    neuron leads the force, positive = neuron lags it).
    """
    found = ([s for s in sessions if os.path.isdir(os.path.join(server, s))]
             if sessions else meta_session.find_session_dirs(server))

    # shared lag grid (identical for every session / trial)
    dt = bin_width
    n_pre = int(round(pre_lag / dt))
    n_post = int(round(post_lag / dt))
    lag_times = np.arange(-n_pre, n_post + 1) * dt
    freq = 1.0 / dt

    sessions_results = []
    for session in found:
        # no alignment timepoint here, so the timepoints file is not needed
        try:
            sdata = load_session_trials(
                server, processed_server, session, only_good=only_good, load_timepoints=False,
                use_threshold_crossings=use_threshold_crossings)
            unit_depths = read_nwb_unit_depths(sdata['nwb_path'])
        except Exception as e:  # noqa: BLE001
            ws('Skipping session {}: {}'.format(session, e))
            continue
        used_msession = sdata['trials']
        neuron_selection, neuron_labels = sdata['neuron_selection'], sdata['neuron_labels']
        meta_neural = sdata['meta_neural']

        # First pass (serial, cheap): the neuron-independent per-trial context over
        # each usable trial's active-grasp span -- grid edges and the force sampled on
        # the core grid.  The grid is widened by the lag range so every lag is
        # evaluated over the full active span (bin edge 0 sits at the span start).
        n_sel = len(neuron_selection)
        kept_trials, trial_edges, trial_force_core = [], [], []
        trial_t0, trial_ncore = [], []
        core_duration = 0.0
        for trial in used_msession:
            if not trial.do_pre_ps_files_exist():
                continue
            try:
                ftimes, force = forces.load_summed_force_trace(
                    list(trial.get_pre_ps_filenames().values()))
            except Exception as e:  # noqa: BLE001
                ws('Session {} trial {}: could not read force ({}); skipping trial.'.format(
                    session, trial.trial_number, e))
                continue

            ap_start, ap_end = forces.active_period_bounds(force, fraction=force_fraction)
            n_core = int(round((ftimes[ap_end - 1] - ftimes[ap_start]) / dt)) if ap_end > ap_start \
                else 0
            if n_core < MIN_CORE_BINS:
                continue

            t0 = ftimes[ap_start]
            ext_start = t0 - n_pre * dt
            n_bins = n_pre + n_core + n_post
            edges = ext_start + np.arange(n_bins + 1) * dt
            centers = edges[:-1] + dt / 2
            core_centers = centers[n_pre:n_pre + n_core]

            kept_trials.append(trial)
            trial_edges.append(edges)
            trial_force_core.append(np.interp(core_centers, ftimes, force))
            trial_t0.append(t0)
            trial_ncore.append(n_core)
            core_duration += n_core * dt

        n_used_trials = len(kept_trials)
        if n_used_trials == 0:
            ws('Skipping session {}: no trial with a usable active-force period.'.format(session))
            continue

        # One task per neuron: its spikes across the kept trials, windowed to each
        # trial's extended grid (keeps the pickled payload small).
        tasks = []
        for sel in neuron_selection:
            per_trial = []
            for trial, edges in zip(kept_trials, trial_edges):
                s = np.asarray(trial.spikes[sel])
                per_trial.append(s[(s >= edges[0]) & (s <= edges[-1])])
            tasks.append(per_trial)

        # Split the neurons across a process pool (serial when processes <= 1); the
        # neuron-independent per-trial context is shared through the pool initializer.
        # tqdm reports progress as each neuron finishes (imap yields in task order).
        ctx = (trial_edges, trial_force_core, trial_t0, trial_ncore,
               n_pre, n_post, freq, filter_sigma, dt)
        desc = 'x-corr {} ({} neurons)'.format(session, n_sel)
        if processes and processes > 1:
            with multiprocessing.Pool(processes=processes, initializer=_xcorr_pool_init,
                                      initargs=(ctx,)) as pool:
                results = list(tqdm.tqdm(pool.imap(_xcorr_neuron_worker, tasks),
                                         total=n_sel, desc=desc, ncols=100))
        else:
            _xcorr_pool_init(ctx)
            results = [_xcorr_neuron_worker(task)
                       for task in tqdm.tqdm(tasks, total=n_sel, desc=desc, ncols=100)]

        xcorr = np.array([r[0] for r in results])
        spike_count = np.array([r[1] for r in results], dtype=float)
        mean_rate = spike_count / core_duration if core_duration > 0 else np.zeros(n_sel)
        keep = np.nonzero(mean_rate > min_rate)[0]
        rs('Session {}: activity filter kept {} / {} unit(s) with mean rate > {} Hz over '
           '{} trial(s).'.format(session, len(keep), n_sel, min_rate, n_used_trials))
        if keep.size == 0:
            ws('Skipping session {}: no unit exceeds the {} Hz activity threshold.'.format(
                session, min_rate))
            continue

        kept_labels = [neuron_labels[j] for j in keep]
        sessions_results.append({
            'session': session,
            'region': meta_neural.get('region', '') or '',
            'burr_hole': meta_neural.get('burr_hole', '') or '',
            'xcorr': xcorr[keep, :],
            'neuron_labels': kept_labels,
            # depth (um along the probe) of each kept neuron, aligned to xcorr rows;
            # NaN where the NWB carries no depth for that unit (older products).
            'depths': np.array([unit_depths.get(lbl, np.nan) for lbl in kept_labels],
                               dtype=float),
            'n_trials': n_used_trials,
        })

    return sessions_results, lag_times
