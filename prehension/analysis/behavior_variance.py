#!python3
# -*- coding: utf-8 -*-
"""
Behavior variance analysis: how much of a session's total behavioural signal each of its
channels explains -- each hand segment's force share of the total grasp force, or each joint
DOF's share of the total joint-angle variance.

For a session, every successful trial's signal is read on its own time base, cropped to a trial
sub-period (encoding.PERIODS; by default the signal's encoding default, encoding.DEFAULT_PERIODS:
the active grasp for forces, the reach + retreat for joint angles) and pooled over the
session's trials.  One number per channel and session is then computed:

  * 'segment_forces' -- the per-segment forces (export_digit_forces: the force on the
    pressure-sensor sensels matched to each phalanx / metacarpal) against the measured total
    force (every sensel of both filtered pressure sensors summed,
    tools.forces.load_summed_force_trace, so it includes force no segment claims), which is
    interpolated onto the segment-force times.  Each segment's share is
        share_i = cov(s_i, T) / var(T).
    The shares are additive: summed over segments they give cov(sum_i s_i, T) / var(T), the
    part of the total-force variance the segments explain together ('explained_by_channels');
    the remainder is carried by the unclaimed force T - sum_i s_i ('unclaimed_share').  A
    share is negative when the segment's force tends to fall as the total rises.  Each
    segment's share of the summed force itself (sum s_i / sum T, 'mean_share') is saved too,
    as is the R2 of T by the segment sum ('r2_channel_sum').
  * 'joint_angles' -- the independent right-arm joint DOFs (encoding._load_predictor),
    restricted to a joint group (encoding.JOINT_GROUPS: 'hand', 'proximal', 'digits', 'all')
    or to an explicit list of DOFs.  Joint angles do not add up to a meaningful total, so the
    total is the summed variance of the selected DOFs (the trace of their covariance) and each
    DOF's share is
        share_i = var(a_i) / sum_j var(a_j),
    which also sums to 1; DOFs with a larger range of motion carry a larger share.

The channels are also summed into groups (digits for the segments; shoulder / elbow, wrist and
the digits for the DOFs).  Per session the numbers are written, human-readably, to
<processed_server>/<session>/behavior_variance/behavior_variance_<signal>[_<period>]
[_<joint selection>].json and drawn as bar charts (channels, groups) into the session's
prehension_plots.  With several sessions a summary figure (per-channel and per-group shares,
one point per session) and a JSON table of every session's shares go to
<processed_server>/pooled_figures/behavior_variance, named after the --sessions string
(cmd_args.sessions_name_stub), which keeps the names short.

Behaviour-only (no neural data).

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
import hashlib
import os

import numpy as np

from .. import meta_session
from ..tools import io, forces
from ..tools.constants import (
    SEGMENTS, DIGITS, UNCLAIMED_NAME, ALL_DOFS, PROXIMAL_DOFS, WRIST_DOFS, PER_DIGIT_DOFS)
from ..tools.logs import rs, ws
from ..neural_plotting.common.behaviour import load_timepoints_into_msession
from .encoding import (
    PERIODS, PERIOD_ALL, JOINT_GROUPS, DEFAULT_JOINT_GROUP, resolve_period,
    _trial_period_windows, _period_suffix, _joint_group_suffix, _load_predictor, _round)

# signals the analysis supports
SIGNAL_SEGMENT_FORCES = 'segment_forces'
SIGNAL_JOINT_ANGLES = 'joint_angles'
SIGNALS = (SIGNAL_SEGMENT_FORCES, SIGNAL_JOINT_ANGLES)

# <session>/<this> folder of the per-session results, and the stem of every output name
OUTPUT_SUBDIR = 'behavior_variance'
OUTPUT_NAME = 'behavior_variance'
# pooled_figures/<this> subfolder of the several-session summary
POOLED_FIGURE_NAME = 'behavior_variance'

# metric of each signal, as recorded in the outputs
METRICS = {
    SIGNAL_SEGMENT_FORCES: 'cov(segment force, total force) / var(total force), samples '
                           'pooled over the session trials',
    SIGNAL_JOINT_ANGLES: 'var(DOF angle) / sum of the selected DOFs\' variances, samples '
                         'pooled over the session trials',
}
TOTALS = {
    SIGNAL_SEGMENT_FORCES: 'sum over every sensel of both filtered pressure sensors '
                           '(includes unclaimed force)',
    SIGNAL_JOINT_ANGLES: 'summed variance of the selected DOFs (trace of their covariance)',
}
CHANNEL_LABELS = {SIGNAL_SEGMENT_FORCES: 'Segments', SIGNAL_JOINT_ANGLES: 'Joint DOFs'}
GROUP_LABELS = {SIGNAL_SEGMENT_FORCES: 'Digits', SIGNAL_JOINT_ANGLES: 'Joints'}
Y_LABELS = {
    SIGNAL_SEGMENT_FORCES: 'Share of total-force variance\ncov(segment, total) / var(total)',
    SIGNAL_JOINT_ANGLES: 'Share of total joint-angle variance\nvar(DOF) / sum var(DOFs)',
}

# digits in hand order (the segment names start with the digit, e.g. 'index_mp')
DIGIT_NAMES = tuple(d for d in DIGITS if d != UNCLAIMED_NAME)
# DOF -> joint group (shoulder + elbow, wrist, then each digit), in proximal-to-distal order
DOF_GROUPS = dict([(d, 'arm') for d in PROXIMAL_DOFS] + [(d, 'wrist') for d in WRIST_DOFS] +
                  [(d, digit) for digit, dofs in PER_DIGIT_DOFS.items() for d in dofs])
GROUP_ORDER = ('arm', 'wrist') + DIGIT_NAMES
# colour intensity (materialsio shade) of each segment kind, proximal (light) to distal (dark)
SEGMENT_SHADES = {'mc': 300, 'pp': 500, 'mp': 700, 'dp': 900}
GROUP_HUES = {'arm': 'blue', 'wrist': 'teal'}
UNCLAIMED_COLOR = '#9E9E9E'
# an explicit DOF list is spelled out in file names up to this many DOFs, else counted + hashed
MAX_NAMED_DOFS = 3


def resolve_signal_period(signal, period=None):
    """Effective period for `signal`: `period`, else the signal's encoding default."""
    return resolve_period(signal, period)


def selection_suffix(signal, joint_group=DEFAULT_JOINT_GROUP, dofs=None):
    """File-name suffix of the joint selection; '' for the forces and the 'all' group.

    An explicit `dofs` list -> '_dofs-<names without ra_>' for up to MAX_NAMED_DOFS DOFs, else
    '_<n>dofs-<6-character hash>', so file names stay short; a joint group -> as in
    encoding ('_hand', '_proximal', '_digits'; 'all' unsuffixed).
    """
    if signal != SIGNAL_JOINT_ANGLES:
        return ''
    if dofs:
        if len(dofs) <= MAX_NAMED_DOFS:
            return '_dofs-' + '-'.join(d[3:] if d.startswith('ra_') else d for d in dofs)
        digest = hashlib.md5(','.join(dofs).encode('utf-8')).hexdigest()[:6]
        return '_{}dofs-{}'.format(len(dofs), digest)
    return _joint_group_suffix(joint_group)


def _output_stem(signal, period, joint_group, dofs):
    """'behavior_variance_<signal>[_<period>][_<selection>]' (no extension)."""
    return '{}_{}{}{}'.format(OUTPUT_NAME, signal, _period_suffix(period),
                              selection_suffix(signal, joint_group, dofs))


def session_json_path(processed_server, session, signal, period, joint_group=DEFAULT_JOINT_GROUP,
                      dofs=None):
    """Path to a session's saved behavior variance shares for one signal / period / selection."""
    return os.path.join(processed_server, session, OUTPUT_SUBDIR,
                        _output_stem(signal, period, joint_group, dofs) + '.json')


def _group_of(signal, channel):
    """Group a channel is summed into: the digit of a segment, the joint group of a DOF."""
    if signal == SIGNAL_SEGMENT_FORCES:
        return channel.split('_')[0]
    return DOF_GROUPS.get(channel, 'other')


def _channel_color(signal, channel):
    """Bar colour of a channel: its group's hue, shaded by segment kind for the segments."""
    from ..tools.materialsio_colors import materialsio_colors_hex as micolors

    if signal == SIGNAL_SEGMENT_FORCES:
        hue = SEGMENTS.get(channel, {}).get('c')
        shade = SEGMENT_SHADES.get(channel.split('_')[-1], 500)
    else:
        hue = _group_hue(DOF_GROUPS.get(channel))
        shade = 500
    return micolors[hue][shade] if hue in micolors else UNCLAIMED_COLOR


def _group_hue(group):
    """materialsio hue of a group (digit colours from constants.DIGITS)."""
    if group in GROUP_HUES:
        return GROUP_HUES[group]
    return DIGITS.get(group, {}).get('c') if group != UNCLAIMED_NAME else None


def _group_color(group):
    """Bar colour of a group; the unclaimed force (and unknown groups) -> grey."""
    from ..tools.materialsio_colors import materialsio_colors_hex as micolors

    hue = _group_hue(group)
    return micolors[hue][600] if hue in micolors else UNCLAIMED_COLOR


def _select_dofs(names, values, dofs):
    """Restrict joint-angle channels to the explicit `dofs` (in the given order)."""
    missing = [d for d in dofs if d not in names]
    if missing:
        raise ValueError('DOF(s) {} not among the joint-angle channels.'.format(missing))
    idx = [names.index(d) for d in dofs]
    return list(dofs), np.asarray(values)[idx]


def _load_trial(trial, signal, joint_group, dofs):
    """One trial's (times, channel names, values (n_channels, n_times), total or None)."""
    if signal == SIGNAL_SEGMENT_FORCES:
        times, names, values = io.import_timed_csv(trial.segment_forces_filename)
        times = np.asarray(times, dtype=float)
        values = np.asarray(values, dtype=float)
        t_tot, total = forces.load_summed_force_trace(trial.get_pre_ps_filenames().values())
        return times, list(names), values, np.interp(times, t_tot, total)
    # joint angles: the encoding's independent right-arm DOFs; explicit DOFs pick from all
    times, names, values = _load_predictor(trial, SIGNAL_JOINT_ANGLES,
                                           'all' if dofs else joint_group)
    names = list(names)
    if dofs:
        names, values = _select_dofs(names, values, dofs)
    return times, names, values, None


def _trial_usable(trial, signal):
    """Whether a successful trial has the files `signal` needs."""
    if not trial.success:
        return False
    if signal == SIGNAL_SEGMENT_FORCES:
        return trial.does_segment_force_file_exist() and trial.do_pre_ps_files_exist()
    return trial.does_post_kin_file_exist()


def load_session_signal(server, processed_server, session, signal, period,
                        joint_group=DEFAULT_JOINT_GROUP, dofs=None):
    """A signal's channels (and, for the forces, the total force) over a session's trials.

    `server` {str} --- the raw data root (meta files).
    `processed_server` {str} --- the processed data root.
    `session` {str} --- the session directory name.
    `signal` {str} --- one of SIGNALS.
    `period` {str} --- trial sub-period to keep (encoding.PERIODS; windows from timepoints.csv).
    `joint_group` {str} --- joint group of the joint angles (encoding.JOINT_GROUPS).
    `dofs` {list} --- explicit joint DOFs (overrides `joint_group`); None -> the group.
    Every successful trial with the signal's files contributes the samples inside its `period`
    windows; trials that cannot be read, or have no valid window, are skipped.  Returns
    (channel_names, values (n_samples, n_channels), total (n_samples,) or None, trial_numbers).
    """
    mstruct, _, _, msession = meta_session.load_meta_information(
        os.path.join(server, session), os.path.join(processed_server, session))
    if period != PERIOD_ALL:
        load_timepoints_into_msession(msession, mstruct)

    names, val_parts, tot_parts, trial_numbers = None, [], [], []
    n_candidates = 0
    for trial in msession:
        if not _trial_usable(trial, signal):
            continue
        n_candidates += 1
        try:
            times, ch_names, values, total = _load_trial(trial, signal, joint_group, dofs)
        except Exception as e:  # noqa: BLE001
            ws('Session {} trial {}: could not read {} ({}); skipping.'.format(
                session, trial.trial_number, signal, e))
            continue
        if times.size < 2:
            continue
        if names is None:
            names = ch_names
        elif ch_names != names:
            ws('Session {} trial {}: {} channels differ from the first trial; skipping.'.format(
                session, trial.trial_number, signal))
            continue
        keep = np.zeros(times.size, dtype=bool)
        for t0, t1 in _trial_period_windows(trial, period):
            keep |= (times >= t0) & (times <= t1)
        if not np.any(keep):
            continue
        val_parts.append(values[:, keep].T)
        if total is not None:
            tot_parts.append(total[keep])
        trial_numbers.append(int(trial.trial_number))

    if not val_parts:
        raise ValueError("No successful trials with {} and a valid '{}' window ({} candidate "
                         'trial(s)).'.format(signal, period, n_candidates))
    rs('Session {}: {} / {} trial(s) with {} in the {} period.'.format(
        session, len(trial_numbers), n_candidates, signal, period))
    total = np.concatenate(tot_parts) if tot_parts else None
    return names, np.vstack(val_parts), total, trial_numbers


def variance_shares(values, total=None):
    """Each channel's share of the total variance, pooled over every sample.

    `values` {ndarray} --- (n_samples, n_channels) channel values.
    `total` {ndarray} --- (n_samples,) total signal (the measured total force); None -> the
    channels have no common total (joint angles) and the total is their summed variance.
    With a `total`: share_i = cov(x_i, T) / var(T); 'explained_by_channels' is the shares'
    sum, 'unclaimed_share' 1 minus it, 'r2_channel_sum' the R2 of T by the channel sum and
    'mean_share' sum x_i / sum T.  Without: share_i = var(x_i) / sum_j var(x_j), which sums to
    1 (the other entries are None).  The shares are NaN when the total does not vary.
    Returns a dict with 'variance_share' and 'mean_share' arrays (n_channels,) and the scalars.
    """
    values = np.asarray(values, dtype=float)
    n_ch = values.shape[1]
    centred = values - values.mean(axis=0)
    nan = np.full(n_ch, np.nan)
    if total is None:
        variances = np.sum(centred ** 2, axis=0)
        var = float(np.sum(variances))
        return {'variance_share': variances / var if var > 0 else nan,
                'mean_share': nan, 'explained_by_channels': 1.0 if var > 0 else np.nan,
                'unclaimed_share': None, 'r2_channel_sum': None}
    total = np.asarray(total, dtype=float)
    tc = total - total.mean()
    var = float(np.sum(tc ** 2))
    if var <= 0:
        return {'variance_share': nan, 'mean_share': nan, 'explained_by_channels': np.nan,
                'unclaimed_share': np.nan, 'r2_channel_sum': np.nan}
    shares = centred.T @ tc / var
    residual = total - values.sum(axis=1)
    rc = residual - residual.mean()
    explained = float(np.sum(shares))
    total_sum = float(np.sum(total))
    return {'variance_share': shares,
            'mean_share': values.sum(axis=0) / total_sum if total_sum > 0 else nan,
            'explained_by_channels': explained,
            'unclaimed_share': 1.0 - explained,
            'r2_channel_sum': 1.0 - float(np.sum(rc ** 2)) / var}


def _group_rows(signal, names, result):
    """Per-group rows (shares summed over the group's channels), in GROUP_ORDER / hand order."""
    present = list(dict.fromkeys(_group_of(signal, n) for n in names))
    order = [g for g in GROUP_ORDER if g in present] + [g for g in present if g not in GROUP_ORDER]
    rows = []
    for group in order:
        idx = [i for i, n in enumerate(names) if _group_of(signal, n) == group]
        rows.append({'group': group,
                     'variance_share': _round(np.sum(result['variance_share'][idx])),
                     'mean_share': _round(np.sum(result['mean_share'][idx]))})
    return rows


def _maybe_round(x):
    """_round for a scalar that may be None."""
    return None if x is None else _round(x)


def session_behavior_variance(server, processed_server, session, signal=SIGNAL_SEGMENT_FORCES,
                              period=None, joint_group=DEFAULT_JOINT_GROUP, dofs=None,
                              overwrite=False):
    """Compute (or read back) and save one session's behavior variance shares.

    `server` {str} --- the raw data root.
    `processed_server` {str} --- the processed data root.
    `session` {str} --- the session directory name.
    `signal` {str} --- one of SIGNALS.
    `period` {str} --- trial sub-period (encoding.PERIODS); None -> the signal's default.
    `joint_group` {str} --- joint group of the joint angles (encoding.JOINT_GROUPS).
    `dofs` {list} --- explicit joint DOFs, overriding `joint_group`; None -> the group.
    `overwrite` {bool} --- recompute even when the session's JSON already exists.
    Returns the saved dict; an existing file is read instead of recomputed unless `overwrite`.
    """
    period = resolve_signal_period(signal, period)
    path = session_json_path(processed_server, session, signal, period, joint_group, dofs)
    if os.path.exists(path) and not overwrite:
        rs('  {}: {} exists; reading it (use --overwrite to recompute).'.format(
            session, os.path.basename(path)))
        return io.load_json(path)
    names, values, total, trial_numbers = load_session_signal(
        server, processed_server, session, signal, period, joint_group, dofs)
    result = variance_shares(values, total)
    saved = {
        'session': session,
        'signal': signal,
        'period': period,
        'joint_group': (None if signal != SIGNAL_JOINT_ANGLES or dofs else joint_group),
        'dofs': list(dofs) if signal == SIGNAL_JOINT_ANGLES and dofs else None,
        'metric': 'variance_share: ' + METRICS[signal],
        'total': TOTALS[signal],
        'n_trials': len(trial_numbers),
        'n_samples': int(values.shape[0]),
        'trial_numbers': trial_numbers,
        'mean_total': None if total is None else _round(np.mean(total)),
        'sd_total': None if total is None else _round(np.std(total)),
        'explained_by_channels': _maybe_round(result['explained_by_channels']),
        'unclaimed_share': _maybe_round(result['unclaimed_share']),
        'r2_channel_sum': _maybe_round(result['r2_channel_sum']),
        'channels': [{'channel': n, 'group': _group_of(signal, n),
                      'variance_share': _round(v), 'mean_share': _round(m),
                      'mean': _round(mu), 'sd': _round(sd)}
                     for n, v, m, mu, sd in zip(names, result['variance_share'],
                                                result['mean_share'], values.mean(axis=0),
                                                values.std(axis=0))],
        'groups': _group_rows(signal, names, result),
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    io.save_json(saved, path)
    rs('  {} / {} [{}]: channels explain {} of the total variance ({} trials, {} samples) -> '
       '{}'.format(session, signal, period, saved['explained_by_channels'], saved['n_trials'],
                   saved['n_samples'], path))
    return saved


def _shares_panel(ax, labels, per_label, colors, ylabel, title, rng=None):
    """Bars of each label's share; with `rng`, bars at the mean over sessions plus a jittered
    point per session (per_label[i] a list of session values), else one value per label."""
    x = np.arange(len(labels))
    if rng is None:
        heights = [np.nan if v is None else float(v) for v in per_label]
    else:
        heights = [float(np.nanmean(v)) if np.any(np.isfinite(v)) else np.nan
                   for v in per_label]
    ax.bar(x, np.nan_to_num(heights), color=colors, edgecolor='k', linewidth=0.4,
           alpha=1.0 if rng is None else 0.8)
    if rng is not None:
        for xi, vals in zip(x, per_label):
            vals = np.asarray(vals, dtype=float)
            vals = vals[np.isfinite(vals)]
            ax.scatter(xi + rng.uniform(-0.22, 0.22, vals.size), vals, s=9, color='k',
                       zorder=3, linewidths=0)
    for xi, h in zip(x, heights):
        if np.isfinite(h):
            ax.annotate('{:.2f}'.format(h), (xi, h), textcoords='offset points',
                        xytext=(0, 2 if h >= 0 else -9), ha='center', fontsize=6)
    ax.axhline(0.0, color='0.4', lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=60, ha='right', fontsize=7)
    ax.set_xlim(-0.6, len(labels) - 0.4)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


def _with_unclaimed(groups, unclaimed):
    """Group labels plus 'unclaimed' when the signal has an unclaimed share."""
    return groups + (['unclaimed'] if unclaimed is not None else [])


def _selection_label(saved):
    """Short title tag of the joint selection ('' for the forces)."""
    if saved.get('dofs'):
        return ', {} DOFs'.format(len(saved['dofs']))
    if saved.get('joint_group'):
        return ', {} DOFs'.format(saved['joint_group'])
    return ''


def plot_session(processed_server, saved, save=True):
    """Bar charts of one session's per-channel and per-group variance shares.

    `processed_server` {str} --- the processed data root (for the save folder).
    `saved` {dict} --- the session's results (session_behavior_variance).
    `save` {bool} --- save into <session>/prehension_plots as
    behavior_variance_<signal>[_<period>][_<selection>].png.
    Returns the figure.
    """
    import matplotlib.pyplot as plt
    from ..neural_plotting.common.traces import resolve_session_save_dir, figure_filename

    signal = saved['signal']
    chans = saved['channels']
    groups = saved['groups']
    unclaimed = saved.get('unclaimed_share')
    g_labels = _with_unclaimed([g['group'] for g in groups], unclaimed)
    fig, (ax_c, ax_g) = plt.subplots(
        1, 2, figsize=(max(8, 0.45 * len(chans) + 0.45 * len(g_labels) + 3), 4.2),
        gridspec_kw={'width_ratios': [len(chans), len(g_labels) + 1]})
    _shares_panel(ax_c, [c['channel'] for c in chans], [c['variance_share'] for c in chans],
                  [_channel_color(signal, c['channel']) for c in chans], Y_LABELS[signal],
                  CHANNEL_LABELS[signal])
    _shares_panel(ax_g, g_labels,
                  [g['variance_share'] for g in groups] + ([unclaimed] if unclaimed is not None
                                                            else []),
                  [_group_color(g) for g in g_labels], '', GROUP_LABELS[signal])
    extra = ('; segments together explain {} (R$^2$ of segment sum {})'.format(
        saved['explained_by_channels'], saved['r2_channel_sum'])
        if signal == SIGNAL_SEGMENT_FORCES else '')
    fig.suptitle('{}: {} variance shares [{}{}]{}, {} trials'.format(
        saved['session'], signal, saved['period'], _selection_label(saved), extra,
        saved['n_trials']), fontsize=9)
    fig.tight_layout()

    save_dir = resolve_session_save_dir(processed_server, saved['session'], save)
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        out = os.path.join(save_dir, figure_filename(_output_stem(
            signal, saved['period'], saved.get('joint_group'), saved.get('dofs'))))
        fig.savefig(out, dpi=150, bbox_inches='tight')
        rs('Saved {}'.format(out))
    return fig


def plot_summary(processed_server, saved_by_session, save=True, name=None):
    """Summary of the variance shares across sessions, plus a JSON table of them.

    `processed_server` {str} --- the processed data root (for the save folder).
    `saved_by_session` {dict} --- session -> its results (session_behavior_variance), in order;
    every session for the same signal / period / selection.
    `save` {bool} --- save into <processed_server>/pooled_figures/behavior_variance.
    `name` {str} --- file-name stub (the --sessions string, cmd_args.sessions_name_stub);
    None -> built from the sessions.
    Panels: each channel's share (bar = mean over sessions, points = sessions), the same per
    group (with the unclaimed share for the forces) and, for the forces, each session's share
    explained by all segments.  Saved as
    <name>_behavior_variance_<signal>[_<period>][_<selection>].png / .json.  Returns the figure.
    """
    import matplotlib.pyplot as plt
    from ..tools.cmd_args import sessions_name_stub
    from ..neural_plotting.common.traces import resolve_pooled_save_dir, figure_filename

    sessions = list(saved_by_session)
    first = saved_by_session[sessions[0]]
    signal = first['signal']
    channels = list(dict.fromkeys(c['channel'] for v in saved_by_session.values()
                                  for c in v['channels']))
    groups = list(dict.fromkeys(g['group'] for v in saved_by_session.values()
                                for g in v['groups']))

    def _num(x):
        return np.nan if x is None else float(x)

    def _values(rows_key, item_key, item):
        out = []
        for session in sessions:
            row = next((r for r in saved_by_session[session][rows_key]
                        if r[item_key] == item), None)
            out.append(np.nan if row is None else _num(row['variance_share']))
        return out

    chan_vals = [_values('channels', 'channel', c) for c in channels]
    group_vals = [_values('groups', 'group', g) for g in groups]
    has_total = signal == SIGNAL_SEGMENT_FORCES
    unclaimed = [_num(saved_by_session[s].get('unclaimed_share')) for s in sessions]
    explained = [_num(saved_by_session[s].get('explained_by_channels')) for s in sessions]
    g_labels = groups + (['unclaimed'] if has_total else [])

    rng = np.random.default_rng(0)
    ratios = [len(channels), len(g_labels) + 1] + ([max(3, len(sessions))] if has_total else [])
    fig, axs = plt.subplots(1, len(ratios), figsize=(max(10, 0.4 * sum(ratios) + 3), 4.5),
                            gridspec_kw={'width_ratios': ratios})
    _shares_panel(axs[0], channels, chan_vals, [_channel_color(signal, c) for c in channels],
                  Y_LABELS[signal], '{} (bar: mean over sessions)'.format(
                      CHANNEL_LABELS[signal]), rng)
    _shares_panel(axs[1], g_labels, group_vals + ([unclaimed] if has_total else []),
                  [_group_color(g) for g in g_labels], '', GROUP_LABELS[signal], rng)
    if has_total:
        ax_e = axs[2]
        x = np.arange(len(sessions))
        ax_e.bar(x, np.nan_to_num(explained), color='0.6', edgecolor='k', linewidth=0.4)
        ax_e.set_xticks(x)
        ax_e.set_xticklabels(sessions, rotation=60, ha='right', fontsize=7)
        top = np.nanmax(explained) if np.any(np.isfinite(explained)) else 1.0
        ax_e.set_ylim(0, max(1.05, top + 0.05))
        ax_e.axhline(1.0, color='0.4', lw=0.6, ls=':')
        ax_e.set_title('Explained by all segments, per session', fontsize=9)
        ax_e.spines['top'].set_visible(False)
        ax_e.spines['right'].set_visible(False)
    fig.suptitle('{} sessions: {} variance shares [{}{}]'.format(
        len(sessions), signal, first['period'], _selection_label(first)), fontsize=10)
    fig.tight_layout()

    save_dir = resolve_pooled_save_dir(processed_server, POOLED_FIGURE_NAME, save)
    if save_dir is not None:
        stem = '{}_{}'.format(name or sessions_name_stub(sessions), _output_stem(
            signal, first['period'], first.get('joint_group'), first.get('dofs')))
        os.makedirs(save_dir, exist_ok=True)
        out = os.path.join(save_dir, figure_filename(stem))
        fig.savefig(out, dpi=150, bbox_inches='tight')
        rs('Saved {}'.format(out))
        table = {
            'signal': signal,
            'period': first['period'],
            'joint_group': first.get('joint_group'),
            'dofs': first.get('dofs'),
            'metric': first['metric'],
            'sessions': sessions,
            'explained_by_channels': dict(zip(sessions, explained)),
            'unclaimed_share': dict(zip(sessions, unclaimed)) if has_total else None,
            'channels': {c: dict(zip(sessions, vals)) for c, vals in zip(channels, chan_vals)},
            'groups': {g: dict(zip(sessions, vals)) for g, vals in zip(groups, group_vals)},
        }
        json_path = os.path.splitext(out)[0] + '.json'
        io.save_json(_finite_or_none(table), json_path)
        rs('Wrote the per-session variance shares -> {}'.format(json_path))
    return fig


def _finite_or_none(obj):
    """Copy of a nested dict / list with non-finite floats replaced by None (valid JSON)."""
    if isinstance(obj, dict):
        return {k: _finite_or_none(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_finite_or_none(v) for v in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def behavior_variance(server, processed_server, sessions, signal=SIGNAL_SEGMENT_FORCES,
                      period=None, joint_group=DEFAULT_JOINT_GROUP, dofs=None, save=True,
                      overwrite=False, name=None):
    """Per-session share of a behavioural signal's total variance carried by each channel.

    `server` {str} --- the raw data root.
    `processed_server` {str} --- the processed data root.
    `sessions` {list} --- the sessions; empty -> every session under `processed_server`.
    `signal` {str} --- 'segment_forces' (each segment's share of the total grasp force) or
    'joint_angles' (each DOF's share of the summed joint-angle variance); see SIGNALS.
    `period` {str} --- trial sub-period (encoding.PERIODS); None -> the signal's encoding
    default (active grasp for the forces, reach + retreat for the joint angles).
    `joint_group` {str} --- joint group of the joint angles (encoding.JOINT_GROUPS).
    `dofs` {list} --- explicit joint DOFs (constants.ALL_DOFS names), overriding `joint_group`.
    `save` {bool} --- save the figures (the per-session JSONs are always written).
    `overwrite` {bool} --- recompute sessions whose JSON already exists.
    `name` {str} --- file-name stub of the several-session summary (the --sessions string).
    For each session computes and saves the shares (session_behavior_variance) and draws them
    (plot_session); with several sessions also draws the summary (plot_summary).  Sessions
    that fail are skipped with a warning.  Returns {session: results}.
    """
    if signal not in SIGNALS:
        raise ValueError('Unknown signal {!r} (expected one of {}).'.format(signal, SIGNALS))
    period = resolve_signal_period(signal, period)
    if period not in PERIODS:
        raise ValueError('Unknown period {!r} (expected one of {}).'.format(period, PERIODS))
    if signal == SIGNAL_JOINT_ANGLES:
        if dofs:
            unknown = [d for d in dofs if d not in ALL_DOFS]
            if unknown:
                raise ValueError('Unknown DOF(s) {}; expected names from constants.ALL_DOFS.'
                                 .format(unknown))
            dofs = list(dict.fromkeys(dofs))
        elif joint_group not in JOINT_GROUPS:
            raise ValueError('Unknown joint_group {!r}; expected one of {}.'.format(
                joint_group, sorted(JOINT_GROUPS)))
    elif dofs:
        ws('dofs only apply to the joint angles; ignored for {}.'.format(signal))
        dofs = None
    if not sessions:
        sessions = meta_session.find_session_dirs(processed_server)
    saved_by_session = {}
    for session in sessions:
        try:
            saved = session_behavior_variance(server, processed_server, session, signal, period,
                                              joint_group, dofs, overwrite)
        except Exception as e:  # noqa: BLE001
            ws('Skipping session {}: {}'.format(session, e))
            continue
        saved_by_session[session] = saved
        plot_session(processed_server, saved, save=save)
    if not saved_by_session:
        ws('No session had usable {}; nothing plotted.'.format(signal))
    elif len(saved_by_session) > 1:
        plot_summary(processed_server, saved_by_session, save=save, name=name)
    return saved_by_session
