#!python3
# -*- coding: utf-8 -*-
"""
Cross-validated classification of transport ball properties through time, across sessions.

For every session, joins the marked transport trials (tools.transport_neural) to the
session's spikes and, for each alignment (first contact, lift, release, reward), bins every
trial's spikes around the event, causally smooths and square-roots the rate
(common.pooling.sqrt_causal_rate, optionally with the per-unit linear session drift
subtracted) and keeps the units above `min_hz`.  Each alignment uses only the trials marked
with that event.  The ball weight and/or texture is then classified per session and on a
condition-matched pseudo-population pooled across sessions (classify_sessions_data of
figure_classification_time), and every panel is drawn like figure_classification_time:
sessions thin grey, the pooled pseudo-population thick black, shuffle chance dashed and the
theoretical chance solid green.  For every alignment and property, a second figure shows
each session's and the pooled cross-validated confusion matrix (tools.decoding
cv_lda_confusion) at its peak-accuracy time bin.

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
import itertools
import os

import matplotlib.pyplot as plt
import numpy as np
import scipy.ndimage

from .. import meta_session
from .figure_classification_time import (
    GROUP_STYLES, SHUFFLE_PERCENTILE, classify_sessions_data, theoretical_chance)
from ..neural_plotting.common.pooling import CAUSAL_SIGMA, sqrt_causal_rate
from ..neural_plotting.common.traces import draw_classification_time, resolve_pooled_save_dir
from ..neural_processing.common.population import MIN_RATE_HZ
from ..neural_processing.common.spikes import BIN_WIDTH, fit_session_drift, drift_offset
from ..tools import decoding, filters, io, plotting, transport
from ..tools.cmd_args import sessions_name_stub
from ..tools.logs import rs, ws
from ..tools.transport_neural import event_windows, load_transport_session

ALIGNMENTS = (*transport.EVENTS, 'ttl_to_reward')


def _session_activity(server, processed_server, session, units, features, events, before,
                      after, min_hz, kernel, win_bins, drift_correct):
    """One session's activity around each event.

    Returns ({event: (X, rows)}, times): X is the (n_trials, n_active_units, n_time)
    square-rooted rate of the trials marked with the event, rows their transport rows.
    """
    labelled, spikes, unit_ids, events_time = load_transport_session(
        server, processed_server, session, units, features=features)
    # Per-unit linear session drift, subtracted from each trial's rate below.
    slopes, t_ref = fit_session_drift(spikes, events_time) if drift_correct else (None, 0.)
    # Include the filter history before the first reported bin.
    history = len(kernel) - 1
    activities = {}
    for event in events:
        pairs, trains, edges = event_windows(labelled, spikes, event,
                                             before + history * BIN_WIDTH, after)
        times = (edges[1:] + edges[:-1])[history:] / 2
        activity = np.empty((len(pairs), len(unit_ids), len(times)), dtype=np.float32)
        spike_counts = np.zeros(len(unit_ids), dtype=int)
        for i, ((trial, _), trial_trains) in enumerate(zip(pairs, trains)):
            for j, train in enumerate(trial_trains):
                counts, _ = np.histogram(train, bins=edges)
                # The extra bins initialize the causal filter only.
                spike_counts[j] += counts[history:].sum()
                activity[i, j] = sqrt_causal_rate(
                    counts, BIN_WIDTH, kernel, drift_offset(slopes, t_ref, j, trial.ttl_start),
                    history)
        keep = spike_counts > min_hz * len(pairs) * len(times) * BIN_WIDTH
        activity = activity[:, keep, :]
        if win_bins and activity.size:
            activity = scipy.ndimage.uniform_filter1d(
                activity, size=win_bins, axis=2, mode='nearest')
        rs('{} {}: {} trials, {} / {} units above {:g} Hz.'.format(
            session, event, len(pairs), keep.sum(), len(unit_ids), min_hz))
        activities[event] = (activity, [row for _, row in pairs])
    return activities, times


def _session_entry(session, X, rows, feature, n_folds):
    """pool_trials-style entry {'session', 'X', 'labels'} for `feature`, or None (with a
    warning) when the session has no active units or too few labelled trials."""
    labels = np.asarray([row[feature] for row in rows])
    classes, class_counts = np.unique(labels, return_counts=True)
    folds = min(n_folds, min(class_counts, default=0))
    # LDA needs more training observations than classes in every fold.
    enough_trials = (folds >= 2 and len(classes) >= 2
                     and len(rows) - np.ceil(len(rows) / folds) > len(classes))
    if X.shape[1] and enough_trials:
        return {'session': session, 'X': X, 'labels': labels}
    ws('{}: not classifying {} ({}).'.format(
        session, feature, 'insufficient labelled trials' if X.shape[1] else 'no active units'))
    return None


def _peak_confusions(sessions_data, result, times, order, n_folds, seed):
    """Cross-validated confusion matrix at each dataset's peak-accuracy time bin.

    `result` is classify_sessions_data's output for `sessions_data`.  Returns
    [(dataset, peak time, peak accuracy, classes, matrix)] for every session and the pooled
    pseudo-population, with the classes ordered as in `order`.
    """
    datasets = [(sd['session'], sd['X'], sd['labels'], r['accuracy'])
                for sd, r in zip(sessions_data, result['per_session_results'])]
    pooled = result['pooled_result']
    if pooled is not None:
        datasets.append(('pooled', pooled['X'], pooled['labels'], pooled['accuracy']))
    confusions = []
    for dataset, X, labels, accuracy in datasets:
        if not np.isfinite(accuracy).any():
            continue
        peak = int(np.nanargmax(accuracy))
        classes, matrix = decoding.cv_lda_confusion(X[:, :, peak], labels, n_folds, seed)
        if matrix is None:
            continue
        idx = [list(classes).index(c) for c in order if c in classes]
        confusions.append((dataset, times[peak], accuracy[peak], classes[idx],
                           matrix[np.ix_(idx, idx)]))
    return confusions


def _plot_confusions(confusions, title):
    """One white-to-black confusion matrix subplot per dataset; returns the figure."""
    ncols = min(len(confusions), 4)
    nrows = int(np.ceil(len(confusions) / ncols))
    fig, axes = plt.subplots(nrows, ncols, squeeze=False,
                             figsize=(3.2 * ncols + 1, 3.2 * nrows + .6))
    for ax in axes.flat[len(confusions):]:
        ax.set_axis_off()
    for ax, (dataset, time, accuracy, classes, matrix) in zip(axes.flat, confusions):
        image = ax.imshow(matrix, cmap='Greys', vmin=0., vmax=1.)
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(j, i, '{:.2f}'.format(value), ha='center', va='center', fontsize=8,
                    color='w' if value > .5 else 'k')
        ticks = np.arange(len(classes))
        ax.set_xticks(ticks)
        ax.set_xticklabels(classes, fontsize=8)
        ax.set_yticks(ticks)
        ax.set_yticklabels(classes, fontsize=8)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('True')
        ax.set_title('{}\npeak {:.2f} at {:.2f} s'.format(dataset, accuracy, time), fontsize=9)
    fig.suptitle(title)
    fig.tight_layout(rect=(0, 0, 1, .95))
    fig.colorbar(image, ax=axes.ravel().tolist(), shrink=.8, label='Fraction of true class')
    return fig


def classify_transport(server, processed_server, sessions=None, units=None, before=1.,
                       after=1., n_folds=5, processes=1, seed=None, min_hz=MIN_RATE_HZ,
                       group=None, show=False, causal_sigma=CAUSAL_SIGMA, avg_window=None,
                       align='all', drift_correct=False):
    """Classify the ball properties through time around each alignment, per session and
    pooled across sessions.

    Arguments:
        sessions {list} --- Sessions to classify; empty/None -> every session with a
            transport_trials.csv.  Sessions that cannot be used are skipped with a warning.
        units {list} --- Unit ids or the keywords all, good, modulated (None -> all).
        before, after {float} --- Seconds reported before / after each event.
        min_hz {float} --- Keep units whose mean rate in the event window exceeds this.
        group {str} --- Classify only this transport.BALL property (None -> all).
        causal_sigma {float} --- SD (s) of the causal half-Gaussian rate filter.
        avg_window {float} --- Width (s) of a centred moving average after the square root.
        align {str or list} --- 'all' or one or more of ALIGNMENTS, in plot order.
        drift_correct {bool} --- Subtract each unit's linear session drift (default False).

    Saves PNG, PDF and CSV into <processed_server>/pooled_figures/classify_transport, named
    after the sessions (sessions_name_stub), plus one '<name>_confusion_<event>_<feature>'
    figure per panel and '<name>_confusion.csv'.  Returns the path of the accuracy PNG.
    """
    if isinstance(align, str):
        align = (align,)
    if not align or any(key not in ('all', *ALIGNMENTS) for key in align):
        raise ValueError('Select all or one or more of {}'.format(', '.join(ALIGNMENTS)))
    events = ALIGNMENTS if 'all' in align else tuple(dict.fromkeys(align))
    if n_folds < 2:
        raise ValueError('Classification requires at least two folds')
    if not np.isfinite(min_hz) or min_hz < 0:
        raise ValueError('Minimum firing rate must be finite and nonnegative')
    if not np.isfinite(causal_sigma) or causal_sigma < 0:
        raise ValueError('causal_sigma must be finite and nonnegative')
    if avg_window is not None and (not np.isfinite(avg_window) or avg_window < 0):
        raise ValueError('avg_window must be finite and nonnegative')
    win_bins = max(1, int(round(avg_window / BIN_WIDTH))) if avg_window else None
    features = tuple(transport.BALL) if group is None else (group,)
    kernel = filters.causal_halfgaussian_kernel(causal_sigma, BIN_WIDTH)
    name = 'transport_classification_' + sessions_name_stub(sessions or [])
    if group:
        name += '_' + group
    if events != ALIGNMENTS:
        name += '_' + '_'.join(events)
    out = resolve_pooled_save_dir(processed_server, 'classify_transport', save=True)
    if not sessions:
        sessions = [s for s in meta_session.find_session_dirs(processed_server)
                    if os.path.exists(os.path.join(processed_server, s, transport.FILENAME))]

    activities = {}
    for session in sessions:
        try:
            activities[session], times = _session_activity(
                server, processed_server, session, units, features, events, before, after,
                min_hz, kernel, win_bins, drift_correct)
        except (OSError, ValueError) as exc:
            ws('Skipping session {}: {}'.format(session, exc))
    if not activities:
        raise ValueError('No usable transport sessions among {}'.format(list(sessions)))

    fig, axes = plt.subplots(len(features), len(events), sharex=True, sharey=True,
                             squeeze=False, figsize=(4.5 * len(events), 3.5 * len(features)))
    fig.suptitle('Cross-validated LDA classification of the ball properties through time')
    scores, confusion_rows, figures = [], [], [fig]
    for col, event in enumerate(events):
        title = event.replace('ttl_to_', '').replace('_', ' ')
        axes[0, col].set_title('Aligned to {}'.format(title))
        for idx, feature in enumerate(features):
            ax = axes[idx, col]
            rs('{}, {}:'.format(title, feature))
            sessions_data = [_session_entry(session, *activity[event], feature, n_folds)
                             for session, activity in activities.items()]
            sessions_data = [sd for sd in sessions_data if sd is not None]
            if sessions_data:
                result = classify_sessions_data(sessions_data, times, n_folds,
                                                SHUFFLE_PERCENTILE, processes, seed)
                result.update(GROUP_STYLES[0])
                draw_classification_time(ax, times, [result], theoretical_chance([result]),
                                         SHUFFLE_PERCENTILE)
                ax.legend(loc='best', fontsize=6)
                datasets = [(r['session'], r) for r in result['per_session_results']]
                if result['pooled_result'] is not None:
                    datasets.append(('pooled', result['pooled_result']))
                scores.extend((event, feature, label, t, a, r['chance'], r['n_neurons'])
                              for label, r in datasets
                              for t, a in zip(times, r['accuracy']))
                confusions = _peak_confusions(sessions_data, result, times,
                                              transport.BALL[feature], n_folds, seed)
                if confusions:
                    figures.append(_plot_confusions(
                        confusions, '{} confusion at peak accuracy, aligned to {}'.format(
                            feature.capitalize(), title)))
                    plotting.savefig(out, '{}_confusion_{}_{}'.format(name, event, feature),
                                     fig=figures[-1], dpi=150)
                confusion_rows.extend(
                    (event, feature, dataset, time, true, predicted, matrix[i, j])
                    for dataset, time, _, classes, matrix in confusions
                    for (i, true), (j, predicted) in itertools.product(
                        enumerate(classes), repeat=2))
            else:
                ax.axvline(0.0, color='k', linewidth=0.8, linestyle=':')
                ax.text(.5, .5, 'No classifiable sessions', ha='center', transform=ax.transAxes)
            if col == 0:
                ax.set_ylabel('{} classification accuracy'.format(feature.capitalize()))
            if idx == len(features) - 1:
                ax.set_xlabel('Time, s')
    fig.tight_layout()
    plotting.savefig(out, name, fig=fig, dpi=150)
    io.export_csv_vertical(os.path.join(out, name + '.csv'),
                           ('event', 'feature', 'dataset', 'time_s', 'accuracy',
                            'shuffle_{:.0f}th_percentile'.format(SHUFFLE_PERCENTILE),
                            'n_neurons'), scores)
    io.export_csv_vertical(os.path.join(out, name + '_confusion.csv'),
                           ('event', 'feature', 'dataset', 'peak_time_s', 'true', 'predicted',
                            'fraction'), confusion_rows)
    if show:
        plt.show()
    else:
        for figure in figures:
            plt.close(figure)
    return os.path.join(out, name + '.png')
