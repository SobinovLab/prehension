#!python3
# -*- coding: utf-8 -*-
"""
Selection of a session's modulated units by their firing-rate modulation depth.

Following the manuscript Methods, a unit's modulation depth is the difference between the
90th and the 5th percentile of its binned firing rate (BIN_WIDTH = 0.5 s bins by default;
the manuscript used 20 ms bins, which quantize the 90th percentile in 50 Hz steps).  The
rate is binned
inside every successful trial's TTL window (the same span the encoding models are fit on;
neural_plotting.common.pooling.load_session_trials pairs the pulses to the trials), only
whole bins are kept, and the bins of all those trials are pooled before the percentiles are
taken.  Every unit of the session is a candidate.

Instead of keeping a fixed number of the most modulated units (30 in the manuscript), the
units are kept by a threshold on the modulation depth: the distribution of the depths is
plotted (histogram and the depths ranked from the most modulated, with the manuscript's
30th unit marked) and the threshold is asked for interactively, starting from the
DEFAULT_THRESHOLD guess (20 Hz) drawn on the figure.  The kept unit ids,
ordered from the most modulated, are written to the session's meta_neural.json
'modulated_neurons'; nothing else in meta_neural.json is changed.
select_modulated_neurons_sessions goes through several sessions in sequence, closing each
session's figure once its selection is done.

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
import matplotlib.pyplot as plt

from .. import meta_session
from ..tools import io
from ..tools.logs import rs, ws
from . import config
from ..neural_plotting.common.pooling import load_session_trials
from ..neural_plotting.common.traces import resolve_session_save_dir, figure_filename

FIGURE_NAME = 'figure_modulation_depth'
MODULATED_KEY = 'modulated_neurons'   # meta_neural.json field the selection is written to
HIGH_PERCENTILE = 90.0   # modulation depth = HIGH_PERCENTILE - LOW_PERCENTILE of the rate
LOW_PERCENTILE = 5.0
MANUSCRIPT_TOP_N = 30    # units kept per session in the manuscript; marked on the ranked plot
N_HIST_BINS = 40
BIN_WIDTH = 0.5          # s, firing-rate bin width (the manuscript used 0.02 s)
DEFAULT_THRESHOLD = 20.0   # Hz, initial modulation-depth threshold guess offered at the prompt

THRESHOLD_COLOR = '#F44336'


def _json_unit_id(uid):
    """A unit id as a plain JSON value (NWB ids may come as numpy scalars)."""
    return uid.item() if isinstance(uid, np.generic) else uid


def binned_trial_rates(trials, durations, n_units, bin_width=BIN_WIDTH):
    """Per-unit firing rate (Hz) in whole `bin_width` bins, pooled over the trials.

    ``trials[i].spikes`` are the trial's per-unit spike times in seconds since its TTL pulse
    and ``durations[i]`` the length (s) of its TTL window; each window is cut into whole bins
    from its start (a trailing partial bin is dropped, so it does not bias the rate).
    Returns (n_bins_total, n_units); trials shorter than one bin contribute nothing.
    """
    rates = []
    for trial, duration in zip(trials, durations):
        n_bins = int(np.floor(duration / bin_width))
        if n_bins < 1:
            continue
        edges = np.arange(n_bins + 1) * bin_width
        rate = np.zeros((n_bins, n_units))
        for i_n in range(n_units):
            counts, _ = np.histogram(trial.spikes[i_n], bins=edges)
            rate[:, i_n] = counts / bin_width
        rates.append(rate)
    if not rates:
        return np.zeros((0, n_units))
    return np.vstack(rates)


def modulation_depths(rates, high=HIGH_PERCENTILE, low=LOW_PERCENTILE):
    """Modulation depth of each unit: its high minus its low percentile over the bins."""
    return np.percentile(rates, high, axis=0) - np.percentile(rates, low, axis=0)


def session_modulation_depths(server, processed_server, session, bin_width=BIN_WIDTH):
    """Modulation depth (Hz) of every unit of a session over its successful trials.

    Arguments:
        server {str} --- Folder where the raw sessions are located.
        processed_server {str} --- Folder where the processed data is located.
        session {str} --- Session directory name.
        bin_width {float} --- Firing-rate bin width (s); default BIN_WIDTH (0.5 s).

    Returns (unit_ids [unit id, ...], depths (n_units,), n_trials, n_bins).
    """
    # every paired trial is kept so trial i still matches TTL window i; the successful ones
    # are picked here
    sdata = load_session_trials(server, processed_server, session, successful_only=False,
                                load_timepoints=False)
    unit_ids = sdata['unit_ids']
    paired = [(t, float(ev[1]) - float(ev[0]))
              for t, ev in zip(sdata['trials'], sdata['events_time']) if t.success]
    if not paired:
        raise ValueError('Session {}: no successful trials.'.format(session))
    trials, durations = zip(*paired)

    rates = binned_trial_rates(trials, durations, len(unit_ids), bin_width)
    if rates.shape[0] == 0:
        raise ValueError('Session {}: no whole {} s bins in the successful trials.'.format(
            session, bin_width))
    depths = modulation_depths(rates)
    rs('Session {}: modulation depth ({:g}th - {:g}th percentile of the {:g} ms binned rate) '
       'of {} unit(s) over {} successful trial(s), {} bins; median {:.1f} Hz, '
       'range {:.1f}-{:.1f} Hz.'.format(
           session, HIGH_PERCENTILE, LOW_PERCENTILE, bin_width * 1e3, len(unit_ids),
           len(trials), rates.shape[0], np.median(depths), np.min(depths), np.max(depths)))
    return list(unit_ids), depths, len(trials), rates.shape[0]


def plot_modulation_depths(depths, title):
    """Distribution of the modulation depths: histogram (left) and ranked depths (right).

    The ranked panel orders the units from the most modulated and marks the manuscript's
    MANUSCRIPT_TOP_N-th unit.  Returns (fig, axs); draw a threshold with draw_threshold.
    """
    order = np.sort(depths)[::-1]
    ranks = np.arange(1, len(order) + 1)

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
    ax = axs[0]
    ax.hist(depths, bins=N_HIST_BINS, color='0.35', edgecolor='w', linewidth=0.5)
    ax.set_xlabel('Modulation depth, Hz')
    ax.set_ylabel('Units')

    ax = axs[1]
    ax.plot(ranks, order, '-o', color='0.35', linewidth=1, markersize=3)
    if len(order) >= MANUSCRIPT_TOP_N:
        ax.axvline(MANUSCRIPT_TOP_N, color='0.6', linewidth=0.8, linestyle=':')
        ax.annotate('top {} ({:.1f} Hz)'.format(MANUSCRIPT_TOP_N, order[MANUSCRIPT_TOP_N - 1]),
                    (MANUSCRIPT_TOP_N, order[MANUSCRIPT_TOP_N - 1]), xytext=(5, 5),
                    textcoords='offset points', fontsize=8, color='0.4')
    ax.set_xlabel('Unit rank (most modulated first)')
    ax.set_ylabel('Modulation depth, Hz')

    for ax in axs:
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    return fig, axs


def draw_threshold(fig, axs, threshold, n_kept, n_units, lines=None):
    """Draw (or move) the threshold on both panels and refresh an open figure.

    ``lines`` are the artists of a previously drawn threshold, removed first.  Returns the
    new artists, to pass back on the next call.
    """
    for artist in lines or []:
        artist.remove()
    label = '{:g} Hz: {} / {} units'.format(threshold, n_kept, n_units)
    lines = [axs[0].axvline(threshold, color=THRESHOLD_COLOR, linestyle='--', linewidth=1,
                            label=label),
             axs[1].axhline(threshold, color=THRESHOLD_COLOR, linestyle='--', linewidth=1)]
    lines.append(axs[0].legend(fontsize=8, frameon=False))
    fig.canvas.draw_idle()
    plt.pause(0.001)
    return lines


def ask_threshold(depths, fig, axs, guess=DEFAULT_THRESHOLD):
    """Ask for the modulation-depth threshold until one is accepted.

    The `guess` is drawn on the figure first and offered as the default (an empty entry keeps
    the threshold currently drawn).  Each entered threshold is drawn with the number of units
    at or above it, then accepted or re-entered.  Returns the accepted threshold, or None when
    cancelled ('q').
    """
    threshold = float(guess)
    lines = draw_threshold(fig, axs, threshold, int(np.sum(depths >= threshold)),
                           len(depths))
    while True:
        answ = input('Modulation-depth threshold (Hz); units at or above it are kept '
                     '[empty: {:g}, q: cancel]: '.format(threshold)).strip()
        if answ.lower() in ('q', 'quit'):
            return None
        if answ:
            try:
                threshold = float(answ)
            except ValueError:
                ws('Not a number: {!r}.'.format(answ))
                continue
        n_kept = int(np.sum(depths >= threshold))
        lines = draw_threshold(fig, axs, threshold, n_kept, len(depths), lines)
        answ = input('{} / {} unit(s) at or above {:g} Hz. Accept? [y/N]: '.format(
            n_kept, len(depths), threshold)).strip().lower()
        if answ in ('y', 'yes'):
            return threshold


def select_by_threshold(unit_ids, depths, threshold):
    """Unit ids with a modulation depth at or above `threshold`, most modulated first."""
    order = np.argsort(-depths, kind='stable')
    return [unit_ids[i] for i in order if depths[i] >= threshold]


def write_modulated_neurons(processed_server, session, unit_ids):
    """Write `unit_ids` to the session's meta_neural.json 'modulated_neurons'.

    Only that field is set (added, or replaced when present); the rest of the file is
    written back unchanged.  Raises ValueError when meta_neural.json does not exist.
    """
    path = config.meta_neural_path(processed_server, session)
    if not os.path.exists(path):
        raise ValueError('meta_neural.json not found for session {} at {}. Run '
                         'create_meta_neural first.'.format(session, path))
    meta = io.load_json(path)
    previous = meta.get(MODULATED_KEY)
    meta[MODULATED_KEY] = [_json_unit_id(u) for u in unit_ids]
    io.save_json(meta, path)
    if previous is not None:
        rs('Replaced the previous {} unit(s) in {}.'.format(len(previous), MODULATED_KEY))
    rs('Wrote {} unit(s) to {} in {}.'.format(len(unit_ids), MODULATED_KEY, path))
    return path


def select_modulated_neurons(server, processed_server, session, threshold=None,
                             default_threshold=DEFAULT_THRESHOLD, bin_width=BIN_WIDTH,
                             save=True, save_dir=None):
    """Select a session's modulated units by a modulation-depth threshold.

    Computes each unit's modulation depth (session_modulation_depths), plots its
    distribution and -- unless `threshold` is given -- asks for the threshold
    interactively (ask_threshold) with the figure open.  The units at or above it are
    written, most modulated first, to meta_neural.json 'modulated_neurons'
    (write_modulated_neurons); cancelling ('q') leaves meta_neural.json untouched.

    Arguments:
        server {str} --- Folder where the raw sessions are located.
        processed_server {str} --- Folder where the processed data is located.
        session {str} --- Session directory name.
        threshold {float} --- Modulation-depth threshold (Hz). None -> ask interactively.
        default_threshold {float} --- Initial guess (Hz) drawn and offered at the prompt;
            default DEFAULT_THRESHOLD (20 Hz).
        bin_width {float} --- Firing-rate bin width (s); default BIN_WIDTH (0.5 s).
        save {bool} --- Save the figure (default True) into
            <processed_server>/<session>/prehension_plots/figure_modulation_depth.png,
            with the accepted threshold drawn.
        save_dir {str} --- Explicit output folder overriding the default. None -> default.

    Returns (fig, unit_ids, depths, threshold, modulated): all unit ids, their depths (Hz),
    the accepted threshold and the selected unit ids (None for both when cancelled).
    """
    unit_ids, depths, n_trials, n_bins = session_modulation_depths(
        server, processed_server, session, bin_width)

    title = ('{}: modulation depth ({:g}th - {:g}th percentile of the {:g} ms binned rate)\n'
             '({} units, {} successful trials, {} bins)').format(
                 session, HIGH_PERCENTILE, LOW_PERCENTILE, bin_width * 1e3, len(unit_ids),
                 n_trials, n_bins)
    fig, axs = plot_modulation_depths(depths, title)

    if threshold is None:
        plt.show(block=False)
        plt.pause(0.1)
        threshold = ask_threshold(depths, fig, axs, guess=default_threshold)
    else:
        draw_threshold(fig, axs, threshold, int(np.sum(depths >= threshold)), len(depths))

    modulated = None
    if threshold is None:
        rs('No threshold accepted; meta_neural.json left unchanged.')
    else:
        modulated = select_by_threshold(unit_ids, depths, threshold)
        rs('Kept {} / {} unit(s) with modulation depth >= {:g} Hz.'.format(
            len(modulated), len(unit_ids), threshold))
        write_modulated_neurons(processed_server, session, modulated)

    save_dir = resolve_session_save_dir(processed_server, session, save, save_dir)
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        out = os.path.join(save_dir, figure_filename(FIGURE_NAME))
        fig.savefig(out, dpi=150, bbox_inches='tight')
        rs('Saved {}'.format(out))
    return fig, unit_ids, depths, threshold, modulated


def select_modulated_neurons_sessions(server, processed_server, sessions,
                                      default_threshold=DEFAULT_THRESHOLD,
                                      bin_width=BIN_WIDTH, save=True):
    """Select the modulated units of several sessions in sequence (select_modulated_neurons).

    Each session's figure is shown while its threshold is asked for and closed once its
    selection is done (accepted or cancelled).  A session that cannot be used (no
    meta_neural.json, no neural NWB, TTL/trial mismatch, ...) is skipped with a warning.

    Arguments:
        server {str} --- Folder where the raw sessions are located.
        processed_server {str} --- Folder where the processed data is located.
        sessions {list[str]} --- Session directory names; empty -> all sessions.
        default_threshold {float} --- Initial threshold guess (Hz) offered for each session.
        bin_width {float} --- Firing-rate bin width (s); default BIN_WIDTH (0.5 s).
        save {bool} --- Save each session's figure (default True).

    Returns {session: selected unit ids, or None when cancelled} for the sessions processed.
    """
    if not sessions:
        sessions = meta_session.find_session_dirs(server)
    rs('select_modulated_neurons: {} session(s): {}'.format(len(sessions), ', '.join(sessions)))

    selected = {}
    for i_s, session in enumerate(sessions):
        rs('--- Session {} ({} / {}) ---'.format(session, i_s + 1, len(sessions)))
        try:
            fig, _, _, _, modulated = select_modulated_neurons(
                server, processed_server, session, default_threshold=default_threshold,
                bin_width=bin_width, save=save)
        except Exception as e:  # noqa: BLE001
            ws('Skipping session {}: {}'.format(session, e))
            plt.close('all')
            continue
        plt.close(fig)
        selected[session] = modulated
    return selected
