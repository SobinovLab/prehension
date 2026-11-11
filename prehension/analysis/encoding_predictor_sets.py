#!python3
# -*- coding: utf-8 -*-
"""
Compare the lasso-selected predictor sets of the encoding models across modalities, by digit.

With --max_predictors, each unit's Poisson GLM keeps only a few predictor channels per CV fold
(tools.encoding.select_predictors).  A unit's predictor set for a modality is the channels
kept in a majority of its folds; only units whose cross-validated pR2 for that modality
reaches a threshold (MIN_PR2) get a set, so poorly-encoded units, whose selected channels carry
little meaning, are left out of the digit mapping and of the comparisons.  Every channel is assigned to the digit it belongs to
(predictor_digit: e.g. ra_pip2_e_f -> index, thumb_dp -> thumb, ring -> ring; wrist / arm
channels have no digit), so each unit gets a set of digits per modality.

Two modalities are compared per unit with two digit-set distances (DIGIT_METRICS), counted in
digits along thumb-index-middle-ring-pinky: the minimum distance, between the closest digits of
the two sets (0 = they share a digit, 1 = neighbouring digits, ...; digit_distance), and the
Hausdorff distance, from the digit of either set farthest from the other set (0 = the same
digits; digit_hausdorff, a true metric on sets).  Their null distributions re-pair the units at
random (the unit identity of the second modality is shuffled), and each actual mean distance is
tested against the shuffled means.

Several sessions are plotted together, one session per column of subplots, and their units are
also pooled into one digit-distance comparison shuffled across the pooled units (see
compare_modality_predictors).  Several sessions also get a between-session swarm of the
digit distribution, per modality: one dot per session and digit, the percent of the session's
units passing MIN_PR2 whose selected predictors include that digit (plot_digit_percent_swarm).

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
import re

import numpy as np

from ..tools.logs import rs

# Digits in anatomical order: the digit distance counts steps along this order.
DIGIT_ORDER = ('thumb', 'index', 'middle', 'ring', 'pinky')
OTHER_GROUP = 'other'    # predictor channels on no digit (wrist, shoulder, elbow, PCs)
N_SHUFFLES = 1000        # unit-identity shuffles for the digit-distance null
MIN_PR2 = 0.05           # units below this cross-validated pR2 get no predictor set

# joint DOF / torque channels carry their digit number after the joint name (cmc1, mcp2,
# pip3, dip4, ip1, ...; 1 = thumb .. 5 = pinky)
_JOINT_DIGIT = re.compile(r'(?:cmc|mcp|pip|dip|ip)([1-5])')


def predictor_digit(name):
    """Digit (a DIGIT_ORDER name) a predictor channel belongs to, or None for no digit.

    Joint channels are matched by the digit number of their joint (ra_pip2_e_f -> index,
    ra_cmc1_opp -> thumb); force channels by their leading digit name (thumb, thumb_dp,
    index_mc, ...).  A combined-group prefix ('joint_angles:...') is ignored.
    """
    base = name.split(':')[-1]
    m = _JOINT_DIGIT.search(base)
    if m:
        return DIGIT_ORDER[int(m.group(1)) - 1]
    head = base.split('_')[0]
    return head if head in DIGIT_ORDER else None


def unit_predictor_sets(unit_ids, names, results, min_pr2=MIN_PR2):
    """{unit id: set of predictor channels kept in a majority of the unit's CV folds}.

    `results` is fit_glms_over_units output aligned to `unit_ids`, fit with max_predictors
    (its fit_info 'selected_columns' index `names`).  Only units whose cross-validated pR2
    (results[i][0]) is finite and at least `min_pr2` are included; None keeps every unit.
    """
    sets = {}
    for uid, r in zip(unit_ids, results):
        if min_pr2 is not None and not (np.isfinite(r[0]) and r[0] >= min_pr2):
            continue
        folds = r[3]['selected_columns']
        counts = np.bincount(np.concatenate(folds).astype(int), minlength=len(names))
        sets[str(uid)] = {names[c] for c in np.nonzero(counts > len(folds) / 2)[0]}
    return sets


def saved_predictor_sets(units, n_folds, min_pr2=MIN_PR2):
    """unit_predictor_sets, rebuilt from the units of a saved encoding JSON.

    `units` {list} --- the file's 'units' entries, each with 'unit_id', 'pr2' and
    'selected_predictors' {channel: number of CV folds that kept it}.
    `n_folds` {int} --- the CV folds of the fit (the file's 'n_folds').
    `min_pr2` {float} --- as in unit_predictor_sets (None keeps every unit).
    Returns {unit id: set of channels kept in a majority of the folds}.
    """
    sets = {}
    for u in units:
        pr2 = np.nan if u['pr2'] is None else float(u['pr2'])
        if min_pr2 is not None and not (np.isfinite(pr2) and pr2 >= min_pr2):
            continue
        sets[str(u['unit_id'])] = {c for c, n in u['selected_predictors'].items()
                                   if n > n_folds / 2}
    return sets


def _digit_indices(predictor_set):
    """Indices (into DIGIT_ORDER) of the digits a predictor set covers."""
    return {DIGIT_ORDER.index(d) for d in map(predictor_digit, predictor_set) if d}


def digit_distance(digits_a, digits_b):
    """Smallest |i - j| over digit indices i of one set and j of the other; NaN if one is empty.

    0 when the sets share a digit, 1 when their closest digits are neighbours, and so on.
    """
    if not digits_a or not digits_b:
        return np.nan
    return float(min(abs(a - b) for a in digits_a for b in digits_b))


def digit_hausdorff(digits_a, digits_b):
    """Hausdorff distance between two sets of digit indices; NaN if one is empty.

    The largest distance from a digit of either set to the nearest digit of the other, so it is
    0 only when the two sets cover the same digits; unlike digit_distance, a true metric.
    """
    if not digits_a or not digits_b:
        return np.nan
    a_to_b = max(min(abs(a - b) for b in digits_b) for a in digits_a)
    b_to_a = max(min(abs(a - b) for a in digits_a) for b in digits_b)
    return float(max(a_to_b, b_to_a))


# digit-set distances compared between modalities: name -> (function, axis label)
DIGIT_METRICS = {
    'min': (digit_distance, 'Min digit distance (0 = shared digit)'),
    'hausdorff': (digit_hausdorff, 'Hausdorff digit distance (0 = same digits)'),
}


def compare_digit_sets(sets_a, sets_b, distance=digit_distance, n_shuffles=N_SHUFFLES, seed=0):
    """Per-unit digit-set `distance` between two modalities' predictor sets, and its null.

    Only units with at least one digit predictor in both modalities are compared.  The null
    re-pairs those units at random (`n_shuffles` permutations of the second modality's unit
    identities; the same permutations for every `distance` at the same `seed`).  Returns
    (unit_ids, actual (n_units,), shuffled (n_shuffles, n_units)).
    """
    units = [u for u in sets_a if u in sets_b]
    digits_a = [_digit_indices(sets_a[u]) for u in units]
    digits_b = [_digit_indices(sets_b[u]) for u in units]
    keep = [i for i in range(len(units)) if digits_a[i] and digits_b[i]]
    units = [units[i] for i in keep]
    dist = np.array([[distance(digits_a[i], digits_b[j]) for j in keep] for i in keep],
                    dtype=float).reshape(len(keep), len(keep))
    rng = np.random.default_rng(seed)
    rows = np.arange(len(keep))
    shuffled = np.array([dist[rows, rng.permutation(len(keep))] for _ in range(n_shuffles)],
                        dtype=float).reshape(n_shuffles, len(keep))
    return units, np.diag(dist).copy(), shuffled


def shuffle_p_value(actual, shuffled):
    """One-sided permutation p that the actual mean distance is below the shuffled means."""
    if actual.size == 0:
        return np.nan
    return float((np.sum(shuffled.mean(axis=1) <= actual.mean()) + 1) / (len(shuffled) + 1))


def _mark_medians(ax, groups, values, fmt='{:.2f}', color='tab:blue'):
    """Draw and label each swarm column's median (as in plot_encoding_pr2_swarm).

    `fmt` {str} --- format of the median in its 'med ...' label.
    `color` {str} --- colour of the median line and label.
    """
    for i, g in enumerate(groups):
        if len(values[g]):
            med = float(np.median(values[g]))
            ax.plot([i - 0.4, i + 0.4], [med] * 2, color=color, lw=2.0)
            ax.annotate('med ' + fmt.format(med), (i, med), textcoords='offset points',
                        xytext=(6, 2), fontsize=7, color=color)


def _draw_predictor_digits(ax, sets, title):
    """Bar plot on `ax` of how many units of one modality have each digit among their predictors.

    `sets` {dict} --- unit_predictor_sets output of the modality.
    `title` {str} --- the panel title, completed with the unit count.
    x is the digit group (DIGIT_ORDER, then OTHER_GROUP for channels on no digit), y the number
    of units with at least one selected predictor on it (a unit with predictors on several
    digits counts once on each).
    """
    groups = DIGIT_ORDER + (OTHER_GROUP,)
    unit_groups = [{predictor_digit(n) or OTHER_GROUP for n in s} for s in sets.values()]
    n_units = [sum(g in ug for ug in unit_groups) for g in groups]
    bars = ax.bar(np.arange(len(groups)), n_units, color='0.5')
    ax.bar_label(bars, fontsize=7)
    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels(groups)
    ax.set_title('{} (n={} units)'.format(title, len(unit_groups)), fontsize=9)
    ax.set_xlabel('Digit')
    ax.tick_params(labelsize=8)


def _session_grid(keys_by_session, single_rows):
    """Panel layout of a figure drawn for one or several sessions.

    `keys_by_session` {dict} --- session -> ordered panel keys of that session.
    `single_rows` {callable} --- for one session, maps its keys to the rows of its own layout
    (a list of rows, each a list of keys).
    With several sessions every session gets a column and every key (in order of first
    appearance across sessions) a row.  Returns a list of rows, each a list of (session, key)
    cells; a session without that key gives (session, None), an empty panel.
    """
    sessions = list(keys_by_session)
    if len(sessions) == 1:
        session = sessions[0]
        return [[(session, k) for k in row] for row in single_rows(keys_by_session[session])]
    keys = list(dict.fromkeys(k for s in sessions for k in keys_by_session[s]))
    return [[(s, k if k in keys_by_session[s] else None) for s in sessions] for k in keys]


def _suptitle_rect(nrows, single_top):
    """tight_layout rect leaving about the same absolute room for the suptitle at any height."""
    return (0, 0, 1, single_top if nrows <= 1 else 1 - (1 - single_top) / nrows)


def plot_predictor_digits(sets_by_session, title):
    """Histogram, per modality, of how many units have each digit among their predictors.

    `sets_by_session` {dict} --- session -> {modality: unit_predictor_sets output}, in order.
    `title` {str} --- the figure title.
    For one session, one panel per modality in a row (_draw_predictor_digits).  For several,
    one column per session with its modalities stacked down it (one row per modality; a
    session lacking a modality leaves that panel empty), the top panels naming their
    session.  Returns the figure.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    multi = len(sets_by_session) > 1
    grid = _session_grid({s: list(m) for s, m in sets_by_session.items()},
                         lambda modalities: [modalities])
    nrows, ncols = len(grid), len(grid[0])
    fig, axs = plt.subplots(nrows=nrows, ncols=ncols, sharey=True, squeeze=False,
                            figsize=(4.5 * ncols, 4.5 * nrows))
    for i_r, row in enumerate(grid):
        for ax, (session, modality) in zip(axs[i_r], row):
            if modality is None:
                ax.axis('off')
                continue
            _draw_predictor_digits(
                ax, sets_by_session[session][modality],
                '{}\n{}'.format(session, modality) if multi and i_r == 0 else modality)
    for ax in axs[:, 0]:
        ax.set_ylabel('Units with a predictor on the digit')
    fig.suptitle(title)
    sns.despine(fig=fig)
    fig.tight_layout(rect=_suptitle_rect(nrows, 0.94))
    return fig


def digit_unit_percent(sets):
    """Percent of a modality's units that have each digit among their selected predictors.

    `sets` {dict} --- unit_predictor_sets output of the modality: the units passing the pR2
    threshold (MIN_PR2), which are the denominator.
    Returns a (len(DIGIT_ORDER),) array of percentages in DIGIT_ORDER; a unit with predictors
    on several digits counts on each, so the percentages may sum to over 100.  All NaN when
    `sets` is empty.
    """
    if not sets:
        return np.full(len(DIGIT_ORDER), np.nan)
    digits = [_digit_indices(s) for s in sets.values()]
    return np.array([100.0 * sum(i in d for d in digits) / len(digits)
                     for i in range(len(DIGIT_ORDER))])


def plot_digit_percent_swarm(sets_by_session, title):
    """Swarm, per modality, of each session's percent of units with a predictor on each digit.

    `sets_by_session` {dict} --- session -> {modality: unit_predictor_sets output}, in order.
    `title` {str} --- the figure title.
    One panel per modality (in order of first appearance across sessions), sharing the y axis.
    x is the digit (DIGIT_ORDER) and every dot is one session: the percent of its units passing
    the pR2 threshold whose selected predictors include that digit (digit_unit_percent).  The
    dots are coloured by session and the median over the sessions is marked.  A session lacking a
    modality, or with no unit passing the threshold for it, adds no dot to that panel.  Returns
    the figure.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns
    from matplotlib.lines import Line2D

    sessions = list(sets_by_session)
    modalities = list(dict.fromkeys(m for s in sessions for m in sets_by_session[s]))
    palette = sns.color_palette('tab10', len(sessions))
    fig, axs = plt.subplots(ncols=len(modalities), sharey=True, squeeze=False,
                            figsize=(4.5 * len(modalities) + 2, 4.5))
    for ax, modality in zip(axs[0], modalities):
        # long-form (digit, session, percent) rows of the sessions that have the modality
        rows = [(DIGIT_ORDER[i], s, p) for s in sessions if modality in sets_by_session[s]
                for i, p in enumerate(digit_unit_percent(sets_by_session[s][modality]))
                if np.isfinite(p)]
        if rows:
            sns.swarmplot(x=[r[0] for r in rows], y=[r[2] for r in rows],
                          hue=[r[1] for r in rows], hue_order=sessions, order=DIGIT_ORDER,
                          ax=ax, palette=palette, size=5, alpha=0.8)
            if ax.get_legend() is not None:
                ax.get_legend().remove()
        _mark_medians(ax, DIGIT_ORDER, {d: [r[2] for r in rows if r[0] == d]
                                        for d in DIGIT_ORDER}, fmt='{:.0f}%', color='k')
        ax.set_title('{} (n={} sessions)'.format(modality, len({r[1] for r in rows})),
                     fontsize=9)
        ax.set_xticks(np.arange(len(DIGIT_ORDER)))
        ax.set_xticklabels(DIGIT_ORDER)
        ax.set_xlim(-0.6, len(DIGIT_ORDER) - 0.4)
        ax.set_xlabel('Digit')
        ax.tick_params(labelsize=8)
    axs[0, 0].set_ylim(-3, 103)
    axs[0, 0].set_ylabel('% of encoded units with a predictor on the digit')
    handles = [Line2D([0], [0], marker='o', color=c, linestyle='none', markersize=5)
               for c in palette]
    axs[0, -1].legend(handles, sessions, title='session', fontsize=7, title_fontsize=8,
                      loc='upper left', bbox_to_anchor=(1.01, 1.0))
    fig.suptitle(title)
    sns.despine(fig=fig)
    fig.tight_layout(rect=_suptitle_rect(1, 0.92))
    return fig


def _draw_digit_distance(ax, title, actual, shuffled):
    """Swarm on `ax` of the per-unit digit distances vs one unit-shuffled re-pairing.

    `title` {str} --- the modality-pair label heading the panel title.
    `actual` {np.ndarray} --- per-unit distances (compare_digit_sets).
    `shuffled` {np.ndarray} --- (n_shuffles, n_units) shuffled distances (compare_digit_sets).
    The actual distances are shown next to the first shuffle's, and the title adds the mean
    over all shuffles and the permutation p (shuffle_p_value).
    """
    import seaborn as sns

    groups = ('actual', 'shuffled')
    values = {'actual': actual, 'shuffled': shuffled[0] if len(shuffled) else actual}
    if actual.size:
        sns.swarmplot(x=[g for g in groups for _ in actual],
                      y=np.concatenate([values[g] for g in groups]), order=groups,
                      ax=ax, color='k', size=3, alpha=0.7)
    _mark_medians(ax, groups, values)
    ax.set_title('{}\nmean {:.2f} vs shuffle {:.2f}, p={:.3f} (n={})'.format(
        title, np.mean(actual) if actual.size else np.nan,
        np.mean(shuffled) if shuffled.size else np.nan,
        shuffle_p_value(actual, shuffled), actual.size), fontsize=8)
    ax.tick_params(labelsize=8)


def plot_digit_distance_swarm(comparisons_by_session, title):
    """Swarm of the per-unit digit distances vs one unit-shuffled re-pairing, per modality pair.

    `comparisons_by_session` {dict} --- session -> list of (label, {metric: (actual,
    shuffled)}) with the metrics of DIGIT_METRICS and (actual, shuffled) from
    compare_digit_sets (_compare_session).
    `title` {str} --- the figure title.
    For one session, one row per metric and one column per modality pair.  For several, one
    column per session with a row per (modality pair, metric), the top panels naming their
    session.  Each panel is drawn by _draw_digit_distance.  Returns the figure.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    multi = len(comparisons_by_session) > 1
    lookup = {s: dict(c) for s, c in comparisons_by_session.items()}
    keys = {s: [(label, metric) for label in by_label for metric in DIGIT_METRICS]
            for s, by_label in lookup.items()}
    # one session: rows are the metrics, columns the modality pairs
    grid = _session_grid(keys, lambda ks: [[k for k in ks if k[1] == metric]
                                           for metric in DIGIT_METRICS])
    nrows, ncols = len(grid), len(grid[0])
    fig, axs = plt.subplots(nrows=nrows, ncols=ncols, sharey=True, squeeze=False,
                            figsize=(4 * ncols, 4 * nrows))
    for i_r, row in enumerate(grid):
        for ax, (session, key) in zip(axs[i_r], row):
            if key is None:
                ax.axis('off')
                continue
            label, metric = key
            actual, shuffled = lookup[session][label][metric]
            _draw_digit_distance(
                ax, '{}\n{}'.format(session, label) if multi and i_r == 0 else label,
                actual, shuffled)
        row_metric = next(key[1] for _, key in row if key is not None)
        axs[i_r, 0].set_ylabel(DIGIT_METRICS[row_metric][1], fontsize=9)
    axs[0, 0].set_yticks(range(len(DIGIT_ORDER)))
    fig.suptitle(title)
    sns.despine(fig=fig)
    fig.tight_layout(rect=_suptitle_rect(nrows / len(DIGIT_METRICS), 0.95))
    return fig


def _compare_session(session, sets_by_modality, n_shuffles=N_SHUFFLES):
    """Pairwise digit distances between one session's modalities, logged per pair.

    `session` {str} --- the session name, for the log.
    `sets_by_modality` {dict} --- modality -> unit_predictor_sets output, in order.
    `n_shuffles` {int} --- unit-identity shuffles of the null (compare_digit_sets).
    Returns a list of (label, {metric: (actual, shuffled)}), one per modality pair.
    """
    comparisons = []
    for mod_a, mod_b in itertools.combinations(sets_by_modality, 2):
        label = '{} vs {}'.format(mod_a, mod_b)
        by_metric = {}
        for metric, (distance, _) in DIGIT_METRICS.items():
            _, actual, shuffled = compare_digit_sets(
                sets_by_modality[mod_a], sets_by_modality[mod_b], distance, n_shuffles)
            by_metric[metric] = (actual, shuffled)
            rs('  {} predictor digits, {}: {} unit(s), mean {} distance {:.3f} vs shuffle '
               '{:.3f} (p={:.4f}, {} shuffles).'.format(
                   session, label, actual.size, metric,
                   np.mean(actual) if actual.size else np.nan,
                   np.mean(shuffled) if shuffled.size else np.nan,
                   shuffle_p_value(actual, shuffled), n_shuffles))
        comparisons.append((label, by_metric))
    return comparisons


def compare_modality_predictors(save_dir, sets_by_session, suffix='', prefix='',
                                n_shuffles=N_SHUFFLES, save=True):
    """Digit distribution of every modality's predictor sets, and their pairwise digit distances.

    `save_dir` {str} --- folder the figures are saved to (None -> not saved).
    `sets_by_session` {dict} --- session -> {modality: unit_predictor_sets output}, in order.
    `suffix` {str} --- appended to the figure file names.
    `prefix` {str} --- prepended to the figure file names (e.g. the pooled sessions' stub).
    `n_shuffles` {int} --- unit-identity shuffles of the digit-distance null.
    `save` {bool} --- whether to save the figures.
    Plots the per-modality histogram of units per digit (plot_predictor_digits) and, for every
    pair of modalities, the per-unit minimum and Hausdorff digit distances (DIGIT_METRICS)
    against their unit-shuffled nulls (compare_digit_sets, plot_digit_distance_swarm), logging
    each pair's means and permutation p.  Several sessions are drawn together in each figure,
    one column per session, and their units are also pooled (pool_session_sets) into one
    digit-distance comparison whose null shuffles the unit identities across the pooled units
    of every session.  Several sessions also get a between-session summary of the digit
    distribution: per modality, one dot per session and digit for the percent of the session's
    units with a predictor on that digit (plot_digit_percent_swarm; the median percent per digit
    is logged).  Saved to `save_dir` as <prefix>encoding_predictor_digits<suffix>,
    <prefix>encoding_digit_distance<suffix> and, for several sessions,
    <prefix>encoding_digit_distance_pooled<suffix> and <prefix>encoding_digit_percent<suffix>.
    Returns the four figures (the last two None for a single session).
    """
    from ..tools import plotting

    sessions = list(sets_by_session)
    comparisons = {s: _compare_session(s, sets_by_session[s], n_shuffles) for s in sessions}
    head = sessions[0] if len(sessions) == 1 else '{} sessions'.format(len(sessions))
    fig_digits = plot_predictor_digits(
        sets_by_session, '{} encoding: lasso-selected predictors by digit'.format(head))
    fig_dist = plot_digit_distance_swarm(
        comparisons, '{} encoding: digit distance between modalities\' predictors'.format(head))
    fig_pooled, fig_percent = None, None
    if len(sessions) > 1:
        pooled_label = 'pooled {} sessions'.format(len(sessions))
        pooled = _compare_session(pooled_label, pool_session_sets(sets_by_session), n_shuffles)
        fig_pooled = plot_digit_distance_swarm(
            {pooled_label: pooled},
            '{} encoding: digit distance between modalities\' predictors, units pooled '
            '(shuffled across sessions)'.format(head))
        _log_digit_percent(sets_by_session)
        fig_percent = plot_digit_percent_swarm(
            sets_by_session, '{} encoding: % of each session\'s encoded units with a '
            'lasso-selected predictor on the digit'.format(head))
    if save and save_dir is not None:
        plotting.savefig(save_dir, '{}encoding_predictor_digits{}'.format(prefix, suffix),
                         fig=fig_digits)
        plotting.savefig(save_dir, '{}encoding_digit_distance{}'.format(prefix, suffix),
                         fig=fig_dist)
        if fig_pooled is not None:
            plotting.savefig(save_dir, '{}encoding_digit_distance_pooled{}'.format(
                prefix, suffix), fig=fig_pooled)
        if fig_percent is not None:
            plotting.savefig(save_dir, '{}encoding_digit_percent{}'.format(prefix, suffix),
                             fig=fig_percent)
        rs('Saved predictor-digit comparison of {} session(s) -> {}.'.format(
            len(sessions), save_dir))
    return fig_digits, fig_dist, fig_pooled, fig_percent


def _log_digit_percent(sets_by_session):
    """Log, per modality, the median over sessions of the percent of units on each digit.

    `sets_by_session` {dict} --- session -> {modality: unit_predictor_sets output}, in order.
    The percentages are those of plot_digit_percent_swarm (digit_unit_percent); sessions
    without the modality, or with no unit passing the pR2 threshold for it, are left out.
    """
    modalities = list(dict.fromkeys(m for by_mod in sets_by_session.values() for m in by_mod))
    for modality in modalities:
        percent = np.array([digit_unit_percent(by_mod[modality])
                            for by_mod in sets_by_session.values() if modality in by_mod])
        percent = percent[np.all(np.isfinite(percent), axis=1)]
        if not len(percent):
            continue
        rs('  {} predictor digits over {} session(s), median % of encoded units: {}.'.format(
            modality, len(percent), ', '.join(
                '{} {:.0f}%'.format(d, m) for d, m in zip(DIGIT_ORDER,
                                                          np.median(percent, axis=0)))))


def pool_session_sets(sets_by_session):
    """Pool every session's per-unit predictor sets into one set per modality.

    `sets_by_session` {dict} --- session -> {modality: unit_predictor_sets output}.
    Returns {modality: {'<session>:<unit id>': predictor set}} with the modalities in order of
    first appearance; the session-qualified ids keep units of different sessions apart, so a
    unit is still compared only with itself across modalities while the shuffled null
    (compare_digit_sets) re-pairs units across all the pooled sessions.
    """
    pooled = {}
    for session, by_modality in sets_by_session.items():
        for modality, sets in by_modality.items():
            pooled.setdefault(modality, {}).update(
                ('{}:{}'.format(session, uid), s) for uid, s in sets.items())
    return pooled
