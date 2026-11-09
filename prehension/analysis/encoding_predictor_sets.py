#!python3
# -*- coding: utf-8 -*-
"""
Compare the lasso-selected predictor sets of the encoding models across modalities, by digit.

With --max_predictors, each unit's Poisson GLM keeps only a few predictor channels per CV fold
(tools.encoding.select_predictors).  A unit's predictor set for a modality is the channels
kept in a majority of its folds.  Every channel is assigned to the digit it belongs to
(predictor_digit: e.g. ra_pip2_e_f -> index, thumb_dp -> thumb, ring -> ring; wrist / arm
channels have no digit), so each unit gets a set of digits per modality.

Two modalities are compared per unit with two digit-set distances (DIGIT_METRICS), counted in
digits along thumb-index-middle-ring-pinky: the minimum distance, between the closest digits of
the two sets (0 = they share a digit, 1 = neighbouring digits, ...; digit_distance), and the
Hausdorff distance, from the digit of either set farthest from the other set (0 = the same
digits; digit_hausdorff, a true metric on sets).  Their null distributions re-pair the units at
random (the unit identity of the second modality is shuffled), and each actual mean distance is
tested against the shuffled means.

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


def unit_predictor_sets(unit_ids, names, results):
    """{unit id: set of predictor channels kept in a majority of the unit's CV folds}.

    `results` is fit_glms_over_units output aligned to `unit_ids`, fit with max_predictors
    (its fit_info 'selected_columns' index `names`).
    """
    sets = {}
    for uid, r in zip(unit_ids, results):
        folds = r[3]['selected_columns']
        counts = np.bincount(np.concatenate(folds).astype(int), minlength=len(names))
        sets[str(uid)] = {names[c] for c in np.nonzero(counts > len(folds) / 2)[0]}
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


def _mark_medians(ax, groups, values):
    """Draw and label each swarm column's median (as in plot_encoding_pr2_swarm)."""
    for i, g in enumerate(groups):
        if len(values[g]):
            med = float(np.median(values[g]))
            ax.plot([i - 0.4, i + 0.4], [med] * 2, color='tab:blue', lw=2.0)
            ax.annotate('med {:.2f}'.format(med), (i, med), textcoords='offset points',
                        xytext=(6, 2), fontsize=7, color='tab:blue')


def plot_predictor_digits(sets_by_modality, title):
    """Histogram, per modality, of how many units have each digit among their predictors.

    One panel per modality; x is the digit group (DIGIT_ORDER, then OTHER_GROUP for channels
    on no digit), y the number of units with at least one selected predictor on it (a unit
    with predictors on several digits counts once on each).  Returns the figure.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    groups = DIGIT_ORDER + (OTHER_GROUP,)
    fig, axs = plt.subplots(ncols=len(sets_by_modality), sharey=True, squeeze=False,
                            figsize=(4.5 * len(sets_by_modality), 4.5))
    for ax, (modality, sets) in zip(axs[0], sets_by_modality.items()):
        unit_groups = [{predictor_digit(n) or OTHER_GROUP for n in s} for s in sets.values()]
        n_units = [sum(g in ug for ug in unit_groups) for g in groups]
        bars = ax.bar(np.arange(len(groups)), n_units, color='0.5')
        ax.bar_label(bars, fontsize=7)
        ax.set_xticks(np.arange(len(groups)))
        ax.set_xticklabels(groups)
        ax.set_title('{} (n={} units)'.format(modality, len(unit_groups)), fontsize=9)
        ax.set_xlabel('Digit')
        ax.tick_params(labelsize=8)
    axs[0, 0].set_ylabel('Units with a predictor on the digit')
    fig.suptitle(title)
    sns.despine(fig=fig)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


def plot_digit_distance_swarm(comparisons, title):
    """Swarm of the per-unit digit distances vs one unit-shuffled re-pairing, per modality pair.

    `comparisons` is a list of (label, {metric: (actual, shuffled)}) with the metrics of
    DIGIT_METRICS and (actual, shuffled) from compare_digit_sets; one row per metric and one
    column per modality pair.  Each panel shows the actual distances and the first shuffle's,
    with the mean over all shuffles and the permutation p (shuffle_p_value) in its title.
    Returns the figure.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    groups = ('actual', 'shuffled')
    fig, axs = plt.subplots(nrows=len(DIGIT_METRICS), ncols=len(comparisons), sharey=True,
                            squeeze=False, figsize=(4 * len(comparisons), 4 * len(DIGIT_METRICS)))
    for i_m, (metric, (_, ylabel)) in enumerate(DIGIT_METRICS.items()):
        for ax, (label, by_metric) in zip(axs[i_m], comparisons):
            actual, shuffled = by_metric[metric]
            values = {'actual': actual, 'shuffled': shuffled[0] if len(shuffled) else actual}
            if actual.size:
                sns.swarmplot(x=[g for g in groups for _ in actual],
                              y=np.concatenate([values[g] for g in groups]), order=groups,
                              ax=ax, color='k', size=3, alpha=0.7)
            _mark_medians(ax, groups, values)
            ax.set_title('{}\nmean {:.2f} vs shuffle {:.2f}, p={:.3f} (n={})'.format(
                label, np.mean(actual) if actual.size else np.nan,
                np.mean(shuffled) if shuffled.size else np.nan,
                shuffle_p_value(actual, shuffled), actual.size), fontsize=8)
            ax.tick_params(labelsize=8)
        axs[i_m, 0].set_ylabel(ylabel, fontsize=9)
    axs[0, 0].set_yticks(range(len(DIGIT_ORDER)))
    fig.suptitle(title)
    sns.despine(fig=fig)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


def compare_modality_predictors(save_dir, session, sets_by_modality, suffix='',
                                n_shuffles=N_SHUFFLES, save=True):
    """Digit distribution of every modality's predictor sets, and their pairwise digit distances.

    `sets_by_modality` maps each modality (in order) to unit_predictor_sets output.  Plots the
    per-modality histogram of units per digit (plot_predictor_digits) and, for every pair of
    modalities, the per-unit minimum and Hausdorff digit distances (DIGIT_METRICS) against
    their unit-shuffled nulls (compare_digit_sets, plot_digit_distance_swarm), logging each
    pair's means and permutation p.  Saved to
    `save_dir` as encoding_predictor_digits<suffix> and encoding_digit_distance<suffix>.
    Returns the two figures.
    """
    from ..tools import plotting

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

    fig_digits = plot_predictor_digits(
        sets_by_modality, '{} encoding: lasso-selected predictors by digit'.format(session))
    fig_dist = plot_digit_distance_swarm(
        comparisons, '{} encoding: digit distance between modalities\' predictors'.format(
            session))
    if save:
        plotting.savefig(save_dir, 'encoding_predictor_digits{}'.format(suffix), fig=fig_digits)
        plotting.savefig(save_dir, 'encoding_digit_distance{}'.format(suffix), fig=fig_dist)
        rs('Saved predictor-digit comparison of {} modalities.'.format(len(sets_by_modality)))
    return fig_digits, fig_dist
