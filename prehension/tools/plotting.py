#!python3
# -*- coding: utf-8 -*-
"""
Miscellaneous functions for plotting in matplotlib.

Copyright (C) 2019-2024 Anton Sobinov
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
import copy
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt


############ Export
def savefig(dirname, filename, fig=None, dpi=None, bbox_inches=None):
    '''Save a figure as both PNG and PDF into dirname (created if needed).

    Saves the current pyplot figure by default, or ``fig`` when given.  ``dpi`` and
    ``bbox_inches`` are forwarded to savefig when provided.
    '''
    if dirname is None:
        return
    os.makedirs(dirname, exist_ok=True)

    saver = fig.savefig if fig is not None else plt.savefig
    kwargs = {}
    if dpi is not None:
        kwargs['dpi'] = dpi
    if bbox_inches is not None:
        kwargs['bbox_inches'] = bbox_inches
    saver(os.path.join(dirname, filename + '.png'), **kwargs)
    saver(os.path.join(dirname, filename + '.pdf'), **kwargs)


############ Colors
def cmap_norm(values, vmax, cmap_name='autumn_r', vmin=0):
    '''Build a colormap + linear norm (vmin..vmax) and per-value colours.

    Returns (cmap, norm, [cmap(norm(v)) for v in values]).  vmax <= vmin falls back to
    a range of 1 so the norm stays valid.
    '''
    cmap = plt.get_cmap(cmap_name)
    norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax if vmax > vmin else vmin + 1)
    return cmap, norm, [cmap(norm(v)) for v in values]


############# Drawing
def actual_vline(ax, x, **kwargs):
    '''Draws a vline covering the whole y-range, preserving the previous ylim.'''
    ymin, ymax = ax.get_ylim()
    ax.vlines(x, ymin, ymax, **kwargs)
    ax.set_ylim(ymin, ymax)


def actual_hline(ax, x, **kwargs):
    '''Draws a hline covering the whole x-range, preserving the previous xlim.'''
    xmin, xmax = ax.get_xlim()
    ax.hlines(x, xmin, xmax, **kwargs)
    ax.set_xlim(xmin, xmax)


def annotated_vbar(ax, x, title, ha='center', color='#F44336', linestyle='--', continue_axs=None):
    '''Makes and annotates a vline, continues it onto other axes.'''
    _, ymax = ax.get_ylim()
    actual_vline(ax, x, color=color, linestyle=linestyle)
    ax.annotate(
        title, (x, ymax),
        xycoords='data', ha=ha, va='bottom')
    if continue_axs is not None:
        for ax_ in continue_axs:
            actual_vline(ax_, x, color=color, linestyle=linestyle)


def annotated_vspan(ax, xmin, xmax, title,
                    ha='center', color='#F44336', alpha=0.3, continue_axs=None):
    '''Makes and annotates a vspan (shaded box), continues it onto other axes.'''
    _, ymax = ax.get_ylim()
    ax.axvspan(xmin, xmax, color=color, alpha=alpha)
    ax.annotate(
        title, ((xmax-xmin)/2, ymax),
        xycoords='data', ha=ha, va='bottom')
    if continue_axs is not None:
        for ax_ in continue_axs:
            ax_.axvspan(xmin, xmax, color=color, alpha=alpha)


def plot_spike_raster(ax, spike_times, row_labels=None, color='k', linewidth=0.5,
                      tick_height=0.8, rasterized=True):
    '''Draw a spike raster: one row of vertical ticks per unit (a tick per spike).

    ``spike_times`` is a list of 1-D arrays, one per unit, of spike times (any shared
    time unit).  Row 0 is drawn at the bottom in the order given, so sort the list
    before calling (e.g. by depth, tip at the bottom).  Uses matplotlib's eventplot;
    the ticks are rasterized by default so a dense, whole-session raster stays a small
    figure.  When ``row_labels`` is given it labels the y-ticks (kept sparse if there
    are many rows); otherwise the y-axis is just the row index.  Returns the eventplot
    artists.
    '''
    positions = [np.asarray(s, dtype=float) for s in spike_times]
    n = len(positions)
    offsets = np.arange(n)
    artists = ax.eventplot(positions, lineoffsets=offsets, linelengths=tick_height,
                           colors=color, linewidths=linewidth)
    for a in np.atleast_1d(artists):
        a.set_rasterized(rasterized)
    ax.set_ylim(-0.5, n - 0.5 if n else 0.5)
    if row_labels is not None:
        step = max(1, int(np.ceil(n / 40)))   # keep at most ~40 tick labels
        ticks = offsets[::step]
        ax.set_yticks(ticks)
        ax.set_yticklabels([row_labels[i] for i in ticks], fontsize=6)
    return artists


def plot_event_lines(axs, xs, color='red', linestyle='--', linewidth=1.0, alpha=0.8,
                     label=None):
    '''Draw vertical lines at each x in ``xs`` on every axis in ``axs``.

    Marks shared events (e.g. TTL pulses, reward times) across a stack of subplots that
    share an x-axis.  ``axs`` may be a single Axes or an iterable of them.  Non-finite
    xs are skipped, and only the first line drawn on each axis carries ``label`` (so a
    legend shows a single entry per event type).
    '''
    axs = np.atleast_1d(axs)
    xs = np.asarray(xs, dtype=float)
    xs = xs[np.isfinite(xs)]
    for ax in axs:
        for j, x in enumerate(xs):
            ax.axvline(x, color=color, linestyle=linestyle, linewidth=linewidth,
                       alpha=alpha, label=label if j == 0 else None)


def stitch_traces_with_gaps(segments):
    '''Concatenate per-segment (x, y) traces into one x/y pair separated by NaN gaps.

    ``segments`` is an iterable of (x, y) array pairs (e.g. one per trial), each already
    on a common axis (e.g. absolute time).  A single NaN sample is inserted between
    consecutive segments so a single ``ax.plot`` of the result draws each segment as a
    continuous trace without connecting a line across the gaps between them.  Returns
    (x, y) 1-D numpy arrays (empty arrays when no segments are given).
    '''
    xs, ys = [], []
    for x, y in segments:
        xs.append(np.asarray(x, dtype=float))
        ys.append(np.asarray(y, dtype=float))
        xs.append(np.array([np.nan]))
        ys.append(np.array([np.nan]))
    if not xs:
        return np.array([]), np.array([])
    return np.concatenate(xs), np.concatenate(ys)


def plot_binned_heatmap(ax, x, y_edges, values, cmap_name='viridis', vmin=0.0, vmax=1.0,
                        empty_color='0.85'):
    '''Draw `values` (n_rows, n_cols) as a heatmap: columns along x, rows on y-bins.

    ``x`` (n_cols,) are the column centres on a uniform grid (e.g. time-bin centres) and
    ``y_edges`` (n_rows + 1,) the row-bin edges (e.g. depth bins), so row 0 is drawn at
    the bottom.  NaN cells (e.g. empty bins) are drawn in ``empty_color``.  The colour
    scale spans [vmin, vmax].  Returns the QuadMesh (pass it to fig.colorbar).
    '''
    x = np.asarray(x, dtype=float)
    dx = float(np.median(np.diff(x))) if x.size > 1 else 1.0
    x_edges = np.concatenate([x - dx / 2, [x[-1] + dx / 2]])
    cmap = copy.copy(plt.get_cmap(cmap_name))
    cmap.set_bad(empty_color)
    return ax.pcolormesh(x_edges, y_edges, np.ma.masked_invalid(values), cmap=cmap,
                         vmin=vmin, vmax=vmax, shading='flat')


############# Arranging subplots
def xy_numsubplots(numsubplots):
    '''Calculates the number of columns/rows to fit numsubplots approximately in a square.'''
    yn_subplots = int(np.ceil(np.sqrt(numsubplots)))
    xn_subplots = int(np.ceil(numsubplots / yn_subplots))
    return xn_subplots, yn_subplots


def grid_axes_rects(width_ratios, height_ratios, margins=(0, 0, 0, 0), spacing=(0, 0)):
    '''Figure-fraction rectangles of a grid of panels with relative column/row sizes.

    Arguments:
        width_ratios {list of float} -- relative widths of the columns, left to right.
        height_ratios {list of float} -- relative heights of the rows, top to bottom.
    Keyword Arguments:
        margins {4 floats} -- (left, bottom, right, top) figure margins, figure fractions.
        spacing {2 floats} -- (horizontal, vertical) gaps between panels, figure fractions.
    Returns:
        rects {list [NRows][NCols] of [left, bottom, width, height]} -- row 0 is the top one;
            ready for fig.add_axes.
    '''
    width_ratios = np.asarray(width_ratios, dtype=float)
    height_ratios = np.asarray(height_ratios, dtype=float)
    avail_w = 1 - margins[0] - margins[2] - spacing[0] * (len(width_ratios) - 1)
    avail_h = 1 - margins[1] - margins[3] - spacing[1] * (len(height_ratios) - 1)
    widths = avail_w * width_ratios / np.sum(width_ratios)
    heights = avail_h * height_ratios / np.sum(height_ratios)
    lefts = margins[0] + np.concatenate(([0], np.cumsum(widths + spacing[0])[:-1]))
    tops = 1 - margins[3] - np.concatenate(([0], np.cumsum(heights + spacing[1])[:-1]))
    return [[[float(lefts[ic]), float(tops[ir] - heights[ir]),
              float(widths[ic]), float(heights[ir])]
             for ic in range(len(widths))]
            for ir in range(len(heights))]


def inset_rect(rect, padding):
    '''Shrinks [left, bottom, width, height] by (left, bottom, right, top) fractions of it.

    Useful to leave room for tick labels inside a panel from grid_axes_rects.
    '''
    left, bottom, width, height = rect
    return [left + padding[0] * width, bottom + padding[1] * height,
            width * (1 - padding[0] - padding[2]), height * (1 - padding[1] - padding[3])]


def split_rect_horizontally(rect, n, gap=0):
    '''Splits [left, bottom, width, height] into n side-by-side rects.

    ``gap`` is the space between neighbours as a fraction of the rect width.
    '''
    left, bottom, width, height = rect
    sub_width = width * (1 - gap * (n - 1)) / n
    return [[left + i * (sub_width + gap * width), bottom, sub_width, height] for i in range(n)]


############# Rendering
def figure_to_rgb(fig):
    '''Draws a figure with an Agg canvas and returns its pixels: uint8 H X W X 3 (RGB).'''
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()


def force_map_level(matrix, vmax, power=0.5):
    '''Display level in [0, 1] of pressure-sensor forces: (force / vmax) ** power.

    The force_map_transform of the pressure-sensor displays (manually_label_forces,
    animate_grasp, animate_pressure_sensors): power < 1 lifts the weak contacts.
    '''
    matrix = np.asarray(matrix, dtype=float)
    if not vmax > 0:
        return np.zeros(matrix.shape)
    return np.power(np.clip(matrix / vmax, 0, 1), power)


def pressure_group_rgb(matrix, group_map, colors, vmax, power=0.5, shading='saturation',
                       unclaimed_color=(0.25, 0.25, 0.25)):
    '''RGB image of a pressure-sensor frame with each sensel coloured by its group.

    The force is turned into a level with force_map_level, which sets the saturation (blend from
    white at no force to the group colour at ``vmax``) or the intensity (blend from black) of the
    group colour.

    Arguments:
        matrix {array rows X cols} -- forces of the sensels.
        group_map {array rows X cols of int} -- index into ``colors`` per sensel (e.g. from
            forces.matched_contacts_group_map); out-of-range indices use ``unclaimed_color``.
        colors {list of RGB(A) tuples} -- colour per group.
        vmax {float} -- force shown at full colour.
    Keyword Arguments:
        power {float} -- exponent of force_map_level.
        shading {str} -- 'saturation' (white background) or 'intensity' (black background).
    Returns:
        rgb {ndarray rows X cols X 3 of floats in [0, 1]}
    '''
    colors = np.asarray(colors, dtype=float)[:, :3]
    group_map = np.asarray(group_map, dtype=int)
    rgb = np.empty(group_map.shape + (3,))
    rgb[:] = unclaimed_color
    valid = (group_map >= 0) & (group_map < len(colors))
    rgb[valid] = colors[group_map[valid]]
    level = force_map_level(matrix, vmax, power=power)[..., None]
    if shading == 'saturation':
        return 1 - level * (1 - rgb)
    if shading == 'intensity':
        return level * rgb
    raise ValueError('Unknown shading {}, use "saturation" or "intensity".'.format(shading))


############# Interval tracks
def interval_step(starts, stops):
    '''Build x/y arrays of a 0/1 step signal that is high during each [start, stop].

    Overlapping intervals are clamped to 1.  Returns (xs, ys) numpy arrays.
    '''
    edges = [(float(s), 1) for s in starts]
    edges += [(float(e), -1) for e in stops if np.isfinite(e)]
    edges.sort(key=lambda p: (p[0], -p[1]))
    if not edges:
        return np.array([0.0]), np.array([0])

    xs, ys, level = [edges[0][0]], [0], 0
    for t, d in edges:
        xs.append(t)
        ys.append(level)
        level = max(0, min(1, level + d))  # clamp for overlapping intervals
        xs.append(t)
        ys.append(level)
    xs.append(edges[-1][0])
    ys.append(level)
    return np.array(xs), np.array(ys)


def plot_interval_track(ax, starts, stops, indices, ylabel, up_label, down_label,
                        max_labels=40):
    '''Draw a 0/1 track high during each [start, stop], with sparse index labels.

    Rising edges are marked in green (labelled ``up_label``), falling edges in cyan
    (``down_label``); at most ``max_labels`` of the ``indices`` are annotated.
    '''
    starts = np.asarray(starts, dtype=float)
    stops = np.asarray(stops, dtype=float)
    xs, ys = interval_step(starts, stops)
    ax.plot(xs, ys, color='k', linewidth=1.0)
    ax.plot(starts, np.ones_like(starts), '|', color='tab:green', markersize=10,
            label=up_label)
    finite_stops = stops[np.isfinite(stops)]
    ax.plot(finite_stops, np.zeros_like(finite_stops), '|', color='tab:cyan',
            markersize=10, label=down_label)
    ax.axvline(0.0, color='tab:blue', linestyle='--', linewidth=0.8)
    ax.set_ylim(-0.2, 1.4)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(['low', 'high'])
    ax.set_ylabel(ylabel)
    ax.legend(loc='upper right', fontsize=8)

    label_every = max(1, int(np.ceil(len(starts) / max_labels)))
    for k, (s, idx) in enumerate(zip(starts, indices)):
        if k % label_every == 0:
            ax.annotate(str(idx), xy=(s, 1.0), xytext=(s, 1.12), ha='center',
                        va='bottom', fontsize=7, color='tab:green', rotation=90)


############# Ranges
def match_yaxes_ranges(axs):
    '''Makes the y-ranges (spans) of axes [y_max;y_min] match between axes.

    Preserves the middle of the range.
    '''
    max_yrange = -np.inf
    for ax in axs:
        ymin, ymax = ax.get_ylim()
        yrange = ymax - ymin
        max_yrange = max(yrange, max_yrange)

    if np.isinf(max_yrange):
        return

    yhrange = max_yrange / 2
    for ax in axs:
        ymin, ymax = ax.get_ylim()
        ymid = ymin + (ymax - ymin) / 2
        ax.set_ylim((ymid - yhrange, ymid + yhrange))


def share_ylim(axs):
    '''Forces the axes to share the limit without using linkaxes.'''
    min_ylim = min([ax.get_ylim()[0] for ax in axs])
    max_ylim = max([ax.get_ylim()[1] for ax in axs])

    for ax in axs:
        ax.set_ylim([min_ylim, max_ylim])


def symmetrize_y_axis(ax):
    '''Makes the axes symmetrical around 0.'''
    ymin, ymax = ax.get_ylim()
    ymax = max(abs(ymin), abs(ymax))
    ymin = -ymax
    ax.set_ylim([ymin, ymax])
