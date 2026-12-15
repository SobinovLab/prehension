#!python3
# -*- coding: utf-8 -*-
"""
Per-unit transport PETHs grouped by ball weight or texture.

For each unit, plots the Gaussian-smoothed firing rate around first contact, ball lift and
ball release, averaged over the trials of each ball weight or texture (tools.transport).
Each event uses the trials marked with it.  Five units per page of a multi-page PDF.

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
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from ..neural_processing.common.spikes import aligned_rate, BEFORE, AFTER, FILTER_SIGMA
from .common.traces import resolve_session_save_dir
from ..tools import transport
from ..tools.logs import rs
from ..tools.transport_neural import event_windows, load_transport_session


def figure_transport_peth(server, processed_server, session, group='weight', units=None,
                          before=BEFORE, after=AFTER):
    """Save the PETHs of the selected units by `group` to a PDF and return its path."""
    labelled, spikes, unit_ids, _ = load_transport_session(
        server, processed_server, session, units, features=(group,))
    groups = transport.BALL[group]
    colors = ('forestgreen', 'goldenrod', 'firebrick') if group == 'weight' else ('C0', 'C1', 'C2')
    panels = []
    for event in transport.EVENTS:
        pairs, trains, edges = event_windows(labelled, spikes, event, before, after)
        centers = (edges[1:] + edges[:-1]) / 2
        means = {}
        for value in groups:
            selected = [s for (_, row), s in zip(pairs, trains) if row[group] == value]
            if selected:
                mean = np.zeros((len(unit_ids), len(centers)))
                for trial in selected:
                    for j, train in enumerate(trial):
                        mean[j] += aligned_rate(train, 0., edges, FILTER_SIGMA)
                means[value] = (mean / len(selected), len(selected))
        panels.append(means)

    out = Path(resolve_session_save_dir(processed_server, session, save=True))
    out.mkdir(exist_ok=True)
    path = out / 'transport_peth_{}.pdf'.format(group)
    with PdfPages(path) as pdf:
        for first in range(0, len(unit_ids), 5):
            page = unit_ids[first:first + 5]
            fig, axes = plt.subplots(len(page), len(panels), squeeze=False, sharex=True,
                                     sharey='row', figsize=(12, 1.9 * len(page) + 1.3))
            fig.suptitle('{} — transport PETH by {}'.format(session, group))
            for i, unit in enumerate(page):
                axes[i, 0].set_ylabel('Unit {}\nRate (Hz)'.format(unit))
                for j, (event, means) in enumerate(zip(transport.EVENTS, panels)):
                    ax = axes[i, j]
                    ax.axvline(0, color='.5', lw=.8)
                    for value, color in zip(groups, colors):
                        if value in means:
                            rates, n = means[value]
                            ax.plot(centers, rates[first + i], color=color,
                                    label='{} ({})'.format(value, n))
                    if i == 0:
                        ax.set_title(event.replace('_', ' '))
                        if means:
                            ax.legend(fontsize=7)
                    if i == len(page) - 1:
                        ax.set_xlabel('Time from event (s)')
            fig.tight_layout(rect=(0, 0, 1, .95))
            pdf.savefig(fig)
            plt.close(fig)
    rs('{}: saved transport PETHs of {} units by {}.'.format(session, len(unit_ids), group))
    return path
