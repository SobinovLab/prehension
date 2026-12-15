#!python3
# -*- coding: utf-8 -*-
"""
Join transport labels to TTL-paired neural trials and extract full event windows.

The marked rows of transport_trials.csv (tools.transport) are joined to the session's
successful, TTL-paired trials (common.pooling.load_session_trials); each trial's marked
events become its timepoints, so get_timepoint finds them as well as the meta_session
'ttl_to_*' offsets.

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

import numpy as np

from . import transport
from .logs import rs, ws
from ..neural_plotting.common.behaviour import get_timepoint
from ..neural_plotting.common.pooling import load_session_trials
from ..neural_processing.common.spikes import get_trial_data_spike, BIN_WIDTH


def load_transport_session(server, processed_server, session, units=None,
                           features=tuple(transport.BALL)):
    """Return the successful trials labelled with every feature, paired with their rows.

    Events are optional: a trial gets timepoints only for its marked events, and
    event_windows skips trials without the requested one.  Also returns the selected units'
    spikes, their ids and the paired TTL windows (for fit_session_drift).
    """
    rows = transport.read_annotations(Path(processed_server) / session / transport.FILENAME)
    data = load_session_trials(server, processed_server, session, neuron_ids=units,
                               load_timepoints=False)
    labelled, unordered = [], []
    for trial in data['trials']:
        row = rows.get(transport.trial_id(trial))
        if row is None or not all(row[key] for key in features):
            continue
        for feature in features:
            if row[feature] not in transport.BALL[feature]:
                raise ValueError('Invalid {} for trial {}'.format(feature, row['trial_id']))
        if transport.events_out_of_order(row):
            unordered.append(row['trial_id'])
        trial.timepoints = {key: float(row[key]) for key in transport.EVENTS if row[key]}
        labelled.append((trial, row))
    if not labelled:
        raise ValueError('No successful trials with {} in {}'.format(
            ' and '.join(features), session))
    if unordered:
        ws('{}: events out of order in trial(s) {}; check them with label_transport.'.format(
            session, ', '.join(unordered)))
    rs('{}: {} / {} successful trials have {}.'.format(
        session, len(labelled), len(data['trials']), ' and '.join(features)))
    spikes = [data['spikes'][i] for i in data['neuron_selection']]
    return labelled, spikes, data['neuron_labels'], data['events_time']


def event_windows(labelled, spikes, event, before, after, bin_width=BIN_WIDTH):
    """Return the (trial, row) pairs with `event`, their event-relative spikes and bin edges."""
    if not all(np.isfinite(x) and x > 0 for x in (before, after, bin_width)):
        raise ValueError('Window durations and bin width must be finite and positive')
    edges = np.arange(-before, after + bin_width * .5, bin_width)
    if len(edges) < 2:
        raise ValueError('Event window is shorter than a bin')
    kept, windows = [], []
    for trial, row in labelled:
        offset = get_timepoint(trial, event)
        if offset is not None:
            center = trial.ttl_start + offset
            windows.append((center + edges[0], center + edges[-1]))
            kept.append((trial, row))
    # Use the continuous NWB spikes: the requested reward window can extend past TTL end.
    sliced = get_trial_data_spike(spikes, windows, relative_to_start=True)
    for trains in sliced:
        for train in trains:
            train += edges[0]
    return kept, sliced, edges
