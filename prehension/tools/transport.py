#!python3
# -*- coding: utf-8 -*-
"""
Trial annotations shared by the transport video and neural workflows.

transport_trials.csv in the processed session holds one row per trial: the TTL-relative
times (s) of the transport EVENTS marked in video and the ball properties (BALL).  Blank
cells are unmarked.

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
import csv
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

EVENTS = ('first_contact', 'ball_lift', 'ball_release')
BALL = {'weight': ('teal', 'yellow', 'red'), 'texture': ('smooth', 'mid', 'rough')}
COLUMNS = ('trial_id', *EVENTS, *BALL)
FILENAME = 'transport_trials.csv'


def trial_id(trial):
    """Use the session trial number, with its occurrence suffix for repeated recordings."""
    if trial.dup_index:
        return '{}_{}'.format(trial.trial_number, trial.dup_index)
    return str(trial.trial_number)


def events_out_of_order(row):
    """Whether the row's marked events are not in EVENTS order (blank events are ignored)."""
    times = [float(row[key]) for key in EVENTS if row[key]]
    return any(a > b for a, b in zip(times, times[1:]))


def read_annotations(path):
    with open(path, newline='') as stream:
        reader = csv.DictReader(stream)
        # Older session tables used ball_grasp for the first event.
        if tuple(reader.fieldnames or ()) == ('trial_id', 'ball_grasp', *COLUMNS[2:]):
            reader.fieldnames = list(COLUMNS)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError('Expected columns {} in {}'.format(COLUMNS, path))
        rows = {}
        for row in reader:
            key = row['trial_id']
            if not key or key in rows or None in row or None in row.values():
                raise ValueError('Invalid or duplicate trial row {!r} in {}'.format(key, path))
            # Older session tables called the teal weight green.
            if row['weight'] == 'green':
                row['weight'] = 'teal'
            rows[key] = row
    return rows


def write_annotations(path, rows):
    """Replace the table only after the complete, numerically sorted CSV is on disk."""
    keys = sorted(rows, key=lambda key: tuple(map(int, key.split('_'))))
    with NamedTemporaryFile(dir=Path(path).parent, delete=False) as tmp:
        name = tmp.name
    try:
        with open(name, 'w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=COLUMNS)
            writer.writeheader()
            writer.writerows(rows[k] for k in keys)
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def initialize_annotations(path, trials):
    rows = read_annotations(path) if path.exists() else {}
    initial_count = len(rows)
    for trial in trials:
        key = trial_id(trial)
        rows.setdefault(key, dict.fromkeys(COLUMNS, ''))
        rows[key]['trial_id'] = key
    if not path.exists() or len(rows) != initial_count:
        write_annotations(path, rows)
    return rows
