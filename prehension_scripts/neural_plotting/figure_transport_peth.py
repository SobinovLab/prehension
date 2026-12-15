#!python3
# -*- coding: utf-8 -*-
"""
Per-unit transport PETHs aligned to first contact, ball lift and ball release.

Uses the trials marked with label_transport (transport_trials.csv in the processed session)
and averages each unit's smoothed rate over the trials of each ball weight or texture.
Saves a multi-page PDF into the session's prehension_plots folder.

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
import argparse

from prehension import preset
from prehension.tools import cmd_args
from prehension.neural_plotting.figure_transport_peth import figure_transport_peth
from prehension.neural_processing.common.spikes import BEFORE, AFTER
from prehension.tools.transport import BALL


if __name__ == '__main__':
    _, current_preset, argv = preset.process_args_for_preset()
    parser = argparse.ArgumentParser(
        description='Plot transport PETHs aligned to first contact, lift and release.')
    cmd_args.add_default_kwarguments(
        parser, {'server': current_preset['default_server'],
                 'processed_server': current_preset['processed_server']})
    cmd_args.add_default_arguments(parser, ('session',))
    parser.add_argument('--group', choices=tuple(BALL), default='weight')
    parser.add_argument('--units', nargs='+',
                        help='Unit IDs or all, good, modulated (default: all).')
    parser.add_argument('--before', type=float, default=BEFORE,
                        help='Seconds before each event (default: %(default)s).')
    parser.add_argument('--after', type=float, default=AFTER,
                        help='Seconds after each event (default: %(default)s).')
    args = parser.parse_args(argv)
    print(figure_transport_peth(args.server, args.processed_server, args.session, args.group,
                                args.units, args.before, args.after))
