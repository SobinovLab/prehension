#!python3
# -*- coding: utf-8 -*-
"""
Mark transport events and ball properties in two synchronized camera views.

For each trial, marks the TTL-relative first contact, ball lift and ball release and chooses
the ball weight and texture.  Saves after every trial to transport_trials.csv in the
processed session, which classify_transport and figure_transport_peth read.  Only successful
trials are shown unless --include_unsuccessful is given.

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
from prehension.kinematics.label_transport import label_transport


if __name__ == '__main__':
    _, current_preset, argv = preset.process_args_for_preset()
    parser = argparse.ArgumentParser(
        description='Mark TTL-relative first contact, lift, release, weight and texture.')
    cmd_args.add_default_kwarguments(
        parser, {'server': current_preset['default_server'],
                 'processed_server': current_preset['processed_server']})
    cmd_args.add_default_arguments(parser, ('session', 'trials'))
    parser.add_argument('--unset', action='store_true',
                        help='Only show trials missing an event, weight or texture. '
                             'Can combine with --trials.')
    parser.add_argument('--include_unsuccessful', dest='successful_only', action='store_false',
                        help='Also show unsuccessful trials. By default only successful trials '
                             'are shown.')
    parser.add_argument('--cameras', nargs=2, metavar=('CAM1', 'CAM2'),
                        help='Two camera names, e.g. cam22401385 cam22459048.')
    args = parser.parse_args(argv)
    label_transport(args.server, args.processed_server, args.session, args.trials, args.cameras,
                    unset=args.unset, successful_only=args.successful_only)
