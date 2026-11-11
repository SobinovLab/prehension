#!python3
# -*- coding: utf-8 -*-
"""
Select the modulated units of one or more sessions by a threshold on their modulation depth.

The modulation depth of each unit is the 90th minus the 5th percentile of its firing rate in
--bin_width bins (0.5 s by default; the manuscript used 20 ms), pooled over the session's
successful trials (manuscript Methods).  The script plots the distribution of the depths
(histogram and the ranked depths, with the manuscript's top-30 unit marked), asks for a
threshold (starting from a 20 Hz guess, kept with an empty entry), shows how many units
pass it, and on acceptance writes the passing unit ids, most modulated first, to the
session's meta_neural.json 'modulated_neurons' (nothing else in the file is changed).
Entering 'q' cancels without writing.  The --sessions are gone through in sequence (empty ->
all sessions), and each session's figure is closed once its selection is done.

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
import datetime
import time

from prehension import preset
from prehension.tools import cmd_args
from prehension.neural_processing.modulated_neurons import (
    select_modulated_neurons_sessions, BIN_WIDTH)

if __name__ == "__main__":
    current_preset_name, current_preset, argv = preset.process_args_for_preset()

    parser = argparse.ArgumentParser(
        description="For each session in turn, plot the distribution of unit modulation "
                    "depths (90th - 5th percentile of the binned rate over the successful "
                    "trials), ask for a threshold and write the units at or above it to "
                    "meta_neural.json 'modulated_neurons'.")
    cmd_args.add_default_kwarguments(
        parser, {"server": current_preset["default_server"],
                 "processed_server": current_preset["processed_server"]})
    cmd_args.add_default_arguments(parser, ("sessions",))
    parser.add_argument(
        "--bin_width", type=float, default=BIN_WIDTH, metavar="SECONDS",
        help="Firing-rate bin width (s). Default: {} (the manuscript used 0.02).".format(
            BIN_WIDTH))
    parser.add_argument(
        "--no_save", dest="save", action="store_false",
        help="Do not save the figures (saving is on by default, into "
             "<processed_server>/<session>/prehension_plots/figure_modulation_depth.png).")

    args = parser.parse_args(args=argv)
    sessions = cmd_args.resolve_sessions(args.sessions, args.processed_server)

    start_time = time.time()
    select_modulated_neurons_sessions(args.server, args.processed_server, sessions,
                                      bin_width=args.bin_width, save=args.save)
    print("Program took {}.".format(datetime.timedelta(seconds=time.time() - start_time)))
