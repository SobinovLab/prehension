#!python3
# -*- coding: utf-8 -*-
"""
Behavior variance analysis: per session, how much of the total behavioural signal each of its
channels explains.

--signal segment_forces (default): pools the successful trials' segment forces and their
measured total force (both filtered pressure sensors summed) over the active grasp and computes
each segment's share of the total-force variance, cov(segment, total) / var(total).
--signal joint_angles: pools the selected joint DOFs (--joint_group, or an explicit --dofs
list) over the reach + retreat and computes each DOF's share of their summed variance,
var(DOF) / sum var(DOFs).  Either way it is one number per channel and session, also summed
per group (digits; arm / wrist / digits for the DOFs).  Several signals
(--signal segment_forces joint_angles) are analysed separately, one after the other.

The numbers are written to <session>/behavior_variance/behavior_variance_<signal>_<period>
[_<selection>].json and drawn into the session's prehension_plots.  With several --sessions a
summary figure and a table of every session's shares go to
<processed_server>/pooled_figures/behavior_variance, named after the --sessions string.  See
prehension.analysis.behavior_variance.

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

import matplotlib.pyplot as plt

from prehension import preset
from prehension.tools import cmd_args
from prehension.tools.constants import ALL_DOFS
from prehension.analysis.encoding import JOINT_GROUPS, DEFAULT_JOINT_GROUP
from prehension.analysis.behavior_variance import (
    behavior_variance, SIGNALS, SIGNAL_SEGMENT_FORCES, SIGNAL_JOINT_ANGLES)

if __name__ == "__main__":
    current_preset_name, current_preset, argv = preset.process_args_for_preset()

    parser = argparse.ArgumentParser(
        description="Behavior variance analysis: per session, each channel's share of the "
                    "total variance of a behavioural signal -- each hand segment's share of "
                    "the total grasp force, cov(segment, total) / var(total), or each joint "
                    "DOF's share of the summed joint-angle variance; with several sessions "
                    "also a summary figure across them.")
    cmd_args.add_default_kwarguments(
        parser, {"server": current_preset["default_server"],
                 "processed_server": current_preset["processed_server"]})
    cmd_args.add_default_arguments(parser, ("sessions", "overwrite"))
    parser.add_argument(
        "--signal", "--signals", dest="signals", nargs="+", choices=SIGNALS,
        default=[SIGNAL_SEGMENT_FORCES], metavar="SIGNAL",
        help="Which signal(s) to decompose: 'segment_forces' (segment shares of the measured "
             "total force, over the active grasp) and/or 'joint_angles' (DOF shares of the "
             "summed joint-angle variance, over the reach + retreat). Several signals are "
             "analysed one after the other, each with its own outputs. Default: {}.".format(
                 SIGNAL_SEGMENT_FORCES))
    parser.add_argument(
        "--joint_group", choices=sorted(JOINT_GROUPS), default=DEFAULT_JOINT_GROUP,
        metavar="GROUP",
        help="Joint angles only: the DOF group to decompose -- 'hand' (wrist + digits), "
             "'proximal' (shoulder + elbow), 'digits' (thumb + fingers) or 'all'. Ignored "
             "when --dofs is given. Default: {}.".format(DEFAULT_JOINT_GROUP))
    parser.add_argument(
        "--dofs", nargs="+", default=None, choices=ALL_DOFS, metavar="DOF",
        help="Joint angles only: decompose exactly these DOFs instead of a --joint_group, "
             "e.g. --dofs ra_mcp2_e_f ra_pip2_e_f ra_dip2_e_f. Names from "
             "constants.ALL_DOFS.")
    parser.add_argument(
        "--no_save", dest="save", action="store_false",
        help="Do not save the figures (saving is on by default: per session into "
             "<session>/prehension_plots, the several-session summary into "
             "<processed_server>/pooled_figures/behavior_variance). The per-session "
             "results JSON is always written.")

    args = parser.parse_args(args=argv)
    sessions = cmd_args.resolve_sessions(args.sessions, args.processed_server)

    start_time = time.time()
    # each signal is a separate analysis (own per-session JSONs, figures and summary)
    for signal in dict.fromkeys(args.signals):
        behavior_variance(
            args.server, args.processed_server, sessions, signal=signal,
            joint_group=args.joint_group,
            dofs=args.dofs if signal == SIGNAL_JOINT_ANGLES else None, save=args.save,
            overwrite=args.overwrite, name=cmd_args.sessions_name_stub(args.sessions))
    print("Program took {}.".format(datetime.timedelta(seconds=time.time() - start_time)))

    plt.show()
