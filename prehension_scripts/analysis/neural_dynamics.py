#!python3
# -*- coding: utf-8 -*-
"""
Per-session neural population dynamics around the grasp, following Suresh et al. 2020 (eLife
9:e58848): rotational (jPCA) and unconstrained linear dynamics of the condition-averaged
population response, and neural vs kinematic tangling.

For each session, averages every unit's firing rate and the joint angles (with their velocity
and acceleration) per condition (an object property, the target force by default) aligned to
an event (the maximum grip aperture MGA_time by default, as the paper's grasp alignment), then
computes: the fraction of variance of dx/dt explained by the best rotational (skew-symmetric)
and the best unconstrained linear dynamical system on the top 10 PCs, cross-validated across
conditions, with the jPCA planes and a window-shift control; and the tangling metric Q of the
neural vs the kinematic trajectories across subspace dimensionalities.  Results are saved to the
session's neural_dynamics/ folder (a JSON summary + a companion .npz); existing results are
skipped unless --overwrite, and the figures are drawn straight from the saved files (per
session, into prehension_plots/).  Per-session settings (the unit activity floor 'min_rate',
the TTL pairing skips) are read from the session meta files.  See
prehension.analysis.neural_dynamics and documentation/neural_dynamics.md.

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
from prehension.tools.population_dynamics import SOFT_NORM, TANGLING_ALPHA
from prehension.neural_processing.common.spikes import GROUP_COLUMN
from prehension.analysis.neural_dynamics import (
    dynamics_analysis, ALIGN_EVENT, ALIGN_EVENTS, FILTER_SIGMA, MIN_TRIALS, N_PCS, JPCA_WINDOW,
    WINDOW_SHIFT_MAX, WINDOW_SHIFT_STEP, N_FOLDS, TANGLING_WINDOW, N_PCS_TANGLING,
    TANGLING_DIMS, JOINT_GROUPS, DEFAULT_JOINT_GROUP)

if __name__ == "__main__":
    current_preset_name, current_preset, argv = preset.process_args_for_preset()

    parser = argparse.ArgumentParser(
        description="Per-session neural population dynamics (Suresh et al. 2020): jPCA / "
                    "linear-dynamics FVE of dx/dt cross-validated across conditions, and neural "
                    "vs kinematic tangling; saved to each session's neural_dynamics/ folder and "
                    "plotted from there.")
    cmd_args.add_default_kwarguments(
        parser, {"server": current_preset["default_server"],
                 "processed_server": current_preset["processed_server"]})
    cmd_args.add_default_arguments(parser, ("sessions", "overwrite", "drift_correct"))
    # conditions / alignment / preprocessing
    parser.add_argument(
        "--align", dest="align_event", type=str, default=ALIGN_EVENT,
        help="Event the trials are aligned to: a timepoints.csv column (e.g. {}), a "
             "meta_session 'ttl_to_*' column, or 'movement_onset' (the earliest limb-movement "
             "onset). Default: {} (maximum grip aperture, the paper's grasp alignment).".format(
                 ', '.join(ALIGN_EVENTS), ALIGN_EVENT))
    parser.add_argument(
        "--group_column", type=str, default=GROUP_COLUMN,
        help="Object property that defines the conditions. Default: {}.".format(GROUP_COLUMN))
    parser.add_argument(
        "--min_trials", type=int, default=MIN_TRIALS, metavar="N",
        help="Drop conditions with fewer trials. Default: {}.".format(MIN_TRIALS))
    parser.add_argument(
        "--bin_width", type=float, default=None, metavar="SECONDS",
        help="Firing-rate / kinematic bin width. Default: the session kinematic/video period "
             "1/fps (the paper used 10 ms).")
    parser.add_argument(
        "--filter_sigma", type=float, default=FILTER_SIGMA, metavar="SECONDS",
        help="SD of the Gaussian smoothing of the condition-averaged rates (0 disables). "
             "Default: {} (as in the paper).".format(FILTER_SIGMA))
    parser.add_argument(
        "--soft_norm", type=float, default=SOFT_NORM, metavar="HZ",
        help="Soft normalization constant: each unit is divided by its range + this. "
             "Default: {}.".format(SOFT_NORM))
    parser.add_argument(
        "--joint_group", "--joints", dest="joint_group", choices=sorted(JOINT_GROUPS),
        default=DEFAULT_JOINT_GROUP, metavar="GROUP",
        help="Joint DOFs whose angles / velocities / accelerations form the kinematics for "
             "tangling: 'hand' (distal), 'proximal', 'digits' or 'all'. Default: {}.".format(
                 DEFAULT_JOINT_GROUP))
    # jPCA / linear dynamics
    parser.add_argument(
        "--n_pcs", type=int, default=N_PCS, metavar="N",
        help="PCs of the jPCA / linear-dynamics fits. Default: {}.".format(N_PCS))
    parser.add_argument(
        "--jpca_window", type=float, nargs=2, default=list(JPCA_WINDOW),
        metavar=("START", "END"),
        help="jPCA analysis window (s from the event). Default: {} {}.".format(*JPCA_WINDOW))
    parser.add_argument(
        "--shift_max", type=float, default=WINDOW_SHIFT_MAX, metavar="SECONDS",
        help="Window-shift control: slide the jPCA window by up to +/- this. Default: "
             "{}.".format(WINDOW_SHIFT_MAX))
    parser.add_argument(
        "--shift_step", type=float, default=WINDOW_SHIFT_STEP, metavar="SECONDS",
        help="Window-shift control step (0 disables the control). Default: {}.".format(
            WINDOW_SHIFT_STEP))
    parser.add_argument(
        "--n_folds", type=int, default=N_FOLDS, metavar="K",
        help="Cross-validation folds across conditions (capped at the number of conditions -> "
             "leave-one-condition-out). Default: {}.".format(N_FOLDS))
    # tangling
    parser.add_argument(
        "--tangling_window", type=float, nargs=2, default=list(TANGLING_WINDOW),
        metavar=("START", "END"),
        help="Tangling epoch (s from the event). Default: {} {}.".format(*TANGLING_WINDOW))
    parser.add_argument(
        "--n_pcs_tangling", type=int, default=N_PCS_TANGLING, metavar="N",
        help="Subspace dimension the neural vs kinematic tangling is reported at. Default: "
             "{}.".format(N_PCS_TANGLING))
    parser.add_argument(
        "--tangling_dims", type=int, nargs="+", default=list(TANGLING_DIMS), metavar="D",
        help="Subspace dimensions of the tangling-vs-dimensionality sweep. Default: {}.".format(
            ' '.join(str(d) for d in TANGLING_DIMS)))
    parser.add_argument(
        "--tangling_alpha", type=float, default=TANGLING_ALPHA, metavar="A",
        help="Tangling eps = A x the total state variance. Default: {}.".format(TANGLING_ALPHA))
    # misc
    parser.add_argument(
        "--seed", type=int, default=None, metavar="S",
        help="Random seed of the condition folds. Default: None (random).")
    parser.add_argument(
        "--threshold_crossings", action="store_true",
        help="Use the threshold-crossing channels (neural_threshold_crossings.nwb) instead of "
             "the sorted units.")
    parser.add_argument(
        "--no_save", dest="save", action="store_false",
        help="Do not save the figures (saving is on by default, into each "
             "<session>/prehension_plots/). The neural_dynamics/ result files are always "
             "written.")

    args = parser.parse_args(args=argv)
    sessions = cmd_args.resolve_sessions(args.sessions, args.processed_server)

    start_time = time.time()
    dynamics_analysis(
        args.server, args.processed_server, sessions, overwrite=args.overwrite, save=args.save,
        align_event=args.align_event, group_column=args.group_column,
        bin_width=args.bin_width, filter_sigma=args.filter_sigma,
        jpca_window=tuple(args.jpca_window), shift_max=args.shift_max,
        shift_step=args.shift_step, tangling_window=tuple(args.tangling_window),
        n_pcs=args.n_pcs, n_pcs_tangling=args.n_pcs_tangling,
        tangling_dims=args.tangling_dims, soft_norm=args.soft_norm, n_folds=args.n_folds,
        tangling_alpha=args.tangling_alpha, min_trials=args.min_trials,
        joint_group=args.joint_group, use_threshold_crossings=args.threshold_crossings,
        drift_correct=args.drift_correct, seed=args.seed)
    print("Program took {}.".format(datetime.timedelta(seconds=time.time() - start_time)))

    plt.show()
