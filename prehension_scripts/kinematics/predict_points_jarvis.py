#!python3
# -*- coding: utf-8 -*-
"""
Generate 3D point predictions using Jarvis machine vision network.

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
import argparse
import datetime
import time

from prehension import preset
from prehension.tools import cmd_args
from prehension.kinematics.predict_points_jarvis import predict_points_jarvis


if __name__ == "__main__":
    current_preset_name, current_preset, argv = preset.process_args_for_preset()

    parser = argparse.ArgumentParser(
        description=('Runs a trained Jarvis model on videos generating 3D points and IK files.'))
    cmd_args.add_default_kwarguments(
        parser, {
            'server': current_preset['default_server'],
            'processed_server': current_preset['processed_server']})
    cmd_args.add_default_arguments(parser, ('sessions', 'temp', 'overwrite', 'trials', 'processes'))

    # # custom
    parser.add_argument(
        '--make_videos',
        action='store_true',
        help='Renders videos with prediction.')
    parser.add_argument(
        '--jarvis_proj',
        type=str, default=current_preset['jarvis_config_path'],
        help='Jarvis project(s) to use; several comma-separated projects are merged (first'
        ' wins for duplicated keypoints), e.g. Hand_Only,Arm_Only.')
    parser.add_argument(
        '--threshold',
        type=float, default=0.4,
        help='Threshold for likelihood of 3D points to be used.')
    parser.add_argument(
        '--dont_predict',
        action='store_true',
        help='Do not run JARVIS on the videos.')
    parser.add_argument(
        '--dont_transform',
        action='store_true',
        help='Do not transform JARVIS files into our format and create IK files.')
    parser.add_argument(
        '--calibration_dir',
        type=str, default=None,
        help='Directory with calib_cam<serial>.yaml to use instead of the session calibration.')
    parser.add_argument(
        '--output_server',
        type=str, default=None,
        help='Write all outputs to <output_server>/<session> instead of the processed server.')
    parser.add_argument(
        '--sync',
        type=str, default='timestamps', choices=['timestamps', 'none'],
        help='Temporal alignment of cameras (timestamps: per-trial camera csvs + trial logs).')
    parser.add_argument(
        '--dont_save_2d',
        action='store_true',
        help='Do not save per-camera 2D keypoints from the HybridNet heatmaps.')
    parser.add_argument(
        '--frame_range',
        type=int, nargs=2, default=None,
        help='Only predict this range of (aligned) frames [start, end).')
    parser.add_argument(
        '--rotation',
        type=str, default='none', choices=['none', 'ncams'],
        help='Rotation from the calibration world frame to OpenSim for the trc ("ncams" for'
        ' calibrations in the NCams board convention, as in triangulate.py).')
    parser.add_argument(
        '--missing_cameras',
        type=str, default='error', choices=['error', 'blank'],
        help='Cameras without a calibration: error out, or feed black images.')
    parser.add_argument(
        '--fps',
        type=float, default=None,
        help='Frame rate for the trc if the session meta structure has none.')
    parser.add_argument(
        '--triangulate_2d',
        action='store_true',
        help='Build 3D markers by robust triangulation of the per-camera 2D heatmap peaks'
        ' instead of the HybridNet 3D output (better on sessions the model was not trained on).')
    parser.add_argument(
        '--mirror',
        action='store_true',
        help='Flip images and use mirrored cameras, e.g. to run left-hand networks on right-hand'
        ' data. Outputs are in the real (unmirrored) world frame.')

    args = parser.parse_args(args=argv)
    start_time = time.time()

    predict_points_jarvis(
        args.server, args.processed_server, args.sessions, args.temp, args.trials,
        args.jarvis_proj, args.threshold, args.overwrite, args.processes,
        not args.dont_predict, not args.dont_transform, args.make_videos,
        calibration_dir=args.calibration_dir, output_server=args.output_server,
        sync=args.sync, save_2d=not args.dont_save_2d, frame_range=args.frame_range,
        rotation=args.rotation, missing_cameras=args.missing_cameras, fps=args.fps,
        mirror=args.mirror, triangulate_2d=args.triangulate_2d)

    print('Program took {}.'.format(
        datetime.timedelta(seconds=time.time() - start_time)))
