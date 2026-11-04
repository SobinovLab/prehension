#!python3
# -*- coding: utf-8 -*-
"""
Renders a four-panel overview video of a trial: one or two camera recordings side by side
(optionally with the 2D markers), the MuJoCo rendering, the pressure sensors with sensels coloured by digit, and the
digit force traces, all synchronized on the trial's TTL time base.

The MuJoCo video has to be written first (automatically_match.py --write_video).  Adjust the
panel sizes with LAYOUT below (see DEFAULT_LAYOUT in
prehension/visualization/trial_overview_video.py for all the options).

Copyright (C) 2019-2026 Anton Sobinov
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
from prehension.tools.logs import rs
from prehension.visualization.trial_overview_video import make_trial_overview_video

# Panel sizes and looks; any key missing here keeps its DEFAULT_LAYOUT value.
LAYOUT = {
    'figsize': (16, 9),  # inches; video resolution is figsize * dpi
    'dpi': 120,
    'width_ratios': (1, 1),  # left column (cameras, pressure) : right column (MuJoCo, forces)
    'height_ratios': (1, 1),  # top row (cameras, MuJoCo) : bottom row (pressure, forces)
    # explicit [left, bottom, width, height] figure fractions per panel, overriding the grid:
    # 'panel_rects': {'pressure': [0.0, 0.0, 0.4, 0.45]},
    # (x_min, x_max, y_min, y_max) pixels of the MuJoCo frames to show (cameras: CLI options):
    'mujoco_crop': None,
    # pressure maps: (force / max force) ** power, max per 'sensor' or 'total', colour
    # 'saturation' (from white) or 'intensity' (from black)
    'pressure_power': 0.5,
    'pressure_normalize': 'sensor',
    'pressure_shading': 'saturation',
}


def camera_crop(x_range, y_range):
    '''(x_min, x_max, y_min, y_max) from the optional --x_range / --y_range of a camera.'''
    x_range = (None, None) if x_range is None else x_range
    y_range = (None, None) if y_range is None else y_range
    return (x_range[0], x_range[1], y_range[0], y_range[1])


if __name__ == '__main__':
    current_preset_name, current_preset, argv = preset.process_args_for_preset()

    parser = argparse.ArgumentParser(
        description='Renders a synchronized four-panel overview video of a trial (camera, '
                    'MuJoCo, pressure sensors, digit forces).')
    cmd_args.add_default_kwarguments(
        parser, {'server': current_preset['default_server'],
                 'processed_server': current_preset['processed_server']})
    cmd_args.add_default_arguments(parser, ('session', 'trial', 'overwrite'))
    parser.add_argument(
        '--dup_index', type=int, default=None,
        help='Occurrence of a duplicated trial number to use (0 -- first). Default: first.')
    parser.add_argument(
        '--cameras', type=str, nargs='+', default=None, metavar='CAMERA',
        help='One or two camera keys (in the meta structure "cameras") to show side by side. '
             'Default: the first camera.')
    for i_camera in (1, 2):
        parser.add_argument(
            '--x_range{}'.format(i_camera), type=int, nargs=2, default=None,
            metavar=('MIN', 'MAX'),
            help='Horizontal pixel range of camera {} to show. Default: all.'.format(i_camera))
        parser.add_argument(
            '--y_range{}'.format(i_camera), type=int, nargs=2, default=None,
            metavar=('MIN', 'MAX'),
            help='Vertical pixel range (from the top) of camera {} to show. Default: all.'.format(
                i_camera))
    parser.add_argument(
        '--markers', type=str, default=None, choices=('2d', '3d'),
        help='Draw the markers on the camera: "2d" -- DeepLabCut 2D labels, "3d" -- the 3D '
             'markers reprojected with the JARVIS calibration. Default: no markers.')
    parser.add_argument(
        '--marker_threshold', type=float, default=None,
        help='Likelihood threshold of the 2D labels. Default: no threshold.')
    parser.add_argument(
        '--output', type=str, default=None,
        help='Output mp4. Default: <processed_server>/<session>/trial_overview_videos/'
             '<trial>.mp4.')
    parser.add_argument(
        '--fps', type=float, default=None,
        help='Frame rate of the output video. Default: the camera rate.')
    parser.add_argument(
        '--speed', type=float, default=1.0,
        help='Seconds of data per second of video, e.g. 0.25 for 4 times slower. Default: 1.')
    parser.add_argument(
        '--time_range', type=float, nargs=2, default=None, metavar=('START', 'END'),
        help='Span to render, seconds from --align_to. Default: the aligned (MuJoCo) range.')
    parser.add_argument(
        '--align_to', type=str, default=None,
        help='Trial event used as time 0, a meta_session column such as '
             'ttl_to_success_grasp or ttl_to_reach. Default: the TTL pulse.')
    parser.add_argument(
        '--skip', type=float, default=0.0,
        help='Seconds (of data) at the start of the time range not saved into the video; the '
             'force axes still span the whole range. Default: 0.')

    args = parser.parse_args(args=argv)
    if args.cameras is not None and len(args.cameras) > 2:
        parser.error('At most two cameras can be shown, got {}.'.format(len(args.cameras)))
    n_cameras = 1 if args.cameras is None else len(args.cameras)
    camera_crops = [camera_crop(args.x_range1, args.y_range1),
                    camera_crop(args.x_range2, args.y_range2)][:n_cameras]

    start_time = time.time()
    make_trial_overview_video(
        args.server, args.processed_server, args.session, args.trial, cameras=args.cameras,
        camera_crops=camera_crops, markers_source=args.markers,
        marker_threshold=args.marker_threshold, output=args.output, overwrite=args.overwrite,
        layout=LAYOUT, fps=args.fps, speed=args.speed, time_range=args.time_range,
        align_to=args.align_to, skip=args.skip, dup_index=args.dup_index)
    rs('Program took {}.'.format(
        datetime.timedelta(seconds=time.time() - start_time)))
