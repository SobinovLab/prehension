#!python3
# -*- coding: utf-8 -*-
"""
Renders a four-panel overview video of a single trial:

  * top left -- the recordings of one or two cameras side by side, optionally with the 2D marker
    locations: the DeepLabCut 2D labels ('2d') or the JARVIS 3D markers reprojected into the
    camera with its calibration ('3d');
  * top right -- the MuJoCo rendering written by automatically_match (--write_video);
  * bottom left -- the current frame of the two pressure sensors, every sensel coloured by the
    digit it is matched to (matched contacts) and shaded by its force;
  * bottom right -- the force of each digit up to the current time.

All file locations come from the TrialInfo of the trial.

Synchronization.  Every stream is put on the trial's TTL time base (seconds since the trial's
TTL pulse) and, for each output frame, every panel shows its sample nearest to the frame time:
  * camera frame i was recorded at ttl_to_ja_start + i / fps -- the same assumption the
    kinematic pipeline makes (the trc/IK times are i / fps, shifted by ttl_to_ja_start in
    process_and_align_data), so the 2D/3D markers of frame i belong to camera frame i;
  * MuJoCo frame k is the k-th time point of the aligned joint angles
    (post_kinematic_filename_csv): the MuJoCo program steps through those time points writing
    one frame per point (the fps in its video header is only approximate, so it is not used);
  * the aligned pressure-sensor frames and the matched contacts share the aligned time base;
  * the exported digit forces are on the filtered pressure-sensor time base, already relative
    to the TTL pulse; when they were not exported, the digit forces are summed from the aligned
    sensors and the matched contacts instead.
A stream without a sample within one of its sampling periods of the frame time is shown blank
instead of holding a stale frame.  By default the video spans the aligned (MuJoCo) time range,
where all streams have data.

The size of every panel is set by the layout dictionary (see DEFAULT_LAYOUT): the relative
column widths and row heights of the 2 X 2 grid, or an explicit rectangle per panel.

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
import copy
import math
import os

import cv2
import numpy as np
import matplotlib as mpl
import tqdm
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

from .. import meta_session
from ..tools import forces, io, misc, plotting, reprojection, video
from ..tools.constants import DIGITS, LPS_NAME, RPS_NAME
from ..tools.logs import rs, ws
from ..tools.materialsio_colors import materialsio_colors_rgb as micolors

# panel names in the 2 X 2 grid, top row first
PANEL_GRID = (('camera', 'mujoco'),
              ('pressure', 'forces'))

# Layout of the figure.  Pass a dictionary with any subset of these keys to override them.
DEFAULT_LAYOUT = {
    'figsize': (16, 9),  # inches; the video resolution is figsize * dpi pixels
    'dpi': 120,
    'width_ratios': (1, 1),  # relative widths of the left and right columns
    'height_ratios': (1, 1),  # relative heights of the top and bottom rows
    'margins': (0.005, 0.005, 0.005, 0.005),  # left, bottom, right, top; figure fractions
    'spacing': (0.005, 0.01),  # horizontal, vertical gaps between panels; figure fractions
    # explicit [left, bottom, width, height] (figure fractions) of any panel, replacing its
    # place in the grid, e.g. {'camera': [0, 0.4, 0.6, 0.6]}
    'panel_rects': {},
    # padding inside a panel, (left, bottom, right, top) fractions of the panel, e.g. for the
    # tick labels of the force axes
    'insets': {'forces': (0.08, 0.13, 0.03, 0.04)},
    'pressure_gap': 0.04,  # gap between the two sensors, fraction of the pressure panel width
    'camera_gap': 0.01,  # gap between two cameras, fraction of the camera panel width
    # (x_min, x_max, y_min, y_max) pixels to show from the MuJoCo video, any entry None -- the
    # frame edge; the camera ranges are arguments of render_trial_overview
    'mujoco_crop': None,
    'marker_size': 20,  # points^2 of the 2D markers
    'marker_cmap': 'gist_rainbow',
    # sensel display level (force / max force) ** power, as FORCE_POWER_TRANSFORM_FOR_MAP of
    # manually_label_forces (animate_grasp uses 0.25)
    'pressure_power': 0.5,
    # 'sensor' -- max force of each sensor over the trial (as the manual labelling and
    # animate_grasp), 'total' -- max over both sensors
    'pressure_normalize': 'sensor',
    # 'saturation' -- white to the digit colour, 'intensity' -- black to the digit colour
    'pressure_shading': 'saturation',
    'font_size': 10,
    'show_labels': True,  # panel name labels and the time stamp
}

# sensors whose matrix is mirrored left-right so the hand is in the middle (as animate_grasp)
PS_INVERT_X = {LPS_NAME: False, RPS_NAME: True}
PS_LABELS = {LPS_NAME: 'medial', RPS_NAME: 'lateral'}

# shade of the materialsio colours used for the digits
DIGIT_COLOR_SHADE = 600

_LABEL_BBOX = {'boxstyle': 'round', 'fc': (1, 1, 1, 0.75), 'ec': (1, 1, 1, 0.75)}


# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------
def resolve_layout(layout=None):
    '''DEFAULT_LAYOUT updated with the given keys ('panel_rects' and 'insets' are merged).'''
    resolved = copy.deepcopy(DEFAULT_LAYOUT)
    if layout is None:
        return resolved
    for k, v in layout.items():
        if k not in resolved:
            raise ValueError('Unknown layout key {}; known keys: {}.'.format(
                k, ', '.join(resolved.keys())))
        if k in ('panel_rects', 'insets'):
            resolved[k].update(v)
        else:
            resolved[k] = v
    return resolved


def compute_panel_rects(layout):
    '''Figure-fraction [left, bottom, width, height] of each panel: {panel name: rect}.'''
    grid = plotting.grid_axes_rects(
        layout['width_ratios'], layout['height_ratios'],
        margins=layout['margins'], spacing=layout['spacing'])
    rects = {}
    for names_row, rects_row in zip(PANEL_GRID, grid):
        for name, rect in zip(names_row, rects_row):
            rects[name] = list(layout['panel_rects'].get(name, rect))
    for name, padding in layout['insets'].items():
        rects[name] = plotting.inset_rect(rects[name], padding)
    return rects


def digit_colors():
    '''RGB colour of every DIGITS group (including the unclaimed one), in DIGITS order.'''
    return [micolors[d['c']][DIGIT_COLOR_SHADE] for d in DIGITS.values()]


# ---------------------------------------------------------------------------
# Data loading -- everything on the trial's TTL time base
# ---------------------------------------------------------------------------
def camera_frame_times(trial, mstruct, num_frames):
    '''TTL time of every camera frame: ttl_to_ja_start + i / fps.'''
    ttl_to_ja_start = float(getattr(trial, 'ttl_to_ja_start', math.nan))
    if not np.isfinite(ttl_to_ja_start):
        raise ValueError('Trial {} has no camera offset (ttl_to_ja_start).'.format(
            trial.trial_number))
    return ttl_to_ja_start + np.arange(num_frames) / float(mstruct['fps'])


def mujoco_frame_times(trial):
    '''TTL time of every MuJoCo video frame: the aligned joint angles time points.'''
    times, _, _ = io.import_joint_angles(trial.post_kinematic_filename_csv)
    return np.asarray(times, dtype=float)


def markers_on_video_frames(frame_numbers, points, num_frames):
    '''Marker points indexed by video frame: NFrames X NBodyparts X 2, NaN where missing.'''
    out = np.full((num_frames,) + np.shape(points)[1:], np.nan)
    frame_numbers = np.asarray(frame_numbers, dtype=int)
    keep = (frame_numbers >= 0) & (frame_numbers < num_frames)
    out[frame_numbers[keep]] = np.asarray(points)[keep]
    return out


def load_camera_markers(trial, camera, source, num_frames, threshold=None):
    '''2D marker locations in the image of a camera, per video frame.

    Arguments:
        trial {TrialInfo}
        camera {str} -- camera key (in mstruct['cameras']).
        source {str or None} -- '2d': DeepLabCut 2D labels of the camera
            (trial.get_2d_filenames()); '3d': the 3D markers (trial.markers_3D_filename_csv)
            reprojected with the JARVIS calibration of the camera; None: no markers.
        num_frames {int} -- number of frames in the camera video.
    Keyword Arguments:
        threshold {float or None} -- likelihood threshold for the '2d' labels.
    Returns a tuple of:
        bodyparts {list of str or None}
        points {ndarray NFrames X NBodyparts X 2 or None} -- image coordinates, pixels.
    '''
    if source is None:
        return None, None

    if source == '2d':
        filename = trial.get_2d_filenames()[camera]
        if filename is None:
            raise ValueError('No 2D marker file matching {}.'.format(
                trial.markers_2D_filemasks[camera]))
        bodyparts, frame_numbers, points, _ = io.import_dlc_csv(filename, threshold=threshold)

    elif source == '3d':
        if not os.path.isfile(trial.markers_3D_filename_csv):
            raise ValueError('3D marker file {} does not exist.'.format(
                trial.markers_3D_filename_csv))
        calibration_filename = trial.get_jarvis_calibration_filenames()[camera]
        if calibration_filename is None:
            raise ValueError('No calibration matching {}.'.format(
                trial.jarvis_calibration_filemasks[camera]))
        frame_numbers, data = io.import_triangulated_csv(trial.markers_3D_filename_csv)
        bodyparts = list(data.keys())
        # NFrames X NBodyparts X 3
        points3d = np.swapaxes(np.array([data[bp] for bp in bodyparts], dtype=float), 0, 1)
        points = reprojection.reproject_points(
            points3d.reshape(-1, 3), reprojection.import_jarvis_calibration(calibration_filename)
        ).reshape(points3d.shape[:2] + (2,))

    else:
        raise ValueError('Unknown marker source {}, use "2d", "3d" or None.'.format(source))

    return bodyparts, markers_on_video_frames(frame_numbers, points, num_frames)


def load_pressure_frames(trial, mstruct):
    '''Aligned pressure-sensor frames and their per-sensel digit maps.

    Returns a tuple of:
        times {ndarray} -- TTL time of the aligned frames.
        ps_matrices {dict} -- sensor name -> matrices NFrames X rows X cols.
        digit_maps {dict} -- sensor name -> NFrames X rows X cols index into DIGITS.
    '''
    if not trial.do_post_ps_files_exist():
        raise ValueError('Aligned pressure-sensor files of trial {} do not exist.'.format(
            trial.trial_number))
    if not trial.do_matched_contacts_files_exist():
        raise ValueError('Matched contacts of trial {} do not exist.'.format(trial.trial_number))

    times = None
    ps_matrices = {}
    digit_maps = {}
    for ps_name in mstruct['ps_dic'].keys():
        ps_times, matrices = io.import_matrices(trial.get_post_ps_filenames()[ps_name])
        matrices = np.asarray(matrices, dtype=float)
        matched_contacts = io.import_matched_contacts(trial.matched_contacts_filenames[ps_name])
        if len(matched_contacts) != len(matrices):
            ws('{}: {} matched-contact frames for {} aligned frames, truncating.'.format(
                ps_name, len(matched_contacts), len(matrices)))
        n = min(len(matched_contacts), len(matrices))
        if times is None:
            times = np.asarray(ps_times, dtype=float)[:n]
        elif n != len(times) or np.max(np.abs(np.asarray(ps_times)[:n] - times)) > 1e-6:
            raise ValueError('Aligned pressure sensors of trial {} are on different time '
                             'bases.'.format(trial.trial_number))
        ps_matrices[ps_name] = matrices[:n]
        digit_maps[ps_name] = forces.matched_contacts_group_maps(
            matched_contacts[:n], np.shape(matrices)[1:], groups=DIGITS)
    return times, ps_matrices, digit_maps


def load_force_traces(trial, ps_times, ps_matrices, digit_maps):
    '''Digit force traces: exported digit forces if present, else from the matched contacts.

    Returns a tuple of times {ndarray}, names {list of str}, traces {ndarray NDigits X NTimes}.
    '''
    if trial.does_digit_force_file_exist():
        return forces.load_digit_forces(trial)
    ws('Digit forces {} do not exist, summing them from the aligned sensors and matched '
       'contacts.'.format(trial.digit_forces_filename))
    names, traces = forces.group_force_traces(ps_matrices, digit_maps, groups=DIGITS)
    return ps_times, names, traces


def _event_offset(trial, align_to):
    '''TTL time used as 0 of the displayed time (0 -- the TTL pulse itself).'''
    if align_to is None:
        return 0.0
    offset = float(getattr(trial, align_to, math.nan))
    if not np.isfinite(offset):
        raise ValueError('Trial {} has no valid {} to align to.'.format(
            trial.trial_number, align_to))
    return offset


# ---------------------------------------------------------------------------
# Panels -- each one is created on its axes and redrawn by update(t), t in TTL time
# ---------------------------------------------------------------------------
def _clear_ticks(ax):
    ax.set_xticks([])
    ax.set_yticks([])


def _add_label(ax, text, layout):
    if layout['show_labels'] and text is not None:
        return ax.text(0.01, 0.98, text, ha='left', va='top', transform=ax.transAxes,
                       fontsize=layout['font_size'], zorder=np.inf, bbox=_LABEL_BBOX)
    return None


def crop_limits(crop, size):
    '''Axes limits ((x_left, x_right), (y_bottom, y_top)) showing the pixels of a crop.

    Arguments:
        crop {(x_min, x_max, y_min, y_max) or None} -- pixel ranges to show; None or an entry of
            None -- the frame edge.
        size {(int, int)} -- (width, height) of the frame.
    '''
    edges = (0, size[0], 0, size[1])
    if crop is None:
        crop = (None,) * 4
    x_min, x_max, y_min, y_max = [e if c is None else c for c, e in zip(crop, edges)]
    # pixel i spans [i - 0.5, i + 0.5]; image rows go down
    return (x_min - 0.5, x_max - 0.5), (y_max - 0.5, y_min - 0.5)


class VideoPanel:
    '''Frames of a video picked by time.'''
    def __init__(self, ax, reader, frame_times, label, layout, crop=None):
        self.ax = ax
        self.reader = reader
        self.frame_times = np.asarray(frame_times, dtype=float)
        self.tolerance = misc.sampling_period(self.frame_times)
        self.i_frame = -1

        _clear_ticks(ax)
        width, height = reader.size
        self.blank = np.full((height, width, 3), 255, dtype=np.uint8)
        self.image = ax.imshow(self.blank)
        xlim, ylim = crop_limits(crop, reader.size)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        self.label = _add_label(ax, label, layout)

    def update(self, t):
        self.i_frame = int(misc.nearest_indices(self.frame_times, t, tol=self.tolerance)[0])
        frame = self.reader.get_frame(self.i_frame) if self.i_frame >= 0 else None
        self.image.set_data(self.blank if frame is None else frame)


class CameraPanel(VideoPanel):
    '''Camera video with the optional 2D marker locations of the shown frame.'''
    def __init__(self, ax, reader, frame_times, label, layout, crop=None, markers=None):
        super().__init__(ax, reader, frame_times, label, layout, crop=crop)
        self.markers = markers
        self.scatter = None
        if markers is not None:
            cmap = mpl.colormaps[layout['marker_cmap']]
            n_markers = np.shape(markers)[1]
            self.marker_colors = np.array(
                [cmap(i / max(1, n_markers - 1)) for i in range(n_markers)])
            self.scatter = ax.scatter(
                [], [], s=layout['marker_size'], edgecolors='k', linewidths=0.5, zorder=10)

    def update(self, t):
        super().update(t)
        if self.scatter is None:
            return
        if 0 <= self.i_frame < len(self.markers):
            points = self.markers[self.i_frame]
            valid = np.all(np.isfinite(points), axis=1)
        else:
            points = np.zeros((0, 2))
            valid = np.zeros(0, dtype=bool)
        self.scatter.set_offsets(points[valid].reshape(-1, 2))
        self.scatter.set_facecolors(self.marker_colors[valid])


class PressurePanel:
    '''The pressure sensors side by side, sensels coloured by the matched digit.'''
    def __init__(self, fig, rect, ps_times, ps_matrices, digit_maps, layout):
        self.ps_times = np.asarray(ps_times, dtype=float)
        self.tolerance = misc.sampling_period(self.ps_times)
        self.ps_matrices = ps_matrices
        self.digit_maps = digit_maps
        self.colors = digit_colors()
        self.power = layout['pressure_power']
        self.shading = layout['pressure_shading']
        # normalization over the whole trial, per sensor or common to both
        self.vmax = {ps_name: float(np.max(m)) if np.size(m) > 0 else 0.0
                     for ps_name, m in ps_matrices.items()}
        if layout['pressure_normalize'] == 'total':
            total_vmax = max(self.vmax.values())
            self.vmax = {ps_name: total_vmax for ps_name in self.vmax.keys()}
        elif layout['pressure_normalize'] != 'sensor':
            raise ValueError('Unknown pressure_normalize {}, use "sensor" or "total".'.format(
                layout['pressure_normalize']))
        blank_value = 1.0 if self.shading == 'saturation' else 0.0

        ps_names = [n for n in (LPS_NAME, RPS_NAME) if n in ps_matrices]
        ps_names += [n for n in ps_matrices.keys() if n not in ps_names]
        self.axs = {}
        self.images = {}
        self.blanks = {}
        for ps_name, ax_rect in zip(ps_names, plotting.split_rect_horizontally(
                rect, len(ps_names), gap=layout['pressure_gap'])):
            ax = fig.add_axes(ax_rect)
            _clear_ticks(ax)
            n_rows, n_cols = np.shape(ps_matrices[ps_name])[1:]
            self.blanks[ps_name] = np.full((n_rows, n_cols, 3), blank_value)
            self.images[ps_name] = ax.imshow(self.blanks[ps_name])
            ax.set_ylim([-0.5, n_rows - 0.5])  # default is upside down
            if PS_INVERT_X.get(ps_name, False):
                ax.set_xlim([n_cols - 0.5, -0.5])  # monkey in the middle
            _add_label(ax, PS_LABELS.get(ps_name, ps_name), layout)
            self.axs[ps_name] = ax

    def update(self, t):
        i_frame = int(misc.nearest_indices(self.ps_times, t, tol=self.tolerance)[0])
        for ps_name, image in self.images.items():
            if i_frame < 0:
                image.set_data(self.blanks[ps_name])
                continue
            image.set_data(plotting.pressure_group_rgb(
                self.ps_matrices[ps_name][i_frame], self.digit_maps[ps_name][i_frame],
                self.colors, self.vmax[ps_name], power=self.power, shading=self.shading))


class ForcePanel:
    '''Force trace of every digit up to the current time.'''
    def __init__(self, ax, times, names, traces, time_range, time_offset, time_label, layout):
        self.ax = ax
        self.times = np.asarray(times, dtype=float)
        self.traces = np.asarray(traces, dtype=float)
        self.time_offset = time_offset
        self.i_start = int(np.searchsorted(self.times, time_range[0], side='left'))

        colors = digit_colors()
        digit_names = list(DIGITS.keys())
        self.lines = []
        for name in names:
            color = colors[digit_names.index(name)] if name in digit_names else 'k'
            self.lines.append(ax.plot([], [], color=color, label=name)[0])
        self.cursor = ax.axvline(time_range[0] - time_offset, color='k', linestyle='--',
                                 linewidth=0.8)

        in_range = (self.times >= time_range[0]) & (self.times <= time_range[1])
        max_force = np.max(self.traces[:, in_range]) if np.any(in_range) else 0
        ax.set_xlim([time_range[0] - time_offset, time_range[1] - time_offset])
        ax.set_ylim([0, max(max_force, 1e-6) * 1.05])
        ax.spines[['right', 'top']].set_visible(False)
        ax.set_xlabel('Time from {}, s'.format(time_label), fontsize=layout['font_size'])
        ax.set_ylabel('Force, N', fontsize=layout['font_size'])
        ax.tick_params(labelsize=layout['font_size'])
        ax.legend(loc='upper left', frameon=False, fontsize=layout['font_size'])

    def update(self, t):
        i_end = int(np.searchsorted(self.times, t, side='right'))
        i_start = min(self.i_start, i_end)
        for line, trace in zip(self.lines, self.traces):
            line.set_data(self.times[i_start:i_end] - self.time_offset, trace[i_start:i_end])
        self.cursor.set_xdata([t - self.time_offset] * 2)


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def output_frame_times(time_range, fps, speed, skip=0.0):
    '''TTL times shown in the output frames: ``speed`` seconds of data per second of video.

    The frames of the first ``skip`` seconds (of data) of the range are left out.
    '''
    step = speed / fps
    n_frames = int(np.floor((time_range[1] - time_range[0]) / step + 1e-9)) + 1
    times = time_range[0] + np.arange(n_frames) * step
    return times[times >= time_range[0] + skip - 1e-9]


def render_trial_overview(trial, mstruct, output_filename, cameras, camera_crops=None,
                          markers_source=None, marker_threshold=None, layout=None, fps=None,
                          speed=1.0, time_range=None, align_to=None, skip=0.0):
    '''Renders the four-panel overview video of a trial into ``output_filename``.

    Arguments:
        trial {TrialInfo} -- trial to render, with filenames generated.
        mstruct {dict} -- meta structure of the session.
        output_filename {str} -- mp4 to write.
        cameras {str or list of str} -- camera key(s) (in mstruct['cameras']) shown side by side
            in the top left.
    Keyword Arguments:
        camera_crops {list or None} -- (x_min, x_max, y_min, y_max) pixels shown of each camera,
            see crop_limits; None -- whole frames.
        markers_source {str or None} -- '2d', '3d' or None, see load_camera_markers.
        marker_threshold {float or None} -- likelihood threshold of the '2d' markers.
        layout {dict or None} -- overrides of DEFAULT_LAYOUT.
        fps {float or None} -- frame rate of the output video; camera rate if None.
        speed {float} -- seconds of data per second of video (0.25 -- 4 times slower).
        time_range {(float, float) or None} -- span to render in seconds relative to
            ``align_to``; the aligned (MuJoCo) time range if None.
        align_to {str or None} -- trial attribute (e.g. 'ttl_to_success_grasp') used as time 0
            of the displayed time and of ``time_range``; the TTL pulse if None.
        skip {float} -- seconds (of data) at the start of the time range left out of the video;
            the force axes still span the whole range.
    '''
    layout = resolve_layout(layout)
    if isinstance(cameras, str):
        cameras = [cameras]
    for camera in cameras:
        if camera not in trial.videos:
            raise ValueError('Unknown camera {}; available: {}.'.format(
                camera, ', '.join(trial.videos.keys())))
    if camera_crops is None:
        camera_crops = [None] * len(cameras)
    if len(camera_crops) != len(cameras):
        raise ValueError('{} camera crops for {} cameras.'.format(len(camera_crops), len(cameras)))
    if fps is None:
        fps = float(mstruct['fps'])
    time_offset = _event_offset(trial, align_to)
    time_label = 'TTL' if align_to is None else align_to

    # load streams
    rs('Loading data of trial {}.'.format(trial.trial_number))
    camera_readers = []
    camera_times = []
    camera_markers = []
    for camera in cameras:
        reader = video.VideoFrameReader(trial.videos[camera])
        camera_readers.append(reader)
        camera_times.append(camera_frame_times(trial, mstruct, reader.num_frames))
        camera_markers.append(load_camera_markers(
            trial, camera, markers_source, reader.num_frames, threshold=marker_threshold)[1])

    mujoco_reader = video.VideoFrameReader(trial.mujoco_video)
    mujoco_times = mujoco_frame_times(trial)
    if mujoco_reader.num_frames != len(mujoco_times):
        ws('MuJoCo video has {} frames for {} aligned time points, using the first {}.'.format(
            mujoco_reader.num_frames, len(mujoco_times),
            min(mujoco_reader.num_frames, len(mujoco_times))))
        mujoco_times = mujoco_times[:mujoco_reader.num_frames]

    ps_times, ps_matrices, digit_maps = load_pressure_frames(trial, mstruct)
    force_times, force_names, force_traces = load_force_traces(
        trial, ps_times, ps_matrices, digit_maps)

    # time base of the video
    if time_range is None:
        time_range = (mujoco_times[0], mujoco_times[-1])
    else:
        time_range = (time_range[0] + time_offset, time_range[1] + time_offset)
    frame_times = output_frame_times(time_range, fps, speed, skip=skip)
    if len(frame_times) == 0:
        raise ValueError('Nothing to render: skipping {} s of a {:.3f} s range.'.format(
            skip, time_range[1] - time_range[0]))
    rs('Rendering {} frames, {:.3f} to {:.3f} s from {} at {} fps and {}x speed.'.format(
        len(frame_times), frame_times[0] - time_offset, frame_times[-1] - time_offset,
        time_label, fps, speed))

    # figure
    fig = Figure(figsize=layout['figsize'], dpi=layout['dpi'], facecolor='w')
    FigureCanvasAgg(fig)
    rects = compute_panel_rects(layout)
    camera_rects = plotting.split_rect_horizontally(
        rects['camera'], len(cameras), gap=layout['camera_gap'])
    camera_panels = [
        CameraPanel(fig.add_axes(rect), reader, times,
                    'camera {}'.format(mstruct['cameras'][camera]), layout, crop=crop,
                    markers=markers)
        for camera, rect, reader, times, markers, crop in zip(
            cameras, camera_rects, camera_readers, camera_times, camera_markers, camera_crops)]
    panels = camera_panels + [
        VideoPanel(fig.add_axes(rects['mujoco']), mujoco_reader, mujoco_times, None,
                   layout, crop=layout['mujoco_crop']),
        PressurePanel(fig, rects['pressure'], ps_times, ps_matrices, digit_maps, layout),
        ForcePanel(fig.add_axes(rects['forces']), force_times, force_names, force_traces,
                   time_range, time_offset, time_label, layout),
    ]
    time_text = None
    if layout['show_labels']:
        # top right of the right-most camera
        time_ax = camera_panels[-1].ax
        time_text = time_ax.text(
            0.99, 0.98, '', ha='right', va='top', transform=time_ax.transAxes,
            fontsize=layout['font_size'], zorder=np.inf, bbox=_LABEL_BBOX)

    # render
    writer = None
    try:
        for t in tqdm.tqdm(frame_times, ncols=100, desc='Frames'):
            for panel in panels:
                panel.update(t)
            if time_text is not None:
                time_text.set_text('{:+.3f} s'.format(t - time_offset))
            frame = plotting.figure_to_rgb(fig)
            if writer is None:
                # size of the rendered canvas, (width, height)
                writer = video.open_video_writer(
                    output_filename, fps, (frame.shape[1], frame.shape[0]))
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    finally:
        if writer is not None:
            writer.release()
        for reader in camera_readers:
            reader.release()
        mujoco_reader.release()
    rs('Saved {}.'.format(output_filename))


def make_trial_overview_video(server, processed_server, session, trial_number, cameras=None,
                              camera_crops=None, markers_source=None, marker_threshold=None,
                              output=None, overwrite=False, layout=None, fps=None, speed=1.0,
                              time_range=None, align_to=None, skip=0.0, dup_index=None):
    """Renders the four-panel overview video (cameras, MuJoCo, pressure sensors, digit forces)
    of a trial.

    Arguments:
        server {str} --- Folder where the sessions are located.
        processed_server {str} --- Folder where the processed data from sessions are located.
        session {str} --- Session directory to use.
        trial_number {int} --- Trial to render.
        cameras {str or list of str} --- One or two camera keys (in the meta structure
            'cameras') to show side by side. The first camera if None.
        camera_crops {list} --- (x_min, x_max, y_min, y_max) pixels of each camera to show,
            entries of None -- the frame edge. Whole frames if None.
        markers_source {str} --- '2d' (DLC labels), '3d' (reprojected 3D markers) or None.
        marker_threshold {float} --- Likelihood threshold of the 2D labels.
        output {str} --- Output mp4. Defaults to trial.overview_video.
        overwrite {bool} --- Overwrites the video if it exists.
        layout {dict} --- Overrides of DEFAULT_LAYOUT (panel sizes etc).
        fps {float} --- Frame rate of the output. Camera rate if None.
        speed {float} --- Seconds of data per second of video.
        time_range {(float, float)} --- Span to render, seconds from `align_to`.
        align_to {str} --- Trial attribute to use as time 0 (e.g. 'ttl_to_success_grasp');
            the TTL pulse if None.
        skip {float} --- Seconds at the start of the time range left out of the video.
        dup_index {int} --- Occurrence of a duplicated trial number to use.
    """
    raw_ss = os.path.join(server, session)
    proc_ss = os.path.join(processed_server, session)
    mstruct, _, _, msession = meta_session.load_meta_information(raw_ss, proc_ss)

    trial = meta_session.find_trial(msession, trial_number, dup_index=dup_index)
    if trial is None:
        raise ValueError('Could not find trial {} in session {}.'.format(trial_number, session))

    if cameras is None:
        cameras = [list(mstruct['cameras'].keys())[0]]

    if output is None:
        output = trial.overview_video
    if os.path.exists(output) and not overwrite:
        ws('{} exists, use overwrite to replace it.'.format(output))
        return

    render_trial_overview(
        trial, mstruct, output, cameras, camera_crops=camera_crops,
        markers_source=markers_source, marker_threshold=marker_threshold, layout=layout,
        fps=fps, speed=speed, time_range=time_range, align_to=align_to, skip=skip)
