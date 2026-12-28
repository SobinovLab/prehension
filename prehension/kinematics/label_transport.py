#!python3
# -*- coding: utf-8 -*-
"""
Mark transport events and ball properties in synchronized camera views.

Shows two synchronized camera views per trial with a frame slider.  The TTL-relative times
of first contact, ball lift and ball release are marked at the current frame, and the ball
weight and texture are chosen with buttons; the status line warns when the marked events
are out of order.  Rows are saved to transport_trials.csv (tools.transport) in the
processed session.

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
from contextlib import ExitStack
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, Slider
import numpy as np

from .. import meta_session
from ..tools import transport
from ..tools.logs import ws
from ..tools.video import force_reference_cameras, synchronized_frame_grid
from . import camera_sync


def _camera_keys(mstruct, cameras):
    names = {name: key for key, name in mstruct['cameras'].items()}
    if cameras is None:
        preferred = force_reference_cameras(mstruct['hand'])
        cameras = [name for name in preferred if name in names]
        cameras += [name for name in sorted(names) if name not in cameras]
        cameras = cameras[:2]
    if len(set(cameras)) != 2 or any(name not in names for name in cameras):
        raise ValueError('Choose two cameras with --cameras from {}'.format(sorted(names)))
    return [names[name] for name in cameras]


def _style_selection(widget, selected):
    widget.label.set_fontweight('bold' if selected else 'normal')
    for spine in widget.ax.spines.values():
        spine.set_linewidth(3 if selected else .8)
        spine.set_color('#123c69' if selected else '#87919b')


def _show_maximized(fig):
    """Restore the native window frame before maximizing the displayed figure."""
    manager = fig.canvas.manager
    window = getattr(manager, 'window', None)
    if hasattr(window, 'wm_state'):  # Tk
        window.attributes('-fullscreen', False)
        window.overrideredirect(False)
        window.resizable(True, True)
        # Matplotlib deiconifies Tk windows on first show. Maximize after that step.
        manager.show()
        if window.tk.call('tk', 'windowingsystem') == 'x11':
            window.after_idle(window.attributes, '-zoomed', True)
        else:
            window.after_idle(window.wm_state, 'zoomed')
    elif hasattr(window, 'showMaximized'):  # Qt
        from matplotlib.backends.qt_compat import QtCore

        flags = getattr(QtCore.Qt, 'WindowType', QtCore.Qt)
        window.setWindowFlags(flags.Window | flags.WindowTitleHint | flags.WindowSystemMenuHint
                              | flags.WindowMinMaxButtonsHint | flags.WindowCloseButtonHint)
        window.showNormal()
        QtCore.QTimer.singleShot(0, window.showMaximized)
    elif hasattr(window, 'Maximize'):  # wx
        window.ShowFullScreen(False)
        window.Maximize()
    plt.show(block=True)


def _label_trial(trial, keys, names, videos, logs, row, save, position, total):
    times, indices = synchronized_frame_grid(trial, keys, videos, logs)
    fig, axes = plt.subplots(1, 2, figsize=(12, 7))
    fig.subplots_adjust(bottom=.39, top=.88, left=.02, right=.98, wspace=.02)
    for ax, name in zip(axes, names):
        ax.set_title(name)
        ax.set_axis_off()
    fig.suptitle('{}    {}    |    Trial {} / {}'.format(
        trial.session, trial.trial_name, position, total))
    progress = fig.add_axes([.32, .929, .36, .009])
    progress.set_axis_off()
    progress.axvspan(0, 1, color='#e1e6eb')
    progress.axvspan(0, position / total, color='#28765c')
    progress.set_xlim(0, 1)
    images = [ax.imshow(np.zeros((2, 2, 3), dtype=np.uint8)) for ax in axes]
    status = fig.text(.5, .345, '', ha='center')
    initial = next((float(row[k]) for k in transport.EVENTS if row[k]), times[0])
    slider = Slider(fig.add_axes([.13, .29, .71, .035]), 'Frame', 0, max(1, len(times) - 1),
                    valinit=int(np.argmin(abs(times - initial))), valstep=1)
    widgets = []
    advance = False
    readable = False

    def update_status():
        i = min(int(slider.val), len(times) - 1)
        notes = ('' if readable else '   Frame unavailable',
                 '   Events out of order' if transport.events_out_of_order(row) else '')
        status.set_text('{:.4f} s from TTL{}{}'.format(times[i], *notes))

    def display(value):
        nonlocal readable
        i = min(int(value), len(times) - 1)
        readable = True
        for ax, image, video, frames in zip(axes, images, videos, indices):
            video.set(cv2.CAP_PROP_POS_FRAMES, int(frames[i]))
            ok, frame = video.read()
            readable &= ok
            image.set_visible(ok)
            if ok:
                h, w = frame.shape[:2]
                image.set_data(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                image.set_extent((0, w, h, 0))
                ax.set(xlim=(0, w), ylim=(h, 0))
        update_status()
        fig.canvas.draw_idle()

    def button(x, y, width, label, color='#eff2f5'):
        widget = Button(fig.add_axes([x, y, width, .055]), label,
                        color=color, hovercolor='#d7e6f6')
        widgets.append(widget)
        return widget

    def show_event(event, widget):
        label = event.replace('_', ' ').capitalize()
        if row[event]:
            label += '  {} s'.format(row[event])
        widget.label.set_text(label)
        _style_selection(widget, bool(row[event]))

    def mark(event, widget, clear=False):
        if clear:
            row[event] = ''
        elif readable:
            i = min(int(slider.val), len(times) - 1)
            row[event] = '{:.6f}'.format(times[i])
        show_event(event, widget)
        update_status()
        fig.canvas.draw_idle()

    for j, event in enumerate(transport.EVENTS):
        x = .04 + .315 * j
        widget = button(x, .205, .231, '')
        show_event(event, widget)
        widget.on_clicked(lambda _, k=event, w=widget: mark(k, w))
        button(x + .237, .205, .053, 'Clear').on_clicked(
            lambda _, k=event, w=widget: mark(k, w, clear=True))

    def choose(feature, value):
        row[feature] = '' if row[feature] == value else value
        for option, widget in choices[feature].items():
            _style_selection(widget, row[feature] == option)
        fig.canvas.draw_idle()

    choices = {}
    colors = {'teal': '#5cc4bc', 'yellow': '#ffdf5b', 'red': '#f5847e'}
    hatches = {'smooth': '', 'mid': '..', 'rough': 'xxxx'}
    for j, (feature, options) in enumerate(transport.BALL.items()):
        x = .04 + j * .475
        fig.text(x, .163, feature.capitalize())
        choices[feature] = {}
        for k, value in enumerate(options):
            widget = button(x + k * .15, .093, .14, value, colors.get(value, '#eff2f5'))
            if feature == 'texture':
                widget.ax.patch.set_edgecolor('#adb9c5')
                widget.ax.patch.set_hatch(hatches[value])
            else:
                widget.hovercolor = colors[value]
            _style_selection(widget, row[feature] == value)
            widget.on_clicked(lambda _, f=feature, v=value: choose(f, v))
            choices[feature][value] = widget

    def finish(go_next):
        nonlocal advance
        advance = go_next
        plt.close(fig)

    def save_and_close(go_next):
        try:
            save(row)
        except (OSError, ValueError) as exc:
            status.set_text('Could not save: {}'.format(exc))
            fig.canvas.draw_idle()
            return
        if go_next or all(row.values()) or position == total:
            finish(go_next)
            return

        slider.set_active(False)
        for widget in widgets:
            widget.set_active(False)
        for widget in actions:
            widget.ax.set_visible(False)
        fig.text(.04, .033, 'Incomplete trial saved. Move on to the next trial?')
        button(.60, .015, .16, 'Yes').on_clicked(lambda _: finish(True))
        button(.78, .015, .18, 'No, exit').on_clicked(lambda _: finish(False))
        fig.canvas.draw_idle()

    exit_button = button(.49, .015, .10, 'Exit')
    save_exit = button(.605, .015, .16, 'Save and Exit')
    save_next = button(.78, .015, .18, 'Save and Next', '#bce5d5')
    actions = (exit_button, save_exit, save_next)
    exit_button.on_clicked(lambda _: finish(False))
    save_exit.on_clicked(lambda _: save_and_close(False))
    save_next.on_clicked(lambda _: save_and_close(True))

    def step(event):
        if slider.active and event.key in ('left', 'right'):
            delta = 1 if event.key == 'right' else -1
            slider.set_val(np.clip(int(slider.val) + delta, 0, len(times) - 1))

    slider.on_changed(display)
    fig.canvas.mpl_connect('key_press_event', step)
    display(slider.val)
    _show_maximized(fig)
    return advance


def label_transport(server, processed_server, session, trials=None, cameras=None, unset=False,
                    successful_only=True):
    """Label the selected trials one by one; transport_trials.csv keeps a row for every trial.

    Shows only the successful trials unless successful_only is False; `trials` (trial
    numbers) and `unset` (trials missing an event or property) narrow the selection further.
    """
    processed = Path(processed_server) / session
    mstruct, _, _, all_trials = meta_session.load_meta_information(
        str(Path(server) / session), str(processed))
    path = processed / transport.FILENAME
    rows = transport.initialize_annotations(path, all_trials)
    selected = [trial for trial in all_trials
                if (trial.success or not successful_only)
                and (not trials or trial.trial_number in trials)
                and (not unset or not all(rows[transport.trial_id(trial)].values()))]
    if not selected:
        print('No trials match the selection.')
        return
    selected.sort(key=lambda t: (t.trial_number, t.dup_index))
    keys = _camera_keys(mstruct, cameras)
    names = [mstruct['cameras'][key] for key in keys]
    logs = camera_sync.read_trial_logs(mstruct['images_dir'])
    if not logs and mstruct['videos_dir'] != mstruct['images_dir']:
        logs = camera_sync.read_trial_logs(mstruct['videos_dir'])

    def save(row):
        latest = transport.read_annotations(path)
        key = row['trial_id']
        if latest[key] != rows[key]:
            raise ValueError('Trial {} changed on disk. Reopen the labeler.'.format(key))
        latest[key] = row
        transport.write_annotations(path, latest)

    for position, trial in enumerate(selected, start=1):
        with ExitStack() as stack:
            videos = []
            for key in keys:
                video = cv2.VideoCapture(trial.videos[key])
                stack.callback(video.release)
                videos.append(video)
            try:
                advance = _label_trial(trial, keys, names, videos, logs,
                                       rows[transport.trial_id(trial)].copy(), save,
                                       position, len(selected))
            except ValueError as exc:
                ws('Skipping {}: {}'.format(trial.trial_name, exc))
                continue
            if not advance:
                break
