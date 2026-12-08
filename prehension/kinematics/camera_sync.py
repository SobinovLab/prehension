#!python3
# -*- coding: utf-8 -*-
"""
Temporal alignment of hardware-triggered multi-camera, multi-PC recordings.

Facts about the FLIR rig (verified on DaiquiriRH 2023, PimmsLH/PinotLH 2026 data):
  * All cameras are hardware triggered by one reference camera (constant period).
  * Every acquisition PC starts/stops recording on a network message, so cameras can start on
    different trigger pulses (usually 0-2 frames apart, sometimes more).
  * Per-trial camera csv has 'Frame #', 'Time stamp (msec)' (camera clock, precise) and
    'Global Time Stamp (msec)' (PC steady clock when the frame was handled; has a one-sided,
    sometimes growing, delay).
  * 'Frame #' has gaps for dropped frames. The mp4 contains max(Frame #) + 1 frames, i.e. the
    video frame index equals 'Frame #' and dropped frames are filled with duplicates.
  * The per-PC trial log 'trial_log_<serialA>_<serialB>[_...].csv' (in the cameras directory)
    has syncTrialStartTime of the same physical sync message in each PC's clock, which puts
    all PCs on one timeline.

The estimate below takes the lower envelope of (global stamp - sync start - period * frame#)
as the time of frame 0, and rounds the difference to the reference camera into an integer
frame shift. Video frame k of camera c then corresponds to common index k + shift[c].

Copyright (C) 2026 Anton Sobinov
https://github.com/SobinovLab/prehension

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.
"""
import glob
import os

import numpy as np


def read_camera_csv(path):
    '''Reads per-trial camera csv into a dict of numpy arrays.'''
    d = np.genfromtxt(path, delimiter=',', skip_header=1)
    if d.ndim == 1:
        d = d[None, :]
    return {'frame': d[:, 0].astype(int), 'cam_ts': d[:, 1], 'global_ts': d[:, 2]}


def read_trial_logs(cameras_dir):
    '''Returns {camera_name ('cam<serial>'): array of rows [trial, startedRecording,
    syncTrialStartTime, syncTrialEndTime, finishedRecording]} from per-PC trial logs.'''
    logs = {}
    for f in glob.glob(os.path.join(cameras_dir, 'trial_log_*.csv')):
        base = os.path.splitext(os.path.basename(f))[0]
        serials = base.split('_')[2:]
        try:
            d = np.genfromtxt(f, delimiter=',', skip_header=1)
        except Exception:
            continue
        if d.size == 0:
            continue
        if d.ndim == 1:
            d = d[None, :]
        for s in serials:
            logs['cam' + s] = d[:, :5]
    return logs


def trial_alignment(csv_paths, logs, trial_number, ref=None):
    '''Estimates per-camera integer frame shifts for one trial.

    Arguments:
        csv_paths {dict} -- camera key -> per-trial camera csv path. Camera keys are matched to
            trial log keys by the 'cam<serial>' basename of the csv.
        logs {dict} -- output of read_trial_logs. Cameras without a log row use sync time 0.
        trial_number {int}

    Keyword Arguments:
        ref {key} -- reference camera key (default: first sorted key).

    Returns:
        dict camera key -> {'shift', 'shift_float', 'residual_frames', 't0_ms', 'period_ms',
        'n_frames', 'n_dropped', 'valid' (bool mask over video frames)}.
    '''
    out = {}
    for cam, p in sorted(csv_paths.items(), key=lambda kv: str(kv[0])):
        c = read_camera_csv(p)
        fn, gts, cts = c['frame'], c['global_ts'], c['cam_ts']
        dfn = np.diff(fn)
        ok = dfn > 0
        period = np.median(np.diff(cts)[ok] / dfn[ok]) if ok.any() else np.nan
        sync0 = 0.0
        log_key = os.path.splitext(os.path.basename(p))[0]
        if log_key in logs:
            L = logs[log_key]
            rows = L[L[:, 0] == trial_number]
            if len(rows) > 0:
                sync0 = rows[-1, 2]
        resid = gts - sync0 - period * fn
        t0 = np.percentile(resid, 1)  # lower envelope: delays are one-sided
        n = int(fn.max()) + 1
        valid = np.zeros(n, dtype=bool)
        valid[fn] = True
        out[cam] = {'t0_ms': float(t0), 'period_ms': float(period), 'n_frames': n,
                    'valid': valid, 'n_dropped': int(n - len(np.unique(fn)))}
    if len(out) == 0:
        return out
    if ref is None:
        ref = sorted(out, key=str)[0]
    per = np.nanmedian([v['period_ms'] for v in out.values()])
    for cam, v in out.items():
        sf = (v['t0_ms'] - out[ref]['t0_ms']) / per
        v['shift_float'] = float(sf)
        v['shift'] = int(np.round(sf))
        v['residual_frames'] = float(sf - np.round(sf))
    return out


def no_alignment(video_frame_counts):
    '''Alignment structure for frame-index alignment (legacy behaviour).'''
    return {cam: {'shift': 0, 'shift_float': 0., 'residual_frames': 0., 't0_ms': 0.,
                  'period_ms': np.nan, 'n_frames': int(n), 'valid': np.ones(int(n), dtype=bool),
                  'n_dropped': 0}
            for cam, n in video_frame_counts.items()}


def trial_alignment_from_trial(trial, mstruct, cameras=None):
    '''Convenience wrapper using TrialInfo.videos_logs and the session cameras directory.

    Returns None if the per-trial camera csvs are missing.'''
    cameras = cameras if cameras is not None else list(trial.videos_logs.keys())
    csv_paths = {k: trial.videos_logs[k] for k in cameras}
    if not all(os.path.isfile(p) for p in csv_paths.values()):
        return None
    logs = read_trial_logs(mstruct['images_dir'])
    if len(logs) == 0 and mstruct['videos_dir'] != mstruct['images_dir']:
        logs = read_trial_logs(mstruct['videos_dir'])
    return trial_alignment(csv_paths, logs, trial.trial_number)


def global_range(alignment):
    '''Common-index range [start, end) covered by at least one camera, clipped at 0 (the
    reference camera's first frame).'''
    s = max(0, min(v['shift'] for v in alignment.values()))
    e = max(v['shift'] + v['n_frames'] for v in alignment.values())
    return s, e


def estimate_fps(alignment):
    '''Frame rate from the camera clocks, or None.'''
    per = np.nanmedian([v['period_ms'] for v in alignment.values()])
    return None if not np.isfinite(per) or per <= 0 else 1000. / per
