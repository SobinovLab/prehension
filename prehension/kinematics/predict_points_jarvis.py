#!python3
# -*- coding: utf-8 -*-
"""
Runs trained Jarvis (JARVIS-HybridNet) networks on trials and produces 3D marker files in the
same format as the NCams/DLC triangulation, plus OpenSim IK setup files. Tested on Python 3.11
with torch 2.3 (cu118) and the craman96 fork of JARVIS-HybridNet.

Changes in 2026-11 (relative to the first version):
  * Cameras are temporally aligned with per-trial camera csvs and per-PC trial logs
    (camera_sync). Multi-PC rigs start cameras on different trigger pulses; feeding
    frame-index-aligned images to HybridNet misaligns views.
  * Several Jarvis projects (e.g. Hand_Only + Arm_Only + Sensors_Only) can be run on the same
    trial and merged into one marker set (first project wins for duplicated keypoints).
  * Per-camera 2D keypoints are extracted from the HybridNet 2D heatmaps and saved (npz) for
    quality control (2D/3D consistency, reprojection error).
  * Optional calibration directory override (calibrations computed outside the session folder),
    optional output (processed) directory override, frame range, fps fallback from camera clocks.
  * Fixed filtering in convert_jarvis (only z was filtered, repeatedly) and vectorized it.
  * The world frame of the 3D output follows the calibration. Use rotation='ncams' for
    calibrations in the NCams board convention so the trc matches the DLC/NCams path.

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
import concurrent.futures
import copy
import csv
import glob
import json
import os

import cv2
import numpy as np
import tqdm
from astropy.convolution import convolve, Gaussian1DKernel

from .. import meta_session
from ..tools import io
from ..tools import filters
from ..tools.logs import rs, ws

from . import camera_sync
from . import inverse_kinematics


# --------------------------------------------------------------------------------------------
# Jarvis model handling
# --------------------------------------------------------------------------------------------
def _import_jarvis():
    '''Jarvis/torch are imported lazily so that conversion-only runs do not need a GPU.'''
    import torch
    from jarvis.config.project_manager import ProjectManager
    from jarvis.prediction.jarvis3D import JarvisPredictor3D
    from jarvis.utils.reprojection import ReprojectionTool
    return torch, ProjectManager, JarvisPredictor3D, ReprojectionTool


def find_calibration_files(mstruct, calibration_dir=None):
    '''Returns {camera_id: calib yaml path or None} for all session cameras.'''
    calibration_dir = calibration_dir or mstruct['calibration']
    calib_paths = {}
    for camid in mstruct['cameras']:
        found = glob.glob(os.path.join(calibration_dir, f'calib_*{camid}.yaml'))
        if len(found) > 1:
            ws(f'Found more than one calibration file for camera {camid} in {calibration_dir},'
               ' using first.')
        calib_paths[camid] = found[0] if len(found) > 0 else None
    return calib_paths


MIRROR_M = np.diag([-1., 1., 1.])  # world reflection x -> -x (also camera x-axis flip)


def mirror_calibration_file(src, dst, image_width):
    '''Writes the Jarvis calibration of a virtual camera that sees the horizontally flipped
    image of the world reflected by x -> -x.

    For flipped images u' = W - 1 - u, the scene looks like its mirror image (a right hand
    looks like a left hand). With K' (cx' = W - 1 - cx), R_cv' = F R_cv M, t' = F t
    (F = M = diag(-1, 1, 1)), the reflected point X' = M X projects to u' exactly, so a network
    trained on left hands sees left hands in 2D AND in 3D, and X = M X' recovers the true
    position. Radial distortion (k1, k2) is symmetric and unchanged.
    Jarvis storage: intrinsicMatrix = K^T, R = R_cv^T, T = t.
    '''
    fs = cv2.FileStorage(src, cv2.FILE_STORAGE_READ)
    Ks = fs.getNode('intrinsicMatrix').mat()
    dist = fs.getNode('distortionCoefficients').mat()
    Rj = fs.getNode('R').mat()
    T = fs.getNode('T').mat().reshape(3, 1)
    fs.release()
    K = Ks.T.copy()
    K[0, 2] = image_width - 1 - K[0, 2]
    R_cv = Rj.T
    R_cv2 = MIRROR_M @ R_cv @ MIRROR_M
    T2 = MIRROR_M @ T
    out = cv2.FileStorage(dst, cv2.FILE_STORAGE_WRITE)
    out.write('intrinsicMatrix', K.T)
    out.write('distortionCoefficients', dist)
    out.write('R', R_cv2.T)
    out.write('T', T2)
    out.release()


def get_calibrations(mstruct, calibration_dir=None, missing='error', mirror=False,
                     image_width=None, mirror_dir=None):
    '''Builds a Jarvis ReprojectionTool for the session cameras.

    Arguments:
        missing {'error', 'blank'} -- what to do with cameras that have no calibration. 'blank'
            keeps the camera slot (the network needs a fixed number of cameras) with a copy of
            another camera's calibration; its images are replaced with black frames.
        mirror {bool} -- build the mirrored (virtual) cameras, see mirror_calibration_file.
            Mirrored yamls are written into mirror_dir (a local temporary directory).
    Returns (reproTool, camera_ids in network order, list of blanked camera ids).
    '''
    _, _, _, ReprojectionTool = _import_jarvis()
    calib_paths = find_calibration_files(mstruct, calibration_dir)
    blank = [k for k, v in calib_paths.items() if v is None]
    if len(blank) > 0:
        if missing != 'blank':
            raise ValueError(f'Calibration for cameras {blank} in '
                             f'{calibration_dir or mstruct["calibration"]} not found.')
        donor = [v for v in calib_paths.values() if v is not None][0]
        for k in blank:
            calib_paths[k] = donor
        ws(f'Cameras {blank} have no calibration; they will be fed black images.')
    if mirror:
        if image_width is None or mirror_dir is None:
            raise ValueError('Mirroring needs image_width and mirror_dir.')
        os.makedirs(mirror_dir, exist_ok=True)
        mirrored = {}
        for k, v in calib_paths.items():
            dst = os.path.join(mirror_dir, f'calib_cam{k}.yaml')
            mirror_calibration_file(v, dst, image_width)
            mirrored[k] = dst
        calib_paths = mirrored
    # ReprojectionTool keeps dict order -> network camera order
    repro = ReprojectionTool(calib_paths={str(k): v for k, v in calib_paths.items()})
    return repro, list(calib_paths.keys()), blank


def load_jarvis_project(jarvis_proj):
    _, ProjectManager, _, _ = _import_jarvis()
    pm = ProjectManager()
    if not pm.load(jarvis_proj):
        raise ValueError(f'Could not load Jarvis project {jarvis_proj}.')
    # Jarvis merges every project into one global config object; clone so that several
    # projects can be used side by side.
    return pm.get_cfg().clone()


def make_predictor(proj_cfg, weights_center_detect='latest', weights_hybridnet='latest'):
    _, _, JarvisPredictor3D, _ = _import_jarvis()
    predictor = JarvisPredictor3D(proj_cfg, weights_center_detect, weights_hybridnet, 'off')
    predictor.eval()
    return predictor


def jarvis_forward(predictor, imgs, repro):
    '''Same as JarvisPredictor3D.forward, but also returns per-camera 2D keypoints.

    Returns (points3D (J,3) or None, confidences (J,) or None, points2D (C,J,2) or None,
    peaks2D (C,J) or None, num_cams_detect).
    '''
    torch = _import_jarvis()[0]
    from torchvision import transforms

    p = predictor
    cameraMatrices = repro.cameraMatrices
    intrinsicMatrices = repro.intrinsicMatrices
    distortionCoefficients = repro.distortionCoefficients
    p.reproTool.cameraMatrices = cameraMatrices
    p.reproTool.intrinsicMatrices = intrinsicMatrices
    p.reproTool.distortionCoefficients = distortionCoefficients

    dev = torch.device('cuda')
    img_size = torch.tensor([imgs.shape[3], imgs.shape[2]], device=dev)
    downsampling_scale = torch.tensor([
        imgs.shape[3] / float(p.center_detect_img_size),
        imgs.shape[2] / float(p.center_detect_img_size)], device=dev).float()

    imgs_resized = transforms.functional.resize(
        imgs, [p.center_detect_img_size, p.center_detect_img_size])
    imgs_resized = (imgs_resized - p.transform_mean) / p.transform_std
    outputs = p.centerDetect(imgs_resized)
    heatmaps_gpu = outputs[1].view(outputs[1].shape[0], outputs[1].shape[1], -1)
    m = heatmaps_gpu.argmax(2).view(heatmaps_gpu.shape[0], heatmaps_gpu.shape[1], 1)
    preds = torch.cat((m % outputs[1].shape[2], m // outputs[1].shape[3]), dim=2)
    maxvals = heatmaps_gpu.gather(2, m)
    num_cams_detect = int(torch.numel(maxvals[maxvals > 50]))
    maxvals = maxvals / 255.

    if num_cams_detect < 2:
        return None, None, None, None, num_cams_detect

    center3D = p.reproTool.reconstructPoint(
        (preds.reshape(p.num_cameras, 2) * (downsampling_scale * 2)).transpose(0, 1), maxvals)
    centerHMs = p.reproTool.reprojectPoint(center3D.unsqueeze(0)).int()
    centerHMs[:, 0] = torch.clamp(centerHMs[:, 0], p.bbox_hw, img_size[0] - p.bbox_hw)
    centerHMs[:, 1] = torch.clamp(centerHMs[:, 1], p.bbox_hw, img_size[1] - p.bbox_hw)

    imgs_cropped = torch.zeros((p.num_cameras, 3, p.bounding_box_size, p.bounding_box_size),
                               device=dev)
    for i in range(p.num_cameras):
        imgs_cropped[i] = imgs[i, :,
                               centerHMs[i, 1] - p.bbox_hw:centerHMs[i, 1] + p.bbox_hw,
                               centerHMs[i, 0] - p.bbox_hw:centerHMs[i, 0] + p.bbox_hw]
    imgs_cropped = (imgs_cropped - p.transform_mean) / p.transform_std

    _, heatmaps_padded, points3D, confidences = p.hybridNet(
        imgs_cropped.unsqueeze(0), img_size, centerHMs.unsqueeze(0),
        center3D.int().unsqueeze(0), cameraMatrices.unsqueeze(0),
        intrinsicMatrices.unsqueeze(0), distortionCoefficients.unsqueeze(0))

    # 2D peaks: padded heatmap index i <-> image coordinate 2 * i + centerHM - bbox_hw
    # (see jarvis.hybridnet.repro_layer.ReprojectionLayer.reprojectPoints)
    hm = heatmaps_padded[0]  # (C, J, H+2, W+2)
    C, J, Hh, Wh = hm.shape
    flat = hm.reshape(C, J, -1)
    pk, idx = flat.max(dim=2)
    iy = (idx // Wh).float()
    ix = (idx % Wh).float()
    # sub-pixel refinement with a 3x3 weighted centroid
    iyc = torch.clamp(iy.long(), 1, Hh - 2)
    ixc = torch.clamp(ix.long(), 1, Wh - 2)
    sx = torch.zeros_like(ix)
    sy = torch.zeros_like(iy)
    sw = torch.zeros_like(ix)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            w = torch.gather(flat, 2, ((iyc + dy) * Wh + (ixc + dx)).unsqueeze(2)).squeeze(2)
            w = torch.clamp(w, min=0)
            sx += w * (ixc + dx)
            sy += w * (iyc + dy)
            sw += w
    ok = sw > 0
    ix = torch.where(ok, sx / torch.clamp(sw, min=1e-9), ix)
    iy = torch.where(ok, sy / torch.clamp(sw, min=1e-9), iy)
    u = 2 * ix + (centerHMs[:, 0:1].float() - p.bbox_hw)
    v = 2 * iy + (centerHMs[:, 1:2].float() - p.bbox_hw)
    points2D = torch.stack([u, v], dim=2)

    return (points3D.squeeze(0), confidences.squeeze(0), points2D, pk / 255.,
            num_cams_detect)


# --------------------------------------------------------------------------------------------
# Video reading with temporal alignment
# --------------------------------------------------------------------------------------------
class AlignedVideoReader:
    '''Reads time-aligned frames from several videos.

    Common index g corresponds to video frame g - shift[cam] of each camera. Cameras without a
    frame at g (not started yet / finished / missing video / blanked) give black images.
    '''

    def __init__(self, video_paths, alignment, blank=(), threads=8, mirror=False):
        self.mirror = mirror
        self.cams = list(video_paths.keys())
        self.caps = {}
        self.n = {}
        self.size = None
        for c, p in video_paths.items():
            if c in blank or p is None or not os.path.isfile(p):
                continue
            cap = cv2.VideoCapture(p)
            self.caps[c] = cap
            self.n[c] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            size = (int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
            if self.size is not None and size != self.size:
                raise ValueError('All videos need to have the same resolution.')
            self.size = size
        self.alignment = alignment
        self.next_frame = {c: 0 for c in self.caps}
        self.buffer = np.zeros((len(self.cams), self.size[0], self.size[1], 3), np.uint8)
        self.valid = np.zeros(len(self.cams), dtype=bool)
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, threads))

    def _shift(self, c):
        return self.alignment[c]['shift'] if c in self.alignment else 0

    def end_index(self):
        return max(self._shift(c) + self.n[c] for c in self.caps)

    def _advance(self, i, c, g, decode):
        k = g - self._shift(c)
        if c not in self.caps or k < 0 or k >= self.n[c]:
            self.buffer[i] = 0
            return False
        cap = self.caps[c]
        while self.next_frame[c] < k:  # skip
            cap.grab()
            self.next_frame[c] += 1
        if not decode:
            cap.grab()
            self.next_frame[c] += 1
            return False
        ok, img = cap.read()
        self.next_frame[c] += 1
        if not ok:
            self.buffer[i] = 0
            return False
        self.buffer[i] = img[:, ::-1] if self.mirror else img
        val = self.alignment.get(c, {}).get('valid', None)
        return bool(val[k]) if val is not None and k < len(val) else True

    def read(self, g, decode=True):
        '''Fills self.buffer (C,H,W,3 BGR) for common index g; returns mask of real frames.'''
        futs = [self.pool.submit(self._advance, i, c, g, decode) for i, c in enumerate(self.cams)]
        self.valid = np.array([f.result() for f in futs], dtype=bool)
        return self.valid

    def release(self):
        for cap in self.caps.values():
            cap.release()
        self.pool.shutdown()


def get_trial_alignment(trial, mstruct, cams, sync):
    video_counts = {}
    for c in cams:
        cap = cv2.VideoCapture(trial.videos[c])
        video_counts[c] = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
    alignment = None
    if sync == 'timestamps':
        alignment = camera_sync.trial_alignment_from_trial(trial, mstruct, cams)
        if alignment is None:
            ws(f'Trial {trial.trial_number}: camera csvs missing, using frame-index alignment.')
    if alignment is None:
        alignment = camera_sync.no_alignment(video_counts)
    for c in cams:  # trust the video length (csv may have fewer rows)
        if c in alignment:
            alignment[c]['n_frames'] = video_counts[c]
            v = alignment[c]['valid']
            if len(v) < video_counts[c]:
                alignment[c]['valid'] = np.concatenate(
                    [v, np.zeros(video_counts[c] - len(v), dtype=bool)])
    return alignment


def alignment_to_json(alignment):
    return {str(c): {k: (v if not isinstance(v, np.ndarray) else None)
                     for k, v in a.items() if k != 'valid'} for c, a in alignment.items()}


# --------------------------------------------------------------------------------------------
# Prediction
# --------------------------------------------------------------------------------------------
def my_predict3D(predictors, trial, repro, cams, blank, alignment, out_csvs, out_npzs=None,
                 frame_range=None, threads=8, mirror=False):
    '''Runs one or several Jarvis predictors on one trial with time-aligned frames.

    Arguments:
        predictors {list of (proj_cfg, predictor)}
        out_csvs {list of str} -- one Jarvis-format csv per predictor
            (rows: common index from 0, columns: x,y,z,confidence per keypoint).
        out_npzs {list of str or None} -- per predictor npz with 2D keypoints and diagnostics.
        frame_range {(start, end) or None} -- common-index range to predict; other rows NaN.
        mirror {bool} -- images are flipped horizontally and repro must be the mirrored
            (virtual) camera set (get_calibrations(mirror=True)); outputs are mapped back to
            the real world/image coordinates.
    '''
    torch = _import_jarvis()[0]
    video_paths = {c: trial.videos[c] for c in cams}
    reader = AlignedVideoReader(video_paths, alignment, blank=blank, threads=threads,
                                mirror=mirror)
    n_rows = reader.end_index()
    start, end = (0, n_rows) if frame_range is None else (
        max(0, frame_range[0]), min(n_rows, frame_range[1]))
    image_width = reader.size[1]

    C = len(cams)
    res = []
    for cfg, _ in predictors:
        J = cfg.KEYPOINTDETECT.NUM_JOINTS
        res.append({
            'p3': np.full((n_rows, J, 3), np.nan, np.float32),
            'conf': np.full((n_rows, J), np.nan, np.float32),
            'p2': np.full((n_rows, C, J, 2), np.nan, np.float32),
            'pk': np.full((n_rows, C, J), np.nan, np.float32),
            'ncd': np.zeros(n_rows, np.int8)})
    valid_frames = np.zeros((n_rows, C), dtype=bool)

    with torch.no_grad():
        for g in tqdm.tqdm(range(n_rows), ncols=100, desc=f'trial{trial.trial_number}'):
            decode = start <= g < end
            valid_frames[g] = reader.read(g, decode=decode)
            if not decode:
                continue
            imgs = torch.from_numpy(reader.buffer).cuda().float().permute(0, 3, 1, 2)[
                :, [2, 1, 0]] / 255.
            for (cfg, predictor), r in zip(predictors, res):
                p3, conf, p2, pk, ncd = jarvis_forward(predictor, imgs, repro)
                r['ncd'][g] = ncd
                if p3 is None:
                    continue
                r['p3'][g] = p3.cpu().numpy()
                r['conf'][g] = conf.cpu().numpy()
                r['p2'][g] = p2.cpu().numpy()
                r['pk'][g] = pk.cpu().numpy()
    reader.release()

    if mirror:  # back to the real world (X = M X') and real image coordinates
        for r in res:
            r['p3'][..., 0] *= -1
            r['p2'][..., 0] = image_width - 1 - r['p2'][..., 0]

    for (cfg, _), r, out_csv, i in zip(predictors, res, out_csvs, range(len(res))):
        os.makedirs(os.path.dirname(out_csv), exist_ok=True)
        with open(out_csv, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(sum([[k] * 4 for k in cfg.KEYPOINT_NAMES], []))
            w.writerow(['x', 'y', 'z', 'confidence'] * len(cfg.KEYPOINT_NAMES))
            for g in range(n_rows):
                row = np.concatenate([r['p3'][g], r['conf'][g][:, None]], axis=1).ravel()
                w.writerow(['NaN' if not np.isfinite(v) else repr(float(v)) for v in row])
        if out_npzs is not None:
            np.savez_compressed(
                out_npzs[i], points2D=r['p2'], peaks2D=r['pk'], points3D=r['p3'],
                confidence=r['conf'], num_cams_detect=r['ncd'], valid_frames=valid_frames,
                cameras=np.array([str(c) for c in cams]), blank=np.array([str(c) for c in blank]),
                keypoints=np.array(cfg.KEYPOINT_NAMES),
                shifts=np.array([alignment[c]['shift'] if c in alignment else 0 for c in cams]),
                frame_range=np.array([start, end]), mirror=np.array(mirror))


# --------------------------------------------------------------------------------------------
# Conversion to the NCams/DLC 3D format and IK files
# --------------------------------------------------------------------------------------------
def ncams_filter_3D(x, filt_width=5):
    gauss_filt = Gaussian1DKernel(stddev=filt_width / 10)
    x = filters.nanmedianfilt(x, filt_width)
    x = convolve(x, gauss_filt, boundary='extend', nan_treatment='interpolate',
                 preserve_nan=True)
    return x


def read_jarvis_csv(filename):
    '''Returns (keypoint names, points (N,J,3), confidences (N,J)).'''
    with open(filename, 'r') as f:
        rdr = csv.reader(f)
        names = next(rdr)
        next(rdr)
        data = np.array([[float(v) for v in li] for li in rdr], dtype=float)
    kps = names[::4]
    data = data.reshape(len(data), len(kps), 4) if len(data) else np.zeros((0, len(kps), 4))
    return kps, data[:, :, :3], data[:, :, 3]


def merge_jarvis(jarvis_csvs):
    '''Merges several Jarvis csvs (first wins for duplicate keypoints).'''
    kps, pts, confs = [], [], []
    for fn in jarvis_csvs:
        k, p, c = read_jarvis_csv(fn)
        for i, name in enumerate(k):
            if name in kps:
                continue
            kps.append(name)
            pts.append(p[:, i])
            confs.append(c[:, i])
    n = min(len(p) for p in pts)
    return kps, np.stack([p[:n] for p in pts], 1), np.stack([c[:n] for c in confs], 1)


def write_triangulated_csv(filename, keypoints, points):
    '''Writes the NCams/DLC triangulated format read by io.import_triangulated_csv.'''
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    with open(filename, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['bodyparts'] + sum([[k] * 3 for k in keypoints], []))
        w.writerow(['coords'] + ['x', 'y', 'z'] * len(keypoints))
        for i in range(points.shape[0]):
            w.writerow([i] + ['' if not np.isfinite(v) else repr(float(v))
                              for v in points[i].ravel()])


def convert_jarvis(jarvis_csvs, out_csv, threshold, filter_3D=True):
    '''Thresholds by confidence, filters and writes the 3D csv in the NCams/DLC format.'''
    if isinstance(jarvis_csvs, str):
        jarvis_csvs = [jarvis_csvs]
    kps, pts, confs = merge_jarvis(jarvis_csvs)
    pts = pts.copy()
    pts[~(confs > threshold)] = np.nan
    if filter_3D and len(pts) > 0:
        for j in range(pts.shape[1]):
            for d in range(3):
                if np.isfinite(pts[:, j, d]).sum() > 1:
                    pts[:, j, d] = ncams_filter_3D(pts[:, j, d])
    write_triangulated_csv(out_csv, kps, pts)
    return kps, pts


def prepare_ik(trial, mstruct, reflect, marker_name_dict, fps, rotation=None):
    # export for OpenSim
    marker_weights, time_range = inverse_kinematics.triangulated_to_trc(
        trial.markers_3D_filename_csv, trial.markers_3D_filename_trc, marker_name_dict,
        rotation=rotation, rate=fps, reflect=reflect)

    # make all IK weights the same, otherwise the proximal markers overpower
    marker_weights = {k: 1 for k, v in marker_weights.items() if v > 0}
    marker_weights_general = copy.deepcopy(marker_weights)

    # make general IK file
    ik_xml_str = inverse_kinematics.IK_XML_STR.format(
        model_file=mstruct['opensim_model_locked_base'])
    inverse_kinematics.make_ik_file(
        trial.ik_filename, ik_xml_str, marker_weights_general, trial.markers_3D_filename_trc,
        trial.pre_kinematic_filename, time_range)


# --------------------------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------------------------
def my_create_videos3D(proj_cfg, trial, repro, cams, blank, alignment, jarvis_csv, out_videos,
                       frame_range=None, scale=0.5, threads=8):
    '''Renders reprojected 3D keypoints on time-aligned frames (one video per camera).'''
    torch = _import_jarvis()[0]
    from jarvis.utils.skeleton import get_skeleton
    colors, line_idxs = get_skeleton(proj_cfg)
    colors = [tuple(int(v) for v in c) for c in colors]
    kps, pts, conf = read_jarvis_csv(jarvis_csv)

    video_paths = {c: trial.videos[c] for c in cams}
    reader = AlignedVideoReader(video_paths, alignment, blank=blank, threads=threads)
    n_rows = min(reader.end_index(), len(pts))
    start, end = (0, n_rows) if frame_range is None else (
        max(0, frame_range[0]), min(n_rows, frame_range[1]))
    fps = 1000. / alignment[cams[0]]['period_ms'] if np.isfinite(
        alignment[cams[0]].get('period_ms', np.nan)) else 30
    H, W = reader.size
    size = (int(W * scale), int(H * scale))
    outs = []
    for c in cams:
        os.makedirs(os.path.dirname(out_videos[c]), exist_ok=True)
        outs.append(cv2.VideoWriter(out_videos[c], cv2.VideoWriter_fourcc(*'mp4v'),
                                    min(fps, 30), size))
    for g in range(n_rows):
        decode = start <= g < end
        reader.read(g, decode=decode)
        if not decode:
            continue
        p = pts[g]
        good = np.isfinite(p).all(1)
        if good.any():
            p_t = torch.from_numpy(np.where(good[:, None], p, 0)).float().cuda()
            p2 = repro.reprojectPoint(p_t).cpu().numpy()  # (J, C, 2)
            if p2.ndim == 2:
                p2 = p2[:, None]
        for i, out in enumerate(outs):
            img = reader.buffer[i]
            if good.any():
                for a, b in line_idxs:
                    if good[a] and good[b]:
                        cv2.line(img, tuple(int(v) for v in p2[a, i]),
                                 tuple(int(v) for v in p2[b, i]), colors[b], 3)
                for j in range(len(p)):
                    if good[j]:
                        cv2.circle(img, tuple(int(v) for v in p2[j, i]), 6, colors[j], -1)
            cv2.putText(img, f'{g}', (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 255), 3)
            out.write(cv2.resize(img, size))
    for out in outs:
        out.release()
    reader.release()


# --------------------------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------------------------
def load_marker_name_dict(mstruct, reflect):
    '''DLC/Jarvis -> OpenSim marker names from the dataset's opensim_models folder; falls back
    to the repository default model (osim_models/default_model) if the dataset has no scaled
    model yet (new animals).'''
    name = 'marker_meta_reflect.csv' if reflect else 'marker_meta.csv'
    fn = os.path.join(os.path.split(mstruct['opensim_model'])[0], name)
    if not os.path.isfile(fn):
        fn2 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__)))), 'osim_models', 'default_model', name)
        ws(f'{fn} not found, using the default marker names from {fn2}.')
        fn = fn2
    return io.dic_from_csv(fn, 'sDlcMarker', 'sOpenSimMarker')


def triangulate_from_2d(jarvis_csv, mstruct, calibration_dir, threshold, inlier_px=20.):
    '''Robust triangulation of the saved 2D heatmap peaks; writes and returns
    <jarvis csv base>__tri2d.csv (Jarvis csv format, confidence = mean inlier peak).'''
    from . import robust_triangulation
    npz = os.path.splitext(jarvis_csv)[0] + '_2d.npz'
    if not os.path.isfile(npz):
        return None
    z = np.load(npz)
    cams = [str(c) for c in z['cameras']]
    blank = set(str(b) for b in z['blank']) if 'blank' in z else set()
    files = find_calibration_files(mstruct, calibration_dir)
    files = {str(k): v for k, v in files.items()}
    keep = [i for i, c in enumerate(cams) if c not in blank and files.get(c)]
    rig = robust_triangulation.JarvisRig([files[cams[i]] for i in keep])
    conf = z['peaks2D'][:, keep] * z['valid_frames'][:, keep][:, :, None]
    X, cf, _, _ = robust_triangulation.triangulate_sequence(
        rig, z['points2D'][:, keep].astype(float), conf, threshold=threshold,
        inlier_px=inlier_px)
    out = os.path.splitext(jarvis_csv)[0] + '__tri2d.csv'
    kps = [str(k) for k in z['keypoints']]
    with open(out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(sum([[k] * 4 for k in kps], []))
        w.writerow(['x', 'y', 'z', 'confidence'] * len(kps))
        for g in range(len(X)):
            row = np.concatenate([X[g], cf[g][:, None]], axis=1).ravel()
            w.writerow(['NaN' if not np.isfinite(v) else repr(float(v)) for v in row])
    return out


def _rotation_function(rotation):
    if rotation in (None, 'none'):
        return None
    if rotation == 'ncams':
        from .ncams_3d import rotation_vector
        return rotation_vector
    raise ValueError(f'Unknown rotation {rotation}')


def predict_points_jarvis(server, processed_server, sessions, temp, trials_sel, jarvis_proj,
                          threshold, overwrite, processes, predict, transform, make_videos,
                          calibration_dir=None, output_server=None, sync='timestamps',
                          save_2d=True, frame_range=None, rotation=None, missing_cameras='error',
                          fps=None, mirror=False, mirror_dir=None, triangulate_2d=False):
    """Runs trained Jarvis model(s) on videos generating 3D points and IK files.

    Arguments:
        server {str} --- Folder where the sessions are located.
        processed_server {str} --- Folder where the processed data from sessions are located
            (meta files are read from here).
        sessions {list of str} --- List of directories for processing. If empty, find all.
        temp {str} --- Folder for local temporary storage (unused, kept for compatibility).
        trials_sel {list of int} --- Trials to process. If empty, all trials.
        jarvis_proj {str or list of str} --- Jarvis project(s). Several projects are merged
            (first wins for duplicated keypoints).
        threshold {float} --- Confidence threshold for 3D points to be used.
        overwrite {bool} --- Overwrites the created files if they exist.
        processes {int} --- Number of threads for video decoding.
        predict {bool} --- Run Jarvis on the videos.
        transform {bool} --- Transform Jarvis files into our format and create IK files.
        make_videos {bool} --- Renders videos with predictions.

    Keyword Arguments:
        calibration_dir {str or dict} --- Directory with calib_cam<serial>.yaml files to use
            instead of the session calibration directory; or {session: directory}.
        output_server {str} --- If given, all outputs are written to
            <output_server>/<session>/... instead of the processed server.
        sync {'timestamps', 'none'} --- Temporal alignment of cameras.
        save_2d {bool} --- Save per-camera 2D keypoints (npz next to the Jarvis csv).
        frame_range {(int, int)} --- Only predict this common-index range.
        rotation {None, 'ncams'} --- Rotation applied to points for the trc (world frame).
        missing_cameras {'error', 'blank'} --- Cameras without calibration.
        fps {float} --- Frame rate for the trc if the meta structure has none.
        mirror {bool} --- Flip images horizontally and use mirrored cameras/world, e.g. to run
            networks trained on left hands on right-hand data. Outputs are in the real world.
        mirror_dir {str} --- Local directory for the mirrored calibration yamls.
        triangulate_2d {bool} --- Build the 3D markers by robust multi-view triangulation of
            the per-camera 2D heatmap peaks (saved npz) instead of using the HybridNet 3D
            output. Much more consistent on sessions the network was not trained on.
    """
    if not os.path.exists(server):
        raise ValueError('Server directory {} does not exist or is inaccessible.'.format(server))
    if isinstance(jarvis_proj, str):
        jarvis_proj = [p for p in jarvis_proj.split(',') if p]
    proj_tags = [os.path.basename(os.path.normpath(p)) for p in jarvis_proj]

    if len(sessions) == 0:
        sessions = meta_session.find_session_dirs(server)
    sessions.sort()
    rs('Found {} sessions: {}'.format(len(sessions), ', '.join(sessions)))

    predictors = None
    for session in tqdm.tqdm(sessions, ncols=100, desc='Sessions'):
        print()
        rs('Processing session {}.'.format(session))
        server_session = os.path.join(server, session)
        processed_session = os.path.join(processed_server, session)
        if not os.path.exists(server_session):
            ws('Session {} does not exist on the server.'.format(session))
            continue

        try:
            mstruct, _, _, msession = meta_session.load_meta_information(
                server_session, processed_session)
        except Exception as e:
            ws('Could not load meta data from session {} ({}), skipping.'.format(session, repr(e)))
            continue

        if output_server is not None:
            # re-resolve processed-relative output paths into the output server
            out_session = os.path.join(output_server, session)
            mstruct_out = meta_session.import_meta_structure(
                os.path.join(processed_session, 'meta_structure.json'),
                raw_dir=server_session, proc_dir=out_session)
            for k in ('markers_3D_dir', 'markers_3D_jarvis_dir', 'jarvis_video_dir',
                      'pre_ja_dir'):
                mstruct[k] = mstruct_out[k]
            for trial in msession:
                trial.generate_filenames(mstruct)

        sess_calib = calibration_dir.get(session) if isinstance(calibration_dir, dict) \
            else calibration_dir
        session_fps = fps or mstruct.get('fps')

        trials = []
        for trial in msession:
            if len(trials_sel) != 0 and trial.trial_number not in trials_sel:
                continue
            if (os.path.isfile(trial.markers_3D_filename_jarvis_csv) and
                    os.path.isfile(trial.markers_3D_filename_csv) and not overwrite and
                    not make_videos):
                continue
            trials.append(trial)
        rs('Found {} trials: {}'.format(
            len(trials), ', '.join([str(trial.trial_number) for trial in trials])))
        if len(trials) == 0:
            continue

        reflect = mstruct['hand'] == 'left'
        marker_name_dict = load_marker_name_dict(mstruct, reflect)

        os.makedirs(mstruct['markers_3D_dir'], exist_ok=True)
        os.makedirs(mstruct['markers_3D_jarvis_dir'], exist_ok=True)
        os.makedirs(mstruct['pre_ja_dir'], exist_ok=True)

        def proj_csv(trial, tag):
            base = os.path.splitext(trial.markers_3D_filename_jarvis_csv)[0]
            return trial.markers_3D_filename_jarvis_csv if len(jarvis_proj) == 1 else \
                f'{base}__{tag}.csv'

        if predict or make_videos:
            if predictors is None:
                cfgs = [load_jarvis_project(p) for p in jarvis_proj]
                predictors = [(cfg, make_predictor(cfg)) if predict else (cfg, None)
                              for cfg in cfgs]
            repro, cams, blank = get_calibrations(mstruct, sess_calib, missing_cameras)
            repro_pred = repro
            if mirror:
                cap = cv2.VideoCapture(trials[0].videos[cams[0]])
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                cap.release()
                import tempfile
                mdir = mirror_dir or os.path.join(tempfile.gettempdir(), 'jarvis_mirror_calib',
                                                  session)
                repro_pred, _, _ = get_calibrations(mstruct, sess_calib, missing_cameras,
                                                    mirror=True, image_width=width,
                                                    mirror_dir=mdir)
            n_net = predictors[0][0].HYBRIDNET.NUM_CAMERAS
            if len(cams) != n_net:
                ws(f'Session has {len(cams)} cameras, network expects {n_net}; skipping.')
                continue

        for trial in tqdm.tqdm(trials, ncols=100, desc='Trials'):
            if predict or make_videos:
                alignment = get_trial_alignment(trial, mstruct, cams, sync)
                shifts = {str(c): alignment[c]['shift'] for c in cams}
                rs(f'Trial {trial.trial_number} camera shifts: {shifts}')
            if predict:
                out_csvs = [proj_csv(trial, t) for t in proj_tags]
                out_npzs = [os.path.splitext(f)[0] + '_2d.npz' for f in out_csvs] \
                    if save_2d else None
                my_predict3D(predictors, trial, repro_pred, cams, blank, alignment, out_csvs,
                             out_npzs, frame_range=frame_range, threads=processes,
                             mirror=mirror)
                with open(os.path.splitext(out_csvs[0])[0] + '_sync.json', 'w') as f:
                    json.dump({'sync': sync, 'calibration_dir': sess_calib or
                               mstruct['calibration'], 'projects': jarvis_proj, 'mirror': mirror,
                               'alignment': alignment_to_json(alignment)}, f, indent=1)
            if transform:
                out_csvs = [proj_csv(trial, t) for t in proj_tags]
                if not all(os.path.isfile(f) for f in out_csvs):
                    ws(f'Trial {trial.trial_number}: Jarvis outputs missing, skipping transform.')
                    continue
                if triangulate_2d:
                    out_csvs = [triangulate_from_2d(f, mstruct, sess_calib, threshold)
                                for f in out_csvs]
                    if any(f is None for f in out_csvs):
                        ws(f'Trial {trial.trial_number}: 2D npz missing, skipping transform.')
                        continue
                convert_jarvis(out_csvs, trial.markers_3D_filename_csv, threshold)
                if session_fps is None:
                    a = camera_sync.trial_alignment_from_trial(trial, mstruct)
                    session_fps = camera_sync.estimate_fps(a) if a else None
                if session_fps is None:
                    ws('Unknown fps, cannot create trc/IK files.')
                    continue
                prepare_ik(trial, mstruct, reflect, marker_name_dict, session_fps,
                           rotation=_rotation_function(rotation))
            if make_videos:
                src = proj_csv(trial, proj_tags[0])
                if not os.path.isfile(src):
                    continue
                my_create_videos3D(predictors[0][0], trial, repro, cams, blank, alignment, src,
                                   trial.jarvis_videos, frame_range=frame_range,
                                   threads=processes)
