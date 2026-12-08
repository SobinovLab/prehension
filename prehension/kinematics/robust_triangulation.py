#!python3
# -*- coding: utf-8 -*-
"""
Robust multi-view triangulation of per-camera 2D keypoints with Jarvis-format calibrations
(calib_cam<serial>.yaml; k1, k2 radial distortion, row-vector R/T convention).

For every frame and keypoint: cameras with confidence > threshold are considered, every camera
pair is triangulated (DLT on undistorted normalised coordinates), the hypothesis with the most
inliers (reprojection < inlier_px) is kept and re-triangulated on its inliers with confidence
weights. Used by predict_points_jarvis (triangulate_2d=True) to replace the HybridNet 3D output
when the network does not generalise to a session but its 2D heatmaps still do.

Copyright (C) 2026 Anton Sobinov
https://github.com/SobinovLab/prehension

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.
"""
import itertools

import cv2
import numpy as np


class JarvisRig:
    def __init__(self, calib_files):
        '''calib_files: list of Jarvis yaml paths, in camera order.'''
        self.K, self.k, self.R, self.T = [], [], [], []
        for f in calib_files:
            fs = cv2.FileStorage(f, cv2.FILE_STORAGE_READ)
            Ks = fs.getNode('intrinsicMatrix').mat()  # K^T
            self.K.append((Ks[0, 0], Ks[1, 1], Ks[2, 0], Ks[2, 1]))
            self.k.append(fs.getNode('distortionCoefficients').mat().ravel()[:2])
            self.R.append(fs.getNode('R').mat())  # R_cv^T
            self.T.append(fs.getNode('T').mat().reshape(3))
            fs.release()
        self.P = [np.concatenate([R.T, T[:, None]], 1) for R, T in zip(self.R, self.T)]

    def project(self, X):
        '''X (N,3) -> (N,C,2)'''
        X = np.atleast_2d(X)
        out = []
        for (fx, fy, cx, cy), (k1, k2), R, T in zip(self.K, self.k, self.R, self.T):
            Xc = X @ R + T
            x, y = Xc[:, 0] / Xc[:, 2], Xc[:, 1] / Xc[:, 2]
            r2 = x * x + y * y
            d = 1 + (k1 + k2 * r2) * r2
            out.append(np.stack([fx * x * d + cx, fy * y * d + cy], -1))
        return np.stack(out, 1)

    def normalize(self, c, uv):
        fx, fy, cx, cy = self.K[c]
        k1, k2 = self.k[c]
        xd, yd = (uv[..., 0] - cx) / fx, (uv[..., 1] - cy) / fy
        x, y = xd, yd
        for _ in range(8):
            r2 = x * x + y * y
            d = 1 + (k1 + k2 * r2) * r2
            x, y = xd / d, yd / d
        return np.stack([x, y], -1)


def _dlt(Ps, xs, ws):
    A = []
    for P, (x, y), w in zip(Ps, xs, ws):
        A.append(w * (x * P[2] - P[0]))
        A.append(w * (y * P[2] - P[1]))
    Xh = np.linalg.svd(np.array(A))[2][-1]
    return Xh[:3] / Xh[3]


def triangulate_sequence(rig, p2, conf, threshold=0.4, inlier_px=20., max_pairs=15):
    '''p2 (N,C,J,2), conf (N,C,J) -> X (N,J,3), confidence (N,J) (mean inlier confidence,
    0 if not triangulated), n_views (N,J), reprojection median (N,J).'''
    N, C, J, _ = p2.shape
    norm = np.stack([rig.normalize(c, p2[:, c]) for c in range(C)], 1)
    X = np.full((N, J, 3), np.nan)
    cf = np.zeros((N, J))
    nv = np.zeros((N, J), int)
    rep = np.full((N, J), np.nan)
    for n in range(N):
        for j in range(J):
            ok = np.where((conf[n, :, j] > threshold) & np.isfinite(p2[n, :, j]).all(1))[0]
            if len(ok) < 2:
                continue
            best = None
            for a, b in list(itertools.combinations(ok, 2))[:max_pairs]:
                Xc = _dlt([rig.P[a], rig.P[b]], [norm[n, a, j], norm[n, b, j]], [1, 1])
                e = np.linalg.norm(rig.project(Xc)[0, ok] - p2[n, ok, j], axis=1)
                inl = ok[e < inlier_px]
                if best is None or len(inl) > len(best):
                    best = inl
            if best is None or len(best) < 2:
                continue
            Xr = _dlt([rig.P[c] for c in best], [norm[n, c, j] for c in best],
                      [conf[n, c, j] for c in best])
            e = np.linalg.norm(rig.project(Xr)[0, best] - p2[n, best, j], axis=1)
            X[n, j] = Xr
            cf[n, j] = float(np.mean(conf[n, best, j]))
            nv[n, j] = len(best)
            rep[n, j] = float(np.median(e))
    return X, cf, nv, rep
