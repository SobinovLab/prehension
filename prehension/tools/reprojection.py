#!python3
# -*- coding: utf-8 -*-
"""
Camera calibrations and projection of 3D points into camera images.

Mirrors jarvis.utils.reprojection (ReprojectionTool / TorchCamera) in numpy, so the 3D
markers can be drawn on the videos without torch or a GPU.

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
import cv2
import numpy as np


def import_jarvis_calibration(filename):
    '''Loads a JARVIS (OpenCV FileStorage yaml) camera calibration.

    The matrices are kept in the JARVIS convention: row-vector points, so the intrinsic
    matrix is transposed relative to the textbook one (principal point in its last row).

    Returns a dictionary of:
        intrinsicMatrix {ndarray 3 X 3}
        distortionCoefficients {ndarray of 5}
        R {ndarray 3 X 3} -- rotation.
        T {ndarray of 3} -- translation.
    '''
    fs = cv2.FileStorage(filename, cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        raise ValueError('Could not open calibration file {}.'.format(filename))
    calibration = {
        'intrinsicMatrix': np.asarray(fs.getNode('intrinsicMatrix').mat(), dtype=float),
        'distortionCoefficients': np.asarray(
            fs.getNode('distortionCoefficients').mat(), dtype=float).ravel(),
        'R': np.asarray(fs.getNode('R').mat(), dtype=float),
        'T': np.asarray(fs.getNode('T').mat(), dtype=float).ravel(),
    }
    fs.release()
    return calibration


def reproject_points(points3d, calibration):
    '''Projects 3D points into the image of a camera.

    Same model as jarvis ReprojectionTool.reprojectPoint: pinhole projection followed by the
    radial distortion with the first two coefficients.  NaN points stay NaN.

    Arguments:
        points3d {array N X 3} -- points in the calibration (world) coordinates.
        calibration {dict} -- from import_jarvis_calibration.
    Returns:
        points2d {ndarray N X 2} -- image coordinates (x, y), pixels.
    '''
    points3d = np.asarray(points3d, dtype=float).reshape(-1, 3)
    intrinsic = calibration['intrinsicMatrix']
    dist = calibration['distortionCoefficients']
    camera_matrix = np.vstack((calibration['R'], calibration['T'].reshape(1, 3))) @ intrinsic

    homogeneous = np.hstack((points3d, np.ones((len(points3d), 1)))) @ camera_matrix
    cx, cy = intrinsic[2, 0], intrinsic[2, 1]
    fx, fy = intrinsic[0, 0], intrinsic[1, 1]
    x = homogeneous[:, 0] / homogeneous[:, 2] - cx
    y = homogeneous[:, 1] / homogeneous[:, 2] - cy
    r2 = np.square(x / fx) + np.square(y / fy)
    distort = 1 + (dist[0] + dist[1] * r2) * r2
    return np.stack((x * distort + cx, y * distort + cy), axis=1)
