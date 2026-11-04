#!python3
# -*- coding: utf-8 -*-
"""
Commonly used functions for loading and processing forces.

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
import os

import numpy as np

from . import constants
from . import io
from . import misc
from .logs import rs, ws


def load_summed_force_trace(ps_filenames):
    '''Summed force trace across pressure-sensor files on a shared time base.

    Loads each pressure-sensor matrix file (TSM or CSV), sums every frame over its
    sensels, and combines the per-sensor summed forces onto the union of their
    timestamps (linearly interpolating each onto the union) so sensors sampled on
    slightly different clocks still add up.  Mirrors the summed-force reading in
    matching.process_and_align_data (sum over sensels, then across sensors), but on a
    common base rather than the joint-angle grid.  The times are returned in the file
    reference frame: for the filtered/aligned sensor files this is seconds since the
    trial's TTL pulse, the same frame as the NWB-derived spike times.

    Arguments:
        ps_filenames {iterable of str} --- Pressure-sensor matrix files (e.g. the two
            values of trial.get_pre_ps_filenames()).

    Returns:
        times {ndarray} --- Shared, sorted timestamps.
        summed_force {ndarray} --- Total force summed over all sensels and sensors.
    '''
    times_list, sums_list = [], []
    for filename in ps_filenames:
        times, matrices = io.import_matrices(filename)
        times_list.append(np.asarray(times, dtype=float))
        sums_list.append(np.sum(matrices, axis=(1, 2)))
    if not times_list:
        raise ValueError('No pressure-sensor files provided.')

    union_times = times_list[0]
    for times in times_list[1:]:
        union_times = np.union1d(union_times, times)
    summed_force = np.zeros(union_times.size)
    for times, sums in zip(times_list, sums_list):
        summed_force += np.interp(union_times, times, sums)
    return union_times, summed_force


def load_per_sensor_force_traces(ps_filenames):
    '''Per-sensor summed force traces, each kept on its own time base.

    Like load_summed_force_trace, but does NOT combine the sensors: loads each
    pressure-sensor matrix file (TSM or CSV), sums every frame over its sensels, and
    returns each sensor's summed force on that sensor's own timestamps.  Useful for
    inspecting the left/right (medial/lateral) grasp force separately.  The times are
    returned in the file reference frame: for the filtered/aligned sensor files this is
    seconds since the trial's TTL pulse, the same frame as the NWB-derived spike times.

    Arguments:
        ps_filenames {dict or iterable} --- Pressure-sensor matrix files.  A dict maps a
            sensor name to its file (e.g. trial.get_pre_ps_filenames(), keyed by
            constants.LPS_NAME / RPS_NAME); an iterable of paths is keyed by the file's
            base name instead.

    Returns:
        traces {dict of str: (ndarray, ndarray)} --- sensor name -> (times, summed_force).
    '''
    items = (ps_filenames.items() if isinstance(ps_filenames, dict)
             else [(os.path.splitext(os.path.basename(f))[0], f) for f in ps_filenames])
    traces = {}
    for name, filename in items:
        times, matrices = io.import_matrices(filename)
        traces[name] = (np.asarray(times, dtype=float), np.sum(matrices, axis=(1, 2)))
    return traces


def active_period_bounds(summed_force, fraction=0.05):
    '''First/last indices of the continuous active-force period, threshold-based.

    Mirrors the active (stable grasp) period used in
    matching.process_and_align_data: the span from the first crossing of
    ``fraction`` * max(force) to the last such crossing, treated as one continuous
    non-zero-force period.  Returns a half-open index range [start, end) into
    ``summed_force`` (end already incremented past the last above-threshold sample,
    as in process_and_align_data).  Returns (0, 0) when the force never exceeds the
    threshold (e.g. an all-zero or empty trace).
    '''
    summed_force = np.asarray(summed_force, dtype=float)
    if summed_force.size == 0 or np.max(summed_force) <= 0:
        return 0, 0
    above_thr = summed_force >= (np.max(summed_force) * fraction)
    start = misc.find_first(above_thr)
    if start < 0:
        return 0, 0
    end = misc.find_last(above_thr) + 1  # end + 1, matching process_and_align_data
    return int(start), int(end)


def get_matched_contact_frame_mask(exp, mcf, frame_size):
    frame_mask = np.zeros(frame_size, dtype=bool)
    for k, v in mcf.items():
        if exp(k):
            for ve in v:
                frame_mask[ve[0]][ve[1]] = True
    return frame_mask


def matched_contacts_group_map(mcf, frame_size, groups=constants.DIGITS):
    '''Per-sensel group index (e.g. digit) of one frame of matched contacts.

    Every sensel matched to a hand segment gets the index (in ``groups``) of the first group
    whose expression matches the segment name; a sensel matched to several groups keeps the
    last one, as in load_forces.  Unmatched sensels get the index of the unclaimed group
    (constants.UNCLAIMED_NAME) when ``groups`` has one, -1 otherwise.

    Arguments:
        mcf {dict} -- one frame of io.import_matched_contacts: segment -> [(row, col, dist)].
        frame_size {(int, int)} -- shape of the pressure-sensor matrix.
    Keyword Arguments:
        groups {dict} -- name -> {'exp': callable}, e.g. constants.DIGITS or SEGMENTS.
    Returns:
        group_map {ndarray of int, frame_size}
    '''
    names = list(groups.keys())
    unclaimed = names.index(constants.UNCLAIMED_NAME) if constants.UNCLAIMED_NAME in names else -1
    group_map = np.full(frame_size, unclaimed, dtype=int)
    for i_group, (name, group) in enumerate(groups.items()):
        if name == constants.UNCLAIMED_NAME:
            continue
        group_map[get_matched_contact_frame_mask(group['exp'], mcf, frame_size)] = i_group
    return group_map


def matched_contacts_group_maps(matched_contacts, frame_size, groups=constants.DIGITS):
    '''matched_contacts_group_map for every frame: ndarray NFrames X frame_size of int.'''
    return np.array([matched_contacts_group_map(mcf, frame_size, groups=groups)
                     for mcf in matched_contacts], dtype=int).reshape(
                         (len(matched_contacts),) + tuple(frame_size))


def group_force_traces(ps_matrices, group_maps, groups=constants.DIGITS):
    '''Force traces per group (e.g. digit), summed over sensels and pressure sensors.

    The pressure-sensor matrices and the group maps of each sensor have to be on the same
    time base (e.g. the aligned sensors and their matched contacts).  The unclaimed group is
    left out, as in export_digit_forces.

    Arguments:
        ps_matrices {dict} -- sensor name -> matrices NFrames X rows X cols.
        group_maps {dict} -- sensor name -> matched_contacts_group_maps of that sensor.
    Returns a tuple of:
        names {list of str} -- group names.
        traces {ndarray NGroups X NFrames}
    '''
    names = []
    traces = []
    for i_group, name in enumerate(groups.keys()):
        if name == constants.UNCLAIMED_NAME:
            continue
        trace = 0
        for ps_name, matrices in ps_matrices.items():
            trace = trace + np.sum(np.asarray(matrices) * (group_maps[ps_name] == i_group),
                                   axis=(1, 2))
        names.append(name)
        traces.append(trace)
    return names, np.array(traces, dtype=float)


def load_digit_forces(trial):
    '''Digit force traces exported by export_digit_forces (trial.digit_forces_filename).

    Returns a tuple of:
        times {ndarray} -- seconds since the trial's TTL pulse (filtered sensor time base).
        names {list of str} -- digit names.
        traces {ndarray NDigits X NTimes}
    '''
    times, names, values = io.import_timed_csv(trial.digit_forces_filename)
    return np.asarray(times, dtype=float), names, np.array(values, dtype=float)


def load_maps(trial):
    if os.path.exists(trial.lps_map_filename):
        lps_digit_mask = np.array(
            io.import_one_csv_matrix(trial.lps_map_filename, dtype=int))
    else:
        raise ValueError('Map does not exist.')
    if os.path.exists(trial.rps_map_filename):
        rps_digit_mask = np.array(
            io.import_one_csv_matrix(trial.rps_map_filename, dtype=int))
    else:
        raise ValueError('Map does not exist.')
    return lps_digit_mask, rps_digit_mask


def load_forces(mstruct, trial):
    ps_matrices = {}
    matched_contacts = {}

    for ps_name in mstruct['ps_dic'].keys():
        ps_times, ps_matrices[ps_name] = io.import_matrices(
            trial.get_post_ps_filenames()[ps_name])
        matched_contacts[ps_name] = io.import_matched_contacts(
            trial.matched_contacts_filenames[ps_name])

    # some basic force parameters
    dts = np.diff(ps_times)
    trial.dt = np.median(dts)
    # for varied dts, for each time point:
    trial.dts = (np.concatenate(([0], dts)) + np.concatenate((dts, [0]))) / 2
    trial.total_force = (np.sum(ps_matrices['medial_sensor'], axis=(1, 2)) +
                         np.sum(ps_matrices['lateral_sensor'], axis=(1, 2)))
    trial.max_total_force = np.max(trial.total_force)
    trial.summed_force = np.sum(trial.total_force)
    trial.summed_impulse = np.sum(trial.total_force * trial.dts)
    trial.active_period_flag = trial.total_force >= (0.05 * trial.max_total_force)

    # export
    trial.ps_times = ps_times
    trial.ps_matrices = ps_matrices
    trial.matched_contacts = matched_contacts

    # pool all distances
    trial.pooled_distances = []
    for mc_fl, mc_fr in zip(matched_contacts['medial_sensor'], matched_contacts['lateral_sensor']):
        # print(sum([mc for mc in mc_fl.values()], []))
        # print(sum([mc for mc in mc_fr.values()], []))
        trial.pooled_distances.append([mc[2] for mc in sum([mc for mc in mc_fl.values()], [])] +
                                      [mc[2] for mc in sum([mc for mc in mc_fr.values()], [])])

    # load maps
    manual_digit_maps = {}
    # lps_digit_mask, rps_digit_mask  # rigidly set for ps_names
    (manual_digit_maps['medial_sensor'],
     manual_digit_maps['lateral_sensor']) = load_maps(trial)

    # find mask-based difference between manual and automatic labels
    mask_based_diff_per_sensor = {}
    unclaimed_force = {}
    for ps_name in mstruct['ps_dic'].keys():
        manual_digit_map = manual_digit_maps[ps_name]
        mask_based_diff_per_sensor[ps_name] = []
        unclaimed_force[ps_name] = []
        for i_frame in range(len(ps_times)):
            # build auto mask
            auto_mask = (len(constants.DIGITS) - 1) * np.ones(np.shape(manual_digit_map))
            for i_digit, d in enumerate(constants.DIGITS.values()):
                if i_digit == len(constants.DIGITS) - 1:
                    break
                digit_auto_mask = get_matched_contact_frame_mask(
                    d['exp'], matched_contacts[ps_name][i_frame],
                    np.shape(manual_digit_map))
                auto_mask[digit_auto_mask] = i_digit

            # diff mask
            diff_mask = np.not_equal(auto_mask, manual_digit_map)
            ps_matrix_frame = ps_matrices[ps_name][i_frame]
            mask_based_diff_per_sensor[ps_name].append(np.sum(np.abs(ps_matrix_frame[diff_mask])))

            # manual unclaimed mask
            unclaimed_mask = manual_digit_map == (len(constants.DIGITS) - 1)
            unclaimed_force[ps_name].append(np.sum(np.abs(ps_matrix_frame[unclaimed_mask])))

        mask_based_diff_per_sensor[ps_name] = np.array(mask_based_diff_per_sensor[ps_name])
        unclaimed_force[ps_name] = np.array(unclaimed_force[ps_name])
    # sum across sensors
    trial.mask_based_diff = (mask_based_diff_per_sensor['medial_sensor'] +
                             mask_based_diff_per_sensor['lateral_sensor'])
    trial.unclaimed_force = (unclaimed_force['medial_sensor'] +
                             unclaimed_force['lateral_sensor'])



def get_summed_force_data(tsm1_file, tsm2_file, verbose=False):
    # Handle different start/end times
    # load time and ps data for each file
    ps_times1, ps_matrices1 = io.import_tsm_matrix(tsm1_file)  # import_matrices(tsm1_file)
    ps_times2, ps_matrices2 = io.import_tsm_matrix(tsm2_file)  # import_matrices(tsm2_file)

    # Get the sums at each timestep
    ps_sum1 = np.sum(ps_matrices1, axis=(1, 2))
    ps_sum2 = np.sum(ps_matrices2, axis=(1, 2))

    # MEM ISSUE FIX
    ps_matrices1 = None
    ps_matrices2 = None

    # Sanity check that time and pressure data are the same size
    if ps_times1.size != ps_sum1.size:
        raise ValueError("Size of tsm1 time and pressure data not equal")
    if ps_times2.size != ps_sum2.size:
        raise ValueError("Size of tsm2 time and pressure data not equal")

    # find smallest common time range
    tmin = max([ps_times1[0], ps_times2[0]])
    tmax = min([ps_times1[-1], ps_times2[-1]])

    # trim both datasets to that range
    valid_idx1 = (ps_times1 >= tmin) & (ps_times1 <= tmax)
    ps_times1 = np.array(ps_times1[valid_idx1])
    ps_sum1 = np.array(ps_sum1[valid_idx1])

    valid_idx2 = (ps_times2 >= tmin) & (ps_times2 <= tmax)
    ps_times2 = np.array(ps_times2[valid_idx2])
    ps_sum2 = np.array(ps_sum2[valid_idx2])

    # Take union of times to get all common times
    U_times = np.union1d(ps_times1, ps_times2)
    max_size = max(ps_times1.size, ps_times2.size)
    added_times_pct = abs(U_times.size - max_size) / max_size
    if added_times_pct > 0.05:
        if verbose:
            ws(f"Times union size is greater 5% of the max \
            ps_times array: pct diff = ({added_times_pct})")

    # Interp the missing sums
    ps_sum1_fill = np.interp(U_times, ps_times1, ps_sum1)
    ps_sum2_fill = np.interp(U_times, ps_times2, ps_sum2)

    if ps_sum1_fill.size != ps_sum2_fill.size:
        raise ValueError(
            f"Len of ps sum 1 and 2 not equal "
            f"({ps_sum1_fill.size} / {ps_sum2_fill.size})"
        )

    # Left/Right force sums
    fss_total = np.sum([ps_sum1_fill, ps_sum2_fill], axis=0)

    return (
        U_times,
        fss_total
    )
