#!python3
# -*- coding: utf-8 -*-
"""
Filters, resamples, and aligns pressure sensor and kinematic data to grasp onset.

Copyright (C) 2019 Anton Sobinov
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
import os

import matplotlib.pyplot as plt
import numpy as np
import scipy
import tqdm
from reporting_pool import ReportingPool
from scipy.spatial.transform import Rotation

from ..tools import io
from ..tools import opensim_io
from .. import meta_session
from .. import tools
from ..tools.logs import rs, ws


# TODO read from mstruct
JA_FREQUENCY = 50
JA_TIME_PERIOD_MS = 1000 / JA_FREQUENCY
# body-fixed rotation sequence of rot1 (z), rot2 (y), rot3 (x) in the OpenSim CustomJoints
OSIM_EULER_SEQ = 'ZYX'


def rot_indices(mdof, prefix):
    return [mdof['{}{}'.format(prefix, i)]['index'] for i in (1, 2, 3)]


def load_trial(trial, mdof, ja_filter):
    # load joint angles
    f_dof_names, ja_times, dofs = opensim_io.import_mot(trial.pre_kinematic_filename)
    ja_times = np.array(ja_times)

    # offset ja_times, ja are not offset to TTL yet
    ja_times = ja_times + trial.ttl_to_ja_start
    ja_period = np.median(np.diff(ja_times))

    # process joint angles
    dofs2 = []
    for i_dof, (dof_name, dof_info) in enumerate(mdof.items()):
        dof = np.array(dofs[f_dof_names.index(dof_name)])

        # filter the data
        if ja_filter is not None:
            dof = ja_filter(dof)

        # put data into bounds
        dof = tools.filters.enforce_rom(dof, dof_info['range'])

        dofs2.append(dof)
        # used to find the correct row
        dof_info['index'] = i_dof
    dofs = np.array(dofs2)

    # load pressure sensors
    ps_times_tot = []
    ps_matrices_tot = []
    # and find common range of time
    tmin = ja_times[0]
    tmax = ja_times[-1]
    for ps_filename in trial.get_pre_ps_filenames().values():
        ps_times, ps_matrices = io.import_matrices(ps_filename)

        # range of time
        tmin = max((tmin, ps_times[0]))
        tmax = min((tmax, ps_times[-1]))

        ps_times_tot.append(ps_times)
        ps_matrices_tot.append(ps_matrices)
    common_times = np.arange(tmin, tmax, ja_period)
    n_times = len(common_times)

    # trim to the common time period
    time_slice = tools.filters.get_slice_to_time_base(tmin, n_times, ja_times)
    dofs = dofs[:, time_slice]
    # downsample pressure sensors
    for i_ps, ps_times in enumerate(ps_times_tot):
        ps_matrices_tot[i_ps] = tools.filters.downsample_at_timeseries(
            ps_times, ps_matrices_tot[i_ps], common_times)

    # find the active period - from the first crossing of 5% to the last
    ps_force_summed = np.zeros(np.size(common_times))
    for pmt in ps_matrices_tot:
        ps_force_summed += np.sum(pmt, axis=(1, 2))
    ps_force_summed_thr = np.max(ps_force_summed) * 0.05
    ps_force_above_thr = ps_force_summed >= ps_force_summed_thr
    ap_start = tools.misc.find_first(ps_force_above_thr)
    ap_end = tools.misc.find_last(ps_force_above_thr) + 1  # end + 1
    ap_mask = np.zeros(np.size(common_times)).astype(bool)
    ap_mask[ap_start:ap_end] = True

    return common_times, dofs, ps_matrices_tot, ap_mask


def get_ps_orientation(trial, mdof, ja_filter):
    '''Median world orientation of the pressure sensor during the active period.'''
    _, dofs, _, ap_mask = load_trial(trial, mdof, ja_filter)
    thorax, ps = [
        Rotation.from_euler(
            OSIM_EULER_SEQ, np.median(dofs[rot_indices(mdof, p)][:, ap_mask], axis=1),
            degrees=True)
        for p in ('Thorax_rot', 'ps_rot')]
    return thorax * ps


# to be run in parallel
def transform_trial(trial, mdof, ja_filter, object_def, ps_vertical_rotation, make_plots=False):
    common_times, dofs, ps_matrices_tot, ap_mask = load_trial(trial, mdof, ja_filter)
    dofs_prefilter = copy.deepcopy(dofs)

    ## redo the pressure sensor position from average center position and recorded desired
    ## rotation angle. Use minimum width between the sensor surfaces as minimum width measured with
    ## finger pads?
    ## width estimate:
    estimated_width_offset = 0  # mm
    estimated_object_width = (estimated_width_offset + object_def['pos_aperture(mm)'] / 1000.)
    ## measuring from the data instead
    object_width = np.median(dofs[[mdof['ps_halfwidth_tra']['index'],
                                  mdof['ps_halfwidth_tra_d']['index']]]) * 2
    if abs(object_width - estimated_object_width) > 0.05:
        ws('Calculated object width ({} m) is different from what it should be ({} m).'.format(
            object_width, estimated_object_width))
    if abs(object_width - estimated_object_width) > 0.10:
        ValueError('Calculated object width ({} m) is critically different from what it should be'
                   ' ({} m).'.format(
                       object_width, estimated_object_width))
    dofs[mdof['ps_halfwidth_tra']['index']] = object_width / 2
    dofs[mdof['ps_halfwidth_tra_d']['index']] = object_width / 2
    ## tra
    ps_tra_i_1 = mdof['ps_tra1']['index']
    ps_tra_i_2 = mdof['ps_tra2']['index']
    ps_tra_i_3 = mdof['ps_tra3']['index']
    # find the median of the final object position and replace with it the hold period position
    dofs[ps_tra_i_1, ap_mask] = np.median(dofs[ps_tra_i_1, ap_mask])
    dofs[ps_tra_i_2, ap_mask] = np.median(dofs[ps_tra_i_2, ap_mask])
    dofs[ps_tra_i_3, ap_mask] = np.median(dofs[ps_tra_i_3, ap_mask])
    ## rot
    ps_rot_i_1 = mdof['ps_rot1']['index']
    ps_rot_i_2 = mdof['ps_rot2']['index']
    ps_rot_i_3 = mdof['ps_rot3']['index']
    # find the median of the final object position and replace with it the hold period position
    dofs[ps_rot_i_1, ap_mask] = np.median(dofs[ps_rot_i_1, ap_mask])
    dofs[ps_rot_i_2, ap_mask] = np.median(dofs[ps_rot_i_2, ap_mask])
    dofs[ps_rot_i_3, ap_mask] = np.median(dofs[ps_rot_i_3, ap_mask])

    # rotate the world around the thorax so that the pressure sensor at tilt=0 is vertical
    if ps_vertical_rotation is not None:
        th_rot_is = rot_indices(mdof, 'Thorax_rot')
        dofs[th_rot_is] = (ps_vertical_rotation * Rotation.from_euler(
            OSIM_EULER_SEQ, dofs[th_rot_is].T, degrees=True)).as_euler(
                OSIM_EULER_SEQ, degrees=True).T

    # # TODO remove - potentially not needed
    # # push DOFs deeper within its ROM
    # for i_dof, dof_info in enumerate(mdof.values()):
    #     dofs[i_dof] = tools.filters.enforce_rom(dofs[i_dof], dof_info['range'], padding=0.01)

    # Save processed ja data
    opensim_io.export_mot(trial.post_kinematic_filename_mot,
                          list(mdof.keys()), common_times, dofs)

    # export to CSV with rotational transformed to radians
    rots = np.array([dof_info['rot'] for dof_info in mdof.values()], dtype=bool)
    dofs[rots, :] = dofs[rots, :] / 180 * np.pi
    dofs_prefilter[rots, :] = dofs_prefilter[rots, :] / 180 * np.pi
    io.export_csv(trial.post_kinematic_filename_csv,
                  ['time'] + list(mdof.keys()), [common_times] + dofs.tolist())

    # save processed pressure sensor data
    for ps_filename, ps_matrices in zip(trial.post_ps_tsm_filenames.values(), ps_matrices_tot):
        io.export_tsm_matrix(ps_filename, common_times, ps_matrices, type='period')

    if make_plots:
        ps_dofs = [k for k in mdof.keys() if k[:3] == 'ps_' and k[-2:] != '_d']
        dependent_dofs = [k for k in mdof.keys() if k[-2:] == '_d']
        anat_dofs = [k for k in mdof.keys() if k not in ps_dofs and k not in dependent_dofs]

        plot_some_dofs(
            'ps dofs trial {}'.format(trial.trial_number), common_times, dofs,
            dofs_prefilter, mdof, ps_dofs)
        plot_some_dofs(
            'anatomical dofs trial {}'.format(trial.trial_number), common_times, dofs,
            dofs_prefilter, mdof, anat_dofs)

        plt.figure()
        ax = plt.subplot(2, 1, 1)
        for dof_name in anat_dofs:
            ax.plot(common_times, dofs_prefilter[mdof[dof_name]['index']] -
                    dofs_prefilter[mdof[dof_name]['index']][0], 'k')
        ax.set_ylabel('DOFs, au')

        ax = plt.subplot(2, 1, 2, sharex=ax)
        for ps_matrices in ps_matrices_tot:
            ax.plot(common_times, np.sum(ps_matrices, axis=(1, 2)), 'k')
        ax.set_ylabel('PS, N')
        ax.set_xlabel('Time to TTL, s')




def plot_some_dofs(label, times, dofs, dofs_prefilter, mdof, dof_names, figsize=(16, 9)):
    xn_subplots, yn_subplots = tools.plotting.xy_numsubplots(len(dof_names))

    fig, axs = plt.subplots(xn_subplots, yn_subplots, sharex=True, figsize=figsize)
    axs = axs.flatten()
    plt.suptitle(label)
    axs_tra = []
    ax_rot = None

    for i_dof, (dof_name, ax) in enumerate(zip(dof_names, axs)):
        ax.plot(times, dofs_prefilter[mdof[dof_name]['index']], 'k')
        ax.plot(times, dofs[mdof[dof_name]['index']], 'r--')
        ax.set_ylabel(dof_name)
        ax.set_xlabel('Time, s')
        if mdof[dof_name]['rot']:
            if ax_rot is None:
                ax_rot = ax
            else:
                ax.sharey(ax_rot)
        else:
            axs_tra.append(ax)
    tools.plotting.match_yaxes_ranges(axs_tra)


def ja_filter(data):
    # butterworth low-pass (shared with tools.filters.joint_velocity)
    data = tools.filters.lowpass_butter(data, 20, JA_FREQUENCY, order=2)

    # gaussian
    gaussian_sd = 100  # ms
    gaussian_sd /= JA_TIME_PERIOD_MS
    data = scipy.ndimage.gaussian_filter1d(data, gaussian_sd, mode='reflect')

    # data = scipy.ndimage.median_filter(data, size=3, mode='nearest')

    return data


def process_and_align_data(
        preset, sessions, trials_sel, temp, processes, overwrite, make_plots):
    """Filters, resamples, and aligns pressure sensor and kinematic data to grasp onset.

    Arguments:
        server {str} --- Folder where the sessions are located.
        sessions {list of str} --- List of directories for processing. If empty, find all
            unprocessed directories.
        trials_sel {list of str} --- List of trials for processing. If empty, find all
            unprocessed trials.
        temp {str} --- Folder for local temporary storage.
        processes {int} --- Number of parallel processes in the pool.
        overwrite {bool} --- Overwrites the created files if they exist.
        preset {dict} --- Preset dictionary.
        make_plots {bool} --- Makes some inspection figures. Run with --processes 1.
    """
    rserv = preset['default_server']
    pserv = preset['processed_server']
    tools.logs.setup_logging(temp, sessions_dir=pserv)

    if not os.path.exists(rserv):
        raise ValueError('Server directory {} does not exist or is inaccessible.'.format(
            rserv))

    if len(sessions) == 0:
        sessions = meta_session.find_session_dirs(rserv)
    elif sessions[0].lower() == 'good':
        sessions = preset['good_sessions']

    if len(trials_sel) > 0 and len(sessions) > 1:
        ws('A subset of trials was selected, only the first session will be used.')
        sessions = sessions[:1]

    # sort
    sessions.sort()
    rs('Found {} sessions: {}'.format(len(sessions), ', '.join(sessions)))

    failed_trial_reports = []
    for session in tqdm.tqdm(sessions, ncols=100, desc='Sessions'):
        print()
        rs('Processing session {}.'.format(session))
        raw_ss = os.path.join(rserv, session)
        proc_ss = os.path.join(pserv, session)

        if not os.path.exists(raw_ss):
            ws('Session {} does not exist on the server.'.format(session))
            continue

        # load session meta
        try:
            mstruct, mdof, mobject, msession = meta_session.load_meta_information(raw_ss, proc_ss)
        except Exception as e:
            ws('Could not load meta data from session {}, skipping.'.format(session))
            ws('Error message: {}'.format(e))
            continue

        # accumulate data
        trials = []
        object_defs = []
        for trial in msession:
            if len(trials_sel) != 0 and trial.trial_number not in trials_sel:
                continue
            if not trial.do_all_pre_files_exist():
                continue
            if not overwrite and trial.do_all_post_files_exist():
                continue
            trials.append(trial)
            object_defs.append(copy.deepcopy(mobject[trial.object_id]['def']))

        rs('Found {} trials: {}'.format(
            len(trials), ', '.join([str(t.trial_number) for t in trials])))

        # average pressure sensor orientation over all tilt=0 trials of the session
        ps_vertical_rotation = None
        if mstruct['vertical_ps'] and len(trials) > 0:
            tilt0_trials = [
                trial for trial in msession if trial.do_all_pre_files_exist() and
                mobject[trial.object_id]['def']['pos_tilt(deg)'] == 0]
            if len(tilt0_trials) > 0:
                ps_orientation = Rotation.concatenate([
                    get_ps_orientation(trial, copy.deepcopy(mdof), ja_filter)
                    for trial in tqdm.tqdm(tilt0_trials, ncols=100, desc='PS orientation')]).mean()
                rs('Average PS orientation at tilt=0 ({}): {} deg'.format(
                    OSIM_EULER_SEQ, ps_orientation.as_euler(OSIM_EULER_SEQ, degrees=True)))
                ps_vertical_rotation = ps_orientation.inv()
            else:
                ws('No tilt=0 trials found, pressure sensor will not be made vertical.')

        os.makedirs(mstruct['post_ja_dir'], exist_ok=True)
        os.makedirs(mstruct['post_ps_dir'], exist_ok=True)

        p_args = list(zip(*[
            trials,
            [copy.deepcopy(mdof) for _ in trials],
            [ja_filter for _ in trials],
            object_defs,
            [ps_vertical_rotation for _ in trials],
            [make_plots for _ in trials]
        ]))

        # transform_trial(*(p_args[0]))
        # sys.exit()

        if len(p_args) > 0:
            pool = ReportingPool(transform_trial, p_args, processes=processes,
                                 report_on_change=True, track_failures=True)
            pool.start()

            if len(pool.failed_i_jobs) > 0:
                print()
                ws('Failed to transform trials:')
                for v in pool.failed_i_jobs:
                    ws('\t{}: {}'.format(trials[v].trial_number, pool.error_reports[v]))
                    failed_trial_reports.append('session {} trial {} error: {}'.format(
                        session, trials[v].trial_number, pool.error_reports[v]))

    if len(failed_trial_reports) > 0:
        print()
        ws('Failed trials across sessions:')
        for failed_trial_report in failed_trial_reports:
            ws('\t{}'.format(failed_trial_report))
