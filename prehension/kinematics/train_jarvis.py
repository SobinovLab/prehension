#!python3
# -*- coding: utf-8 -*-
"""
Trains Jarvis (JARVIS-HybridNet) networks: CenterDetect (cd), KeypointDetect (kd) and
HybridNet (hn) for one or several projects.

2026-11 fixes:
  * single-combo runs were trained twice (serial run fell through to the process pool);
  * HybridNet weight selection followed the wrong branch (keypoint weights were ignored and the
    HybridNet path was validated only when keypoint weights were empty);
  * Jarvis writes models/logs INTO the project folder. Use `local_copy` to train on a local copy
    of a project (e.g. one stored on the processed-data server) and optionally re-point the
    project's training datasets (`dataset_root`), since old configs reference retired servers.
  * Parallel training of several combos on one GPU is opt-in (`parallel`), default serial.

Copyright (C) 2024 Caleb Raman, Rashi Bhatt; 2026 Anton Sobinov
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
import os
import shutil

## CODE adapted from:
## JARVIS-HybridNet/jarvis/ui/interactive_cli/train_cli.py


def validate_pth_file(fp):
    assert os.path.isfile(fp), f'{fp} does not exist'
    assert fp.split(".")[-1] == 'pth', f'{fp} is not a .pth file'


def make_local_project_copy(src, dst, dataset_root=None, copy_models=True):
    '''Copies a Jarvis project (config.yaml, and models for fine-tuning) to dst.

    Arguments:
        dataset_root {str or None} -- if given, DATASET.DATASET_2D/3D in the copied config are
            replaced by os.path.join(dataset_root, basename(old path)).
    Returns dst.
    '''
    from ruamel.yaml import YAML
    os.makedirs(dst, exist_ok=True)
    shutil.copy(os.path.join(src, 'config.yaml'), os.path.join(dst, 'config.yaml'))
    if copy_models and os.path.isdir(os.path.join(src, 'models')):
        shutil.copytree(os.path.join(src, 'models'), os.path.join(dst, 'models'),
                        dirs_exist_ok=True)
    if dataset_root is not None:
        yaml = YAML()
        with open(os.path.join(dst, 'config.yaml')) as f:
            cfg = yaml.load(f)
        for k in ('DATASET_2D', 'DATASET_3D'):
            old = str(cfg['DATASET'][k]).replace('\\', '/').rstrip('/')
            cfg['DATASET'][k] = os.path.join(dataset_root, old.split('/')[-1])
        with open(os.path.join(dst, 'config.yaml'), 'w') as f:
            yaml.dump(cfg, f)
    return dst


def train_hybridnet(proj_name, weights_pretrain='None', keypoint_weights_pth=None,
                    HN_weights_pth=None, num_epochs=50, training_mode='all', bar_position=0,
                    bar_desc=''):
    import torch
    import jarvis.train_interface as train_interface
    from jarvis.config.project_manager import ProjectManager

    projectManager = ProjectManager()
    if not projectManager.load(proj_name):
        print(f"Could not load Project {proj_name}!")
        return

    if weights_pretrain == 'None':
        # keypoint detector: given file, else the latest trained KeypointDetect of the project
        if keypoint_weights_pth in (None, ''):
            weights_keypoint_detect = 'latest'
        else:
            validate_pth_file(keypoint_weights_pth)
            weights_keypoint_detect = keypoint_weights_pth
        # hybridnet: given file (continue training), else from scratch
        if HN_weights_pth in (None, ''):
            weights_hybridnet = None
        else:
            validate_pth_file(HN_weights_pth)
            weights_hybridnet = HN_weights_pth
    else:
        weights_keypoint_detect = None
        weights_hybridnet = weights_pretrain

    assert training_mode in ['3D_only', 'last_layers', 'bifpn', 'all']
    finetune = training_mode != '3D_only'
    assert torch.cuda.device_count() > 0
    train_interface.train_hybridnet(proj_name, num_epochs, weights_keypoint_detect,
                                    weights_hybridnet, training_mode, finetune,
                                    bar_position=bar_position, bar_desc=bar_desc)
    print('Training finished! Your HybridNet is ready for prediction.')


def train_keypoint_detect(proj_name, weights='None', num_epochs=50, bar_position=0, bar_desc=''):
    import torch
    import jarvis.train_interface as train_interface
    from jarvis.config.project_manager import ProjectManager
    projectManager = ProjectManager()
    if not projectManager.load(proj_name):
        print(f"Could not load Project {proj_name}!")
        return
    assert torch.cuda.device_count() > 0
    train_interface.train_efficienttrack('KeypointDetect', proj_name, num_epochs, weights,
                                         bar_position=bar_position, bar_desc=bar_desc)
    print('Training finished! Your KeypointDetect network is ready for prediction.')


def train_center_detect(proj_name, weights='None', num_epochs=50, bar_position=0, bar_desc=''):
    import torch
    import jarvis.train_interface as train_interface
    from jarvis.config.project_manager import ProjectManager
    projectManager = ProjectManager()
    if not projectManager.load(proj_name):
        print(f"Could not load Project {proj_name}!")
        return
    assert torch.cuda.device_count() > 0
    train_interface.train_efficienttrack('CenterDetect', proj_name, num_epochs, weights,
                                         bar_position=bar_position, bar_desc=bar_desc)
    print('Training finished! Your CenterDetect network is ready for prediction.')


def train(project, model, num_epochs, verbose, id):
    bar_desc = f"{project} | {model}"
    if model == 'cd':
        train_center_detect(project, num_epochs=num_epochs, bar_position=id, bar_desc=bar_desc)
    elif model == 'hn':
        train_hybridnet(project, num_epochs=num_epochs, bar_position=id, bar_desc=bar_desc)
    elif model == 'kd':
        train_keypoint_detect(project, num_epochs=num_epochs, bar_position=id, bar_desc=bar_desc)
    else:
        print(f'unrecognized training model name {model} (choose from: hn, cd, kd)')


def train_jarvis(combos, epochs, verbose, parallel=False, local_copy=None, dataset_root=None):
    """Trains Jarvis (pronounced 'Yar-vuh-s') in BULK.

    Arguments:
        combos {list of tuple} --- List of (project, model) tuples to train, model in
            {'cd', 'kd', 'hn'}. Order matters for serial runs: train kd before hn.
        epochs {int} --- Num epochs for training.
        verbose {bool}

    Keyword Arguments:
        parallel {bool} --- train combos in parallel processes (all on one GPU!).
        local_copy {str or None} --- train on copies of the projects in this directory
            (<local_copy>/<project basename>), leaving the original projects untouched.
        dataset_root {str or None} --- re-point training datasets of the copies.
    """
    if local_copy is not None:
        copied = {}
        new_combos = []
        for project, model in combos:
            if project not in copied:
                copied[project] = make_local_project_copy(
                    project, os.path.join(local_copy, os.path.basename(os.path.normpath(project))),
                    dataset_root=dataset_root)
            new_combos.append((copied[project], model))
        combos = new_combos

    if not parallel or len(combos) == 1:
        for i, (project, model) in enumerate(combos):
            train(project, model, epochs, verbose, 0)
        return

    with concurrent.futures.ProcessPoolExecutor(max_workers=min(8, len(combos))) as executor:
        futures = {executor.submit(train, p, m, epochs, verbose, i): (p, m)
                   for i, (p, m) in enumerate(combos)}
        for future in concurrent.futures.as_completed(futures):
            try:
                future.result()
            except Exception as exc:
                print(f'Exception occurred while training {futures[future]}: {exc}')
