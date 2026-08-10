# Copyright (c) OpenMMLab. All rights reserved.
import argparse
import logging
import os
import os.path as osp
import sys
import subprocess
import glob

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mmengine.config import Config, DictAction
from mmengine.logging import print_log
from mmengine.runner import Runner

from mmseg.registry import RUNNERS

import model
# Import custom datasets
import datasets  # noqa: F401, E402

def parse_args():
    parser = argparse.ArgumentParser(description='Train a segmentor')
    parser.add_argument('config', help='train config file path')
    parser.add_argument('--work-dir', help='the dir to save logs and models')
    parser.add_argument(
        '--resume',
        action='store_true',
        default=False,
        help='resume from the latest checkpoint in the work_dir automatically')
    parser.add_argument(
        '--amp',
        action='store_true',
        default=False,
        help='enable automatic-mixed-precision training')
    parser.add_argument(
        '--cfg-options',
        nargs='+',
        action=DictAction,
        help='override some settings in the used config, the key-value pair '
        'in xxx=yyy format will be merged into config file. If the value to '
        'be overwritten is a list, it should be like key="[a,b]" or key=a,b '
        'It also allows nested list/tuple values, e.g. key="[(a,b),(c,d)]" '
        'Note that the quotation marks are necessary and that no white space '
        'is allowed.')
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none',
        help='job launcher')
    parser.add_argument('--data-path', help='dataset path', type=str)
    # When using PyTorch version >= 2.0.0, the `torch.distributed.launch`
    # will pass the `--local-rank` parameter to `tools/train.py` instead
    # of `--local_rank`.
    parser.add_argument('--local_rank', '--local-rank', type=int, default=0)

    # ------------------- Bootstrap arguments -------------------
    parser.add_argument(
        '--bootstrap',
        action='store_true',
        default=True,
        help='run bootstrap inference after training (default: True)')
    parser.add_argument(
        '--num-bootstraps',
        type=int,
        default=5,
        help='number of bootstrap samples (default: 5)')
    parser.add_argument(
        '--seeds',
        nargs='+',
        type=int,
        default=[42, 123, 456, 789, 2024],
        help='seeds for each bootstrap run (default: 42 123 456 789 2024)')
    # ----------------------------------------------------------------

    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)

    return args

def main():
    args = parse_args()
    if args.data_path is not None:
        args.cfg_options = dict(
            train_dataloader=dict(dataset=dict(data_root=args.data_path)),
            val_dataloader=dict(dataset=dict(data_root=args.data_path)),
        )
    # load config
    cfg = Config.fromfile(args.config)
    cfg.launcher = args.launcher
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)

    # work_dir is determined in this priority: CLI > segment in file > filename
    if args.work_dir is not None:
        # update configs according to CLI args if args.work_dir is not None
        cfg.work_dir = args.work_dir
    elif cfg.get('work_dir', None) is None:
        # use config filename as default work_dir if cfg.work_dir is None
        cfg.work_dir = osp.join('./work_dirs',
                                osp.splitext(osp.basename(args.config))[0])

    # enable automatic-mixed-precision training
    if args.amp is True:
        optim_wrapper = cfg.optim_wrapper.type
        if optim_wrapper == 'AmpOptimWrapper':
            print_log(
                'AMP training is already enabled in your config.',
                logger='current',
                level=logging.WARNING)
        else:
            assert optim_wrapper == 'OptimWrapper', (
                '`--amp` is only supported when the optimizer wrapper type is '
                f'`OptimWrapper` but got {optim_wrapper}.')
            cfg.optim_wrapper.type = 'AmpOptimWrapper'
            cfg.optim_wrapper.loss_scale = 'dynamic'

    # resume training
    cfg.resume = args.resume

    # Ensure checkpoint hook saves best model based on mDice
    if 'checkpoint' in cfg.default_hooks:
        cfg.default_hooks['checkpoint']['save_best'] = 'mDice'
        cfg.default_hooks['checkpoint']['rule'] = 'greater'
    else:
        cfg.default_hooks['checkpoint'] = dict(
            type='CheckpointHook', save_best='mDice', rule='greater')

    # build the runner from config
    if 'runner_type' not in cfg:
        # build the default runner
        runner = Runner.from_cfg(cfg)
    else:
        # build customized runner from the registry
        # if 'runner_type' is set in the cfg
        runner = RUNNERS.build(cfg)

    # start training
    runner.train()

    # ------------------- Bootstrap inference after training -------------------
    if args.bootstrap:
        # Determine best checkpoint
        best_checkpoint = osp.join(cfg.work_dir, 'best_mDice.pth')
        if not osp.exists(best_checkpoint):
            # Fallback to latest checkpoint if best not found
            ckpt_files = glob.glob(osp.join(cfg.work_dir, '*.pth'))
            if ckpt_files:
                # take the latest by modification time
                best_checkpoint = max(ckpt_files, key=os.path.getmtime)
                print_log(f'best_mDice.pth not found; using latest: {best_checkpoint}', logger='current')
            else:
                raise FileNotFoundError(f'No checkpoint found in {cfg.work_dir}')

        print_log(f'Starting bootstrap inference with checkpoint: {best_checkpoint}', logger='current')

        # Build command to call the bootstrap script
        bootstrap_script = osp.join(osp.dirname(__file__), 'bootstrap_test_spatialmamba.py')
        cmd = [
            sys.executable,
            bootstrap_script,
            args.config,
            best_checkpoint,
            '--work-dir', cfg.work_dir,
            '--out', 'bootstrap_metrics.json',
            '--num-bootstraps', str(args.num_bootstraps),
            '--seeds'
        ] + [str(s) for s in args.seeds]

        # Pass cfg-options if any
        if args.cfg_options:
            # flatten dict into list of key=value strings
            opts = []
            for k, v in args.cfg_options.items():
                opts.append(f'{k}={v}')
            cmd.extend(['--cfg-options'] + opts)

        # Execute bootstrap script
        try:
            subprocess.run(cmd, check=True)
            print_log('Bootstrap inference completed successfully.', logger='current')
        except subprocess.CalledProcessError as e:
            print_log(f'Bootstrap inference failed with error: {e}', logger='current', level=logging.ERROR)
            raise
    # ------------------------------------------------------------------------

if __name__ == '__main__':
    main()