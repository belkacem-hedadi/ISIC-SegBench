import torch
import argparse
import json
import os
from glob import glob
from mmengine.config import Config

dtype_mapping = {
    "fp32": torch.float,
    "tf32": torch.float,
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
}

def parse_args(is_training=False):
    parser = argparse.ArgumentParser(description="Parse configuration and command-line arguments.")
    parser.add_argument("--config", help="Path to the model configuration file.")
    parser.add_argument("--seed", default=42, type=int, help="Random seed for reproducibility.")
    parser.add_argument("--checkpoint-path", default=None, type=str, help="Path to the model checkpoint. Overrides 'cfg.model.from_pretrained' if specified.")
    parser.add_argument("--batch-size", default=None, type=int, help="Batch size for training or inference.")
    parser.add_argument(
        "--outputs", 
        default=None, 
        type=str, 
        help=(
            "Directory path where output files will be saved, including checkpoints, "
            "videos, logs, and other experiment artifacts. If not specified, defaults "
            "to the current directory."
        )
    )
    if is_training:
        parser.add_argument("--lr", default=None, type=float, help="learning rate")
        parser.add_argument("--wandb", default=None, type=bool, help="enable wandb")
    else:
        parser.add_argument("--num-frames", default=None, type=int, help="Number of frames to process during inference.")

    return parser.parse_args()

def merge_args(cfg, args, training=False):
    if args.checkpoint_path is not None:
        cfg.model["from_pretrained"] = args.checkpoint_path
        if cfg.get("discriminator") is not None:
            cfg.discriminator["from_pretrained"] = args.checkpoint_path

        args.checkpoint_path = None
        if args.num_frames is not None:
            cfg.dataset["num_frames"] = args.num_frames

    for k, v in vars(args).items():
        if v is not None:
            cfg[k] = v
    return cfg

def load_configs(config_path):
    return Config.fromfile(config_path)

def parse_configs(training=False):
    args = parse_args(training)
    cfg = load_configs(args.config)
    cfg = merge_args(cfg, args, training)
    return cfg

def define_experiment_workspace(args, use_last_workspace=False):
    os.makedirs(args.outputs, exist_ok=True)
    experiment_directories = glob(os.path.join(args.outputs, "*"))
    experiment_count = len(experiment_directories)
    if use_last_workspace and experiment_count > 0:
        experiment_index = experiment_count - 1
    else:
        experiment_index = experiment_count

    model_name = args.model["type"].replace("/", "-")
    experiment_folder_name = f"{experiment_index:03d}-{model_name}"
    experiment_folder_path = os.path.join(args.outputs, experiment_folder_name)
    return experiment_folder_name, experiment_folder_path

def save_training_config(args, experiment_dir):
    with open(f"{experiment_dir}/config.json", "w") as f:
        json.dump(args, f, indent=4)

__all__ = [
    'load_configs',
    'parse_configs', 
    'define_experiment_workspace', 
    'save_training_config'
]