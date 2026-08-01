import os
import random
import argparse
import glob
import importlib
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from module.unet import Diff_SFCT
from monai.inferers import SlidingWindowInferer
from monai.utils import set_determinism

from light_training.evaluation.metric import dice, hausdorff_distance_95, jaccard
from light_training.trainer import Trainer

from thop import profile, clever_format

set_determinism(123)

# -------------------- Per-dataset configuration --------------------
DATASET_CONFIG = {
    "isic2016": dict(
        data_root="/mnt/c/Users/Utilisateur/Desktop/ISIC2016",
        logdir="./logs_isic2016/",
        dataloader_module="dataloader_isic2016",
        checkpoint_glob="best_model_*.pt",
        display_name="ISIC 2016",
    ),
    "isic2017": dict(
        data_root="/mnt/c/Users/Utilisateur/Desktop/ISIC2017",
        logdir="./logs_isic2017/",
        dataloader_module="dataloader_isic2017",
        checkpoint_glob="final_model_*.pt",
        display_name="ISIC 2017",
    ),
    "isic2018": dict(
        data_root="/mnt/c/Users/Utilisateur/Desktop/ISIC_2018",
        logdir="./logs_isic/",
        dataloader_module="dataloader_isic2016",
        checkpoint_glob="best_model_*.pt",
        display_name="ISIC 2018",
    ),
}

image_size = 224
num_modality = 3
num_classes = 1

max_epoch = 100
batch_size = 8
val_every = 5

env = "pytorch"
num_gpus = 1
device = "cuda:0"
# ---------------------------------------------------------------------


class DiffSFCT(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = Diff_SFCT(2, num_modality, num_classes, [64, 128, 256, 512, 1024, 128],
                               act=("LeakyReLU", {"negative_slope": 0.1, "inplace": False}))

        betas = get_named_beta_schedule("linear", 1000)
        self.diffusion = SpacedDiffusion(use_timesteps=space_timesteps(1000, [1000]),
                                         betas=betas,
                                         model_mean_type=ModelMeanType.START_X,
                                         model_var_type=ModelVarType.FIXED_LARGE,
                                         loss_type=LossType.MSE,
                                         )

        self.sample_diffusion = SpacedDiffusion(use_timesteps=space_timesteps(1000, [10]),
                                                betas=betas,
                                                model_mean_type=ModelMeanType.START_X,
                                                model_var_type=ModelVarType.FIXED_LARGE,
                                                loss_type=LossType.MSE,
                                                )
        self.sampler = UniformSampler(1000)

    def forward(self, image=None, x=None, pred_type=None, step=None):
        if pred_type == "q_sample":
            noise = torch.randn_like(x).to(x.device)
            t, weight = self.sampler.sample(x.shape[0], x.device)
            return self.diffusion.q_sample(x, t, noise=noise), t, noise
        elif pred_type == "denoise":
            return self.model(x, t=step, image=image)
        elif pred_type == "ddim_sample":
            sample_out = self.sample_diffusion.ddim_sample_loop(self.model,
                                                                (1, num_classes, image_size, image_size),
                                                                model_kwargs={"image": image})
            sample_out = sample_out["pred_xstart"]
            return sample_out

class ISICEvaluator(Trainer):
    def __init__(self, env_type, max_epochs, batch_size, device="cpu", val_every=1, num_gpus=1,
                 logdir="./logs/", master_ip='localhost', master_port=17750, training_script="train.py"):
        super().__init__(env_type, max_epochs, batch_size, device, val_every, num_gpus,
                         logdir, master_ip, master_port, training_script)
        self.window_infer = SlidingWindowInferer(roi_size=[image_size, image_size],
                                                 sw_batch_size=1,
                                                 overlap=0.6)
        self.model = DiffSFCT()
        if os.path.exists(checkpoint_path):
            print(f"Loading checkpoint from {checkpoint_path}")
            self.model.load_state_dict(torch.load(checkpoint_path, map_location=device), strict=False)
        else:
            print("No checkpoint found, using random weights.")

    def get_input(self, batch):
        image = batch["image"]
        label = batch["label"]
        label = label.float()
        return image, label

    # ---------- Single-pass evaluation (original) ----------
    def validation_ds(self):
        test_loader = get_loader_isic(DATA_ROOT, image_size, num_classes, batch_size=1, split='test')
        dices = []
        ious = []
        hd95s = []
        accs = []
        precs = []
        recs = []
        specs = []

        self.model.eval()
        self.model.to(device)

        with torch.no_grad():
            for batch in test_loader:
                image = batch["image"].to(device)
                label = batch["label"].to(device)

                output = self.window_infer(image, self.model, pred_type="ddim_sample")
                output = torch.sigmoid(output)
                output = (output > 0.5).float().cpu().numpy()
                target = label.cpu().numpy()

                pred = output[0,0]
                gt = target[0,0]

                d = dice(pred, gt)
                i = jaccard(pred, gt)
                h = hausdorff_distance_95(pred, gt)

                # Additional metrics
                p_flat = pred.flatten()
                t_flat = gt.flatten()
                tp = np.sum((p_flat == 1) & (t_flat == 1))
                fp = np.sum((p_flat == 1) & (t_flat == 0))
                fn = np.sum((p_flat == 0) & (t_flat == 1))
                tn = np.sum((p_flat == 0) & (t_flat == 0))
                acc = (tp + tn) / (tp + tn + fp + fn + 1e-8)
                prec = tp / (tp + fp + 1e-8)
                rec = tp / (tp + fn + 1e-8)
                spec = tn / (tn + fp + 1e-8)

                dices.append(d)
                ious.append(i)
                hd95s.append(h)
                accs.append(acc)
                precs.append(prec)
                recs.append(rec)
                specs.append(spec)

                print(f"File: {batch['file'][0]}, Dice: {d:.4f}, IoU: {i:.4f}, HD95: {h:.2f}, "
                      f"Acc: {acc:.4f}, Prec: {prec:.4f}, Rec: {rec:.4f}, Spec: {spec:.4f}")

        avg_dice = np.mean(dices)
        avg_iou = np.mean(ious)
        avg_hd95 = np.nanmean(hd95s)   # ignore NaN
        avg_acc = np.mean(accs)
        avg_prec = np.mean(precs)
        avg_rec = np.mean(recs)
        avg_spec = np.mean(specs)

        print(f"\n--- {DATASET_DISPLAY_NAME} Test Results (single pass) ---")
        print(f"Average Dice:       {avg_dice:.4f}")
        print(f"Average IoU:        {avg_iou:.4f}")
        print(f"Average HD95:       {avg_hd95:.2f}" if not np.isnan(avg_hd95) else "Average HD95: N/A")
        print(f"Average Accuracy:   {avg_acc:.4f}")
        print(f"Average Precision:  {avg_prec:.4f}")
        print(f"Average Recall:     {avg_rec:.4f}")
        print(f"Average Specificity:{avg_spec:.4f}")
        return [avg_dice, avg_iou]

    def validation_step(self, batch):
        image, label = self.get_input(batch)
        output = self.window_infer(image, self.model, pred_type="ddim_sample")
        output = torch.sigmoid(output)
        output = (output > 0.5).float().cpu().numpy()
        target = label.cpu().numpy()
        return output, target

    # ---------- Bootstrap evaluation (inference only) ----------
    def compute_per_image_metrics(self, pred, target):
        """Return dict of all metrics for a single image (numpy arrays)."""
        p = pred.flatten()
        t = target.flatten()
        tp = np.sum((p == 1) & (t == 1))
        fp = np.sum((p == 1) & (t == 0))
        fn = np.sum((p == 0) & (t == 1))
        tn = np.sum((p == 0) & (t == 0))

        d = 2*tp / (2*tp + fp + fn + 1e-8)
        iou = tp / (tp + fp + fn + 1e-8)
        hd = hausdorff_distance_95(pred, target)          # may be NaN
        acc = (tp + tn) / (tp + tn + fp + fn + 1e-8)
        prec = tp / (tp + fp + 1e-8)
        rec = tp / (tp + fn + 1e-8)
        spec = tn / (tn + fp + 1e-8)

        return {"Dice": d, "IoU": iou, "HD95": hd, "Accuracy": acc,
                "Precision": prec, "Recall": rec, "Specificity": spec}

    def bootstrap_test_evaluation(self):
        """Perform bootstrap resampling on test set with 5 different seeds."""
        # Ensure model is loaded
        if not hasattr(self, 'model') or self.model is None:
            self.model = DiffSFCT()
            if os.path.exists(checkpoint_path):
                self.model.load_state_dict(torch.load(checkpoint_path, map_location=device), strict=False)
        self.model.to(device)
        self.model.eval()

        transform_test = transforms.Compose([ValidGenerator([image_size, image_size], num_classes)])
        test_dataset = ISICDataset(DATA_ROOT, split='test', transform=transform_test)
        n_test = len(test_dataset)

        metric_names = ["Dice", "IoU", "HD95", "Accuracy", "Precision", "Recall", "Specificity"]
        run_means = {name: [] for name in metric_names}

        seeds = [42, 123, 456, 789, 2024]

        for seed in seeds:
            print(f"\n--- Bootstrap run with seed {seed} ---")
            torch.manual_seed(seed)
            np.random.seed(seed)
            random.seed(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

            indices = np.random.choice(n_test, size=n_test, replace=True)
            bootstrap_dataset = Subset(test_dataset, indices)
            bootstrap_loader = DataLoader(bootstrap_dataset, batch_size=1, shuffle=False,
                                          num_workers=4, pin_memory=True)

            per_image_metrics = {name: [] for name in metric_names}

            with torch.no_grad():
                for batch in bootstrap_loader:
                    image = batch["image"].to(device)
                    label = batch["label"].to(device)

                    output = self.window_infer(image, self.model, pred_type="ddim_sample")
                    output = torch.sigmoid(output)
                    pred_np = (output > 0.5).float().cpu().numpy()[0,0]
                    target_np = label.cpu().numpy()[0,0]

                    metrics = self.compute_per_image_metrics(pred_np, target_np)
                    for name in metric_names:
                        per_image_metrics[name].append(metrics[name])

            # Compute mean for this run, ignoring NaN for HD95 only
            run_mean = {}
            for name in metric_names:
                vals = per_image_metrics[name]
                if name == "HD95":
                    vals_valid = [v for v in vals if not np.isnan(v)]
                    run_mean[name] = np.mean(vals_valid) if vals_valid else np.nan
                else:
                    run_mean[name] = np.mean(vals)
                run_means[name].append(run_mean[name])

            print(f"Run {seed} mean metrics: {run_mean}")

        # Compute overall mean and std across runs
        final_stats = {}
        for name in metric_names:
            means = np.array(run_means[name])
            valid_means = means[~np.isnan(means)]
            if len(valid_means) > 0:
                final_stats[name] = {"mean": np.mean(valid_means), "std": np.std(valid_means, ddof=1)}
            else:
                final_stats[name] = {"mean": np.nan, "std": np.nan}

        print("\n===== Final Bootstrap Statistics (Mean ± Std) =====")
        for name in metric_names:
            mean_val = final_stats[name]['mean']
            std_val = final_stats[name]['std']
            if np.isnan(mean_val):
                print(f"{name}: N/A")
            else:
                print(f"{name}: {mean_val:.4f} ± {std_val:.4f}")

        output_file = os.path.join(logdir, "mean_std_metrics_evaluate.txt")
        with open(output_file, 'w') as f:
            f.write("Metric\tMean\tStd\n")
            for name in metric_names:
                mean_val = final_stats[name]['mean']
                std_val = final_stats[name]['std']
                if np.isnan(mean_val):
                    f.write(f"{name}\tN/A\tN/A\n")
                else:
                    f.write(f"{name}\t{mean_val:.6f}\t{std_val:.6f}\n")
        print(f"\nBootstrap results saved to {output_file}")


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Diff-SFCT on an ISIC dataset")
    parser.add_argument("--dataset", required=True, choices=list(DATASET_CONFIG.keys()))
    parser.add_argument("--data-root", default=None, help="override the default data root for this dataset")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = DATASET_CONFIG[args.dataset]

    DATA_ROOT = args.data_root or cfg["data_root"]
    logdir = cfg["logdir"]
    model_save_path = os.path.join(logdir, "model")
    DATASET_DISPLAY_NAME = cfg["display_name"]

    _dl = importlib.import_module(cfg["dataloader_module"])
    get_loader_isic = _dl.get_loader_isic
    ValidGenerator = _dl.ValidGenerator
    ISICDataset = _dl.ISICDataset

    best_models = glob.glob(os.path.join(model_save_path, cfg["checkpoint_glob"]))
    if best_models:
        checkpoint_path = max(best_models, key=lambda x: float(x.split('_')[-1].replace('.pt', '')))
    else:
        checkpoint_path = None

    print("Calculating model complexity...")
    dummy_image = torch.randn(1, num_modality, image_size, image_size).to(device)
    dummy_label = torch.randn(1, num_classes, image_size, image_size).to(device)
    model = DiffSFCT().to(device)
    model.eval()

    flops, params = profile(model, inputs=(dummy_image, dummy_label, "denoise", torch.tensor([0]).to(device)),
                            verbose=False)
    macs = flops / 2
    flops, params, macs = clever_format([flops, params, macs], "%.3f")
    print(f"Params: {params}, FLOPs: {flops}, MACs: {macs}")

    evaluator = ISICEvaluator(env_type=env,
                              max_epochs=max_epoch,
                              batch_size=batch_size,
                              device=device,
                              logdir=logdir,
                              val_every=val_every,
                              num_gpus=num_gpus,
                              master_port=17751,
                              training_script=__file__)

    # Run single-pass evaluation
    evaluator.validation_ds()

    # Run bootstrap evaluation (inference only) - produces mean+/-std for all metrics
    evaluator.bootstrap_test_evaluation()
