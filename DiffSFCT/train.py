import os
import random
import argparse
import importlib
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import transforms

from module.unet import Diff_SFCT
from monai.inferers import SlidingWindowInferer
from monai.losses.dice import DiceLoss
from monai.utils import set_determinism

from guided_diffusion.gaussian_diffusion import get_named_beta_schedule, ModelMeanType, ModelVarType, LossType
from guided_diffusion.resample import UniformSampler
from guided_diffusion.respace import SpacedDiffusion, space_timesteps

from light_training.evaluation.metric import dice, jaccard, hausdorff_distance_95
from light_training.trainer import Trainer
from light_training.utils.files_helper import save_new_model_and_delete_last
from light_training.utils.lr_scheduler import LinearWarmupCosineAnnealingLR

from thop import profile, clever_format

set_determinism(123)

# -------------------- Per-dataset configuration --------------------
DATASET_CONFIG = {
    "isic2016": dict(
        data_root="/mnt/c/Users/Utilisateur/Desktop/ISIC2016",
        logdir="./logs_isic2016/",
        dataloader_module="dataloader_isic2016",
    ),
    "isic2017": dict(
        data_root="/mnt/c/Users/Utilisateur/Desktop/ISIC2017",
        logdir="./logs_isic2017/",
        dataloader_module="dataloader_isic2017",
    ),
    "isic2018": dict(
        data_root="/mnt/c/Users/Utilisateur/Desktop/ISIC_2018",
        logdir="./logs_isic/",
        dataloader_module="dataloader_isic2016",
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

class ISICTrainer(Trainer):
    def __init__(self, env_type, max_epochs, batch_size, device="cpu", val_every=1, num_gpus=1,
                 logdir="./logs/", master_ip='localhost', master_port=17750, training_script="train.py"):
        super().__init__(env_type, max_epochs, batch_size, device, val_every, num_gpus,
                         logdir, master_ip, master_port, training_script)
        self.window_infer = SlidingWindowInferer(roi_size=[image_size, image_size],
                                                 sw_batch_size=1,
                                                 overlap=0.5)
        self.model = DiffSFCT()
        self.best_mean_dice = 0.0
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=2e-4, weight_decay=1e-3)
        self.ce = nn.CrossEntropyLoss()
        self.mse = nn.MSELoss()
        self.scheduler = LinearWarmupCosineAnnealingLR(self.optimizer,
                                                       warmup_epochs=100,
                                                       max_epochs=max_epochs)
        self.bce = nn.BCEWithLogitsLoss()
        self.dice_loss = DiceLoss(sigmoid=True, to_onehot_y=False)

    def get_input(self, batch):
        image = batch["image"]
        label = batch["label"]
        label = label.float()
        return image, label

    def training_step(self, batch):
        image, label = self.get_input(batch)
        x_start = label

        x_start = x_start * 2 - 1
        x_t, t, noise = self.model(x=x_start, pred_type="q_sample")
        pred_xstart = self.model(x=x_t, step=t, image=image, pred_type="denoise")

        loss_dice = self.dice_loss(pred_xstart, label)
        loss_bce = self.bce(pred_xstart, label)

        pred_xstart_sigmoid = torch.sigmoid(pred_xstart)
        loss_mse = self.mse(pred_xstart_sigmoid, label)

        loss = loss_dice + loss_bce + loss_mse
        self.log("train_loss", loss, step=self.global_step)
        return loss

    def validation_ds(self):
        val_loader = get_loader_isic(DATA_ROOT, image_size, num_classes, batch_size=1, split='val')

        dices = []
        ious = []

        self.model.eval()
        with torch.no_grad():
            for batch in val_loader:
                image = batch["image"].to(device)
                label = batch["label"].to(device)

                output = self.window_infer(image, self.model, pred_type="ddim_sample")
                output = torch.sigmoid(output)
                output = (output > 0.5).float().cpu().numpy()
                target = label.cpu().numpy()

                d = dice(output[0,0], target[0,0])
                i = jaccard(output[0,0], target[0,0])

                dices.append(d)
                ious.append(i)

        avg_dice = np.mean(dices)
        avg_iou = np.mean(ious)

        print(f"Validation Dice: {avg_dice:.4f}, IoU: {avg_iou:.4f}")

        self.log("val_dice", avg_dice, step=self.epoch)
        self.log("val_iou", avg_iou, step=self.epoch)

        return [avg_dice]

    def validation_step(self, batch):
        image, label = self.get_input(batch)
        output = self.window_infer(image, self.model, pred_type="ddim_sample")
        output = torch.sigmoid(output)
        output = (output > 0.5).float().cpu().numpy()
        target = label.cpu().numpy()
        return output, target

    def validation_end(self, mean_val_outputs):
        mean_dice = mean_val_outputs[0]
        if mean_dice > self.best_mean_dice:
            self.best_mean_dice = mean_dice
            save_new_model_and_delete_last(self.model,
                                           os.path.join(model_save_path, f"best_model_{mean_dice:.4f}.pt"),
                                           delete_symbol="best_model")
        save_new_model_and_delete_last(self.model,
                                       os.path.join(model_save_path, f"final_model_{mean_dice:.4f}.pt"),
                                       delete_symbol="final_model")

    # ---------- Bootstrap test evaluation (with NaN handling) ----------
    def compute_per_image_metrics(self, pred, target):
        """
        pred, target: binary numpy arrays of shape (H, W) with values 0/1
        Returns dict with Dice, IoU, HD95, Accuracy, Precision, Recall, Specificity
        """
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
        import glob
        best_models = glob.glob(os.path.join(model_save_path, "best_model_*.pt"))
        if best_models:
            checkpoint_path = max(best_models, key=lambda x: float(x.split('_')[-1].replace('.pt','')))
            print(f"Loading best checkpoint from {checkpoint_path}")
            self.model.load_state_dict(torch.load(checkpoint_path, map_location=device), strict=False)
        else:
            print("No best checkpoint found, using current model weights.")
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
                    # Filter out NaN values
                    vals_valid = [v for v in vals if not np.isnan(v)]
                    run_mean[name] = np.mean(vals_valid) if vals_valid else np.nan
                else:
                    run_mean[name] = np.mean(vals)
                run_means[name].append(run_mean[name])

            print(f"Run {seed} mean metrics: {run_mean}")

        # Compute overall mean and std across runs, handling possible NaNs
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

        output_file = os.path.join(logdir, "mean_std_metrics.txt")
        with open(output_file, 'w') as f:
            f.write("Metric\tMean\tStd\n")
            for name in metric_names:
                mean_val = final_stats[name]['mean']
                std_val = final_stats[name]['std']
                if np.isnan(mean_val):
                    f.write(f"{name}\tN/A\tN/A\n")
                else:
                    f.write(f"{name}\t{mean_val:.6f}\t{std_val:.6f}\n")
        print(f"\nResults saved to {output_file}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train Diff-SFCT on an ISIC dataset")
    parser.add_argument("--dataset", required=True, choices=list(DATASET_CONFIG.keys()))
    parser.add_argument("--data-root", default=None, help="override the default data root for this dataset")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = DATASET_CONFIG[args.dataset]

    DATA_ROOT = args.data_root or cfg["data_root"]
    logdir = cfg["logdir"]
    model_save_path = os.path.join(logdir, "model")

    _dl = importlib.import_module(cfg["dataloader_module"])
    get_loader_isic = _dl.get_loader_isic
    ValidGenerator = _dl.ValidGenerator
    ISICDataset = _dl.ISICDataset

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

    trainer = ISICTrainer(env_type=env,
                          max_epochs=max_epoch,
                          batch_size=batch_size,
                          device=device,
                          logdir=logdir,
                          val_every=val_every,
                          num_gpus=num_gpus,
                          master_port=17751,
                          training_script=__file__)

    train_loader = get_loader_isic(DATA_ROOT, image_size, num_classes, batch_size, 'train')
    val_loader = get_loader_isic(DATA_ROOT, image_size, num_classes, batch_size, 'val')

    trainer.train(train_dataset=train_loader.dataset, val_dataset=val_loader.dataset)
    trainer.bootstrap_test_evaluation()
