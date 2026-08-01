from pathlib import Path
import torch
import numpy as np
from models import *

from utils.helper_funcs import (
    load_config,
    save_sampling_results_as_imgs,
    get_model_path,
    get_conf_name,
    print_config,
    draw_boundary,
    mean_of_list_of_tensors,
)
from forward.forward_schedules import ForwardSchedule
from reverse.reverse_process import sample
import matplotlib.pyplot as plt
from tqdm import tqdm
from modules.transforms import DiffusionTransform
import torchvision
import json
import shutil
from torch.utils.tensorboard import SummaryWriter
from common.logging import get_logger
from argument import get_argparser, sync_config
import sys, os
from metrics import get_binary_metrics
from loaders.dataloaders import get_dataloaders
import warnings
import random
import scipy.ndimage as ndimage   # for HD95
warnings.filterwarnings("ignore")


# ------------------- Monkey-patch reverse.reverse_process.p_sample -------------------
import reverse.reverse_process
original_p_sample = reverse.reverse_process.p_sample

def new_p_sample(forward_schedule, model, images, x, t, t_index):
    fs = forward_schedule
    exs = fs.extract(t, x.shape)
    betas_t = exs["betas"]
    sqrt_one_minus_alphas_cumprod_t = exs["sqrt_one_minus_alphas_cumprod"]
    sqrt_recip_alphas_t = exs["sqrt_recip_alphas"]

    if isinstance(model, DermoSegDiff):
        predicted_noise = model(x, images, t)
    elif isinstance(model, Baseline):
        predicted_noise = model(x, t, images)
    else:
        raise NotImplementedError(f'given model is unknown: {type(model)}')

    model_mean = sqrt_recip_alphas_t * (
        x - betas_t * predicted_noise / sqrt_one_minus_alphas_cumprod_t
    )

    if t_index == 0:
        return model_mean
    else:
        posterior_variance_t = exs["posterior_variance"]
        noise = torch.randn_like(x)
        return model_mean + torch.sqrt(posterior_variance_t) * noise

reverse.reverse_process.p_sample = new_p_sample
# ---------------------------------------------------------------------------------


# ------------------- Helper for HD95 -------------------
def compute_hd95_per_image(pred, gt):
    """
    pred, gt: binary 2D numpy arrays (0/1)
    Returns HD95 (float) or inf if either set is empty.
    """
    # Ensure binary
    pred = (pred > 0.5).astype(np.uint8)
    gt = (gt > 0.5).astype(np.uint8)

    if np.sum(pred) == 0 or np.sum(gt) == 0:
        return float('inf')

    # Distance transform of complement
    # For each foreground pixel in pred, distance to nearest foreground in gt
    dist_gt = ndimage.distance_transform_edt(1 - gt)
    d_pred_to_gt = dist_gt[pred == 1]

    # For each foreground pixel in gt, distance to nearest foreground in pred
    dist_pred = ndimage.distance_transform_edt(1 - pred)
    d_gt_to_pred = dist_pred[gt == 1]

    # Directed distances
    if len(d_pred_to_gt) == 0 or len(d_gt_to_pred) == 0:
        return float('inf')

    # 95th percentile of the maximum of the two directions
    hd = max(np.percentile(d_pred_to_gt, 95), np.percentile(d_gt_to_pred, 95))
    return hd


# ------------------- params --------------------
argparser = get_argparser()
args = argparser.parse_args(sys.argv[1:])

config = load_config(args.config_file)
config = sync_config(config, args)

logger = get_logger(
    filename=f"{config['model']['name']}_test", dir=f"logs/{config['dataset']['name']}"
)
print_config(config, logger)


jet = plt.get_cmap("jet")


def write_imgs(
    imgs, msks, prds, mid_prds, step, id, dataset, ids=None
):
    imgs = (imgs - imgs.min()) / (imgs.max() - imgs.min())
    img_grid = torchvision.utils.make_grid(imgs)
    msk_grid = torchvision.utils.make_grid(msks)
    prd_grid = torchvision.utils.make_grid(prds)

    mid_prds_jet = torch.zeros_like(imgs)
    for i, mid_prd in enumerate(mid_prds.detach().cpu().numpy()):
        t = jet(mid_prd[0]).transpose(2, 0, 1)[:-1, :, :]
        t = np.log(t + 0.1)
        t = (t - t.min()) / (t.max() - t.min())
        mid_prds_jet[i, :, :, :] = torch.tensor(t)

    mid_prd_grid = torchvision.utils.make_grid(mid_prds_jet)

    res_grid = draw_boundary(torch.where(msk_grid > 0, 1, 0), img_grid, (0, 255, 0))
    res_grid = draw_boundary(torch.where(prd_grid > 0, 1, 0), res_grid, (0, 0, 255))
    img_msk_prd_grid = torch.concat(
        [
            img_grid,
            mid_prd_grid,
            torch.tensor(res_grid).to(device)
        ],
        dim=1,
    )
    writer.add_image(f"{dataset}/Test:{id}", img_msk_prd_grid, step)


writer = SummaryWriter(f'{config["run"]["writer_dir"]}/{config["model"]["name"]}')

timesteps = config["diffusion"]["schedule"]["timesteps"]
epochs = config["training"]["epochs"]
INPUT_SIZE = config["dataset"]["input_size"]

batch_size = config["data_loader"]["train"]["batch_size"]
img_channels = config["dataset"]["img_channels"]
msk_channels = config["dataset"]["msk_channels"]

ensemble = config["testing"]["ensemble"]

ID = get_conf_name(config)
device = torch.device(config["run"]["device"])
logger.info(f"Device is <{device}>")


# --------- check required dirs --------------------
Path(config["model"]["save_dir"]).mkdir(exist_ok=True)
if config["testing"]["result_imgs"]["save"]:
    try:
        Path(config["testing"]["result_imgs"]["dir"] + "/" + ID).mkdir()
    except FileExistsError:
        shutil.rmtree(Path(config["testing"]["result_imgs"]["dir"] + "/" + ID))
        Path(config["testing"]["result_imgs"]["dir"] + "/" + ID).mkdir()


forward_schedule = ForwardSchedule(**config["diffusion"]["schedule"])
DT = DiffusionTransform((INPUT_SIZE, INPUT_SIZE))

# --------------- Datasets and Dataloaders -----------------
te_dataloader = get_dataloaders(config, "te")
test_dataset = te_dataloader.dataset


Net = globals()[config["model"]["class"]]
model = Net(**config["model"]["params"])
model.to(device)


# ------------------------ EMA -------------------------------
from ema_pytorch import EMA
try:
    if config["training"]["ema"]["use"]:
        ema = EMA(model=model, **config["training"]["ema"]["params"])
        ema.to(device)
    else:
        ema = None
except KeyError:
    logger.exception("You need to determine the EMA parameters at <config.training>!")


if config["testing"]["model_weigths"]["overload"]: 
    logger.info(f"trying to load the desired model:")
    best_model_path = config["testing"]["model_weigths"]["file_path"]
else:
    logger.info(f"trying to load the best model:")
    best_model_path = get_model_path(name=ID, dir=config["model"]["save_dir"])

logger.info(f" -> {best_model_path}")
if not os.path.isfile(best_model_path):
    logger.exception(f"wanted to load {best_model_path} file but it does not exist!")

checkpoint = torch.load(best_model_path, map_location="cpu")
try:
    if ema:
        ema.load_state_dict(checkpoint["ema"])
        model = ema.ema_model
        logger.info("ema loaded...")
    else:
        model.load_state_dict(checkpoint["model"])
        logger.info("simple model loaded...")
except:
    logger.exception("Something happened on loading the model weights!")

if torch.cuda.is_available():
    torch.cuda.empty_cache()
model.to(device)
total_params = sum(p.numel() for p in model.parameters())
logger.info(f"Number of model parameters: {total_params}")
model.eval()


# -------------------- Bootstrap sampler --------------------
class BootstrapSampler(torch.utils.data.Sampler):
    def __init__(self, data_source, replacement=True, num_samples=None):
        self.data_source = data_source
        self.num_samples = num_samples if num_samples is not None else len(data_source)
        self.replacement = replacement
    def __iter__(self):
        return iter(np.random.choice(len(self.data_source), size=self.num_samples, replace=self.replacement).tolist())
    def __len__(self):
        return self.num_samples


# -------------------- Bootstrap inference --------------------
seeds = [42, 123, 456, 789, 2024]
num_bootstrap = len(seeds)
bootstrap_results = []

save_images_for_first_seed = config["testing"]["result_imgs"]["save"]
test_loader_cfg = config["data_loader"]["test"]
test_batch_size = test_loader_cfg["batch_size"]

for run_idx, seed in enumerate(seeds):
    logger.info(f"\n--- Bootstrap run {run_idx+1}/{num_bootstrap} with seed {seed} ---")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    bootstrap_sampler = BootstrapSampler(test_dataset, replacement=True, num_samples=len(test_dataset))
    bootstrap_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=test_batch_size,
        sampler=bootstrap_sampler,
        num_workers=test_loader_cfg["num_workers"],
        pin_memory=test_loader_cfg["pin_memory"],
        drop_last=False,
    )

    # Standard binary metrics (no HD95)
    test_metrics = get_binary_metrics()

    # List to collect per‑image HD95 values for this bootstrap run
    all_hd95 = []

    if run_idx == 0 and save_images_for_first_seed:
        save_imgs = True
    else:
        save_imgs = False

    for step, batch in tqdm(
        enumerate(bootstrap_loader),
        desc=f"Bootstrap {run_idx+1} - Testing",
        total=len(bootstrap_loader),
    ):
        batch_imgs = batch["image"].to(device)
        batch_msks = batch["mask"].to(device)
        batch_ids = batch["id"]

        samples_list, mid_samples_list = [], []
        all_samples_list = []
        for en in range(ensemble):
            samples = sample(
                forward_schedule,
                model,
                images=batch_imgs,
                out_channels=batch_msks.shape[1],
                desc=f"ensemble {en+1}/{ensemble}",
            )
            samples_list.append(samples[-1][:, :1, :, :].to(device))
            mid_samples_list.append(
                samples[-int(0.1 * timesteps)][:, :1, :, :].to(device)
            )
            all_samples_list.append([s[:, :1, :, :] for s in samples])

        preds = mean_of_list_of_tensors(samples_list)
        mid_preds = mean_of_list_of_tensors(mid_samples_list)

        if batch_msks.shape[1] > 1:
            batch_msks = batch_msks[:, 0, :, :].unsqueeze(1)

        if batch_msks.shape[1] > 1:
            preds_ = torch.argmax(preds, 1, keepdim=False).float()
            msks_ = torch.argmax(batch_msks, 1, keepdim=False)
        else:
            preds_ = torch.where(preds > 0, 1, 0).float()
            msks_ = torch.where(batch_msks > 0, 1, 0)

        # Update standard metrics
        test_metrics.update(preds_, msks_)

        # Compute HD95 per image in this batch
        preds_np = preds_.cpu().numpy().astype(np.uint8)   # (B, H, W)
        msks_np = msks_.cpu().numpy().astype(np.uint8)     # (B, H, W)
        for i in range(preds_np.shape[0]):
            hd = compute_hd95_per_image(preds_np[i], msks_np[i])
            all_hd95.append(hd)

        if save_imgs:
            write_imgs(
                batch_imgs,
                batch_msks,
                preds,
                mid_preds,
                step=step,
                id=f"{ID}_BV_E{ensemble}_seed{seed}",
                dataset=config["dataset"]["name"].upper()
            )
            if config["testing"]["result_imgs"]["save"]:
                save_sampling_results_as_imgs(
                    batch_imgs,
                    batch_msks,
                    batch_ids,
                    preds,
                    all_samples_list,
                    middle_steps_of_sampling=8,
                    save_dir=config["testing"]["result_imgs"]["dir"],
                    dataset_name=config["dataset"]["name"].upper(),
                    result_id=f"{ID}_BV_E{ensemble}_seed{seed}",
                    img_ext="png",
                    save_mat=True,
                )

    # Compute all metrics
    result = test_metrics.compute()
    result_dict = {k: v.item() for k, v in result.items()}

    # Aggregate HD95: filter infs, then mean
    valid_hd95 = [h for h in all_hd95 if np.isfinite(h)]
    hd95_mean = np.mean(valid_hd95) if len(valid_hd95) > 0 else float('nan')
    result_dict["metrics/BinaryHausdorffDistance95"] = hd95_mean

    logger.info(f"Results for seed {seed}:")
    logger.info(json.dumps(result_dict, indent=4))
    bootstrap_results.append(result_dict)

# -------------------- Aggregate --------------------
metric_names = list(bootstrap_results[0].keys())
means = {}
stds = {}
for metric in metric_names:
    values = [res[metric] for res in bootstrap_results]
    means[metric] = np.mean(values)
    stds[metric] = np.std(values, ddof=1)

logger.info("\n" + "="*50)
logger.info("BOOTSTRAP AGGREGATED RESULTS (Mean ± Std Dev over 5 seeds):")
for metric in metric_names:
    logger.info(f"{metric}: {means[metric]:.6f} ± {stds[metric]:.6f}")
logger.info("="*50 + "\n")

output_path = "mean_std_metrics.txt"
with open(output_path, "w") as f:
    f.write("Metric\tMean\tStdDev\n")
    for metric in metric_names:
        f.write(f"{metric}\t{means[metric]:.6f}\t{stds[metric]:.6f}\n")
logger.info(f"Mean and std metrics saved to {output_path}")

writer.add_text("Bootstrap/Mean_Std", 
                "\n".join([f"{k}: {means[k]:.6f} ± {stds[k]:.6f}" for k in metric_names]))

writer.flush()
writer.close()
logger.info("Bootstrap inference completed.")