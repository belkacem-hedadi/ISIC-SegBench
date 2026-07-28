import os
import torch
from torchvision.utils import save_image
from collections import OrderedDict
from SegDT.utils.misc import rgb_to_grayscale

@torch.no_grad()
def update_ema(
    ema_model: torch.nn.Module,
    model: torch.nn.Module,
    optimizer=None,
    decay: float = 0.9999,
    sharded: bool = False
) -> None:
    """
    Update Exponential Moving Average of model parameters.
    
    """
    ema_params = OrderedDict(ema_model.named_parameters())
    model_params = OrderedDict(model.named_parameters())
    for name, param in model_params.items():
        if name == "pos_embed" or not param.requires_grad:
            continue
        if name not in ema_params:
            print(f"Warning: {name} not in EMA model")
            continue
        if not sharded:
            param_data = param.data
            ema_params[name].mul_(decay).add_(param_data, alpha=1 - decay)
        else:
            if param.data.dtype != torch.float32:
                param_id = id(param)
                master_param = optimizer.working_to_master_param[param_id]
                param_data = master_param.data
            else:
                param_data = param.data
            if ema_params[name].shape != param_data.shape:
                param_data = param_data.view_as(ema_params[name])
            ema_params[name].mul_(decay).add_(param_data, alpha=1 - decay)


def forward_step(
    config,
    vae,
    model,
    scheduler,
    images,
    masks,
    device,
    timers,
    timer_list,
    record_execution_time
):
    """
    Perform a single forward step during training.

    """
    with timers["encode"] as encode_t:
        with torch.no_grad():
            if config.get("load_image_features", False):
                y = images.to(device)
                z = masks.to(device)
            else:
                y = vae.encode(images.float()).latents

                # TAESD expects 3-channel input, so convert 1-channel masks
                if masks.shape[1] == 1:
                    masks_3ch = masks.repeat(1, 3, 1, 1)
                else:
                    masks_3ch = masks
                z = vae.encode(masks_3ch.float()).latents
            t = None

    if record_execution_time:
        timer_list.append(encode_t)

    model_kwargs = dict(y=y)

    with timers["diffusion"] as loss_t:
        # Compute rectified flow loss in latent space
        loss_dict = scheduler.training_losses(model, z, t, model_kwargs, noise=None)

    if record_execution_time:
        timer_list.append(loss_t)

    return loss_dict["loss"]


def backward_step(
    loss,
    optimizer,
    lr_scheduler=None,
    timers=None,
    timer_list=None,
    record_execution_time=False,
    step_scheduler: bool = False
):
    """
    Perform backward pass and optimizer step.

    Args:
        step_scheduler: If False (default), don't step scheduler here.
                       It will be stepped per-epoch in train.py instead.
    """
    if timers is None:
        timers = {"backward": DummyTimer()}

    with timers["backward"] as backward_t:
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        
        if step_scheduler and lr_scheduler is not None:
            lr_scheduler.step()

    if record_execution_time and timer_list is not None:
        timer_list.append(backward_t)

    return loss


class DummyTimer:
    """Dummy timer for when timing is not needed."""
    def __enter__(self):
        return self
    def __exit__(self, *args):
        pass


@torch.no_grad()
def visualize(
    args,
    model,
    vae,
    scheduler,
    dataloader,
    writer,
    global_step,
    device,
    sp_rank
):
    """
    Generate visualization of segmentation results.

    """
    model.eval()
    save_dir = os.path.join(args.experiment_directory, 'validation_images')
    if sp_rank == 0:
        os.makedirs(save_dir, exist_ok=True)

    for _, batch in enumerate(dataloader):
        images = batch["images"].to(device)
        masks = batch["masks"].to(device)

        y = vae.encode(images.float()).latents

        
        z = torch.randn(y.shape[0], 4, 32, 32, device=device)

        model_kwargs = dict(y=y)

        z_sample = scheduler.sample(
            model, z.shape, z, device=device,
            model_kwargs=model_kwargs,
            num_timesteps=scheduler.num_sampling_steps
        )

        
        samples = vae.decode(z_sample.float()).sample

        # Convert 3-channel output to grayscale for segmentation
        samples_gray = rgb_to_grayscale(samples)

        
        labels = (masks > args.threshold).float().cpu()
        outputs = (samples_gray > args.threshold).float().cpu()

        if writer is not None or sp_rank == 0:
            combined_images = []
            for idx in range(min(labels.shape[0], outputs.shape[0])):
                label_img = labels[idx]
                output_img = outputs[idx]
                if label_img.shape != output_img.shape:
                    output_img = torch.nn.functional.interpolate(
                        output_img.unsqueeze(0),
                        size=label_img.shape[-2:],
                        mode='bilinear',
                        align_corners=False
                    ).squeeze(0)
                combined = torch.cat((label_img, output_img), dim=2)
                combined_images.append(combined)
            if combined_images:
                final_image = torch.cat(combined_images, dim=1)
                save_path = os.path.join(save_dir, f'final_image_{global_step}.png')
                save_image(final_image, save_path)
                if writer is not None:
                    writer.add_image("Segmentation", final_image, global_step)
        break  
    
    model.train()
