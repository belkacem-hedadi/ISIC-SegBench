import os
from collections import OrderedDict
import torch
import torch.distributed as dist
import torchvision.transforms as T
from torchvision.utils import save_image
# from colossalai.booster.plugin import LowLevelZeroPlugin 
# from SegDT.acceleration.parallel_states import set_data_parallel_group, set_sequence_parallel_group 
# from SegDT.acceleration.plugin import ZeroSeqParallelPlugin 
from SegDT.utils.misc import rgb_to_grayscale

def create_colossalai_plugin(plugin, dtype, grad_clip, sp_size, reduce_bucket_size_in_m: int = 20):
    if plugin == "zero2":
        assert sp_size == 1, "Zero2 plugin does not support sequence parallelism"
        plugin = LowLevelZeroPlugin(
            stage=2,
            precision=dtype,
            initial_scale=2**16,
            max_norm=grad_clip,
            reduce_bucket_size_in_m=reduce_bucket_size_in_m,
        )
        set_data_parallel_group(dist.group.WORLD)
    elif plugin == "zero2-seq":
        assert sp_size > 1, "Zero2-seq plugin requires sequence parallelism"
        plugin = ZeroSeqParallelPlugin(
            sp_size=sp_size,
            stage=2,
            precision=dtype,
            initial_scale=2**16,
            max_norm=grad_clip,
            reduce_bucket_size_in_m=reduce_bucket_size_in_m,
        )
        set_sequence_parallel_group(plugin.sp_group)
        set_data_parallel_group(plugin.dp_group)
    else:
        raise ValueError(f"Unknown plugin {plugin}")
    return plugin

@torch.no_grad()
def update_ema(
    ema_model: torch.nn.Module, 
    model: torch.nn.Module, 
    optimizer=None, 
    decay: float = 0.9999, 
    sharded: bool = True
) -> None:
    ema_params = OrderedDict(ema_model.named_parameters())
    model_params = OrderedDict(model.named_parameters())
    for name, param in model_params.items():
        if name == "pos_embed":
            continue
        if not param.requires_grad:
            continue
        if not sharded:
            param_data = param.data
            ema_params[name].mul_(decay).add_(param_data, alpha=1 - decay)
        else:
            if param.data.dtype != torch.float32:
                param_id = id(param)
                # master_param = optimizer.working_to_master_param[param_id] 
                # param_data = master_param.data 
                param_data = param.data.float() 
            else:
                param_data = param.data
            ema_params[name].mul_(decay).add_(param_data, alpha=1 - decay)

@torch.no_grad()
def visualize(
    args, 
    model, 
    # vae, # VAE is removed
    scheduler,
    dataloader, 
    writer, 
    global_step,
    device,
    dtype,
    sp_rank
):
    model.eval()
    save_dir = os.path.join(args.exp_dir, 'validation_images')
    if sp_rank == 0:
        os.makedirs(save_dir, exist_ok=True) 
    samples = []
    for _, batch in enumerate(dataloader):
        images = batch.pop("images").to(device, dtype)
        masks = batch.pop("masks").to(device, dtype)
        
        y = images.to(device, dtype)
        
        z = torch.randn(y.shape[0], masks.shape[1], masks.shape[2], masks.shape[3]).to(device, dtype)
        
        model_kwargs = dict(y=y)
        
        # Samples are now full-res masks
        samples = scheduler.sample(model, z.shape, z, device=device, model_kwargs=model_kwargs, num_timesteps=None).to(device, dtype)
        # samples = vae.decode(samples / vae.config.scaling_factor).sample # VAE is removed
        
        # Assuming samples are raw logits, apply sigmoid for thresholding
        samples = torch.sigmoid(samples)
        
        labels = torch.where(rgb_to_grayscale(masks.detach()) < args.threshold, 0, 1).cpu().float()
        outputs = torch.where(rgb_to_grayscale(samples.detach()) < args.threshold, 0, 1).cpu().float()
        if writer is not None:
            combined_images = []
            for idx in range(labels.shape[0]):
                combined = torch.cat((labels[idx], outputs[idx]), dim=1)
                combined_images.append(combined)
            final_image = torch.cat(combined_images, dim=2)
            writer.add_image("Image:", final_image, global_step=global_step)
            save_path = os.path.join(save_dir, f'final_image_{global_step}.png')
            save_image(final_image, save_path)
        break
    model.train()

__all__ = [
    # 'create_colossalai_plugin', # Removed
    'update_ema',
    'visualize'
]
