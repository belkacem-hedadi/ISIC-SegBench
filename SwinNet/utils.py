import torch

from config import IMAGE_SIZE


def calculate_model_complexity(model):
    """Calculate model complexity metrics."""
    try:
        from ptflops import get_model_complexity_info
        
        model.eval()
        with torch.cuda.device(0) if torch.cuda.is_available() else torch.device('cpu'):
            macs, params = get_model_complexity_info(
                model, (3, IMAGE_SIZE, IMAGE_SIZE),
                as_strings=False,
                print_per_layer_stat=False,
                verbose=False
            )
        
        params_m = params / 1e6
        macs_g = macs / 1e9
        flops_g = macs_g * 2  # FLOPs ≈ 2 × MACs
        
        print("="*70)
        print("MODEL COMPLEXITY ANALYSIS")
        print("="*70)
        print(f"Parameters: {params_m:.2f} M")
        print(f"MACs: {macs_g:.2f} G")
        print(f"FLOPs: {flops_g:.2f} G")
        print("="*70)
        
        return params_m, flops_g, macs_g
    
    except ImportError:
        print("="*70)
        print("MODEL COMPLEXITY ANALYSIS")
        print("="*70)
        print("⚠ Warning: ptflops not installed. Install with: pip install ptflops")
        
        # Calculate parameters manually
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        params_m = total_params / 1e6
        
        print(f"Parameters: {params_m:.2f} M")
        print(f"Trainable Parameters: {trainable_params / 1e6:.2f} M")
        print("MACs: N/A (install ptflops for this metric)")
        print("FLOPs: N/A (install ptflops for this metric)")
        print("="*70)
        
        return params_m, None, None


# ============================================================================
# TRAINING UTILITIES
# ============================================================================

def clip_gradient(optimizer, grad_clip):
    for group in optimizer.param_groups:
        for param in group['params']:
            if param.grad is not None:
                param.grad.data.clamp_(-grad_clip, grad_clip)


def adjust_lr(optimizer, init_lr, epoch, decay_rate=0.1, decay_epoch=50):
    decay = decay_rate ** (epoch // decay_epoch)
    for param_group in optimizer.param_groups:
        param_group['lr'] = decay * init_lr
    return decay * init_lr
