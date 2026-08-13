import torch

from config import IMAGE_SIZE


# Model Complexity Analysis
def calculate_model_complexity(model):
    from ptflops import get_model_complexity_info

    model.eval()
    with torch.cuda.device(0 if torch.cuda.is_available() else "cpu"):
        macs, params = get_model_complexity_info(
            model,
            (3, IMAGE_SIZE, IMAGE_SIZE),
            as_strings=False,
            print_per_layer_stat=False,
            verbose=False
        )

    params_m = params / 1e6
    macs_g = macs / 1e9
    flops_g = macs_g * 2  # standard definition

    print(f"Parameters: {params_m:.2f} M")
    print(f"MACs: {macs_g:.2f} G")
    print(f"FLOPs: {flops_g:.2f} G")

    return params_m, flops_g, macs_g
