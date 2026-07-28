# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# GLIDE: https://github.com/openai/glide-text2im
# MAE: https://github.com/facebookresearch/mae/blob/main/models_mae.py
# --------------------------------------------------------
import os
import torch
import torch.nn as nn
from einops import repeat
from timm.models.vision_transformer import PatchEmbed, Mlp
from timm.models.layers import DropPath

from SegDT.models.modules import (
    modulate,
    get_2d_sincos_pos_embed,
    get_layernorm,
    Attention,
    MultiHeadCrossAttention,
    FinalLayer,
    TimestepEmbedder,
)
from SegDT.registery import MODELS

class DiTBlock(nn.Module):
    """
    A DiT block with adaptive layer norm zero (adaLN-Zero) conditioning.
    """
    def __init__(self, 
                 hidden_size, 
                 num_heads, 
                 mlp_ratio=4.0, 
                 drop_path=0.0,
                 **block_kwargs):
        super().__init__()
        self.norm1 = get_layernorm(hidden_size, eps=1e-6, elementwise_affine=False, use_kernel=True)
        self.attn = Attention(hidden_size, num_heads=num_heads, qkv_bias=True, **block_kwargs)

        self.norm_cross_attn = get_layernorm(hidden_size, eps=1e-6, elementwise_affine=False, use_kernel=True)
        self.cross_attn = MultiHeadCrossAttention(hidden_size, num_heads=num_heads, **block_kwargs)
        
        self.norm2 = get_layernorm(hidden_size, eps=1e-6, elementwise_affine=False, use_kernel=True)

        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp = Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0)

        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True)
        )

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x, t, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(t).chunk(6, dim=1)
        
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa.unsqueeze(1), scale_msa.unsqueeze(1)))

        x = x + self.drop_path(x)

        normed_x = modulate(self.norm_cross_attn(x), shift_msa.unsqueeze(1), scale_msa.unsqueeze(1))
        
        x = x + self.cross_attn(normed_x, c)

        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp.unsqueeze(1), scale_mlp.unsqueeze(1)))

        return x, c

class DiT(nn.Module):
    """
    Diffusion model with a Transformer backbone.
    """
    def __init__(
        self,
        input_size=32,
        patch_size=2,
        in_channels=4,
        hidden_size=1152,
        depth=28,
        num_heads=16,
        mlp_ratio=4.0,
        learn_sigma=True,
        pretrained_model_name_or_path=None,
    ):
        super().__init__()
        self.learn_sigma = learn_sigma
        self.in_channels = in_channels
        self.out_channels = in_channels * 2 if learn_sigma else in_channels
        self.patch_size = patch_size
        self.num_heads = num_heads

        self.x_embedder = PatchEmbed(input_size, patch_size, in_channels, hidden_size, bias=True)
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.y_embedder = PatchEmbed(input_size, patch_size, in_channels, hidden_size, bias=True)
        num_patches = self.x_embedder.num_patches
        # Will use fixed sin-cos embedding:
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_size), requires_grad=False)

        self.blocks = nn.ModuleList([
            DiTBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio) for _ in range(depth)
        ])

        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels)
        self.initialize_weights()

        if pretrained_model_name_or_path:
            weights = torch.load(os.path.join(pretrained_model_name_or_path, 'model', 'pytorch_model-00001.bin'))
            self.load_state_dict(weights)

    def initialize_weights(self):
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # Initialize (and freeze) pos_embed by sin-cos embedding:
        pos_embed = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.x_embedder.num_patches ** 0.5))
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed).float().unsqueeze(0))

        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d):
        w = self.x_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.x_embedder.proj.bias, 0)

        # Initialize label embedding table:
        w = self.y_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.y_embedder.proj.bias, 0)

        # Initialize timestep embedding MLP:
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        # Zero-out adaLN modulation layers in DiT blocks:
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out output layers:
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def unpatchify(self, x):
        """
        x: (N, T, patch_size**2 * C)
        imgs: (N, H, W, C)
        """
        c = self.out_channels
        p = self.x_embedder.patch_size[0]
        h = w = int(x.shape[1] ** 0.5)
        assert h * w == x.shape[1]

        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
        x = torch.einsum('nhwpqc->nchpwq', x)
        imgs = x.reshape(shape=(x.shape[0], c, h * p, h * p))
        return imgs

    def forward(self, x, t, y):
        """
        Forward pass of DiT.
        x: (B, C, H, W) tensor of spatial inputs (images or latent representations of images)
        t: (B,) tensor of diffusion timesteps
        y: (B, C, H, W) tensor of inputs condition
        """
        # B: batch_size (number of samples in a batch) -> *
        # D: transformer_hidden_size (dimensionality of transformer hidden layers) -> 384
        # P: patch_size (size of each patch) -> 8
        # C: in_channels (number of input channels) -> 4
        # H: height of the input image -> 32
        # W: width of the input image -> 32
        # S: spatial_size (number of patches) calculated as (H * W) / P**2 -> 16

        # x_embedder transforms input x into a sequence of embedded vectors with positional encoding
        x = self.x_embedder(x) + self.pos_embed  # [B, S, D] -> [*, 16, 384]
        # t_embedder transforms input t into a hidden representation
        t = self.t_embedder(t)  # [B, D] -> [*, 384]
        # y_embedder transforms input y into a sequence of embedded vectors
        y = self.y_embedder(y)  # [B, S, D] -> [*, 16, 384]

        # Repeat the embedding of t to match the spatial size S and add it to y for context
        c = repeat(t, "b d -> b s d", s=y.shape[1]) + y  # [B, S, D] -> [*, 16, 384]

        # Process the embedded inputs through each block in the transformer architecture
        for block in self.blocks:
            x, c = block(x, t, c)  # [B, S, D] -> [*, 16, 384]

        # Final layer processing, reshaping the output to have channels equal to out_channels
        x = self.final_layer(x, c)  # [B, D, P**2 * C] --> [*, 384, 256]

        # Unpatchify the output to reconstruct the original image dimensions
        x = self.unpatchify(x)  # [B, C, H, W] / C: out_channels
        return x

    def forward_with_cfg(self, x, t, y, cfg_scale):
        """
        Forward pass of DiT, but also batches the unconditional forward pass for classifier-free guidance.
        """
        # https://github.com/openai/glide-text2im/blob/main/notebooks/text2im.ipynb
        half = x[: len(x) // 2]
        combined = torch.cat([half, half], dim=0)
        model_out = self.forward(combined, t, y)
        # For exact reproducibility reasons, we apply classifier-free guidance on only
        # three channels by default. The standard approach to cfg applies it to all channels.
        # This can be done by uncommenting the following line and commenting-out the line following that.
        # eps, rest = model_out[:, :self.in_channels], model_out[:, self.in_channels:]
        eps, rest = model_out[:, :3], model_out[:, 3:]
        cond_eps, uncond_eps = torch.split(eps, len(eps) // 2, dim=0)
        half_eps = uncond_eps + cfg_scale * (cond_eps - uncond_eps)
        eps = torch.cat([half_eps, half_eps], dim=0)
        return torch.cat([eps, rest], dim=1)

#################################################################################
#                                   DiT Configs                                  #
#################################################################################

@MODELS.register_module("DiT_XL_2")
def DiT_XL_2(**kwargs):
    return DiT(depth=28, hidden_size=1152, patch_size=2, num_heads=16, **kwargs)
@MODELS.register_module("DiT_XL_4")
def DiT_XL_4(**kwargs):
    return DiT(depth=28, hidden_size=1152, patch_size=4, num_heads=16, **kwargs)
@MODELS.register_module("DiT_XL_8")
def DiT_XL_8(**kwargs):
    return DiT(depth=28, hidden_size=1152, patch_size=8, num_heads=16, **kwargs)
@MODELS.register_module("DiT_L_2")
def DiT_L_2(**kwargs):
    return DiT(depth=24, hidden_size=1024, patch_size=2, num_heads=16, **kwargs)
@MODELS.register_module("DiT_L_4")
def DiT_L_4(**kwargs):
    return DiT(depth=24, hidden_size=1024, patch_size=4, num_heads=16, **kwargs)
@MODELS.register_module("DiT_L_8")
def DiT_L_8(**kwargs):
    return DiT(depth=24, hidden_size=1024, patch_size=8, num_heads=16, **kwargs)
@MODELS.register_module("DiT_B_2")
def DiT_B_2(**kwargs):
    return DiT(depth=12, hidden_size=768, patch_size=2, num_heads=12, **kwargs)
@MODELS.register_module("DiT_B_4")
def DiT_B_4(**kwargs):
    return DiT(depth=12, hidden_size=768, patch_size=4, num_heads=12, **kwargs)
@MODELS.register_module("DiT_B_8")
def DiT_B_8(**kwargs):
    return DiT(depth=12, hidden_size=768, patch_size=8, num_heads=12, **kwargs)
@MODELS.register_module("DiT_S_2")
def DiT_S_2(**kwargs):
    return DiT(depth=12, hidden_size=384, patch_size=2, num_heads=6, **kwargs)
@MODELS.register_module("DiT_S_4")
def DiT_S_4(**kwargs):
    return DiT(depth=12, hidden_size=384, patch_size=4, num_heads=6, **kwargs)
@MODELS.register_module("DiT_S_8")
def DiT_S_8(**kwargs):
    return DiT(depth=12, hidden_size=384, patch_size=8, num_heads=6, **kwargs)
@MODELS.register_module("DiT_XS_2")
def DiT_XS_2(**kwargs):
    return DiT(depth=12, hidden_size=192, patch_size=2, num_heads=3, **kwargs)
@MODELS.register_module("DiT_XS_4")
def DiT_XS_4(**kwargs):
    return DiT(depth=12, hidden_size=192, patch_size=4, num_heads=3, **kwargs)
@MODELS.register_module("DiT_XS_8")
def DiT_XS_8(**kwargs):
    return DiT(depth=12, hidden_size=192, patch_size=8, num_heads=3, **kwargs)


DiT_models = {
    'DiT-XL/2': DiT_XL_2,  'DiT-XL/4': DiT_XL_4,  'DiT-XL/8': DiT_XL_8,
    'DiT-L/2':  DiT_L_2,   'DiT-L/4':  DiT_L_4,   'DiT-L/8':  DiT_L_8,
    'DiT-B/2':  DiT_B_2,   'DiT-B/4':  DiT_B_4,   'DiT-B/8':  DiT_B_8,
    'DiT-S/2':  DiT_S_2,   'DiT-S/4':  DiT_S_4,   'DiT-S/8':  DiT_S_8,
    'DiT-XS/2':  DiT_XS_2,   'DiT-XS/4':  DiT_XS_4,   'DiT-XS/8':  DiT_XS_8,
}