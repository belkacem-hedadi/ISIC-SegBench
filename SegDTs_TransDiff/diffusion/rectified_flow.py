# Corrected Rectified Flow implementation matching the SegDT paper
# Based on: "Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow"
# And SegDT paper description

import torch
import torch.nn as nn
from SegDT.schedulers.utils import mean_flat

class RFlow:
    """
    Rectified Flow scheduler for diffusion models.
    
    Key differences from DDPM:
    1. Forward process: Linear interpolation z_t = (1-t)*z_0 + t*noise
    2. Model predicts: Velocity v = noise - z_0 (or z_0 - noise)
    3. Sampling: Euler method z_{t-1} = z_t - v * dt
    
    Based on SegDT paper:
    "We employ a rectified flow approach to learn a modified, more efficient reverse process.
    z_{t-1} = z_t + v_θ(z_t, t, y) * Δt"
    """
    
    def __init__(
        self,
        num_timesteps: int = 1000,
        num_sampling_steps: int = 15,  # SegDT uses 15 steps for inference
    ):
        self.num_timesteps = num_timesteps
        self.num_sampling_steps = num_sampling_steps
        
        # For compatibility with existing code that checks these attributes
        self.betas = torch.zeros(num_timesteps)
        self.alphas = torch.ones(num_timesteps)
        self.alphas_cumprod = torch.ones(num_timesteps)

    def add_noise(
        self,
        original_samples: torch.Tensor,
        noise: torch.Tensor,
        timesteps: torch.IntTensor,
    ) -> torch.Tensor:
        """
        Add noise using linear interpolation (Rectified Flow forward process).
        
        z_t = (1 - t/T) * z_0 + (t/T) * noise
        
        When t=0: z_t = z_0 (clean)
        When t=T: z_t = noise (pure noise)
        
        :param original_samples: Clean samples z_0 [N x C x H x W]
        :param noise: Noise to add [N x C x H x W]
        :param timesteps: Timestep indices [N]
        :return: Noisy samples z_t [N x C x H x W]
        """
        # Normalize timestep to [0, 1]
        t = timesteps.float() / self.num_timesteps
        
        # Reshape for broadcasting: [N] -> [N, 1, 1, 1]
        t = t.view(-1, 1, 1, 1)
        
        # Linear interpolation
        # z_t = (1-t) * z_0 + t * noise
        return (1 - t) * original_samples + t * noise

    def q_sample(
        self,
        x_start: torch.Tensor,
        t: torch.IntTensor,
        noise: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Sample from q(z_t | z_0) using linear interpolation.
        """
        if noise is None:
            noise = torch.randn_like(x_start)
        return self.add_noise(x_start, noise, t)

    def get_velocity_target(
        self,
        x_start: torch.Tensor,
        noise: torch.Tensor,
    ) -> torch.Tensor:
        """
        Get target velocity for Rectified Flow.
        
        Standard formulation: v = noise - x_0
        SegDT formulation: v = x_0 - noise (opposite sign, both valid)
        
        Using SegDT's formulation here for consistency with their training.
        """
        return x_start - noise  # SegDT's formulation

    def training_losses(
        self,
        model: nn.Module,
        x_start: torch.Tensor,
        t: torch.IntTensor,
        model_kwargs: dict = None,
        noise: torch.Tensor = None,
    ) -> dict:
        """
        Compute training losses for Rectified Flow.
        
        :param model: The model that predicts velocity
        :param x_start: Clean latent z_0 [N x C x H x W]
        :param t: Timesteps (can be None, will sample uniformly)
        :param model_kwargs: Additional kwargs for model (e.g., conditioning y)
        :param noise: Optional specific noise
        :return: Dictionary with 'loss' key
        """
        if model_kwargs is None:
            model_kwargs = {}
        if noise is None:
            noise = torch.randn_like(x_start)
        
        # Sample timesteps if not provided
        if t is None:
            t = torch.rand((x_start.shape[0],), device=x_start.device) * self.num_timesteps
            t = t.long()
        
        # Forward process: get noisy sample
        x_t = self.q_sample(x_start, t, noise)
        
        # Model prediction
        model_output = model(x_t, t, **model_kwargs)
        
        # Handle model output (might output velocity + variance)
        # SegDT model outputs 2*C channels: velocity + variance
        if model_output.shape[1] == x_start.shape[1] * 2:
            velocity_pred, _ = model_output.chunk(2, dim=1)
        else:
            velocity_pred = model_output
        
        # Target velocity (SegDT formulation: v = x_0 - noise)
        velocity_target = self.get_velocity_target(x_start, noise)
        
        # MSE loss
        loss = mean_flat((velocity_pred - velocity_target).pow(2))
        
        return {"loss": loss.mean(), "mse": loss.mean()}

    def sample_timesteps(self, batch_size: int, device: torch.device = None) -> torch.IntTensor:
        """
        Sample random timesteps uniformly.
        """
        return torch.randint(0, self.num_timesteps, (batch_size,), device=device)

    def euler_step(
        self,
        model: nn.Module,
        x: torch.Tensor,
        t: torch.IntTensor,
        dt: float,
        model_kwargs: dict = None,
    ) -> torch.Tensor:
        """
        Single Euler integration step for Rectified Flow.
        
        z_{t-1} = z_t - v_θ(z_t, t) * dt
        
        Note: SegDT uses v = x_0 - noise, so to go from noise to clean,
        we need: z_{t-1} = z_t + v * dt (because v points from noise to clean)
        
        Actually, let's derive it properly:
        - SegDT target: v = x_0 - noise = -(noise - x_0)
        - Standard RF: v = noise - x_0 (points from clean to noise)
        - To denoise: z_{t-1} = z_t - v_standard * dt
        - With SegDT's v: z_{t-1} = z_t + v_segdt * dt
        
        :param model: Velocity prediction model
        :param x: Current noisy sample z_t
        :param t: Current timestep
        :param dt: Step size (1/num_steps)
        :param model_kwargs: Additional model kwargs
        :return: Next sample z_{t-1}
        """
        if model_kwargs is None:
            model_kwargs = {}
        
        model_output = model(x, t, **model_kwargs)
        
        # Extract velocity prediction
        if model_output.shape[1] == x.shape[1] * 2:
            velocity_pred, _ = model_output.chunk(2, dim=1)
        else:
            velocity_pred = model_output
        
        # Euler step for SegDT's velocity formulation (v = x_0 - noise)
        # To denoise, we add the velocity (since it points from noise toward clean)
        x_next = x + velocity_pred * dt
        
        return x_next

    def sample(
        self,
        model: nn.Module,
        shape: tuple,
        noise: torch.Tensor = None,
        device: torch.device = torch.device('cpu'),
        dtype: torch.dtype = torch.float32,
        model_kwargs: dict = None,
        num_timesteps: int = None,
        progress: bool = False,
    ) -> torch.Tensor:
        """
        Generate samples using Euler method for Rectified Flow.
        
        Start from pure noise (t=T) and integrate backward to t=0.
        
        :param model: Velocity prediction model
        :param shape: Shape of samples to generate
        :param noise: Optional starting noise
        :param device: Device to generate on
        :param dtype: Data type
        :param model_kwargs: Additional model kwargs (e.g., conditioning)
        :param num_timesteps: Number of sampling steps (default: self.num_sampling_steps)
        :param progress: Whether to show progress bar
        :return: Generated sample
        """
        if num_timesteps is None:
            num_timesteps = self.num_sampling_steps
        
        if noise is not None:
            x = noise.to(device=device, dtype=dtype)
        else:
            x = torch.randn(shape, device=device, dtype=dtype)
        
        # Step size for Euler integration
        dt = 1.0 / num_timesteps
        
        # Iterate from t=T to t=0
        indices = list(range(self.num_timesteps))[::-1]
        
        # Subsample indices for faster sampling
        step_size = self.num_timesteps // num_timesteps
        indices = indices[::step_size]
        
        if progress:
            from tqdm import tqdm
            indices = tqdm(indices, desc="Sampling")
        
        for i, t_idx in enumerate(indices):
            t = torch.tensor([t_idx] * shape[0], device=device, dtype=torch.long)
            
            with torch.no_grad():
                x = self.euler_step(model, x, t, dt, model_kwargs)
        
        return x

    def p_sample_loop(
        self,
        model: nn.Module,
        shape: tuple,
        noise: torch.Tensor = None,
        clip_denoised: bool = False,
        model_kwargs: dict = None,
        device: torch.device = None,
        progress: bool = False,
    ) -> torch.Tensor:
        """
        Generate samples (alias for sample() for API compatibility).
        """
        if device is None:
            device = next(model.parameters()).device
        
        return self.sample(
            model=model,
            shape=shape,
            noise=noise,
            device=device,
            dtype=torch.float32,
            model_kwargs=model_kwargs,
            num_timesteps=self.num_sampling_steps,
            progress=progress,
        )


def create_rflow(
    num_timesteps: int = 1000,
    num_sampling_steps: int = 15,
) -> RFlow:
    """
    Create a Rectified Flow scheduler.
    
    :param num_timesteps: Number of training timesteps
    :param num_sampling_steps: Number of inference steps (SegDT uses 15)
    :return: RFlowFixed instance
    """
    return RFlow(
        num_timesteps=num_timesteps,
        num_sampling_steps=num_sampling_steps,
    )
