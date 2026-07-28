import torch
import torch.nn as nn
import torch.nn.functional as F

class DiffusionScheduler:
    def __init__(self, **kwargs):
        """
        Initialize the diffusion scheduler.
        """
        pass

    def add_noise(
        self,
        original_samples: torch.Tensor,
        noise: torch.Tensor,
        timesteps: torch.IntTensor,
    ) -> torch.Tensor:
        """
        Add noise to the original samples based on the timestep.
        :param original_samples: The original images/samples [N x C x H x W].
        :param noise: The noise to add [N x C x H x W].
        :param timesteps: The timesteps (indices) to use for noise addition [N].
        :return: The noisy samples [N x C x H x W].
        """
        sqrt_alpha_cumprod_t = self.alphas_cumprod[timesteps].sqrt().unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        sqrt_one_minus_alpha_cumprod_t = (1 - self.alphas_cumprod[timesteps]).sqrt().unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
        return sqrt_alpha_cumprod_t * original_samples + sqrt_one_minus_alpha_cumprod_t * noise

    def get_noisy_sample(
        self,
        x_start: torch.Tensor,
        t: torch.IntTensor,
        noise: torch.Tensor = None
    ) -> torch.Tensor:
        """
        Return a noisy sample given the original sample and timestep.
        :param x_start: The original input sample [N x C x H x W].
        :param t: A batch of timesteps [N].
        :param noise: If specified, the noise to add, otherwise random Gaussian noise is generated.
        :return: The noisy sample at the specified timestep.
        """
        if noise is None:
            noise = torch.randn_like(x_start)
        return self.add_noise(x_start, noise, t)

    def training_losses(
        self, 
        model: nn.Module, 
        x_start: torch.Tensor, 
        t: torch.IntTensor, 
        model_kwargs: dict = None, 
        noise: torch.Tensor = None
    ) -> dict:
        """
        Compute training losses for a single timestep.
        :param model: The diffusion model used to predict noise.
        :param x_start: The original inputs [N x C x H x W].
        :param t: The batch of timestep indices [N].
        :param model_kwargs: Additional model keyword arguments (for conditioning, etc.).
        :param noise: The specific Gaussian noise, if provided.
        :return: A dictionary containing the loss.
        """
        if noise is None:
            noise = torch.randn_like(x_start)
        x_noisy = self.get_noisy_sample(x_start, t, noise)
        model_output = model(x_noisy, t, **(model_kwargs or {}))

        # Compute the MSE loss between predicted noise and true noise
        loss = F.mse_loss(model_output, noise)
        return {"loss": loss}

    def sample_timesteps(self, batch_size: int) -> torch.IntTensor:
        """
        Sample random timesteps for a batch.
        :param batch_size: The size of the batch.
        :return: A tensor of timesteps sampled uniformly.
        """
        return torch.randint(0, self.num_timesteps, (batch_size,), dtype=torch.int64)

    def q_sample(self, x_start: torch.Tensor, t: torch.IntTensor, noise: torch.Tensor = None) -> torch.Tensor:
        """
        Diffuse the data (add noise) for a given number of timesteps.
        :param x_start: The original data.
        :param t: The timestep indices for diffusion.
        :param noise: Gaussian noise, if provided, otherwise random noise is generated.
        :return: The noisy samples after applying the diffusion process.
        """
        return self.get_noisy_sample(x_start, t, noise)
