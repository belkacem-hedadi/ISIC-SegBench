import math
import torch
import numpy as np
from enum import auto, Enum

class BetaScheduleType(Enum):
    """
    Specifies the types of beta schedules available for diffusion.
    
    - QUAD: Quadratic schedule.
    - LINEAR: Linear schedule.
    - WARMUP10: Warmup schedule with 10% of the time.
    - WARMUP50: Warmup schedule with 50% of the time.
    - CONST: Constant schedule.
    - JSD: Jensen-Shannon divergence schedule.
    - SQUARED_COS_CAP_V2: Squared cosine schedule with a cap.
    """
    QUAD = auto()
    LINEAR = auto()
    WARMUP10 = auto()
    WARMUP50 = auto()
    CONST = auto()
    JSD = auto()
    SQUARED_COS_CAP_V2 = auto()

class ModelMeanType(Enum):
    """
    Specifies the type of output the model predicts during the diffusion process.
    
    - PREVIOUS_X: The model predicts x_{t-1}, the previous step in the diffusion process.
    - START_X: The model predicts x_0, the original (starting) data point.
    - EPSILON: The model predicts the noise (epsilon) added to the data.
    """
    PREVIOUS_X = auto()
    START_X = auto()
    EPSILON = auto()

class ModelVarType(Enum):
    """
    Specifies the type of variance used by the model.
    
    - LEARNED: The model learns and predicts the variance directly.
    - FIXED_SMALL: The model uses a fixed small variance for predictions.
    - FIXED_LARGE: The model uses a fixed large variance for predictions.
    - LEARNED_RANGE: The model learns a variance between FIXED_SMALL and 
                     FIXED_LARGE, offering flexibility in predictions.
    """
    LEARNED = auto()
    FIXED_SMALL = auto()
    FIXED_LARGE = auto()
    LEARNED_RANGE = auto()

class LossType(Enum):
    """
    Specifies the type of loss function used during training.
    
    - MSE: Uses Mean Squared Error loss (with KL divergence when learning variances).
    - RESCALED_MSE: Uses rescaled MSE loss (with Rescaled KL divergence when learning variances).
    - KL: Uses Kullback-Leibler divergence as the variational lower-bound.
    - RESCALED_KL: Uses a rescaled version of KL to estimate the full Variational Lower Bound (VLB).
    """
    MSE = auto()
    RESCALED_MSE = auto()
    KL = auto()
    RESCALED_KL = auto()

    def is_vb(self):
        """
        Returns True if the loss type is variational-bound (KL or RESCALED_KL).
        """
        return self in {LossType.KL, LossType.RESCALED_KL}

def get_beta_schedule(beta_schedule: str, num_diffusion_timesteps: int) -> torch.Tensor:
    """
    Get beta values based on the specified schedule.

    :param beta_schedule: The type of beta schedule as a string (e.g., "linear", "quad").
    :param num_diffusion_timesteps: The number of diffusion timesteps.
    :return: A PyTorch tensor of beta values.
    :raises ValueError: If the beta_schedule is unknown.
    :raises NotImplementedError: If the beta_schedule is unknown.
    """
    try:
        beta_schedule_type = BetaScheduleType[beta_schedule]
    except KeyError:
        raise ValueError(f"'{beta_schedule}' is not a valid BetaScheduleType. "
                         f"Valid options are: {[e.name for e in BetaScheduleType]}")

    scale = 1000 / num_diffusion_timesteps
    beta_start = scale * 0.0001
    beta_end = scale * 0.02

    if beta_schedule_type == BetaScheduleType.QUAD:
        betas = torch.linspace(beta_start**0.5, beta_end**0.5, num_diffusion_timesteps, dtype=torch.float32) ** 2
    elif beta_schedule_type == BetaScheduleType.LINEAR:
        betas = torch.linspace(beta_start, beta_end, num_diffusion_timesteps, dtype=torch.float32)
    elif beta_schedule_type == BetaScheduleType.WARMUP10:
        betas = beta_end * torch.ones(num_diffusion_timesteps, dtype=torch.float64)
        warmup_time = int(num_diffusion_timesteps * 0.1)
        betas[:warmup_time] = torch.linspace(beta_start, beta_end, warmup_time, dtype=torch.float64)
    elif beta_schedule_type == BetaScheduleType.WARMUP50:
        betas = beta_end * torch.ones(num_diffusion_timesteps, dtype=torch.float64)
        warmup_time = int(num_diffusion_timesteps * 0.5)
        betas[:warmup_time] = torch.linspace(beta_start, beta_end, warmup_time, dtype=torch.float64)
    elif beta_schedule_type == BetaScheduleType.CONST:
        betas = beta_end * torch.ones(num_diffusion_timesteps, dtype=torch.float32)
    elif beta_schedule_type == BetaScheduleType.JSD:
        betas = 1.0 / torch.linspace(num_diffusion_timesteps, 1, num_diffusion_timesteps, dtype=torch.float32)
    elif beta_schedule_type == BetaScheduleType.SQUARED_COS_CAP_V2:
        max_beta = 0.999
        alpha_bar = lambda t: math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2
        betas = torch.zeros(num_diffusion_timesteps, dtype=torch.float32)
        
        for i in range(num_diffusion_timesteps):
            t1 = i / num_diffusion_timesteps
            t2 = (i + 1) / num_diffusion_timesteps
            betas[i] = min(1 - alpha_bar(t2) / alpha_bar(t1), max_beta)
    else:
        raise NotImplementedError(f"unknown beta schedule: {beta_schedule}")
    
    return betas

def get_model_mean_type(model_mean_type: str) -> ModelMeanType:
    """
    Convert a string to the corresponding ModelMeanType enum member.
    
    :param model_mean_type: The name of the ModelMeanType as a string.
    :return: The corresponding ModelMeanType enum.
    :raises ValueError: If the string does not match any ModelMeanType.
    """
    try:
        return ModelMeanType[model_mean_type]
    except KeyError:
        raise ValueError(f"'{model_mean_type}' is not a valid ModelMeanType. "
                         f"Valid options are: {[e.name for e in ModelMeanType]}")

def get_model_var_type(model_var_type: str) -> ModelVarType:
    """
    Convert a string to the corresponding ModelVarType enum member.
    
    :param model_var_type: The name of the ModelVarType as a string.
    :return: The corresponding ModelVarType enum.
    :raises ValueError: If the string does not match any ModelVarType.
    """
    try:
        return ModelVarType[model_var_type]
    except KeyError:
        raise ValueError(f"'{model_var_type}' is not a valid ModelVarType. "
                         f"Valid options are: {[e.name for e in ModelVarType]}")

def get_loss_type(loss_type: str) -> LossType:
    """
    Convert a string to the corresponding LossType enum member.
    
    :param loss_type: The name of the LossType as a string.
    :return: The corresponding LossType enum.
    :raises ValueError: If the string does not match any LossType.
    """
    try:
        return LossType[loss_type]
    except KeyError:
        raise ValueError(f"'{loss_type}' is not a valid LossType. "
                         f"Valid options are: {[e.name for e in LossType]}")

def mean_flat(tensor: torch.Tensor) -> torch.Tensor:
    """
    Calculate the mean of a tensor across all non-batch dimensions.

    Args:
        tensor (torch.Tensor): The input tensor from which to compute the mean.
    
    Returns:
        torch.Tensor: A tensor containing the mean values computed over all non-batch dimensions.
    """
    return tensor.mean(dim=tuple(range(1, tensor.dim())))

def extract_and_broadcast(arr: torch.Tensor, timesteps: torch.Tensor, broadcast_shape: tuple) -> torch.Tensor:
    """
    Extract values from a 1-D tensor at specified timesteps and broadcast to a given shape.
    
    Args:
        arr (torch.Tensor): 1-D tensor to extract from.
        timesteps (torch.Tensor): Tensor of indices.
        broadcast_shape (tuple): Desired broadcasted shape.
    
    Returns:
        torch.Tensor: Tensor of shape broadcast_shape with values extracted and broadcasted.
    """
    res = arr.to(timesteps.device)[timesteps].float()
    return res.view(-1, *[1] * (len(broadcast_shape) - 1)).expand(broadcast_shape)

def normal_kl(mean1: torch.Tensor, logvar1: torch.Tensor, mean2: torch.Tensor, logvar2: torch.Tensor) -> torch.Tensor:
    """
    Compute the KL divergence between two Gaussian distributions.
    Shapes are automatically broadcasted, allowing for comparisons between batches and scalars.

    Args:
        mean1 (torch.Tensor): Mean of the first Gaussian.
        logvar1 (torch.Tensor): Log variance of the first Gaussian.
        mean2 (torch.Tensor): Mean of the second Gaussian.
        logvar2 (torch.Tensor): Log variance of the second Gaussian.
    
    Returns:
        torch.Tensor: The KL divergence between the two Gaussians.
    """
    # Identify a tensor for broadcasting
    tensor = next((obj for obj in (mean1, logvar1, mean2, logvar2) if isinstance(obj, torch.Tensor)), None)
    assert tensor is not None, "At least one argument must be a Tensor"

    # Ensure variances are tensors
    logvar1, logvar2 = [
        x if isinstance(x, torch.Tensor) else torch.tensor(x).to(tensor)
        for x in (logvar1, logvar2)
    ]

    return 0.5 * (
        -1.0
        + logvar2
        - logvar1
        + torch.exp(logvar1 - logvar2)
        + ((mean1 - mean2) ** 2) * torch.exp(-logvar2)
    )

def approx_standard_normal_cdf(x: torch.Tensor) -> torch.Tensor:
    """
    A fast approximation of the cumulative distribution function of the
    standard normal distribution.
    
    Args:
        x (torch.Tensor): Input tensor.
    
    Returns:
        torch.Tensor: Approximated CDF values.
    """
    return 0.5 * (1.0 + torch.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * torch.pow(x, 3))))

def continuous_gaussian_log_likelihood(x: torch.Tensor, *, means: torch.Tensor, log_scales: torch.Tensor) -> torch.Tensor:
    """
    Compute the log-likelihood of a continuous Gaussian distribution.

    Args:
        x (torch.Tensor): The targets.
        means (torch.Tensor): The Gaussian mean tensor.
        log_scales (torch.Tensor): The Gaussian log standard deviation tensor.
    
    Returns:
        torch.Tensor: A tensor of log probabilities (in nats).
    """
    centered_x = x - means
    inv_stdv = torch.exp(-log_scales)
    normalized_x = centered_x * inv_stdv
    log_probs = torch.distributions.Normal(th.zeros_like(x), torch.ones_like(x)).log_prob(normalized_x)
    return log_probs

def discretized_gaussian_log_likelihood(x: torch.Tensor, *, means: torch.Tensor, log_scales: torch.Tensor) -> torch.Tensor:
    """
    Compute the log-likelihood of a Gaussian distribution discretizing to a given image.

    Args:
        x (torch.Tensor): The target images (assumed uint8 values rescaled to [-1, 1]).
        means (torch.Tensor): The Gaussian mean tensor.
        log_scales (torch.Tensor): The Gaussian log standard deviation tensor.
    
    Returns:
        torch.Tensor: A tensor of log probabilities (in nats).
    """
    assert x.shape == means.shape == log_scales.shape, "Shapes of x, means, and log_scales must match"

    centered_x = x - means
    inv_stdv = torch.exp(-log_scales)

    # Calculate CDF values
    plus_in = inv_stdv * (centered_x + 1.0 / 255.0)
    cdf_plus = approx_standard_normal_cdf(plus_in)
    min_in = inv_stdv * (centered_x - 1.0 / 255.0)
    cdf_min = approx_standard_normal_cdf(min_in)

    # Compute log probabilities
    log_cdf_plus = torch.log(cdf_plus.clamp(min=1e-12))
    log_one_minus_cdf_min = torch.log((1.0 - cdf_min).clamp(min=1e-12))
    cdf_delta = cdf_plus - cdf_min

    log_probs = torch.where(
        x < -0.999,
        log_cdf_plus,
        torch.where(x > 0.999, log_one_minus_cdf_min, torch.log(cdf_delta.clamp(min=1e-12))),
    )

    assert log_probs.shape == x.shape, "Output shape must match input shape"
    return log_probs