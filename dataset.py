# Create an 8-Gaussian toy dataset
import math
import torch

def sample_8_gaussians(n: int, scale: float = 5.0, std: float = 0.2, device: str = "cpu") -> torch.Tensor:
    """
    Samples `n` 2D points from a mixture of 8 Gaussians arranged in a circle.
    
    Args:
        n: Number of samples to generate.
        scale: Radius of the circle containing the 8 Gaussian centers.
        std: Standard deviation of each individual Gaussian cluster.
        device: Torch device ('cpu' or 'cuda').
    """
    # Define the 8 centers evenly spaced around a circle
    angles = torch.linspace(0, 2 * math.pi, 9, device=device)[:-1]
    centers = torch.stack([torch.cos(angles), torch.sin(angles)], dim=-1) * scale

    # Randomly assign each sample to one of the 8 centers
    indices = torch.randint(0, 8, (n,), device=device)
    chosen_centers = centers[indices]

    # Add isotropic Gaussian noise around the chosen centers
    noise = torch.randn(n, 2, device=device) * std
    return chosen_centers + noise
