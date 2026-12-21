import os
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from dataset import sample_8_gaussians
from mlp import MLP

def plot(x_1, generated, recursive):        
    title = "Recursive Flow Matching" if recursive else "Flow Matching"
    path = "figs/recfm_samples.png" if recursive else "figs/fm_samples.png"
    
    # plot the initial noise (x_1) and final outcome of flow matching
    x_1 = x_1.reshape(-1, 2)
    generated = generated.reshape(-1, 2)
    real = sample_8_gaussians(n=len(generated))

    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharex=True, sharey=True)

    axes[0].scatter(x_1[:, 0], x_1[:, 1], s=3, alpha=0.5)
    axes[0].set_title("noise x1 (t = 1)")

    axes[1].scatter(real[:, 0], real[:, 1], s=3, alpha=0.3, c="lightgray", label="real")
    axes[1].scatter(generated[:, 0], generated[:, 1], s=3, alpha=0.5, c="tab:orange", label="generated")
    axes[1].set_title("generated (t = 0)")
    axes[1].legend(loc="upper right", markerscale=4)

    for ax in axes:
        ax.set_aspect("equal")
        ax.set_xlim(-7, 7)
        ax.set_ylim(-7, 7)

    fig.suptitle(title)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

def plot_step_grid(x_1, steps=(1, 2, 4, 8), path="figs/step_count_grid.png"):
    real = sample_8_gaussians(n=len(x_1))
    os.makedirs(os.path.dirname(path), exist_ok=True)

    fig, axes = plt.subplots(2, len(steps), figsize=(4 * len(steps), 8.5), sharex=True, sharey=True)
    for col, n in enumerate(steps):
        for row, (name, rec, color) in enumerate([("FM", False, "tab:blue"), ("RecFM", True, "tab:orange")]):
            ax = axes[row, col]
            generated = sample(x_1, n_steps=n, recursive=rec)
            ax.scatter(real[:, 0], real[:, 1], s=2, c="lightgray", label="real")
            ax.scatter(generated[:, 0], generated[:, 1], s=2, c=color, alpha=0.5, label="generated")
            ax.set_title(f"{name}, {n} step" + ("s" if n > 1 else ""))
            ax.set_aspect("equal")
            ax.set_xlim(-7, 7)
            ax.set_ylim(-7, 7)

    fig.suptitle("Sampling step count: FM (top) vs RecFM (bottom)")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

@torch.no_grad()
def sample(x_1, n_steps=50, recursive=False):
    if recursive:
        model = MLP(input_dim=4, hidden_dim=256, output_dim=2)
        model.load_state_dict(torch.load("chkpts/recfm.pth"))
    else:
        model = MLP(input_dim=3, hidden_dim=256, output_dim=2)
        model.load_state_dict(torch.load("chkpts/fm.pth"))
    model.eval()

    x = x_1
    dt = 1/n_steps # delta_t: change in time at each step 
    for i in range(n_steps):
        t = 1 - i * dt
        t = torch.full((x.shape[0], 1), t)
        if recursive:
            alpha = torch.ones_like(t)
            v = model(x, t, alpha)
        else:
            v = model(x, t)
        x = x - v*dt

    return x


if __name__ == "__main__":
    x_1 = torch.randn(2000, 2) # x_1, pure noise at t=1

    # flow matching baseline
    x_fm = sample(x_1, n_steps=2, recursive=False)
    plot(x_1, x_fm, recursive=False)

    # recursive flow matching 
    x_recfm = sample(x_1, n_steps=2, recursive=True)
    plot(x_1, x_recfm, recursive=True)

    # step count comparison grid
    plot_step_grid(x_1, steps=(1, 2, 4, 8))