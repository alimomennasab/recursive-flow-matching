import os
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from dataset import sample_8_gaussians
from mlp import MLP

def plot(x0, xt, path="figs/fm_samples.png", title="Flow matching"):
    # plot the initial noise and final outcome of flow matching
    x0 = x0.reshape(-1, 2)
    xt = xt.reshape(-1, 2)
    real = sample_8_gaussians(n=len(xt))

    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), sharex=True, sharey=True)

    axes[0].scatter(x0[:, 0], x0[:, 1], s=3, alpha=0.5)
    axes[0].set_title("noise (t = 0)")

    axes[1].scatter(real[:, 0], real[:, 1], s=3, alpha=0.3, c="lightgray", label="real")
    axes[1].scatter(xt[:, 0], xt[:, 1], s=3, alpha=0.5, c="tab:orange", label="generated")
    axes[1].set_title("generated (t = 1)")
    axes[1].legend(loc="upper right", markerscale=4)

    for ax in axes:
        ax.set_aspect("equal")
        ax.set_xlim(-7, 7)
        ax.set_ylim(-7, 7)

    fig.suptitle(title)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

@torch.no_grad()
def sample_fm(x0, n_steps=100):
    model = MLP(input_dim=3, hidden_dim=256, output_dim=2)
    model.load_state_dict(torch.load("chkpts/fm.pth"))
    model.eval()

    x = x0
    dt = 1/n_steps # delta_t: change in time at each step 
    for i in range(n_steps):
        t = i * dt
        t = torch.full((x.shape[0], 1), t)
        v = model(x, t)
        x = x + v*dt

    return x


@torch.no_grad()
def sample_rfm(n_steps=100):
    pass

if __name__ == "__main__":
    x0 = torch.randn(2000, 2) # pure noise

    # flow matching baseline
    x_fm = sample_fm(x0, n_steps=100)
    plot(x0, x_fm)

    # recursive flow matching 
    # todo 
