# train baseline flow matching model

import os
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from dataset import sample_8_gaussians
from mlp import MLP

def sample_timesteps(batch_size: int):
    timesteps = torch.rand(batch_size)
    return timesteps

def plot_losses(train_losses, val_losses, val_every=250, path="figs/fm_losses.png"):
    train_losses = [float(l) for l in train_losses]
    val_losses = [float(l) for l in val_losses]
    val_steps = [i * val_every for i in range(len(val_losses))]

    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(train_losses, label="train", alpha=0.6)
    ax.plot(val_steps, val_losses, label="val", marker="o")
    ax.set_xlabel("step")
    ax.set_ylabel("MSE loss")
    ax.set_title("Flow matching losses")
    ax.legend()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

def train_fm(seed=0, steps=10000, batch_size=256, val_set_size=2048):
    torch.manual_seed(0)
    model = MLP(input_dim=3, hidden_dim=256, output_dim=2)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    val_set = sample_8_gaussians(n=val_set_size)

    train_losses = []
    val_losses = []
    for step in range(steps):
        optimizer.zero_grad()

        # train
        model.train()
        x_0 = torch.randn(batch_size, 2) # [B, 2]
        x_1 = sample_8_gaussians(n=batch_size)
        t = sample_timesteps(batch_size=batch_size)
        t = t.view(-1, 1)
        x_t = (1-t)*x_0 + t*x_1

        pred = model(x_t, t)
        loss = criterion(pred, (x_1 - x_0))
        train_losses.append(loss)
        loss.backward()
        optimizer.step()
        print(f"Step {step}: train loss {loss.item()}")

        # validation
        if step % 250 == 0:
            val_batch_size = 2048
            model.eval()
            val_x_0 = torch.randn(val_batch_size, 2)
            val_x_1 = val_set
            val_t = sample_timesteps(batch_size=val_batch_size)
            val_t = val_t.view(-1, 1)
            val_x_t = (1-val_t)*val_x_0 + val_t*val_x_1

            with torch.no_grad():
                pred = model(val_x_t, val_t)
                val_loss = criterion(pred, val_x_1 - val_x_0)
                val_losses.append(val_loss)
                print(f"    val loss {val_loss.item()}")

    plot_losses(train_losses, val_losses)
    torch.save(model.state_dict(), "chkpts/fm.pth")


if __name__ == "__main__":
    train_fm()
