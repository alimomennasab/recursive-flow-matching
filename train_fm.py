# train baseline flow matching model

import os
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from dataset import sample_8_gaussians
from mlp import MLP

# Helpers
def plot_losses(train_losses: list, val_losses: list, recursive: bool, val_every=250):
    if not recursive:
        path = "figs/fm_losses.png"
    else:
        path="figs/recfm_losses.png"

    train_losses = [float(l) for l in train_losses]
    val_losses = [float(l) for l in val_losses]
    val_steps = [i * val_every for i in range(len(val_losses))]

    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(train_losses, label="train", alpha=0.6)
    ax.plot(val_steps, val_losses, label="val", marker="o")
    ax.set_xlabel("step")
    ax.set_ylabel("MSE loss")
    ax.set_title("Recursive flow matching losses" if recursive else "Flow matching losses")
    ax.legend()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

# Sampling
def sample_timesteps(batch_size: int):
    timesteps = torch.rand(batch_size)
    return timesteps

def sample_alpha(t):
    alpha = t + (1 - t) * torch.rand_like(t)
    return alpha

# Losses 
def fm_loss(criterion, pred, x_0, x_1):
    return criterion(pred, (x_1 - x_0))

def recfm_loss(criterion, preds, x_0, x_1, alpha_i, lmbda):
    # trajectory loss: evaluate all trajectories at all scales
    v_star = x_1 - x_0
    loss_trajectory = criterion(preds, alpha_i * v_star)

    # consistency loss: only evaluate scaled trajectories
    # first prediction isn't scaled: alpha[0]^(i - 1), i = 1 -> alpha[0]^0
    v_1 = preds[0]
    loss_consistency = lmbda * criterion(preds[1:], alpha_i[1:] * v_1)

    # the criterion by default is MSE, but the paper does not take the mean over D
    # so, we multiply by D (MSE gets the mean by dividing the sum of losses by D)
    loss_trajectory *= preds.shape[0]
    loss_consistency *= (preds.shape[0] - 1)

    return loss_trajectory + loss_consistency

# Training
def train_fm(seed=0, steps=10000, batch_size=256, val_set_size=2048, recursive=False, D=2):
    torch.manual_seed(seed)

    if not recursive: 
        # baseline fm
        model = MLP(input_dim=3, hidden_dim=256, output_dim=2)
    else:   
        # recursive fm has additional alpha input -> increase input dim
        model = MLP(input_dim=4, hidden_dim=256, output_dim=2)

    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

    val_set = sample_8_gaussians(n=val_set_size)

    train_losses = []
    val_losses = []
    for step in range(steps):
        optimizer.zero_grad()

        # train
        model.train()
        x_0 = sample_8_gaussians(n=batch_size) # [B, 2]
        x_1 = torch.randn(batch_size, 2) # [B, 2]
        t = sample_timesteps(batch_size=batch_size) # [B]
        t = t.view(-1, 1) # [B, 1]
        x_t = (1-t)*x_0 + t*x_1

        if not recursive:
            # baseline fm
            pred = model(x_t, t)
            loss = fm_loss(criterion, pred, x_0, x_1)
        else:
            # recursive fm
            alpha = sample_alpha(t)
            preds = []
            scales = []

            for i in range(1, D + 1):
                alpha_i = alpha ** (i - 1)
                t_i = t / alpha_i
                pred = model(x_t, t_i, alpha_i)

                preds.append(pred)
                scales.append(alpha_i)

            preds = torch.stack(preds)
            alpha_i = torch.stack(scales)

            loss = recfm_loss(criterion, preds, x_0, x_1, alpha_i, lmbda=1)

        train_losses.append(loss.item())
        loss.backward()
        optimizer.step()
        if step % 1000 == 0:
            print(f"Step {step}: train loss {loss.item()}", flush=True)

        # validation
        if step % 1000 == 0:
            val_batch_size = 2048
            model.eval()
            val_x_0 = val_set
            val_x_1 = torch.randn(val_batch_size, 2)
            val_t = sample_timesteps(batch_size=val_batch_size)
            val_t = val_t.view(-1, 1)
            val_x_t = (1-val_t)*val_x_0 + val_t*val_x_1

            with torch.no_grad():
                if not recursive:
                    # baseline fm
                    pred = model(val_x_t, val_t)
                    val_loss = fm_loss(criterion, pred, val_x_0, val_x_1)
                else:
                    # recursive fm
                    val_alpha = sample_alpha(val_t)
                    preds = []
                    scales = []
                    for i in range(1, D+1):
                        alpha_i = val_alpha ** (i - 1)
                        t_i = val_t / alpha_i
                        pred = model(val_x_t, t_i, alpha_i) 
                        preds.append(pred)
                        scales.append(alpha_i)

                    preds = torch.stack(preds)
                    val_alpha_i = torch.stack(scales)
                    val_loss = recfm_loss(criterion, preds, val_x_0, val_x_1, val_alpha_i, lmbda=1)

                val_losses.append(val_loss.item())
                print(f"    val loss {val_loss.item()}")

    plot_losses(train_losses, val_losses, recursive)
    chkpt_path = "chkpts/recfm.pth" if recursive else "chkpts/fm.pth"
    torch.save(model.state_dict(), chkpt_path)


if __name__ == "__main__":
    print("Training baseline flow matching")
    train_fm(recursive=False) # baseline flow matching

    print("Training recursive flow matching")
    train_fm(recursive=True, D=2)    # recursive flow matching
