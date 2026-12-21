# Recursive flow matching
In this project, I implement and compare recursive flow matching (https://arxiv.org/abs/2605.26535) with regular flow matching. I utilize a tiny MLP backbone on an 8 Gaussians toy dataset.

# Background
Flow matching involves training a model to learn a velocity field between two distributions. During inference, we obtain a sample $x_0$ from one distribution (typically Gaussian noise), and follow the velocity field over a set of timesteps to displace the sample towards the other distribution. The sample's intermediate states between distributions are noted as $x_t$, with $t$ being the current timestep. The final result, $x_1$, lies within the other distribution.

In Recursive Flow Matching (Huang et al.), each intermediate state $x_t$ lies on $D$ trajectories at different scales $\alpha^{(i)} = \alpha^{i-1}$, each with a rescaled timestep $\tau^{(i)} = t / \alpha^{(i)}$. Because a single shared network predicts all $D$ trajectories, enforcing velocity consistency across scales ($\hat{v}^{(i)} \approx \alpha^{(i)} \hat{v}^{(1)}$) regularizes the learned velocity field and reduces discretization error when taking large steps. At inference, sampling only uses the unscaled primary trajectory ($\alpha = 1$).

# Model
I implemented an extremely simple MLP model to use as the backbone for both the flow matching and recursive flow matching objectives. The model consists of 4 hidden layers (width 256) with LeakyReLU activations, and a linear output layer that predicts the 2D velocity vector.

The baseline flow matching model is conditioned on the timestep $t$. The recursive flow matching model is conditioned on the rescaled timestep $\tau = t / \alpha$ and the scale $\alpha$.

# Comparison
To compare both methods, I trained two models over 10,000 steps on 256 samples/step. I then generated 2,000 points with both models across varying amounts of generation steps. I only performed a small amount of steps to demonstrate the few-step generation capabilities of both models.

![Step count grid](figs/step_count_grid.png)

Top: flow matching. Bottom: recursive flow matching. Columns: sampling steps (1, 2, 4, 8).

# Conclusion


Run:
1. `uv run train_fm.py`
2. `uv run sampling.py`
