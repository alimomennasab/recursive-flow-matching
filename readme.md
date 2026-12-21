# Recursive flow matching
In this project, I implement and compare recursive flow matching (https://arxiv.org/abs/2605.26535) with regular flow matching. I utilize a tiny MLP backbone on an 8 Gaussians toy dataset.

# Background
Flow matching involves training a model to learn a velocity field between two distributions. During inference, we obtain a sample $x_0$ from one distribution (typically Gaussian noise), and follow the velocity field over a set of timesteps to displace the sample towards the other distribution. The sample's intermediate states between distributions are noted as $x_t$, with $t$ being the current timestep. The final result, $x_1$, lies within the other distribution.

In Recursive Flow Matching (Huang et al.), each intermediate state $x_t$ lies on $D$ trajectories between distributions. Each trajectory has a different scale $\alpha^{(i)}$, with its own rescaled timestep $\tau^{(i)} = t / \alpha^{(i)}$. Training a recursive flow matching model enforces that each $x_t$ maintains consistency with its trajectories, which improves generation. A single network predicts all $D$ trajectories for a sample at a timestep, which makes the predicted velocities across the scales closely aligned. This produces a smoother velocity field, which improves few-step sampling by allowing larger sampling steps to stay closer to the true trajectory. Sampling is performed using the unscaled primary trajectory ($\alpha = 1$).

# Model
I implemented an extremely simple MLP model to use as the backbone for both the flow matching and recursive flow matching objectives. The model consists of 4 hidden layers (width 256) with LeakyReLU activations, and a linear output layer that predicts the 2D velocity vector.

The baseline flow matching model is conditioned on the timestep $t$. The recursive flow matching model is conditioned on the rescaled timestep $\tau = t / \alpha$ and the scale $\alpha$.

# Comparison
To compare both methods, I trained two models over 10,000 steps on 256 samples/step. I then generated 2,000 points with both models across varying amounts of generation steps. I only performed a small amount of steps to demonstrate the few-step generation capabilities of both models.

![Step count grid](figs/step_count_grid.png)

Top: flow matching. Bottom: recursive flow matching. Columns: sampling steps (1, 2, 4, 8).

# Conclusion
In this 8 Gaussian toy dataset setting, RecFM provides a slightly noticeable improvement in cluster tightness amongst the generated points. 

Some interesting next steps for comparision could be conditioning the backbone on the cluster label of the data samples. Additionally, I could change the dataset from 8 Gaussians to actual images or physic-based states (like the paper).

Run:
1. `uv run train_fm.py`
2. `uv run sampling.py`
