# Recursive flow matching
In this project, I implement and compare recursive flow matching (https://arxiv.org/abs/2605.26535) with regular flow matching. I utilize a tiny MLP backbone on an 8 Gaussians toy dataset.

# Background
Flow matching involves training a model to learn a velocity field between two distributions. During inference, we obtain a sample $x_1$ from one distribution (typically Gaussian noise), and follow the velocity field over a set of timesteps to displace the sample towards the other distribution. The sample's intermediate states between distributions are noted as $x_t$, with $t$ being the current timestep. The final result, $x_0$, lies within the other distribution. The loss objective that flow matching seeks to minimize is:

$$
\mathcal{L}_{\text{FM}} = \mathbb{E}_{t, x_0, x_1} \left\| v_\theta(x_t, t) - (x_1 - x_0) \right\|_2^2
$$

Which is the squared error between the predicted velocity at $x_t$ and the target velocity between $x_1$ and $x_0$:

$$
\frac{x_1 - x_0}{1 - 0} = x_1 - x_0
$$

In Recursive Flow Matching (Huang et al.), each intermediate state $x_t$ lies on $D$ trajectories between distributions. Each trajectory has a different scale $\alpha^{(i)}$, with its own rescaled timestep $\tau^{(i)} = t / \alpha^{(i)}$. Training a recursive flow matching model enforces that each $x_t$ maintains consistency with its trajectories, which improves generation. A single network predicts all $D$ trajectories for a sample at a timestep, which makes the predicted velocities across the scales closely aligned. This produces a smoother velocity field, which improves few-step sampling by allowing larger sampling steps to stay closer to the true trajectory. Sampling is performed using the unscaled primary trajectory ($\alpha = 1$). The objectives that recursive flow matching minimizes are: 

$$
\mathcal{L}_{\text{traj}} = \sum_{i=1}^{D} \left\| \hat{v}^{(i)} - \alpha^{(i)} v^* \right\|_2^2
$$

Trajectory loss: each scale is supervised against its target velocity $\alpha^{(i)} v^*$, including the primary trajectory $i = 1$.

$$
\mathcal{L}_{\text{cons}} = \lambda \sum_{i=2}^{D} \left\| \hat{v}^{(i)} - \alpha^{(i)} \hat{v}^{(1)} \right\|_2^2
$$

Consistency loss: each secondary trajectory is tied to the primary prediction. The sum starts at $i = 2$ because the $i = 1$ term is always zero.

Combining the two gives the full objective:

$$
\mathcal{L}_{\text{RecFM}} = \mathcal{L}_{\text{traj}} + \mathcal{L}_{\text{cons}}
$$

where $v^* = x_1 - x_0$, $\alpha^{(i)} = \alpha^{i-1}$, and $\hat{v}^{(i)} = v_\theta(x_t, \tau^{(i)}, \alpha^{(i)})$.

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

# Directory and Running
- `dataset.py`: Generates 2D points from the 8 Gaussians toy distribution.
- `mlp.py`: Contains the MLP velocity network used by both FM and RecFM.
- `train_fm.py`: Trains the FM or RecFM model, logs losses, and saves checkpoints.
- `sampling.py`: Samples from trained checkpoints using the Euler method for both FM and RecFM, then creates plots comparing the generations of both models. 

Run:
1. `uv run train_fm.py`
2. `uv run sampling.py`
