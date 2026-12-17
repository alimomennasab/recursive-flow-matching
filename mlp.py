# shared mlp for both flow matching and recursive flow matching objectives
# input: 2d data sample point [B, 2] and timestep t [1], output: 2d velocity vector prediction [B, 2]

import torch
import torch.nn as nn

class MLP(nn.Module):
    def __init__(self, input_dim=3, hidden_dim=256, output_dim=2):
        super().__init__()
        self.net = nn.Sequential(
            # input
            nn.Linear(input_dim, hidden_dim),
            nn.LeakyReLU(),

            # hidden layers
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LeakyReLU(),

            # output
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x, t):
        # x: [B, 2], t: [1]
        t = t.view(-1, 1)
        x = torch.cat([x, t], dim=1)

        return self.net(x)


if __name__ == "__main__":
    model = MLP()
    x = torch.tensor([[1.0, 2.0]])   # [1, 2]
    timestep = torch.tensor(1.0)
    print(model)
    output = model(x=x, t=timestep)
    print(output)