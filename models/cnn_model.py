import torch
import torch.nn as nn

class SimpleCNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=32,
            kernel_size=3
        )

        self.pool = nn.MaxPool2d(2)

        self.fc1 = nn.Linear(5408, 10)

    def forward(self, x):

        x = self.pool(torch.relu(self.conv1(x)))

        x = x.view(x.size(0), -1)

        x = self.fc1(x)

        return x