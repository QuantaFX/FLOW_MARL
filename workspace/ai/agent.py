import torch
import torch.nn as nn
import torch.nn.functional as F


class FlowPressureAgent(nn.Module):
    def __init__(self, num_movements=12, num_phases=8, hidden_size=64):
        super(FlowPressureAgent, self).__init__()

        # State space: 12 movement pressures only
        self.state_dim = num_movements
        self.action_dim = num_phases

        # Define the Multi-Layer Perceptron (MLP) architecture
        self.fc1 = nn.Linear(self.state_dim, hidden_size)
        self.fc2 = nn.Linear(hidden_size, hidden_size)

        # Output layer representing the Q-value for each of the 8 possible phases
        self.q_values = nn.Linear(hidden_size, self.action_dim)

    def forward(self, state):
        """
        Forward pass for the C++ CityFlowER engine.
        Expected state shape: (batch_size, 20)
        """
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        return self.q_values(x)