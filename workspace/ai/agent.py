import torch
import torch.nn as nn
import torch.nn.functional as F


class FlowPressureAgent(nn.Module):
    """TorchScript-Compatible FRAP (Feature Relation Achieved Traffic Signal Control) Network.
    Uses tensor broadcasting and 1x1 convolutions to model phase competition symmetrically
    without using dynamic Python loops, allowing seamless C++ compilation.

    Architecture flow:
      1. lane_embed:   Projects each state feature (1D) → embed_dim features
      2. phase_layer:  Projects across all state features → num_phases phase vectors
      3. Pairwise cat: For every (phase_i, phase_j) pair, concatenate their feature vectors
                       to form a competition matrix of shape (2*embed_dim, P, P)
      4. conv stack:   1x1 convolutions score each pair, reducing to 1 channel
      5. Row sum:      Summing across columns gives each phase's total competition score = Q-value
    """

    def __init__(self, num_movements: int = 54, num_phases: int = 9, hidden_size: int = 128):
        super(FlowPressureAgent, self).__init__()
        self.num_movements = num_movements
        self.num_phases = num_phases

        # embed_dim is half of hidden_size because pairs are concatenated (2 * embed_dim = hidden_size)
        # This ensures the conv layers always receive a channel count of hidden_size.
        self.embed_dim: int = hidden_size // 2

        # Projects each scalar state feature into a embed_dim-dimensional embedding
        self.lane_embed = nn.Linear(1, self.embed_dim)

        # Projects the embed_dim-dimensional representation across all state features
        # to produce per-phase feature vectors
        self.phase_layer = nn.Linear(num_movements, num_phases)

        # 1x1 conv stack that scores phase-vs-phase competition pairs.
        # Input channels = hidden_size (2 * embed_dim from the concatenated pair).
        self.conv1 = nn.Conv2d(hidden_size, hidden_size, kernel_size=1)
        self.conv2 = nn.Conv2d(hidden_size, hidden_size // 2, kernel_size=1)
        self.score_conv = nn.Conv2d(hidden_size // 2, 1, kernel_size=1)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        # states: (batch, num_movements) where num_movements =
        # max_net_movements + 2 * max_net_phases (queues + phase pressures + one-hot)
        batch_size = states.size(0)

        # Step 1: Embed each state feature independently
        x = states.unsqueeze(-1)                    # (batch, num_movements, 1)
        x = F.relu(self.lane_embed(x))              # (batch, num_movements, embed_dim)

        # Step 2: Project across features to get per-phase representations
        x = x.permute(0, 2, 1)                      # (batch, embed_dim, num_movements)
        phase_features = F.relu(self.phase_layer(x)) # (batch, embed_dim, num_phases)
        phase_features = phase_features.permute(0, 2, 1)  # (batch, num_phases, embed_dim)

        # Step 3: Build pairwise competition matrix by broadcasting each phase
        # against every other phase and concatenating their feature vectors
        p1 = phase_features.unsqueeze(2)             # (batch, num_phases, 1, embed_dim)
        p2 = phase_features.unsqueeze(1)             # (batch, 1, num_phases, embed_dim)

        p1_expanded = p1.expand(-1, -1, self.num_phases, -1)   # (batch, P, P, embed_dim)
        p2_expanded = p2.expand(-1, self.num_phases, -1, -1)   # (batch, P, P, embed_dim)

        # Concatenate along feature dim → hidden_size channels
        pair_features = torch.cat([p1_expanded, p2_expanded], dim=-1)  # (batch, P, P, hidden_size)
        pair_features = pair_features.permute(0, 3, 1, 2)              # (batch, hidden_size, P, P)

        # Step 4: Score each (phase_i vs phase_j) pair with 1x1 convolutions
        x_conv = F.relu(self.conv1(pair_features))   # (batch, hidden_size, P, P)
        x_conv = F.relu(self.conv2(x_conv))          # (batch, hidden_size//2, P, P)
        score_matrix = self.score_conv(x_conv)       # (batch, 1, P, P)
        score_matrix = score_matrix.squeeze(1)       # (batch, P, P)

        # Step 5: Each phase's Q-value = sum of its competition scores against all others
        q_values = torch.sum(score_matrix, dim=-1)   # (batch, num_phases)

        return q_values