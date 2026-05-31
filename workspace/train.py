import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import deque
from ai.environment import MultiAgentFlowEnv
from ai.agent import FlowPressureAgent

# ==========================================
# 1. Hyperparameters
# ==========================================
EPISODES = 1000  # Number of full simulations to run
STEPS_PER_EPISODE = 360  # e.g., 360 steps * 10 seconds per step = 1 hour simulation
BATCH_SIZE = 64  # How many memories to learn from at once
GAMMA = 0.99  # Discount factor for future rewards
LR = 0.001  # Learning rate for the neural network

# Epsilon parameters for Exploration vs Exploitation
EPSILON_START = 1.0
EPSILON_END = 0.05
EPSILON_DECAY = 0.995


# ==========================================
# 2. Replay Buffer (Memory)
# ==========================================
class ReplayBuffer:
    def __init__(self, capacity=10000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (np.array(states), np.array(actions), np.array(rewards),
                np.array(next_states), np.array(dones))

    def __len__(self):
        return len(self.buffer)


# ==========================================
# 3. Initialization
# ==========================================
# Initialize your dynamic 4x4 environment
env = MultiAgentFlowEnv(
    config_path="/workspace/config.json",
    roadnet_path="/workspace/roadnet_4X4.json"
)
intersection_ids = list(env.intersection_movements.keys())

# Initialize the shared neural network and optimizer
policy_net = FlowPressureAgent(num_movements=12, num_phases=8, hidden_size=64)
optimizer = optim.Adam(policy_net.parameters(), lr=LR)
loss_fn = nn.MSELoss()

memory = ReplayBuffer(capacity=50000)
epsilon = EPSILON_START

# ==========================================
# 4. The Main Training Loop
# ==========================================
for episode in range(EPISODES):
    print("--- Starting Episode {} ---".format(episode + 1))

    # Reset the CityFlow engine for a new episode
    env.eng.reset()

    # Get initial states for all intersections
    current_states = {i_id: env.get_state(i_id) for i_id in intersection_ids}
    episode_reward = 0

    for step in range(STEPS_PER_EPISODE):
        actions = {}

        # A. Select Actions (Epsilon-Greedy)
        for i_id in intersection_ids:
            state_tensor = torch.FloatTensor(current_states[i_id]).unsqueeze(0)

            if random.random() < epsilon:
                # Explore: Pick a random phase (0-7)
                actions[i_id] = random.randint(0, 7)
            else:
                # Exploit: Use the neural network to pick the best phase
                with torch.no_grad():
                    q_values = policy_net(state_tensor)
                    actions[i_id] = torch.argmax(q_values).item()

        # B. Execute Actions in the Environment
        next_states, rewards = env.step(actions)

        # C. Store Experiences in Replay Buffer
        for i_id in intersection_ids:
            # We treat every intersection's step as a separate learning experience
            # This is how parameter sharing speeds up training!
            memory.push(
                state=current_states[i_id],
                action=actions[i_id],
                reward=rewards[i_id],
                next_state=next_states[i_id],
                done=(step == STEPS_PER_EPISODE - 1)
            )
            episode_reward += rewards[i_id]

        current_states = next_states

        # D. Optimize the Neural Network
        if len(memory) > BATCH_SIZE:
            # Sample a random batch of memories
            b_states, b_actions, b_rewards, b_next_states, b_dones = memory.sample(BATCH_SIZE)

            b_states = torch.FloatTensor(b_states)
            b_actions = torch.LongTensor(b_actions).unsqueeze(1)
            b_rewards = torch.FloatTensor(b_rewards)
            b_next_states = torch.FloatTensor(b_next_states)
            b_dones = torch.FloatTensor(b_dones)

            # Current Q Values
            current_q = policy_net(b_states).gather(1, b_actions).squeeze()

            # Target Q Values (using Bellman Equation)
            with torch.no_grad():
                max_next_q = policy_net(b_next_states).max(1)[0]
                target_q = b_rewards + (GAMMA * max_next_q * (1 - b_dones))

            # Compute Loss and Backpropagate
            loss = loss_fn(current_q, target_q)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    # Decay Epsilon after each episode
    epsilon = max(EPSILON_END, epsilon * EPSILON_DECAY)

    print("Episode {} completed | Total Reward: {} | Epsilon: {:.3f}".format(episode + 1, episode_reward, epsilon))

# ==========================================
# 5. Export for CityFlowER (C++)
# ==========================================
print("Training complete! Exporting model for C++ Backend...")
# Script the model using TorchScript
scripted_agent = torch.jit.script(policy_net)
# Save it as a .pt file in the workspace
scripted_agent.save("/workspace/models/flow_agent.pt")
print("Saved as /workspace/models/flow_agent.pt")