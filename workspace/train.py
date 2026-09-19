import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
import os
import csv
import traceback
from collections import deque
from ai.environment import MultiAgentFlowEnv
from ai.agent import FlowPressureAgent

# ==========================================
# 1. Hyperparameters & Hardware Configuration
# ==========================================
# TRAIN_EPISODES env var override allows short smoke runs, e.g.:
#   docker run ... my-cityflow-ai env TRAIN_EPISODES=2 python train.py
EPISODES = int(os.environ.get("TRAIN_EPISODES", "500"))
STEPS_PER_EPISODE = 360          # 360 decisions x 10 ticks x 1s = 1 simulated hour
GAMMA = 0.99
LR = 0.0003
TARGET_UPDATE_FREQ = 500
BATCH_SIZE = 512
UPDATE_FREQ = 4
GRADIENT_STEPS = 1
EPSILON_START = 1.0
EPSILON_END = 0.05
# Epsilon decays geometrically so it lands exactly on EPSILON_END on the final
# episode (a fixed 0.99 rate would exhaust exploration around episode 290).
EPSILON_DECAY = (EPSILON_END / EPSILON_START) ** (1.0 / EPISODES)

# Checkpointing: a 500-episode run takes ~30-150h in the container, so the
# latest policy is saved every CHECKPOINT_EVERY episodes and the best
# greedy-eval policy is saved separately. A crash never loses more than 25.
CHECKPOINT_EVERY = 25
EVAL_EVERY = 10
EVAL_STEPS = 120                 # greedy eval length (1200s simulated)

MODEL_DIR = "models/manhattan"
LATEST_PATH = os.path.join(MODEL_DIR, "flow_agent.pt")
BEST_PATH = os.path.join(MODEL_DIR, "flow_agent_best.pt")
RESUME_PATH = os.path.join(MODEL_DIR, "resume.pt")

# Resume support (laptop-friendly): the full training state (networks,
# optimizer, episode counter, epsilon, best-eval records) is saved after
# EVERY episode to resume.pt via an atomic write (tmp file + rename), so a
# laptop shutdown at any moment loses at most the in-progress episode and
# can never corrupt the checkpoint. To continue a stopped run:
#   docker run ... my-cityflow-ai bash
#   cd /workspace && TRAIN_RESUME=1 python train.py
RESUME = os.environ.get("TRAIN_RESUME", "0") == "1"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"TRAINING HARDWARE ASSIGNED TO: {device}")
print(f"Epsilon schedule: {EPSILON_START} -> {EPSILON_END} over {EPISODES} episodes (decay rate: {EPSILON_DECAY:.5f})")


# ==========================================
# 2. Replay Buffer (Memory Module)
# ==========================================
class ReplayBuffer:
    def __init__(self, capacity=700000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done, valid_phases):
        self.buffer.append((state, action, reward, next_state, done, valid_phases))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones, valid_phases = zip(*batch)
        return (
            np.array(states),
            np.array(actions),
            np.array(rewards),
            np.array(next_states),
            np.array(dones),
            np.array(valid_phases)
        )

    def __len__(self):
        return len(self.buffer)


# ==========================================
# 3. System Initialization
# ==========================================
env = MultiAgentFlowEnv(
    config_path="scenarios/manhattan/config.json",
    roadnet_path="scenarios/manhattan/manhattan.json"
)
intersection_ids = list(env.intersection_movements.keys())

num_phases = env.max_net_phases
STATE_DIM = env.state_dim
print(f"NETWORK CONFIGURATION: {len(intersection_ids)} agents | "
      f"{num_phases} useful phase slots | state dim {STATE_DIM}")

# One shared policy + target network across all intersections
# (centralized parameters, decentralized execution).
policy_net = FlowPressureAgent(num_movements=STATE_DIM, num_phases=num_phases, hidden_size=128).to(device)
target_net = FlowPressureAgent(num_movements=STATE_DIM, num_phases=num_phases, hidden_size=128).to(device)

target_net.load_state_dict(policy_net.state_dict())
target_net.eval()

optimizer = optim.Adam(policy_net.parameters(), lr=LR)
loss_fn = nn.SmoothL1Loss()  # Huber: linear for large TD errors, stable for small

# Buffer holds 3 full episodes of experience so early episodes are not
# overwritten before they can be replayed.
TRANSITIONS_PER_EPISODE = len(intersection_ids) * STEPS_PER_EPISODE
BUFFER_CAPACITY = max(700_000, TRANSITIONS_PER_EPISODE * 3)
print(f"REPLAY BUFFER: {TRANSITIONS_PER_EPISODE:,} transitions/episode -> capacity {BUFFER_CAPACITY:,}")

memory = ReplayBuffer(capacity=BUFFER_CAPACITY)
epsilon = EPSILON_START
global_step = 0

# ==========================================
# 3b. Checkpointing & Greedy Evaluation
# ==========================================
def save_latest():
    """Save a deployment checkpoint. Uses a CPU deepcopy because
    torch.jit.script shares parameter storage with the live module -
    scripting the GPU model directly would bake cuda:0 into the file and
    make it unloadable on CPU-only machines (or with CPU inputs)."""
    import copy
    os.makedirs(MODEL_DIR, exist_ok=True)
    with torch.no_grad():
        cpu_copy = copy.deepcopy(policy_net).cpu().eval()
        torch.jit.script(cpu_copy).save(LATEST_PATH)
    print(f"  [CHECKPOINT] latest policy saved -> {LATEST_PATH}")


def greedy_eval():
    """Deterministic (epsilon=0) evaluation on a fresh engine reset.
    Returns (avg_travel_time, avg_waiting_queue)."""
    policy_net.eval()
    states = env.reset()
    total_wait = 0
    with torch.no_grad():
        for _ in range(EVAL_STEPS):
            state_matrix = np.array([states[i_id] for i_id in intersection_ids])
            q = policy_net(torch.tensor(state_matrix, dtype=torch.float32).to(device))
            actions = {}
            for idx, i_id in enumerate(intersection_ids):
                vp = env.intersection_phase_counts[i_id]
                if vp < q.size(1):
                    q[idx, vp:] = -1e9
                actions[i_id] = int(q[idx].argmax())
            states, _ = env.step(actions)
            total_wait += sum(env.eng.get_lane_waiting_vehicle_count().values())
    policy_net.train()
    return env.eng.get_average_travel_time(), total_wait / EVAL_STEPS


best_eval_queue = float("inf")
best_eval_travel = float("inf")
start_episode = 0
completed_episodes = start_episode


def save_resume(next_episode):
    """Atomically persist the full training state (networks, optimizer,
    episode counter, epsilon, best-eval records). Atomic = write to .tmp
    then rename, so a laptop shutdown mid-save cannot corrupt the file.
    The replay buffer is intentionally NOT saved: it refills in one
    episode and is ~4 GB, while DQN quality depends on the weights."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    ckpt = {
        "policy": policy_net.state_dict(),
        "target": target_net.state_dict(),
        "optimizer": optimizer.state_dict(),
        "episode": next_episode,
        "epsilon": epsilon,
        "global_step": global_step,
        "best_eval_queue": best_eval_queue,
        "best_eval_travel": best_eval_travel,
    }
    tmp = RESUME_PATH + ".tmp"
    torch.save(ckpt, tmp)
    os.replace(tmp, RESUME_PATH)
    print(f"  [RESUME-STATE] saved -> {RESUME_PATH} (next episode {next_episode + 1})")


if RESUME:
    if os.path.exists(RESUME_PATH):
        ckpt = torch.load(RESUME_PATH)
        policy_net.load_state_dict(ckpt["policy"])
        target_net.load_state_dict(ckpt["target"])
        opt_state = ckpt["optimizer"]
        for state in opt_state["state"].values():
            for k, v in state.items():
                if torch.is_tensor(v):
                    state[k] = v.to(device)
        optimizer.load_state_dict(opt_state)
        start_episode = ckpt["episode"]
        completed_episodes = start_episode
        epsilon = ckpt["epsilon"]
        global_step = ckpt["global_step"]
        best_eval_queue = ckpt["best_eval_queue"]
        best_eval_travel = ckpt["best_eval_travel"]
        print(f"[RESUME] Loaded {RESUME_PATH}: continuing at episode "
              f"{start_episode + 1}/{EPISODES}, epsilon {epsilon:.4f}")
    else:
        print(f"[RESUME] TRAIN_RESUME=1 set but {RESUME_PATH} not found - starting fresh.")

os.makedirs("outputs", exist_ok=True)
log_path = "outputs/training_log.csv"
resuming = RESUME and start_episode > 0
log_file = open(log_path, "a" if resuming else "w", newline="")
log_writer = csv.writer(log_file)
if not resuming:
    log_writer.writerow([
        "episode",
        "total_reward",
        "avg_reward_per_agent_step",
        "epsilon",
        "buffer_size",
        "eval_travel_time",
        "eval_avg_queue"
    ])
print(f"Training metrics will be logged to: {log_path}")


def log_episode(episode, episode_reward, eval_travel, eval_queue):
    avg_reward = episode_reward / (len(intersection_ids) * STEPS_PER_EPISODE)
    log_writer.writerow([
        episode + 1,
        round(episode_reward, 4),
        round(avg_reward, 6),
        round(epsilon, 6),
        len(memory),
        round(eval_travel, 3) if eval_travel is not None else "",
        round(eval_queue, 3) if eval_queue is not None else ""
    ])
    log_file.flush()


# ==========================================
# 4. The Main Training Loop
# ==========================================
try:
    for episode in range(start_episode, EPISODES):
        print(f"--- Starting Episode {episode + 1} ---")

        current_states = env.reset()
        episode_reward = 0

        for step in range(STEPS_PER_EPISODE):
            # A. Vectorized batch action selection (one forward pass)
            state_matrix = np.array([current_states[i_id] for i_id in intersection_ids])
            state_tensor = torch.tensor(state_matrix, dtype=torch.float32).to(device)
            with torch.no_grad():
                global_q_values = policy_net(state_tensor)

            actions = {}
            for idx, i_id in enumerate(intersection_ids):
                valid_phases = env.intersection_phase_counts[i_id]
                if random.random() < epsilon:
                    actions[i_id] = random.randint(0, valid_phases - 1)
                else:
                    q_vals = global_q_values[idx].clone()
                    if valid_phases < num_phases:
                        q_vals[valid_phases:] = -1e9
                    actions[i_id] = int(q_vals.argmax())

            # B. Advance simulation physics
            next_states, rewards = env.step(actions)

            # C. Commit experiences. done=False: traffic control is treated
            # as a continuous task (the Bellman horizon is not truncated at
            # episode boundaries).
            for i_id in intersection_ids:
                memory.push(
                    state=current_states[i_id],
                    action=actions[i_id],
                    reward=rewards[i_id],
                    next_state=next_states[i_id],
                    done=False,
                    valid_phases=env.intersection_phase_counts[i_id]
                )
                episode_reward += rewards[i_id]

            current_states = next_states

            # D. Double DQN update: policy net SELECTS the next action,
            # target net EVALUATES it (removes the max-operator bias).
            if step % UPDATE_FREQ == 0 and len(memory) > BATCH_SIZE:
                for _ in range(GRADIENT_STEPS):
                    b_states, b_actions, b_rewards, b_next_states, b_dones, b_valid_phases = memory.sample(BATCH_SIZE)

                    b_states      = torch.tensor(b_states,      dtype=torch.float32).to(device)
                    b_actions     = torch.tensor(b_actions,     dtype=torch.long).unsqueeze(1).to(device)
                    b_rewards     = torch.tensor(b_rewards,     dtype=torch.float32).to(device)
                    b_next_states = torch.tensor(b_next_states, dtype=torch.float32).to(device)
                    b_dones       = torch.tensor(b_dones,       dtype=torch.float32).to(device)

                    current_q = policy_net(b_states).gather(1, b_actions).squeeze()

                    with torch.no_grad():
                        policy_next_q = policy_net(b_next_states)
                        for idx, vp in enumerate(b_valid_phases):
                            if vp < num_phases:
                                policy_next_q[idx, vp:] = -1e9
                        best_next_actions = policy_next_q.argmax(1, keepdim=True)

                        target_next_q = target_net(b_next_states)
                        for idx, vp in enumerate(b_valid_phases):
                            if vp < num_phases:
                                target_next_q[idx, vp:] = -1e9
                        max_next_q = target_next_q.gather(1, best_next_actions).squeeze()

                        target_q = b_rewards + (GAMMA * max_next_q * (1 - b_dones))

                    loss = loss_fn(current_q, target_q)
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(policy_net.parameters(), max_norm=1.0)
                    optimizer.step()

                global_step += 1
                if global_step % TARGET_UPDATE_FREQ == 0:
                    target_net.load_state_dict(policy_net.state_dict())
                    print(f"  [Step {global_step}] Target network synced.")

        epsilon = max(EPSILON_END, epsilon * EPSILON_DECAY)

        # E. Greedy evaluation + checkpointing
        eval_travel, eval_queue = None, None
        if (episode + 1) % EVAL_EVERY == 0:
            eval_travel, eval_queue = greedy_eval()
            print(
                f"  [EVAL ep {episode + 1}] greedy avg travel time = {eval_travel:.1f}s | "
                f"avg queue = {eval_queue:.1f} cars"
            )
            if eval_queue < best_eval_queue:
                best_eval_queue = eval_queue
                best_eval_travel = eval_travel
                import copy
                with torch.no_grad():
                    torch.jit.script(copy.deepcopy(policy_net).cpu().eval()).save(BEST_PATH)
                print(f"  [BEST] new best greedy policy saved -> {BEST_PATH}")

        if (episode + 1) % CHECKPOINT_EVERY == 0:
            save_latest()

        log_episode(episode, episode_reward, eval_travel, eval_queue)
        completed_episodes = episode + 1
        save_resume(completed_episodes)
        print(
            f"Episode {episode + 1} completed | "
            f"Total Reward: {episode_reward:.1f} | "
            f"Avg/Agent/Step: {episode_reward / (len(intersection_ids) * STEPS_PER_EPISODE):.4f} | "
            f"Epsilon: {epsilon:.4f} | "
            f"Buffer: {len(memory)}"
        )
finally:
    # Never lose the current policy to a crash: always checkpoint on exit.
    print("Saving final/latest policy checkpoint...")
    try:
        save_latest()
    except Exception:
        traceback.print_exc()
    if completed_episodes < EPISODES:
        save_resume(completed_episodes)
    log_file.close()
    print(f"Training log saved to {log_path}")

# ==========================================
# 5. Final Export
# ==========================================
print("Training complete! Exporting model for C++ Backend...")
import copy
with torch.no_grad():
    torch.jit.script(copy.deepcopy(policy_net).cpu().eval()).save(LATEST_PATH)
# Training is done - drop the resume state so a later TRAIN_RESUME=1 run
# starts fresh instead of no-op'ing at the final episode.
if completed_episodes >= EPISODES and os.path.exists(RESUME_PATH):
    os.remove(RESUME_PATH)
print(f"SUCCESS! Saved deployment model to {LATEST_PATH}")
