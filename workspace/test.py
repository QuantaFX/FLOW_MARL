import os
import torch
import random
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from ai.environment import MultiAgentFlowEnv

# ==========================================
# 1. Initialization
# ==========================================
env = MultiAgentFlowEnv(
    config_path="scenarios/manhattan/config.json",
    roadnet_path="scenarios/manhattan/manhattan.json",
)

intersection_ids = list(env.intersection_movements.keys())
# TEST_STEPS env var override allows short smoke runs
STEPS_PER_EPISODE = int(os.environ.get("TEST_STEPS", "360"))
num_phases = env.max_net_phases

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

marl_agent = torch.jit.load("models/manhattan/flow_agent.pt")
marl_agent.to(device)
marl_agent.eval()

# Guard: the saved model must accept the current state dimension, otherwise
# a stale checkpoint from an older architecture is silently useless.
probe = torch.zeros(1, env.state_dim, dtype=torch.float32).to(device)
with torch.no_grad():
    probe_out = marl_agent(probe)
if probe_out.size(1) != num_phases:
    raise SystemExit(
        f"Model mismatch: expected output {num_phases} phases for state dim "
        f"{env.state_dim}, got {probe_out.size(1)}. Re-run train.py before testing."
    )


# ==========================================
# 2. Strategy Logic Functions
# ==========================================
def get_marl_actions(states):
    """Trained model, one vectorized forward pass over all intersections,
    with masking to each intersection's useful phase count."""
    actions = {}
    state_matrix = np.array([states[i_id] for i_id in intersection_ids])
    with torch.no_grad():
        q_values = marl_agent(torch.tensor(state_matrix, dtype=torch.float32).to(device))
    for idx, i_id in enumerate(intersection_ids):
        valid = env.intersection_phase_counts[i_id]
        if valid < q_values.size(1):
            q_values[idx, valid:] = -1e9
        actions[i_id] = int(q_values[idx].argmax())
    return actions


def get_random_actions():
    return {
        i_id: random.randint(0, env.intersection_phase_counts[i_id] - 1)
        for i_id in intersection_ids
    }


def get_fixed_time_actions(step, phase_duration=3):
    """Fixed-time baseline. Cycles the intersection's USEFUL phases only
    (the old version cycled dummy zero-duration all-red phases too, which
    understated this baseline)."""
    return {
        i_id: (step // phase_duration) % env.intersection_phase_counts[i_id]
        for i_id in intersection_ids
    }


# ==========================================
# 3. The Evaluation Engine
# ==========================================
def run_evaluation(strategy_name):
    print(f"\n--- Testing Strategy: {strategy_name} ---")
    current_states = env.reset()

    total_waiting = 0

    for step in range(STEPS_PER_EPISODE):
        if strategy_name == "MARL (FLOW)":
            actions = get_marl_actions(current_states)
        elif strategy_name == "Random Baseline":
            actions = get_random_actions()
        elif strategy_name == "Fixed-Time (Standard)":
            actions = get_fixed_time_actions(step, phase_duration=3)

        next_states, _ = env.step(actions)
        current_states = next_states

        total_waiting += sum(env.eng.get_lane_waiting_vehicle_count().values())

    avg_travel_time = env.eng.get_average_travel_time()
    avg_grid_queue = total_waiting / STEPS_PER_EPISODE
    cars_currently_stuck = env.eng.get_vehicle_count()

    print(f"[{strategy_name}] Results:")
    print(f"  Average Travel Time : {avg_travel_time:.2f} seconds")
    print(f"  Average Grid Queue  : {avg_grid_queue:.2f} cars stopped")
    print(f"  Cars left on Map    : {cars_currently_stuck}")

    return {
        "travel_time": avg_travel_time,
        "queue": avg_grid_queue,
        "stuck": cars_currently_stuck,
    }


# ==========================================
# 4. Start the Battle Royale
# ==========================================
print("STARTING TRAFFIC CONTROL BATTLE ROYALE...")

results = {}
results["Random"] = run_evaluation("Random Baseline")
results["Fixed"] = run_evaluation("Fixed-Time (Standard)")
results["MARL"] = run_evaluation("MARL (FLOW)")

print("\n=============================================")
print("FINAL LEADERBOARD (Average Travel Time)")
print("=============================================")
sorted_results = sorted(results.items(), key=lambda item: item[1]["travel_time"])
for rank, (name, metrics) in enumerate(sorted_results, 1):
    print(
        f"{rank}. {name}: {metrics['travel_time']:.2f}s (Queue: {metrics['queue']:.1f} cars)"
    )

# ==========================================
# 5. Generate Presentation Graphs
# ==========================================
print("Generating presentation charts...")

strategies = ["Random", "Fixed", "MARL"]
travel_times = [results[s]["travel_time"] for s in strategies]
queues = [results[s]["queue"] for s in strategies]
stuck_cars = [results[s]["stuck"] for s in strategies]

fig, axs = plt.subplots(1, 3, figsize=(15, 6))
fig.suptitle(
    "Traffic Control Strategy Comparison (Manhattan)",
    fontsize=18,
    fontweight="bold",
)

colors = ["#a9a9a9", "#708090", "#2E8B57"]


def add_labels(ax, bars):
    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            f"{height:.1f}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontweight="bold",
        )


bars1 = axs[0].bar(strategies, travel_times, color=colors)
axs[0].set_title("Average Travel Time\n(Lower is Better)", fontsize=14)
axs[0].set_ylabel("Seconds", fontsize=12)
add_labels(axs[0], bars1)

bars2 = axs[1].bar(strategies, queues, color=colors)
axs[1].set_title("Average Grid Queue\n(Lower is Better)", fontsize=14)
axs[1].set_ylabel("Cars Stopped", fontsize=12)
add_labels(axs[1], bars2)

bars3 = axs[2].bar(strategies, stuck_cars, color=colors)
axs[2].set_title("Cars Left on Map\n(Lower is Better)", fontsize=14)
axs[2].set_ylabel("Vehicle Count", fontsize=12)
add_labels(axs[2], bars3)

plt.tight_layout()
plt.savefig("outputs/strategy_comparison.png", dpi=300)
print("SUCCESS! Saved 'strategy_comparison.png' to your workspace.")
