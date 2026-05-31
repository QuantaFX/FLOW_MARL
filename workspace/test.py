import torch
import random
import numpy as np
from ai.environment import MultiAgentFlowEnv
from ai.agent import FlowPressureAgent

# ==========================================
# 1. Initialization
# ==========================================
env = MultiAgentFlowEnv(
    config_path="scenarios/config.json",
    roadnet_path="scenarios/roadnet_4X4.json"
)

intersection_ids = list(env.intersection_movements.keys())
STEPS_PER_EPISODE = 360  # 1 Hour

# Load your Trained MARL Brain
marl_agent = FlowPressureAgent(num_movements=12, num_phases=8)
compiled_model = torch.jit.load("flow_agent.pt")
marl_agent.load_state_dict(compiled_model.state_dict())
marl_agent.eval()


# ==========================================
# 2. Strategy Logic Functions
# ==========================================
def get_marl_actions(states):
    """Uses your trained Deep Learning model."""
    actions = {}
    with torch.no_grad():
        for i_id in intersection_ids:
            state_tensor = torch.FloatTensor(states[i_id]).unsqueeze(0)
            q_values = marl_agent(state_tensor)
            actions[i_id] = torch.argmax(q_values).item()
    return actions


def get_random_actions():
    """Picks a random phase for every intersection."""
    return {i_id: random.randint(0, 7) for i_id in intersection_ids}


def get_fixed_time_actions(step, phase_duration=3):
    """Cycles through phases 0-7, holding each for 'phase_duration' steps."""
    # E.g., if phase_duration is 3 (30 seconds), phase changes every 3 steps.
    current_phase = (step // phase_duration) % 8
    return {i_id: current_phase for i_id in intersection_ids}


# ==========================================
# 3. The Evaluation Engine
# ==========================================
def run_evaluation(strategy_name):
    print(f"\n--- Testing Strategy: {strategy_name} ---")
    current_states = env.reset()

    total_pressure = 0
    total_waiting_cars_over_time = 0

    for step in range(STEPS_PER_EPISODE):
        # 1. Decide actions based on the active strategy
        if strategy_name == "MARL (FLOW)":
            actions = get_marl_actions(current_states)
        elif strategy_name == "Random Baseline":
            actions = get_random_actions()
        elif strategy_name == "Fixed-Time (Standard)":
            actions = get_fixed_time_actions(step, phase_duration=3)

        # 2. Execute actions globally
        next_states, rewards = env.step(actions)
        current_states = next_states

        # 3. Track Metrics
        # Sum up the pressure (rewards are negative pressure)
        total_pressure += sum(rewards.values())

        # Count total waiting cars across the whole grid for this step
        waiting_counts = env.eng.get_lane_waiting_vehicle_count()
        total_waiting_cars_over_time += sum(waiting_counts.values())

    # Calculate final metrics
    avg_travel_time = env.eng.get_average_travel_time()
    avg_grid_queue = total_waiting_cars_over_time / STEPS_PER_EPISODE

    # In CityFlow, total vehicles generated is usually roughly constant per run
    # based on the flow.json, so we check how many are currently stuck.
    cars_currently_stuck = env.eng.get_vehicle_count()

    print(f"[{strategy_name}] Results:")
    print(f"  Average Travel Time : {avg_travel_time:.2f} seconds")
    print(f"  Average Grid Queue  : {avg_grid_queue:.2f} cars stopped at any given time")
    print(f"  Cars left on Map    : {cars_currently_stuck} (Lower is better throughput)")

    return {
        "travel_time": avg_travel_time,
        "queue": avg_grid_queue,
        "stuck": cars_currently_stuck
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
# Sort the results by lowest travel time (the ultimate winner)
sorted_results = sorted(results.items(), key=lambda item: item[1]["travel_time"])
for rank, (name, metrics) in enumerate(sorted_results, 1):
    print(f"{rank}. {name}: {metrics['travel_time']:.2f}s (Queue: {metrics['queue']:.1f} cars)")

# ==========================================
# 5. Generate Presentation Graphs
# ==========================================
import matplotlib.pyplot as plt

print("Generating presentation charts...")

# Extract the data
strategies = ["Random", "Fixed", "MARL"]
travel_times = [results["Random"]["travel_time"], results["Fixed"]["travel_time"], results["MARL"]["travel_time"]]
queues = [results["Random"]["queue"], results["Fixed"]["queue"], results["MARL"]["queue"]]
stuck_cars = [results["Random"]["stuck"], results["Fixed"]["stuck"], results["MARL"]["stuck"]]

# Create a figure with 3 subplots side-by-side
fig, axs = plt.subplots(1, 3, figsize=(15, 6))
fig.suptitle('Traffic Control Strategy Comparison (4x4 Grid)', fontsize=18, fontweight='bold')

# Colors: Gray for baselines, Blue/Green for your MARL agent to make it pop!
colors = ['#a9a9a9', '#708090', '#2E8B57']

def add_labels(ax, bars):
    """Helper function to put the exact numbers on top of the bars."""
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.1f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),  # 3 points vertical offset
                    textcoords="offset points",
                    ha='center', va='bottom', fontweight='bold')

# Chart 1: Travel Time
bars1 = axs[0].bar(strategies, travel_times, color=colors)
axs[0].set_title('Average Travel Time\n(Lower is Better)', fontsize=14)
axs[0].set_ylabel('Seconds', fontsize=12)
add_labels(axs[0], bars1)

# Chart 2: Grid Queue
bars2 = axs[1].bar(strategies, queues, color=colors)
axs[1].set_title('Average Grid Queue\n(Lower is Better)', fontsize=14)
axs[1].set_ylabel('Cars Stopped', fontsize=12)
add_labels(axs[1], bars2)

# Chart 3: Stuck Cars (Throughput)
bars3 = axs[2].bar(strategies, stuck_cars, color=colors)
axs[2].set_title('Cars Left on Map\n(Lower is Better)', fontsize=14)
axs[2].set_ylabel('Vehicle Count', fontsize=12)
add_labels(axs[2], bars3)

# Save the image to your mounted workspace
plt.tight_layout()
plt.savefig("outputs/strategy_comparison.png", dpi=300)
print("SUCCESS! Saved 'strategy_comparison.png' to your workspace.")