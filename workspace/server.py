import asyncio
import websockets
import json
import torch
import numpy as np
from ai.environment import MultiAgentFlowEnv

print("Initializing System...")

# Initialize the CityFlow environment using the Manhattan scenario configuration
env = MultiAgentFlowEnv(
    config_path="scenarios/manhattan/config.json",
    roadnet_path="scenarios/manhattan/manhattan.json"
)
intersection_ids = list(env.intersection_movements.keys())
current_states = env.reset()

# Load the compiled TorchScript model directly (automatically scales to model dimensions)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
agent = torch.jit.load("models/manhattan/flow_agent.pt", map_location=device)
agent.to(device)
agent.eval()

# Guard: reject a stale checkpoint from an older architecture with a clear message
with torch.no_grad():
    _probe = agent(torch.zeros(1, env.state_dim, dtype=torch.float32, device=device))
if _probe.size(1) != env.max_net_phases:
    raise SystemExit(
        f"Model mismatch: expected output {env.max_net_phases} phases for state dim "
        f"{env.state_dim}, got {_probe.size(1)}. Re-run train.py before serving."
    )

is_rebuilding = False
current_grid_size = 4


def build_map_init():
    """Full network topology for the viewer:
    - roads: centerline + per-lane widths (client offsets lanes, matching
      the C++ engine's Road::initLanesPoints convention)
    - intersections: position, width, and each light phase's open roadLink
      indices (client colors approaches green/red per current phase)
    - links: turn curves through each intersection (one per roadLink)
    """
    payload = {"type": "map_init", "intersections": {}, "roads": {}, "links": {}}
    for inter in env.roadnet["intersections"]:
        if inter.get("virtual"):
            continue
        iid = inter["id"]
        phases = [
            list(p.get("availableRoadLinks", []))
            for p in inter.get("trafficLight", {}).get("lightphases", [])
        ]
        payload["intersections"][iid] = {
            "x": inter["point"]["x"],
            "y": inter["point"]["y"],
            "width": inter.get("width", 0),
            "phases": phases,
        }
        links = []
        for idx, rl in enumerate(inter.get("roadLinks", [])):
            pts = None
            for ll in rl.get("laneLinks", []):
                if ll.get("points"):
                    pts = [[p["x"], p["y"]] for p in ll["points"]]
                    break
            if pts and len(pts) >= 2:
                links.append({"idx": idx, "points": pts})
        if links:
            payload["links"][iid] = links
    for road in env.roadnet.get("roads", []):
        pts = [[p["x"], p["y"]] for p in road.get("points", [])]
        if len(pts) < 2:
            continue
        lanes = road.get("lanes")
        widths = [l.get("width", 4) for l in lanes] if lanes else [4.0]
        payload["roads"][road["id"]] = {
            "from": road.get("startIntersection"),
            "to": road.get("endIntersection"),
            "points": pts,
            "laneWidths": widths,
        }
    return payload


async def send_telemetry(websocket):
    """The Producer: Simulates environment steps, aggregates traffic metrics,

    and broadcasts real-time vehicle positions and congestion states to the UI.
    """
    global env, current_states, intersection_ids, is_rebuilding, agent

    while True:
        if not is_rebuilding:
            actions = {}

            # Vectorized Batch Action Selection to eliminate cross-hardware lag
            state_matrix = np.array([current_states[i_id] for i_id in intersection_ids])
            state_tensor = torch.tensor(state_matrix, dtype=torch.float32).to(device)

            with torch.no_grad():
                global_q_values = agent(state_tensor)

            num_phases = global_q_values.size(1)

            for idx, i_id in enumerate(intersection_ids):
                valid_phases = env.intersection_phase_counts[i_id]
                q_vals = global_q_values[idx].clone()

                # Apply action masking to protect the C++ engine from invalid indices
                if valid_phases < num_phases:
                    q_vals[valid_phases:] = -1e9

                actions[i_id] = torch.argmax(q_vals).item()

            # Advance the simulation physics
            next_states, _ = env.step(actions)
            current_states = next_states

            # Query real-time data from the C++ simulator engine
            lane_waiting = env.eng.get_lane_waiting_vehicle_count()
            lane_vehicles = env.eng.get_lane_vehicles()
            veh_distances = env.eng.get_vehicle_distance()

            cars_data = {}
            for lane, vids in lane_vehicles.items():
                cars_data[lane] = [veh_distances.get(vid, 0) for vid in vids]

            payload = {
                "type": "state_update",
                "grid_size": current_grid_size,
                "lights": actions,
                "lane_queues": lane_waiting,
                "cars": cars_data
            }
            try:
                await websocket.send(json.dumps(payload))
            except websockets.exceptions.ConnectionClosed:
                break

        await asyncio.sleep(0.5)


async def listen_for_commands(websocket):
    """The Consumer: Monitors incoming commands from the control center UI

    to handle grid expansion and environment reloading dynamically.
    """
    global env, current_states, intersection_ids, is_rebuilding, current_grid_size

    try:
        async for message in websocket:
            data = json.loads(message)

            if data.get("command") == "add_node":
                print(f"\n[COMMAND RECEIVED] Expanding Grid Structures...")
                is_rebuilding = True
                current_grid_size += 1

                from map_engine.map_builder import generate_grid_files
                generate_grid_files(current_grid_size)
                await asyncio.sleep(1)  # Allow time for files to write to the storage layer

                print(f"Booting new {current_grid_size}x{current_grid_size} Simulation Engine...")

                env = MultiAgentFlowEnv(
                    config_path="scenarios/manhattan/config.json",
                    roadnet_path=f"scenarios/roadnet_{current_grid_size}X{current_grid_size}.json"
                )
                intersection_ids = list(env.intersection_movements.keys())
                current_states = env.reset()

                # Send the refreshed topology so the viewer re-renders the new map
                try:
                    await websocket.send(json.dumps(build_map_init()))
                except websockets.exceptions.ConnectionClosed:
                    return

                print("Engine online. Resuming telemetry broadcasting.")
                is_rebuilding = False

    except websockets.exceptions.ConnectionClosed:
        pass


async def traffic_server(websocket, path):
    """Handles new client connections by compiling and transmitting the complete

    network layout topology map before starting the telemetry loop.
    """
    print("Command Center UI Connected!")

    # Transmit the full network topology (roads, lanes, lights, turns)
    await websocket.send(json.dumps(build_map_init()))

    # Launch concurrent telemetry and command-handling processes
    producer = asyncio.ensure_future(send_telemetry(websocket))
    consumer = asyncio.ensure_future(listen_for_commands(websocket))
    await asyncio.gather(producer, consumer)


print("Server active on ws://localhost:8765")
start_server = websockets.serve(traffic_server, "0.0.0.0", 8765)
asyncio.get_event_loop().run_until_complete(start_server)
asyncio.get_event_loop().run_forever()