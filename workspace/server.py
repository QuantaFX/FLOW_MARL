import asyncio
import websockets
import json
import torch
from ai.environment import MultiAgentFlowEnv
from ai.agent import FlowPressureAgent
from map_engine.map_builder import generate_grid_files

# Use global variables so we can overwrite them when we restart the engine
print("Initializing System...")
env = MultiAgentFlowEnv(
    config_path="scenarios/config.json",
    roadnet_path="scenarios/roadnet_4X4.json"
)
intersection_ids = list(env.intersection_movements.keys())
current_states = env.reset()

agent = FlowPressureAgent(num_movements=12, num_phases=8)
agent.load_state_dict(torch.jit.load("models/flow_agent.pt").state_dict())
agent.eval()

# Flag to pause the engine while we rebuild the map
is_rebuilding = False

current_grid_size = 4

async def send_telemetry(websocket):
    """The Producer: Runs the simulation and sends data to the UI."""
    global env, current_states, intersection_ids, is_rebuilding

    while True:
        if not is_rebuilding:
            actions = {}

            # DEBUGGGG
            test_id = intersection_ids[0]
            print(f"[{test_id}] State Vector: {current_states[test_id]}")

            with torch.no_grad():
                for i_id in intersection_ids:
                    state_tensor = torch.FloatTensor(current_states[i_id]).unsqueeze(0)
                    actions[i_id] = torch.argmax(agent(state_tensor)).item()

            next_states, _ = env.step(actions)
            current_states = next_states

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
                "cars": cars_data  # <--- Send the cars to the frontend!
            }
            try:
                await websocket.send(json.dumps(payload))
            except websockets.exceptions.ConnectionClosed:
                break

        await asyncio.sleep(0.5)


async def listen_for_commands(websocket):
    """The Consumer: Listens for buttons clicked on the web UI."""
    global env, current_states, intersection_ids, is_rebuilding

    try:
        async for message in websocket:
            data = json.loads(message)

            if data.get("command") == "add_node":
                print("\n[COMMAND RECEIVED] Halting engine to add node...")
                is_rebuilding = True

                # --- MAP REBUILD LOGIC GOES HERE ---
                # For now, we will just simulate a restart
                print("1. Generating new roadnet.json...")
                await asyncio.sleep(1)  # Fake loading time
                print("2. Booting new CityFlow Engine...")

                # Completely wipe and reload the environment
                env = MultiAgentFlowEnv(config_path="scenarios/config.json", roadnet_path="scenarios/roadnet_4X4.json")
                intersection_ids = list(env.intersection_movements.keys())
                current_states = env.reset()

                print("3. Engine Online. Resuming simulation.")
                is_rebuilding = False

    except websockets.exceptions.ConnectionClosed:
        pass


async def traffic_server(websocket, path):
    print("Command Center UI Connected!")
    # Run both the sender and the listener at the same time
    producer = asyncio.ensure_future(send_telemetry(websocket))
    consumer = asyncio.ensure_future(listen_for_commands(websocket))
    await asyncio.gather(producer, consumer)


async def listen_for_commands(websocket):
    global env, current_states, intersection_ids, is_rebuilding, current_grid_size

    try:
        async for message in websocket:
            data = json.loads(message)

            if data.get("command") == "add_node":
                print(f"\n[COMMAND RECEIVED] Expanding Grid...")
                is_rebuilding = True

                # 1. Increment the grid size (4x4 becomes 5x5)
                current_grid_size += 1

                # 2. Build the physical map files
                generate_grid_files(current_grid_size)

                # Wait a tiny moment for files to write to the hard drive
                await asyncio.sleep(1)

                print(f"Booting new {current_grid_size}x{current_grid_size} Engine...")

                # 3. Reload the Environment!
                # 3. Reload the Environment!
                env = MultiAgentFlowEnv(
                    config_path="scenarios/config.json",
                    roadnet_path=f"scenarios/roadnet_{current_grid_size}X{current_grid_size}.json"
                )
                intersection_ids = list(env.intersection_movements.keys())
                current_states = env.reset()

                print("Engine Online. Resuming simulation.")
                is_rebuilding = False

    except websockets.exceptions.ConnectionClosed:
        pass

print("Server active on ws://localhost:8765")
start_server = websockets.serve(traffic_server, "0.0.0.0", 8765)
asyncio.get_event_loop().run_until_complete(start_server)
asyncio.get_event_loop().run_forever()