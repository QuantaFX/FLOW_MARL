import json
import cityflow
import numpy as np


class MultiAgentFlowEnv:
    def __init__(self, config_path, roadnet_path):
        # Initialize the C++ CityFlow Engine
        self.eng = cityflow.Engine(config_path, thread_num=1)

        # Load the physical map to map the lanes dynamically
        with open(roadnet_path, 'r') as f:
            self.roadnet = json.load(f)

        # Dictionary to store the 12 movements for each intersection ID
        self.intersection_movements = {}
        self._build_lane_mapping()

    def _build_lane_mapping(self):
        """
        Parses the roadnet.json to automatically find the entering
        and exiting lanes for every intersection in the 4x4 grid.
        """
        for intersection in self.roadnet['intersections']:
            # Skip "virtual" intersections (the outer spawn points with no traffic lights)
            if intersection['virtual']:
                continue

            int_id = intersection['id']
            movements = []

            # roadLinks define the connections (Straight, Left Turn, Right Turn)
            for roadLink in intersection['roadLinks']:
                start_road = roadLink['startRoad']
                end_road = roadLink['endRoad']

                entering_lanes = []
                exiting_lanes = []

                # Map the exact lane IDs (e.g., "road_1_1_0_0")
                for laneLink in roadLink['laneLinks']:
                    entering_lanes.append(f"{start_road}_{laneLink['startLaneIndex']}")
                    exiting_lanes.append(f"{end_road}_{laneLink['endLaneIndex']}")

                movements.append((entering_lanes, exiting_lanes))

            self.intersection_movements[int_id] = movements

    def get_state(self, intersection_id):
        """
        Calculates the 12-dimension pressure vector for a specific intersection.
        """
        lane_vehicles = self.eng.get_lane_waiting_vehicle_count()
        movements = self.intersection_movements[intersection_id]

        state_vector = []
        for entering_lanes, exiting_lanes in movements:
            ent_count = sum([lane_vehicles.get(lane, 0) for lane in entering_lanes])
            ext_count = sum([lane_vehicles.get(lane, 0) for lane in exiting_lanes])

            # Pressure = Upstream Queue - Downstream Queue
            state_vector.append(ent_count - ext_count)

        # Standardize vector size to 12 (in case an edge intersection has fewer roads)
        while len(state_vector) < 12:
            state_vector.append(0)

        return np.array(state_vector[:12])

    def get_reward(self, intersection_id):
        """
        Calculates the negative intersection pressure for the reward function.
        """
        lane_vehicles = self.eng.get_lane_waiting_vehicle_count()
        movements = self.intersection_movements[intersection_id]

        total_entering = 0
        total_exiting = 0

        for entering_lanes, exiting_lanes in movements:
            total_entering += sum([lane_vehicles.get(lane, 0) for lane in entering_lanes])
            total_exiting += sum([lane_vehicles.get(lane, 0) for lane in exiting_lanes])

        intersection_pressure = abs(total_entering - total_exiting)
        return -intersection_pressure

    def step(self, actions_dict):
        """
        Executes actions for multiple agents simultaneously, then advances the engine.
        actions_dict format: {"intersection_1_1": 2, "intersection_1_2": 0, ...}
        """
        # Set the phase for every intersection in the grid
        for intersection_id, action in actions_dict.items():
            self.eng.set_tl_phase(intersection_id, action)

        # Advance the simulation globally
        self.eng.next_step()

        # Gather the new states and rewards for the whole grid
        next_states = {i_id: self.get_state(i_id) for i_id in actions_dict.keys()}
        rewards = {i_id: self.get_reward(i_id) for i_id in actions_dict.keys()}

        return next_states, rewards

    def reset(self):
        """Resets the CityFlow engine and returns the initial states for all agents."""
        self.eng.reset()

        # Loop through all intersections and bundle their starting states into a dictionary
        return {
            int_id: self.get_state(int_id)
            for int_id in self.intersection_movements.keys()
        }