import json
import cityflow
import numpy as np


class MultiAgentFlowEnv:
    """One-agent-per-intersection traffic signal control on top of the
    CityFlow C++ engine.

    Fixes applied after the failed 112-episode run:

    1. Action space = *useful* phases only (positive duration AND at least
       one available road link). The SUMO-converted map contains many
       zero-duration all-red "dummy" phases; they were previously
       selectable and ~28% of random actions greened nothing.
    2. State = per-movement entering queue + per-phase signed pressure
       (entering - exiting over the movements that phase greens) + one-hot
       of the current phase. The per-phase features make the
       phase->movement mapping explicit, so one shared network stays
       identifiable across the 174 distinct light programs.
    3. Reward = delta of the local entering queue (potential-based shaping,
       zero mean) minus a small phase-switch penalty. The old
       |entering - exiting| / 100 metric was near-constant
       (avg -0.061 across 112 episodes) and gave almost no
       action differentiation.
    4. reset() uses the C++ engine's own reset() instead of destroying and
       re-parsing the 18 MB roadnet + 15 MB flow JSON every episode.
    """

    STATE_SCALE = 10.0
    REWARD_SCALE = 50.0
    SWITCH_PENALTY = 0.05

    def __init__(self, config_path, roadnet_path):
        # Initialize the C++ CityFlow Engine
        self.eng = cityflow.Engine(config_path, thread_num=1)
        self.config_path = config_path
        self.roadnet_path = roadnet_path

        # Load the physical map to map the lanes dynamically
        with open(roadnet_path, "r") as f:
            self.roadnet = json.load(f)

        # Per-intersection mappings
        self.intersection_movements = {}   # id -> [(entering_lanes, exiting_lanes)]
        self.phase_real_index = {}         # id -> [real lightphases index per useful phase]
        self.phase_movements = {}          # id -> [tuple of movement indices greened by useful phase k]
        self.intersection_phase_counts = {}  # id -> number of useful phases (>= 1)
        self.max_net_phases = 1            # global max of useful phases
        self.max_net_movements = 0         # global max of movements
        self._build_lane_mapping()

        self.current_phases = {}
        self.prev_local = {}
        self.reset()

    @property
    def state_dim(self):
        return self.max_net_movements + 2 * self.max_net_phases

    def _build_lane_mapping(self):
        """Parses the roadnet JSON, keeps only useful light phases and
        discovers the global maximum movement/phase counts used for the
        fixed-size state vector.
        """
        for intersection in self.roadnet["intersections"]:
            if intersection["virtual"]:
                continue

            int_id = intersection["id"]

            movements = []
            for roadLink in intersection["roadLinks"]:
                start_road = roadLink["startRoad"]
                end_road = roadLink["endRoad"]
                entering_lanes = []
                exiting_lanes = []
                for laneLink in roadLink["laneLinks"]:
                    entering_lanes.append(
                        "%s_%d" % (start_road, laneLink["startLaneIndex"])
                    )
                    exiting_lanes.append(
                        "%s_%d" % (end_road, laneLink["endLaneIndex"])
                    )
                movements.append((entering_lanes, exiting_lanes))

            self.intersection_movements[int_id] = movements
            if len(movements) > self.max_net_movements:
                self.max_net_movements = len(movements)

            # Keep only phases that actually open traffic for a positive time.
            # Zero-duration / no-road-link phases (SUMO all-red gaps) are
            # dropped from the action space entirely.
            lightphases = intersection.get("trafficLight", {}).get("lightphases", [])
            useful_real = []
            useful_movs = []
            for real_idx, phase in enumerate(lightphases):
                if phase["time"] > 0 and phase["availableRoadLinks"]:
                    useful_real.append(real_idx)
                    useful_movs.append(tuple(phase["availableRoadLinks"]))
            if not useful_real:
                # Light that never opens traffic: keep a single do-nothing
                # action so the agent still exists with a valid index.
                useful_real = [0]
                useful_movs = [()]

            self.phase_real_index[int_id] = useful_real
            self.phase_movements[int_id] = useful_movs
            self.intersection_phase_counts[int_id] = len(useful_real)
            if len(useful_real) > self.max_net_phases:
                self.max_net_phases = len(useful_real)

        print("[ENV] Map parsed: %d intersections | max movements = %d | "
              "max useful phases = %d | state dim = %d"
              % (len(self.intersection_movements), self.max_net_movements,
                 self.max_net_phases, self.state_dim))

    def _local_pressure(self, intersection_id, lane_vehicles):
        """Total waiting vehicles on the approaches facing this
        intersection - the queue this agent's light can relieve."""
        total = 0
        for entering_lanes, _ in self.intersection_movements[intersection_id]:
            for lane in entering_lanes:
                total += lane_vehicles.get(lane, 0)
        return total

    def get_state(self, intersection_id, lane_vehicles, current_phase):
        """Fixed-size state:
        [entering queue per movement (max_net_movements)]
        + [signed pressure per useful phase (max_net_phases)]
        + [one-hot current phase (max_net_phases)]
        """
        movements = self.intersection_movements[intersection_id]
        ent = []
        ext = []
        for entering_lanes, exiting_lanes in movements:
            e = 0
            for lane in entering_lanes:
                e += lane_vehicles.get(lane, 0)
            x = 0
            for lane in exiting_lanes:
                x += lane_vehicles.get(lane, 0)
            ent.append(e)
            ext.append(x)

        state = [v / self.STATE_SCALE for v in ent]
        while len(state) < self.max_net_movements:
            state.append(0.0)

        phase_feats = []
        for movs in self.phase_movements[intersection_id]:
            if movs:
                p = 0
                for m in movs:
                    p += ent[m] - ext[m]
            else:
                p = 0
            phase_feats.append(p / self.STATE_SCALE)
        while len(phase_feats) < self.max_net_phases:
            phase_feats.append(0.0)

        one_hot = [0.0] * self.max_net_phases
        if 0 <= current_phase < self.max_net_phases:
            one_hot[current_phase] = 1.0

        return np.array(state + phase_feats + one_hot, dtype=np.float32)

    def reset(self):
        # Fast in-place reset of the C++ engine: clears vehicles, rewinds
        # flows, returns all lights to phase 0, reseeds the RNG with the
        # config seed (deterministic episodes).
        self.eng.reset(True)

        for int_id in self.intersection_movements:
            useful = self.phase_real_index[int_id]
            # Engine lights start at real phase 0; map it into the useful
            # index space (falls back to 0 when phase 0 is a dummy).
            self.current_phases[int_id] = useful.index(0) if 0 in useful else 0

        lane_vehicles = self.eng.get_lane_waiting_vehicle_count()
        self.prev_local = {
            int_id: self._local_pressure(int_id, lane_vehicles)
            for int_id in self.intersection_movements
        }
        return {
            int_id: self.get_state(int_id, lane_vehicles, self.current_phases[int_id])
            for int_id in self.intersection_movements
        }

    def step(self, actions_dict, action_interval=10):
        """actions_dict maps intersection id -> useful-phase index (0..count-1).
        Returns (next_states, rewards) dicts keyed by intersection id.
        """
        previous_phases = dict(self.current_phases)

        for intersection_id, action in actions_dict.items():
            real = self.phase_real_index[intersection_id][action]
            self.eng.set_tl_phase(intersection_id, real)
            self.current_phases[intersection_id] = action

        for _ in range(action_interval):
            self.eng.next_step()

        lane_vehicles = self.eng.get_lane_waiting_vehicle_count()

        next_states = {}
        rewards = {}
        for intersection_id in actions_dict:
            local = self._local_pressure(intersection_id, lane_vehicles)
            switched = 1 if actions_dict[intersection_id] != previous_phases[intersection_id] else 0
            # Potential-based shaping: positive when this decision reduced
            # the local approach queue over the last interval.
            rewards[intersection_id] = (
                (self.prev_local[intersection_id] - local) / self.REWARD_SCALE
                - self.SWITCH_PENALTY * switched
            )
            self.prev_local[intersection_id] = local
            next_states[intersection_id] = self.get_state(
                intersection_id, lane_vehicles, self.current_phases[intersection_id]
            )
        return next_states, rewards
