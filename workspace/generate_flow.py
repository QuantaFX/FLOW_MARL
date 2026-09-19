import json
import random
import networkx as nx

roadnet_file = 'scenarios/pasay/roadnet_pasay.json'
output_file = 'scenarios/pasay/flow_roadnet_pasay.json'

print(f"Loading {roadnet_file} to build the STRICT physical city graph...")
with open(roadnet_file, 'r') as f:
    roadnet = json.load(f)

# 1. Build a Graph where Nodes = Roads, Edges = Valid Turns
G = nx.DiGraph()

# Add all standard roads as nodes
valid_roads = [road['id'] for road in roadnet['roads'] if not road['id'].startswith('intersection')]
for road_id in valid_roads:
    G.add_node(road_id)

# 2. Map ONLY physically possible turns using internal intersection roadLinks!
for inter in roadnet['intersections']:
    if 'roadLinks' in inter:
        for link in inter['roadLinks']:
            start_r = link['startRoad']
            end_r = link['endRoad']
            # If a valid lane connection exists between these two roads, add it as an edge
            if start_r in valid_roads and end_r in valid_roads:
                G.add_edge(start_r, end_r)

flows = []
NUM_FLOWS = 1000

print("Calculating continuously valid turn-by-turn routes...")
successful_flows = 0

while successful_flows < NUM_FLOWS:
    start_road = random.choice(valid_roads)
    end_road = random.choice(valid_roads)

    if start_road == end_road:
        continue

    try:
        route_roads = nx.shortest_path(G, start_road, end_road)

        if len(route_roads) < 2:
            continue

        flow = {
            "vehicle": {
                "length": 5.0, "width": 2.0, "maxPosAcc": 2.0, "maxNegAcc": 4.5,
                "usualPosAcc": 2.0, "usualNegAcc": 4.5, "minGap": 2.5,
                "maxSpeed": 16.67, "headwayTime": 1.5
            },
            "route": route_roads,
            # INCREASE THE INTERVAL: Spawn a car on this route every 30 to 120 seconds
            "interval": round(random.uniform(30.0, 120.0), 1),
            # STAGGER THE STARTS: Spread the traffic buildup over the first 20 minutes (1200 seconds)
            "startTime": random.randint(0, 1200),
            "endTime": 3600
        }
        flows.append(flow)
        successful_flows += 1

    except nx.NetworkXNoPath:
        continue

with open(output_file, 'w') as f:
    json.dump(flows, f, indent=4)

print(f"Successfully saved {successful_flows} strictly legal flows to {output_file}!")