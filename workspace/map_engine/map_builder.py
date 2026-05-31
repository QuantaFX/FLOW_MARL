import json
import os

from map_engine.generate_json_from_grid import gridToRoadnet
from map_engine.generate_grid_scenario import generate_route


def generate_grid_files(grid_size):
    print(f"Generating Map Files for {grid_size}x{grid_size} Grid using CityFlow Math...")

    # 1. Config Dictionary
    # This MUST have a leading slash because CityFlow uses it as an absolute path
    config = {
        "interval": 1.0,
        "seed": 0,
        "dir": "/workspace/scenarios/",
        "roadnetFile": f"roadnet_{grid_size}X{grid_size}.json",
        "flowFile": f"flow_{grid_size}X{grid_size}.json",
        "rlTrafficLight": True,
        "saveReplay": False
    }

    # 2. Save Config
    # NO leading slash here. We want it saved relative to /workspace
    with open("scenarios/config.json", "w") as f:
        json.dump(config, f, indent=2)

    # 3. Setup Grid Math
    grid_params = {
        "rowNumber": grid_size,
        "columnNumber": grid_size,
        "rowDistances": [300] * (grid_size - 1),
        "columnDistances": [300] * (grid_size - 1),
        "outRowDistance": 300,
        "outColumnDistance": 300,
        "intersectionWidths": [[30] * grid_size] * grid_size,
        "numLeftLanes": 1,
        "numStraightLanes": 1,
        "numRightLanes": 1,
        "laneMaxSpeed": 16.67,
        "tlPlan": False
    }

    # 4. Save Roadnet (NO leading slash)
    roadnet_data = gridToRoadnet(**grid_params)
    with open(f"scenarios/roadnet_{grid_size}X{grid_size}.json", "w") as f:
        json.dump(roadnet_data, f, indent=2)
    print(f"-> Created scenarios/roadnet_{grid_size}X{grid_size}.json")

    # 5. Generate Routes & Flow
    vehicle_template = {
        "length": 5.0, "width": 2.0, "maxPosAcc": 2.0, "maxNegAcc": 4.5,
        "usualPosAcc": 2.0, "usualNegAcc": 4.5, "minGap": 2.5,
        "maxSpeed": 16.67, "headwayTime": 1.5
    }

    routes = generate_route(rowNum=grid_size, colNum=grid_size, turn=False)

    flow = []
    for route in routes:
        flow.append({
            "vehicle": vehicle_template,
            "route": route,
            "interval": 2.0,
            "startTime": 0,
            "endTime": -1
        })

    # 6. Save Flow (NO leading slash)
    with open(f"scenarios/flow_{grid_size}X{grid_size}.json", "w") as f:
        json.dump(flow, f, indent=2)
    print(f"-> Created scenarios/flow_{grid_size}X{grid_size}.json")