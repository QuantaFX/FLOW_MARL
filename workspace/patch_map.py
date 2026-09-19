import json

map_file = 'scenarios/.json'
patched_file = 'scenarios/.json'

print(f"Scanning {map_file} for C++ memory traps...")
with open(map_file, 'r') as f:
    roadnet = json.load(f)

fixed_phases = 0
fixed_lights = 0

for inter in roadnet['intersections']:
    if inter['virtual']:
        continue

    num_links = len(inter.get('roadLinks', []))

    # Trap 1: Missing or empty light phases (Ghost Lights)
    if 'trafficLight' not in inter or not inter['trafficLight'].get('lightphases'):
        inter['trafficLight'] = {
            "lightphases": [
                {"time": 30, "availableRoadLinks": list(range(num_links))}
            ]
        }
        fixed_lights += 1
        continue

    # Trap 2: Phases pointing to non-existent lanes (Blind Lights)
    for phase in inter['trafficLight']['lightphases']:
        original_links = phase.get('availableRoadLinks', [])

        # Mathematically strip out any index that is out of bounds
        safe_links = [idx for idx in original_links if idx < num_links]

        if len(original_links) != len(safe_links):
            phase['availableRoadLinks'] = safe_links
            fixed_phases += 1

with open(patched_file, 'w') as f:
    json.dump(roadnet, f, indent=4)

print(f"Sanitization complete!")
print(f"Fixed {fixed_lights} broken traffic lights.")
print(f"Removed {fixed_phases} out-of-bounds lane references.")
print(f"Saved safe map to {patched_file}")