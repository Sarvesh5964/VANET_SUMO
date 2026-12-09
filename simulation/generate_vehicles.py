import subprocess
import xml.etree.ElementTree as ET
import os

NETWORK = "network.net.xml"
TEMP_ROUTE = "temp_routes.rou.xml"
OUTPUT_ROUTE = "routes100_25.rou.xml"

NUM_VEHICLES = 100
SPEED = 25.0

# Generate more routes than needed so we can select 100 valid routes
print("Generating random routes...")

command = [
    "python",
    os.path.join(os.environ["SUMO_HOME"], "tools", "randomTrips.py"),
    "-n", NETWORK,
    "-b", "0",
    "-e", "2",
    "-p", "0.01",
    "--seed", "100",
    "--route-file", TEMP_ROUTE,
    "--trip-attributes",
    'departLane="best" departSpeed="max"'
]

subprocess.run(command, check=True)

print("Reading generated routes...")

tree = ET.parse(TEMP_ROUTE)
root = tree.getroot()

# Find all vehicle elements
vehicles = root.findall("vehicle")

print("Valid routes generated:", len(vehicles))

if len(vehicles) < NUM_VEHICLES:
    print("ERROR: Less than 100 valid routes were generated.")
    print("Try running the script again with a different seed.")
    exit()

# Keep only the first 100 vehicles
selected = vehicles[:NUM_VEHICLES]

# Remove all vehicle elements
for vehicle in list(root.findall("vehicle")):
    root.remove(vehicle)

# Add exactly 100 vehicles
for i, vehicle in enumerate(selected):

    vehicle.set("id", f"veh{i}")
    vehicle.set("depart", "0")
    vehicle.set("departLane", "best")
    vehicle.set("departSpeed", "max")

    # Set vehicle type
    vehicle.set("type", "VANET25")

    root.append(vehicle)

# Add vehicle type
vtype = ET.Element(
    "vType",
    {
        "id": "VANET25",
        "vClass": "passenger",
        "maxSpeed": str(SPEED),
        "accel": "2.6",
        "decel": "4.5"
    }
)

# Insert vType before vehicles
root.insert(0, vtype)

# Write final route file
tree.write(
    OUTPUT_ROUTE,
    encoding="UTF-8",
    xml_declaration=True
)

print()
print("===================================")
print("100-VEHICLE SCENARIO CREATED")
print("===================================")
print("Vehicles :", NUM_VEHICLES)
print("Speed    :", SPEED, "m/s")
print("Route    :", OUTPUT_ROUTE)
print("===================================")