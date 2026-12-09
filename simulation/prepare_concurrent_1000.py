"""Build a reproducible high-concurrency route file for the 1000_10 scenario."""

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path


def build_concurrent_routes(input_path: Path, output_path: Path, departure_window: float) -> None:
    tree = ET.parse(input_path)
    root = tree.getroot()
    vehicles = root.findall("vehicle")
    if len(vehicles) != 1000:
        raise ValueError(f"Expected 1000 vehicles in {input_path}, found {len(vehicles)}")

    for index, vehicle in enumerate(vehicles):
        # Spread departures evenly across a short interval.  This creates a
        # sustained high-demand period without modifying the route geometry.
        vehicle.set("depart", f"{index * departure_window / len(vehicles):.3f}")
        vehicle.set("departLane", "free")
        vehicle.set("departPos", "random_free")
        vehicle.set("departSpeed", "max")

    ET.indent(tree, space="    ")
    tree.write(output_path, encoding="UTF-8", xml_declaration=True)
    print(f"Created: {output_path}")
    print(f"Vehicles: {len(vehicles)}")
    print(f"Departure window: 0.0s to {departure_window:.1f}s")


if __name__ == "__main__":
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Create a concurrent 1000-vehicle SUMO route file")
    parser.add_argument("--input", default=script_dir / "routes1000.rou.xml", type=Path)
    parser.add_argument("--output", default=script_dir / "routes1000_concurrent.rou.xml", type=Path)
    parser.add_argument("--departure-window", type=float, default=10.0)
    args = parser.parse_args()
    build_concurrent_routes(args.input, args.output, args.departure_window)
