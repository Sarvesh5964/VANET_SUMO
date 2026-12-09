import xml.etree.ElementTree as ET
import csv
import argparse

def convert(input_file, output_file):
    tree = ET.parse(input_file)
    root = tree.getroot()

    with open(output_file, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["time", "vehicle_id", "x", "y", "speed", "angle"])

        for timestep in root.findall("timestep"):
            time = timestep.get("time")
            for vehicle in timestep.findall("vehicle"):
                writer.writerow([
                    time,
                    vehicle.get("id"),
                    vehicle.get("x"),
                    vehicle.get("y"),
                    vehicle.get("speed"),
                    vehicle.get("angle"),
                ])

    print("Conversion completed!")
    print("Created:", output_file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert a SUMO FCD trace to a project CSV dataset")
    parser.add_argument("--input", default="fcd100_25.xml")
    parser.add_argument("--output", default="dataset/100_25.csv")
    args = parser.parse_args()
    convert(args.input, args.output)
