import csv
import random

def generate_trajectories(filename="trajets.csv", num_trajectories=50):
    headers = [
        "latitude_depart", "longitude_depart",
        "latitude_arrivee", "longitude_arrivee",
        "distance_km", "duree_min",
        "indice_sinuosite", "nombre_virage",
        "force_virages_moyenne", "congestion_moyenne_percent",
        "prix"
    ]

    with open(filename, mode='w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(headers)

        for _ in range(num_trajectories):
            # Generate random data around France coordinates roughly
            lat_dep = random.uniform(43.0, 50.0)
            lon_dep = random.uniform(-4.0, 7.0)
            
            # Destination within ~50-100km
            lat_arr = lat_dep + random.uniform(-0.5, 0.5)
            lon_arr = lon_dep + random.uniform(-0.5, 0.5)
            
            distance = random.uniform(5.0, 100.0) # 5 to 100 km
            # Rough estimation of duration: 30km/h to 100km/h average speed
            speed = random.uniform(30.0, 100.0)
            duration = (distance / speed) * 60 # in minutes
            
            sinuosity = random.uniform(1.0, 2.5)
            num_turns = int(distance * random.uniform(0.5, 5.0)) # turns per km
            turn_force = random.uniform(0.1, 1.0) # Arbitrary G-force or scale
            congestion = random.uniform(0, 100) # Percentage

            # Price calculation: base price + distance factor + congestion factor
            # Base: 2.00
            # Distance: 0.50 per km
            # Congestion: 0.05 per percent (surcharge)
            price = 2.0 + (distance * 0.5) + (congestion * 0.05)

            writer.writerow([
                f"{lat_dep:.6f}", f"{lon_dep:.6f}",
                f"{lat_arr:.6f}", f"{lon_arr:.6f}",
                f"{distance:.2f}", f"{duration:.2f}",
                f"{sinuosity:.2f}", num_turns,
                f"{turn_force:.2f}", f"{congestion:.1f}",
                f"{price:.2f}"
            ])

    print(f"Generated {num_trajectories} trajectories in {filename}")

if __name__ == "__main__":
    generate_trajectories()
