import csv
import random
import math

# Coordinates for popular locations in Yaoundé (Approximations based on search and general knowledge)
LOCATIONS = {
    "Hotel du plateau": (3.8750, 11.5400), # Approx in Essos/Yaounde 5
    "Poste centrale": (3.8607, 11.5205),
    "Total Melen": (3.8642, 11.4968),
    "Entree Simbock": (3.8210, 11.4732),
    "Mobil Omnisport": (3.8740, 11.5120),
    "Total Ngousso": (3.8900, 11.5600), # Approx Ngousso
    "Etoudi": (3.9000, 11.5200), # Approx Etoudi
    "Nlongkak": (3.8794, 11.5211),
    "Nsimeyong": (3.8300, 11.4800), # Approx South West
    "Essos": (3.8700, 11.5422),
    "Nkoabang": (3.8500, 11.6000), # Approx East exit
    "Mimboman": (3.8600, 11.5500), # Approx East
    "Anguissa": (3.8753, 11.5100),
    "Ekounou": (3.8400, 11.5400), # Approx South East
    "Mvan": (3.8100, 11.5200), # Approx South exit
    "Mvog-Mbi": (3.8489, 11.5214)
}

def haversine_distance(lat1, lon1, lat2, lon2):
    R = 6371  # Earth radius in km
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) * math.sin(dlat / 2) + \
        math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * \
        math.sin(dlon / 2) * math.sin(dlon / 2)
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c

def generate_yaounde_trajectories(filename="trajets_yaounde.csv", num_trajectories=100):
    headers = [
        "nom_depart", "latitude_depart", "longitude_depart",
        "nom_arrivee", "latitude_arrivee", "longitude_arrivee",
        "distance_km", "duree_min",
        "indice_sinuosite", "nombre_virage",
        "force_virages_moyenne", "congestion_moyenne_percent",
        "prix", "meteo", "heure_de_pointe"
    ]

    location_names = list(LOCATIONS.keys())

    with open(filename, mode='w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(headers)

        for _ in range(num_trajectories):
            # Select unique start and end points
            start_name, end_name = random.sample(location_names, 2)
            lat_dep, lon_dep = LOCATIONS[start_name]
            lat_arr, lon_arr = LOCATIONS[end_name]
            
            # Add small random variation to coordinates to simulate specific spots around the landmark
            lat_dep += random.uniform(-0.001, 0.001)
            lon_dep += random.uniform(-0.001, 0.001)
            lat_arr += random.uniform(-0.001, 0.001)
            lon_arr += random.uniform(-0.001, 0.001)

            # Calculate base distance
            crow_fly_distance = haversine_distance(lat_dep, lon_dep, lat_arr, lon_arr)
            # Road distance is usually longer (1.2x to 1.5x)
            distance = crow_fly_distance * random.uniform(1.2, 1.5)
            
            # Context variables
            is_peak_hour = 1 if random.random() < 0.3 else 0 # 30% chance
            bad_weather = 1 if random.random() < 0.2 else 0 # 20% chance of rain

            # Congestion calculation
            base_congestion = random.uniform(10, 40)
            if is_peak_hour:
                base_congestion += random.uniform(30, 50)
            if bad_weather:
                base_congestion += random.uniform(10, 30)
            congestion = min(100.0, base_congestion)

            # Speed calculation (km/h)
            # Base urban speed: 20-40 km/h
            # Congestion reduces speed
            base_speed = random.uniform(20, 40)
            speed_factor = 1.0 - (congestion / 100.0 * 0.8) # Max 80% reduction
            speed = max(5.0, base_speed * speed_factor) # Min 5 km/h

            duration = (distance / speed) * 60 # minutes

            # Other metrics
            sinuosity = random.uniform(1.1, 1.8)
            num_turns = int(distance * random.uniform(2.0, 8.0))
            turn_force = random.uniform(0.2, 0.6)

            # Price calculation (CFA Francs approx logic, but using generic units as per previous file)
            # Let's assume a base price + distance + time + surge
            # Base: 500 (CFA)
            # Distance: 100 per km
            # Time: 10 per min
            # Surge: 1.5x if peak or weather
            
            # Using the scale from previous file (approx 20-50 range), let's adapt to be realistic relative to that or use CFA?
            # User didn't specify currency. Previous file had prices like 20.63.
            # Let's stick to a similar scale but maybe slightly adjusted for "reality" if it was Euros/Dollars.
            # If it's Yaounde, maybe CFA is better? 
            # "données assez proche de la réalité" -> Real prices in Yaounde are in CFA (e.g., 2000 FCFA).
            # But to keep consistency with previous file which might be used by the same prediction model, 
            # I should check if the user wants CFA or the previous scale.
            # The previous file had prices around 20-40. 2000 FCFA is ~3 EUR.
            # I will generate prices in hundreds/thousands to look like CFA, or keep it low?
            # "données assez proche de la réalité" implies local context. I'll use CFA-like values (e.g. 500 - 5000).
            
            price_base = 300
            price_km = 150
            price_min = 20
            
            estimated_price = price_base + (distance * price_km) + (duration * price_min)
            
            if is_peak_hour:
                estimated_price *= 1.2
            if bad_weather:
                estimated_price *= 1.3
                
            # Round to nearest 50
            price = round(estimated_price / 50) * 50

            writer.writerow([
                start_name, f"{lat_dep:.6f}", f"{lon_dep:.6f}",
                end_name, f"{lat_arr:.6f}", f"{lon_arr:.6f}",
                f"{distance:.2f}", f"{duration:.2f}",
                f"{sinuosity:.2f}", num_turns,
                f"{turn_force:.2f}", f"{congestion:.1f}",
                f"{price:.0f}", bad_weather, is_peak_hour
            ])

    print(f"Generated {num_trajectories} trajectories in {filename}")

if __name__ == "__main__":
    generate_yaounde_trajectories()
