# Main algorithm for Duet
# Description: Duet Multi-load implementation attempt
'''
1. Data preprocessing

2. K-Means++ Clustering (Initial Layer)

3. Pick-up time grouping (Chaining Logic) (1st Refinement Layer)

4. Appointment feasibility filtering (2nd Refinement Layer - Optional)

'''

# Caveats
'''
- Without Google Maps API, it does not account for complex road systems and will result in inaccurate ETA (Euclidean distance =/= Road time)
- Does not account for locations requiring long detours e.g. gated communities, thus resulting in inefficient routing
- Time-sensitive or high-volume scheduling -> Heuristics can fall short.
'''

# TO-DO
'''
- Test Google API for new function - DONE
- Account for infectious/solo rider clients - DONE
- Distribution of transportation types (vehicles with more seats should be going toward larger clusters)

(MOST IMPORTANT) spreadsheet of original pickup time, pick up and drop off address, mobility, ---> actual pickup time based on algo, actual drop off time

See ordering of the trips to see if it makes sense

give stats among trips, like range of passengers (one trip where it's 3 multiloads, or 20 multi)

calculate patients onboard time, 15-30 min, compare to their direct travel time

display a map of their route of the trip (blue for pick up, orange for drop off)
'''

# Carpool Optimization (Simplified Heuristic Approach)

import pandas as pd
from sklearn.cluster import KMeans 
from datetime import timedelta
import googlemaps # for googlemaps API on determining optimal routing
import time # used to pause between API requests (avoid rate limits)
import unicodedata # FOR ANNOYING FIX
import os # for API key security
from dotenv import load_dotenv # to load .env file content

load_dotenv() # load .env file content


# 1. Preprocessing - queuing in data (spreadsheet)
'''
Converts raw data & time into full datetime fields. Retrieving only relevant information: Pick-up times, Appointment times (if they exist),
                                                                                          Pickup Latitude, Pickup Longitude
Cleans and standardizes raw manifest data:
	•	Normalizes "Pick-Up" times; replaces "OPEN" with 08:00:00
	•	Flags flexible riders ('Flexible Pickup' = True)
	•	Combines "Date" + "Pick-Up" into Pickup Datetime
	•	Combines "Date" + "Appointment" into Appointment Datetime
	•	Extracts numeric coordinates from latitude/longitude fields
	•	Drops malformed records (e.g., missing or invalid times or locations)

note: Also accounts for missing entries like missing pickup times, latitude, and longitude
'''
def preprocess_manifest(df):
    # Normalize and clean 'Pick-Up' column
    df['Pick-Up'] = (
        df['Pick-Up']
        .astype(str)
        .apply(lambda x: unicodedata.normalize("NFKC", x).strip().replace('\xa0', ''))
    )

    # Replace 'OPEN' with default time and mark flexible pickups
    df.loc[df['Pick-Up'].str.upper() == 'OPEN', 'Pick-Up'] = '08:00:00'
    df['Flexible Pickup'] = df['Pick-Up'] == '08:00:00'

    # Optional: show values that still don’t look like time
    try:
        pd.to_datetime(df['Pick-Up'], format='%H:%M:%S')
    except Exception as e:
        print("Warning: unexpected time format in 'Pick-Up':", e)

    # Combine 'Date' and 'Pick-Up' assuming both are now in proper formats
    df['Pickup Datetime'] = pd.to_datetime(
        df['Date'].astype(str) + ' ' + df['Pick-Up'].astype(str),
        format='%Y-%m-%d %H:%M:%S',
        errors='coerce'
    )

    # Parse 'Appointment' column with explicit format
    df['Appointment Datetime'] = pd.to_datetime(
        df['Date'].astype(str) + ' ' + df['Appointment'].astype(str),
        format='%Y-%m-%d %H:%M:%S',
        errors='coerce'
    )

    # Clean malformed coordinate entries
    df['Pickup Latitude'] = df['Pickup Latitude'].astype(str).str.extract(r'(-?\d+\.\d+)')[0]
    df['Pickup Longitude'] = df['Pickup Longitude'].astype(str).str.extract(r'(-?\d+\.\d+)')[0]

    # Convert to numeric
    df['Pickup Latitude'] = pd.to_numeric(df['Pickup Latitude'], errors='coerce')
    df['Pickup Longitude'] = pd.to_numeric(df['Pickup Longitude'], errors='coerce')

    # Identify malformed rows
    malformed = df[df[['Pickup Datetime', 'Pickup Latitude', 'Pickup Longitude']].isna().any(axis=1)]

    # Drop malformed rows from main DataFrame
    df = df.dropna(subset=['Pickup Datetime', 'Pickup Latitude', 'Pickup Longitude'])
    
    # Drop malformed from main DataFrame
    cleaned_df = df.dropna(subset=['Pickup Datetime', 'Pickup Latitude', 'Pickup Longitude'])

    # Export both to Excel
    cleaned_df.to_excel("cleaned_manifest.xlsx", index=False)
    malformed[['Index', 'Date', 'Pick-Up', 'Pickup Datetime', 'Pickup Latitude', 'Pickup Longitude']].to_excel(
        "malformed_manifest.xlsx", index=False
    )

    return cleaned_df


# 2. K-means++ Clustering (geographic)
'''
Approach clustering of local service regions with K-means++ Clustering to group clients geographically. 
The number of clusters directly corresponds to the number of available vehicles.

Applies K-means++ to cluster clients based on their pickup coordinates.
	•	n_clusters = number of vehicles (e.g., 9)
	•	Each client is assigned a Cluster ID
	•	Each cluster is assumed to map to a dedicated vehicle region

This reduces routing complexity by keeping rides localized.
'''
def apply_clustering(df, n_clusters):
    '''
    input type:
        - df = subsetted dataframe from Step 1.
        - n_clusters = # of vehicles being deployed
    
    output type:
        - dataframe with new column to assign clients to their respective clusters
    '''
    coords = df[['Pickup Latitude', 'Pickup Longitude']] # Retrieve coords from the df
    kmeans = KMeans(n_clusters=n_clusters, init='k-means++', random_state=42) # apply K-means++ clustering algorithm
    df['Cluster'] = kmeans.fit_predict(coords) # append a column to the dataframe with clustering assignments

    return df # return dataframe

# 3. Group by pickup time (chaining logic)
'''
"Chaining" ensures that clients within the same cluster are also close in pickup time (default window = 30 min)
Sort clients first within their clusters.
Grouping clients by time groups within their respective clusters.
This helps enforce time constraints for efficient carpooling.

Sorts clients within each cluster by pickup time, then splits them into 30-minute windows.
	•	Ensures clients in a group are picked up close in time
	•	Adds a Time Group ID column
	•	Each (Cluster, Time Group) combo is a candidate carpool
'''
def assign_time_groups(df, time_threshold_minutes=30):
    df = df.sort_values('Pickup Datetime').copy()
    time_groups = []
    group_id = 1
    prev_time = df.iloc[0]['Pickup Datetime']
    time_groups.append(group_id)
    for i in range(1, len(df)):
        curr_time = df.iloc[i]['Pickup Datetime']

        if (curr_time - prev_time).total_seconds() / 60 <= time_threshold_minutes:
            time_groups.append(group_id)
        else:
            group_id += 1
            time_groups.append(group_id)
        prev_time = curr_time
    df['Time Group'] = time_groups
    return df

# 4. Filter by appointment feasibility (optional to those who have an appointment)
'''
This checks if the client's appointment feasibility by calculating the latest possible pickup time to still arrive ON-TIME.

Flags if the scheduled pickup is early enough to ensure this.

Checks whether each client can arrive on time for their appointment.
	•	Applies to clients with a valid Appointment Datetime
	•	Assumes:
	•	Max ride time = 25 mins
	•	Buffer = 10 mins before appointment
	•	Computes latest allowable pickup time and flags 'On Time?'

This helps you measure on-time performance later.

'''
def filter_with_optional_appointments(df, ride_time_minutes=25, buffer_minutes=10):
    df = df.copy()
    
    # Flag if appointment exists
    df['Has Appointment'] = ~df['Appointment Datetime'].isna()
    # Default everyone to on-time
    df['On Time?'] = True

    # For those with appointments, apply time window logic
    mask = df['Has Appointment'] # These are clients who do have an appointment
    # Calculates the latest they can be dropped off to still have 10-minute buffer before their appointment
    df.loc[mask, 'Latest Drop-off Time'] = df.loc[mask, 'Appointment Datetime'] - timedelta(minutes=buffer_minutes)

    # Calculates the earliest they need to be picked up to allow for the 25-minute max ride duration
    df.loc[mask, 'Earliest Pickup Needed'] = df.loc[mask, 'Latest Drop-off Time'] - timedelta(minutes=ride_time_minutes)

    # Flags whether their assigned pickup time would allow them to arrive on time given travel time and buffer
    df.loc[mask, 'On Time?'] = df.loc[mask, 'Pickup Datetime'] <= df.loc[mask, 'Earliest Pickup Needed']

    return df # return dataframe

# Initialize API client* COME BACK TO THIS LATER
gmaps = googlemaps.Client(key=os.getenv("GOOGLE_MAPS_API_KEY")) # enables sending request to Google Maps services

# Function to get travel times between all pickup locations in a group
'''
Sends API calls to Google to ESTIMATE travel time between any two clients in a group.

Assembles a time matrix that is used to validate: "Can all clients in this group be picked and dropped off within 'X' minutes?"

Checks feasibility of grouping.

'''
def get_travel_times(df_group, ride_time_limit=25):
    '''
    input type:
        - df_group: DataFrame containing a SINGLE time group of clients within a cluster
        - ride_time_limit: The maximum acceptable ride time (in min) for any client in a group
    '''
    # Convert given long/lat into Google compatible coords by extracting from the long/lat of each client row, convert them into a string, then store in list.
    coords = df_group[['Pickup Latitude', 'Pickup Longitude']].apply(
        lambda row: f"{row['Pickup Latitude']},{row['Pickup Longitude']}", axis=1).tolist()
    
    # Matrix that Jing was talking about: Each cell will eventually hold the travel time (min) between two clients.
    time_matrix = pd.DataFrame(index=coords, columns=coords)

    # Populate time matrix by querying Google Distance Matrix API
    # Loop through every origin-destination pair (including on itself)
    for i, origin in enumerate(coords):
        for j, dest in enumerate(coords):
            # Call Google API, if not already computed
            if pd.isna(time_matrix.loc[origin, dest]):
                try:
                    result = gmaps.distance_matrix(origins=[origin], destinations=[dest], mode='driving') # Google Distance Matrix API
                    duration = result['rows'][0]['elements'][0]['duration']['value'] / 60  # in minutes, Extract duration from the API response
                    time_matrix.loc[origin, dest] = duration # Store results in the time matrix
                    time_matrix.loc[dest, origin] = duration

                    time.sleep(1)  # Respect rate limits

                except: # Throw exception in case of error
                    time_matrix.loc[origin, dest] = None
                    time_matrix.loc[dest, origin] = None

    # Check feasibility of group
    max_time = time_matrix.astype(float).max().max() # Check max travel time in the group, convert all cells to floats, find max travel times between any two clients in the group
    # Return True/False and the matrix
    return max_time <= ride_time_limit, time_matrix


# Full pipeline, starting with 4 vehicles
'''
Combines all functions above into one comprehensive pipeline.

Loops through each cluster and each time group and filters through appointment feasibility.

Checks how many clients are in each (Cluster, Time Group). If it exceeds vehicle capacity:
	•	Sorts by Pickup Datetime
	•	Splits into subgroups of size ≤ vehicle capacity
	•	Adds a Subgroup column to track this partitioning

This ensures no trip violates seating limits.
'''


def carpool_pipeline(df, n_clusters=4, vehicle_capacities=None, default_capacity=4):
    # Step 1: Preprocessing
    df = preprocess_manifest(df)

    # Step 2: Everyone is eligible for carpool
    carpool_df = df.copy()

    # Step 3: Apply clustering and time grouping
    carpool_df = apply_clustering(carpool_df, n_clusters=n_clusters)

    results = []

    for cluster_id in carpool_df['Cluster'].unique():
        cluster_df = carpool_df[carpool_df['Cluster'] == cluster_id].copy()
        cluster_df = assign_time_groups(cluster_df)
        vehicle_capacity = (
            vehicle_capacities.get(cluster_id, default_capacity)
            if vehicle_capacities else default_capacity
        )

        for time_group_id in cluster_df['Time Group'].unique():
            tg_df = cluster_df[cluster_df['Time Group'] == time_group_id].copy()

            if len(tg_df) <= vehicle_capacity:
                # Group is small enough, proceed as-is
                tg_df = filter_with_optional_appointments(tg_df)
                tg_df['Subgroup'] = 0  # Optional: tag as first subgroup
                results.append(tg_df)
            else:
                # Too many clients – split into subgroups based on vehicle capacity
                subgroup_count = -(-len(tg_df) // vehicle_capacity)  # ceiling division
                tg_df = tg_df.sort_values("Pickup Datetime").reset_index(drop=True)
                tg_df['Subgroup'] = tg_df.index // vehicle_capacity

                for subgroup_id, subgroup_df in tg_df.groupby('Subgroup'):
                    subgroup_df = filter_with_optional_appointments(subgroup_df)
                    results.append(subgroup_df)

    # Step 4: Combine results
    final_df = pd.concat(results, ignore_index=True)

    return final_df

# UNIT TESTING SECTION
'''
Compares original vs. optimized trips:
	•	Original trips = one per client
	•	Optimized trips = one per unique (Cluster, Time Group, Subgroup)
	•	Outputs:
	•	Trip count reduction
	•	Trips saved
	•	Efficiency gain (%)

'''
def evaluate_carpool_efficiency(df_carpool):
    """
    Compares original trip count (1 per client) to optimized trips (1 per cluster-time group pair).
    """
    original_trips = len(df_carpool)
    if 'Cluster' in df_carpool.columns and 'Time Group' in df_carpool.columns:
        optimized_trips = df_carpool.groupby(['Cluster', 'Time Group']).ngroups
    else:
        raise ValueError("DataFrame must contain 'Cluster' and 'Time Group' columns.")

    trips_saved = original_trips - optimized_trips
    efficiency = (trips_saved / original_trips) * 100 if original_trips else 0

    print(f"Original Trip Count: {original_trips}")
    print(f"Optimized Trip Count: {optimized_trips}")
    print(f"Trips Saved: {trips_saved}")
    print(f"Efficiency Gain: {efficiency:.2f}%")


def calculate_on_time_performance(df):
    if 'On Time?' not in df.columns:
        raise ValueError("'On Time?' column is missing in the DataFrame.")

    total_with_appointments = df['Has Appointment'].sum()
    on_time_count = df[df['On Time?'] & df['Has Appointment']].shape[0]

    if total_with_appointments == 0:
        return 100.0  # Assume 100% if no appointments

    on_time_percentage = (on_time_count / total_with_appointments) * 100
    print(f"On-Time Performance: {on_time_percentage:.2f}% ({on_time_count} out of {total_with_appointments} clients with appointments)")
    return on_time_percentage



#==============================================================================================================================#
# Example usage:
df = pd.read_excel('Daily Manifest KST 2025.xlsx')
# print(len(df))
# print(df)

original_trips = len(df)
vehicle_capacities = {
    0: 4,
    1: 4,
    2: 4,
    3: 4,
    4: 4,
    5: 4,
    6: 4,
    7: 4,
    8: 4,  # adjust as needed if different clusters have different capacities
}

# === STEP 3: Run Carpool Optimization ===
final_df = carpool_pipeline(df, n_clusters=9, vehicle_capacities=vehicle_capacities)

# === PATCH: Assign Vehicle ID manually ===
final_df['Vehicle ID'] = final_df['Cluster']

# === STEP 4: Evaluate Efficiency ===
evaluate_carpool_efficiency(final_df)

# === STEP 5: Export Results to Excel ===
export_columns = [
    'Client Name', 'Pickup Datetime', 'Appointment Datetime',
    'Cluster', 'Time Group', 'Subgroup', 'Vehicle ID', 'On Time?'
]
final_df[export_columns].to_excel("carpool_final_output.xlsx", index=False)
print("Export complete: carpool_final_output.xlsx")
calculate_on_time_performance(final_df)


# === Simplified Group-Level ETA Test Function ===
def estimate_eta_for_single_group(df_group, gmaps_client, ride_duration_minutes=25):
    df_group = df_group.sort_values('Pickup Datetime').reset_index(drop=True)

    # Extract pickup coordinates
    coords = df_group[['Pickup Latitude', 'Pickup Longitude']].apply(
        lambda row: f"{row['Pickup Latitude']},{row['Pickup Longitude']}", axis=1
    ).tolist()

    # Compute cumulative travel times between consecutive pickups
    cumulative_minutes = [0]
    for i in range(1, len(coords)):
        origin = coords[i - 1]
        dest = coords[i]
        try:
            result = gmaps_client.distance_matrix(origins=[origin], destinations=[dest], mode='driving')
            duration = result['rows'][0]['elements'][0]['duration']['value'] / 60  # convert to minutes
        except Exception as e:
            print(f"Google API error between {origin} -> {dest}: {e}")
            duration = 0  # fallback if error
        cumulative_minutes.append(cumulative_minutes[-1] + duration)
        time.sleep(1)  # pause to respect API rate limits

    # Set estimated pickup/dropoff times
    ride_start_time = df_group.iloc[0]['Pickup Datetime']
    df_group['Estimated Pickup Time'] = [ride_start_time + timedelta(minutes=m) for m in cumulative_minutes]
    df_group['Estimated Dropoff Time'] = df_group['Estimated Pickup Time'] + timedelta(minutes=ride_duration_minutes)

    return df_group

# === Example Test Driver Code ===
if __name__ == '__main__':
    gmaps = googlemaps.Client(key=os.getenv("GOOGLE_MAPS_API_KEY"))

    # Load data
    df = pd.read_excel("Daily Manifest KST 2025.xlsx")
    final_df = carpool_pipeline(df, n_clusters=9, vehicle_capacities={i: 4 for i in range(9)})

    # Select a single group to test ETA estimation (adjust values below as needed)
    cluster_id = 0
    time_group_id = 1
    subgroup_id = 0

    test_group = final_df[
        (final_df['Cluster'] == cluster_id) &
        (final_df['Time Group'] == time_group_id) &
        (final_df['Subgroup'] == subgroup_id)
    ].copy()

    # Estimate ETAs for selected group
    test_group_with_eta = estimate_eta_for_single_group(test_group, gmaps)

    # View and export result
    print(test_group_with_eta[['Client Name', 'Pickup Datetime', 'Estimated Pickup Time', 'Estimated Dropoff Time']])
    test_group_with_eta.to_excel("single_group_eta_test.xlsx", index=False)
