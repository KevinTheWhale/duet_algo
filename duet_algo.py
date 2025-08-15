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
import math

# ------------------ Config ------------------
MAX_EXACT_INTERLEAVE_SIZE = 6     # if subgroup is bigger, fall back to simple sequence
DEFAULT_TIME_WINDOW_MIN = 30       # chaining time window
APPT_BUFFER_MINUTES = 10           # latest arrival is Appointment - buffer
MAX_RIDE_MINUTES = 25              # used as "on-time" proxy for riders without appointments
load_dotenv()
gmaps = googlemaps.Client(key=os.getenv("GOOGLE_MAPS_API_KEY"))

# ------------------ Preprocess ------------------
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

    # Combine Date + times
    df['Pickup Datetime'] = pd.to_datetime(
        df['Date'].astype(str) + ' ' + df['Pick-Up'].astype(str),
        format='%Y-%m-%d %H:%M:%S',
        errors='coerce'
    )
    df['Appointment Datetime'] = pd.to_datetime(
        df['Date'].astype(str) + ' ' + df['Appointment'].astype(str),
        format='%Y-%m-%d %H:%M:%S',
        errors='coerce'
    )

    # ---- NEW: robust lat/lon cleaning for both pickup & dropoff ----
    def _extract_float(series):
        # pull first decimal number (handles strings like "37.123 N", "lat: 37.123", etc.)
        s = series.astype(str).str.extract(r'(-?\d+(?:\.\d+)?)')[0]
        return pd.to_numeric(s, errors='coerce')

    df['Pickup Latitude']  = _extract_float(df['Pickup Latitude'])
    df['Pickup Longitude'] = _extract_float(df['Pickup Longitude'])

    # Your sheet uses 'Dropoff Latitude/Longitude'
    if 'Dropoff Latitude' in df.columns and 'Dropoff Longitude' in df.columns:
        df['Dropoff Latitude']  = _extract_float(df['Dropoff Latitude'])
        df['Dropoff Longitude'] = _extract_float(df['Dropoff Longitude'])
    else:
        # If your sheet had older names (e.g., "Drop-off Latitude"), map them:
        for old, new in [
            ('Drop-off Latitude',  'Dropoff Latitude'),
            ('Drop-off Longitude', 'Dropoff Longitude')
        ]:
            if old in df.columns and new not in df.columns:
                df[new] = _extract_float(df[old])

    # Drop rows missing any required fields
    required = ['Pickup Datetime', 'Pickup Latitude', 'Pickup Longitude',
                'Dropoff Latitude', 'Dropoff Longitude']
    malformed = df[df[required].isna().any(axis=1)].copy()
    cleaned_df = df.dropna(subset=required).copy()

    # (Optional) keep a quick log
    if not malformed.empty:
        print(f"Dropping {len(malformed)} rows due to missing/invalid time/coords.")

    return cleaned_df

# HELPER FUNCTIONS FOR LAT/LON / coordinates
def _is_valid_coord(lat, lon) -> bool:
    try:
        lat = float(lat); lon = float(lon)
        return -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0
    except Exception:
        return False

def _coord_str_if_valid(lat, lon):
    if _is_valid_coord(lat, lon):
        return f"{lat},{lon}"
    return None


def validate_and_fix_coordinates(df, lat_cols, lon_cols, default_lat=None, default_lon=None):
    """
    Validates latitude and longitude columns in a DataFrame.
    Fixes missing minus signs for longitude if operating in the Western Hemisphere.
    Optionally fills with defaults if invalid.

    Args:
        df (pd.DataFrame): Input dataframe.
        lat_cols (list): List of latitude column names.
        lon_cols (list): List of longitude column names.
        default_lat (float, optional): Default latitude if invalid.
        default_lon (float, optional): Default longitude if invalid.

    Returns:
        pd.DataFrame: Cleaned dataframe.
    """
    for lat_col, lon_col in zip(lat_cols, lon_cols):
        for idx, (lat, lon) in df[[lat_col, lon_col]].iterrows():

            # Convert to float if possible
            try:
                lat = float(str(lat).strip()) if pd.notnull(lat) else None
            except:
                lat = None
            try:
                lon = float(str(lon).strip()) if pd.notnull(lon) else None
            except:
                lon = None

            # If longitude is positive but we're in Western Hemisphere, flip sign
            if lon is not None and lon > 0:
                lon = -abs(lon)

            # Validate ranges
            if lat is None or not (-90 <= lat <= 90):
                lat = default_lat
            if lon is None or not (-180 <= lon <= 180):
                lon = default_lon

            # Save back to dataframe
            df.at[idx, lat_col] = lat
            df.at[idx, lon_col] = lon

    return df

# ------------------ Clustering & Time Grouping ------------------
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
    df = df.copy()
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
def assign_time_groups(df: pd.DataFrame, time_threshold_minutes: int = DEFAULT_TIME_WINDOW_MIN) -> pd.DataFrame:
    df = df.sort_values('Pickup Datetime').copy()
    time_groups, group_id = [1], 1
    prev_time = df.iloc[0]['Pickup Datetime']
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
def filter_with_optional_appointments(df: pd.DataFrame, ride_time_minutes: int = MAX_RIDE_MINUTES,
                                      buffer_minutes: int = APPT_BUFFER_MINUTES) -> pd.DataFrame:
    """
    Adds appointment feasibility columns (for reporting/visibility).
    """
    df = df.copy()
    df['Has Appointment'] = ~df['Appointment Datetime'].isna()
    df['On Time?'] = True

    mask = df['Has Appointment']
    df.loc[mask, 'Latest Drop-off Time'] = df.loc[mask, 'Appointment Datetime'] - timedelta(minutes=buffer_minutes)
    df.loc[mask, 'Earliest Pickup Needed'] = df.loc[mask, 'Latest Drop-off Time'] - timedelta(minutes=ride_time_minutes)
    df.loc[mask, 'On Time?'] = df.loc[mask, 'Pickup Datetime'] <= df.loc[mask, 'Earliest Pickup Needed']
    return df

# ------------------ Distance Matrix Helpers ------------------
def _coords_str(lat, lon) -> str:
    return f"{lat},{lon}"

def _build_time_matrix(locations, gmaps_client):
    """
    Build origin x destination time matrix (seconds) in one Distance Matrix call.
    locations: list of "lat,lon"
    Returns: dict[(i,j)] -> seconds
    """
    res = gmaps_client.distance_matrix(
        origins=locations,
        destinations=locations,
        mode='driving'
    )
    matrix = {}
    for i, row in enumerate(res['rows']):
        for j, elem in enumerate(row['elements']):
            if elem.get('status') == 'OK':
                matrix[(i, j)] = elem['duration']['value']
            else:
                matrix[(i, j)] = float('inf')
    return matrix

# ------------------ Interleaving: Feasible Sequences ------------------
def _enumerate_feasible_sequences(num_riders: int, capacity: int):
    """
    Enumerate all pickup/dropoff sequences that obey:
      - precedence (pickup r before drop r)
      - vehicle capacity at all times
    Nodes: ('P', r) or ('D', r)
    """
    riders = list(range(num_riders))
    pickups_remaining = set(riders)
    delivered = set()
    onboard = set()
    seq = []
    feasible_sequences = []

    def dfs():
        if len(delivered) == num_riders:
            feasible_sequences.append(seq.copy())
            return

        # Try pickups
        for r in list(pickups_remaining):
            if len(onboard) < capacity:
                pickups_remaining.remove(r)
                onboard.add(r)
                seq.append(('P', r))
                dfs()
                seq.pop()
                onboard.remove(r)
                pickups_remaining.add(r)

        # Then try dropoffs
        for r in list(onboard):
            if r not in delivered:
                delivered.add(r)
                seq.append(('D', r))
                onboard.remove(r)
                dfs()
                onboard.add(r)
                seq.pop()
                delivered.remove(r)

    dfs()
    return feasible_sequences

# ------------------ Interleaving: Scoring (Appointment + No-Appt protection) ------------------
def _score_sequence_and_timestamps(
    seq,
    start_loc_idx,
    pickup_loc_idx,
    drop_loc_idx,
    time_matrix,
    departure_time,
    # === ADDED: Appointment constraint ===
    appt_latest_by_rider=None,    # dict[rider] -> latest allowable DROP-OFF time (datetime) if has appointment; else None
    # === ADDED: No-appointment rider protection (max onboard time) ===
    max_onboard_seconds=None      # if provided, enforce onboard duration <= cap for riders without appointments
):
    """
    Score a feasible sequence by total drive time; produce per-rider pickup/drop ETAs.
    Enforce:
      - If rider has appointment → drop ETA <= Appointment - buffer
      - If rider doesn't → onboard time <= MAX_RIDE_MINUTES (soft fairness cap made hard)
    """
    curr_loc = start_loc_idx
    t_cum = 0
    rider_pick_times = {}
    rider_drop_times = {}
    itinerary = []
    step = 1

    for action, r in seq:
        next_loc = pickup_loc_idx[r] if action == 'P' else drop_loc_idx[r]
        leg_sec = time_matrix[(curr_loc, next_loc)]
        if math.isinf(leg_sec):
            return float('inf'), {}, {}, []
        t_cum += leg_sec
        eta = pd.to_datetime(departure_time) + pd.to_timedelta(t_cum, unit='s')

        if action == 'P':
            rider_pick_times[r] = eta
            itinerary.append({"Step": step, "Action": "Pickup", "Rider": r, "ETA": eta})
        else:
            rider_drop_times[r] = eta
            itinerary.append({"Step": step, "Action": "Drop-off", "Rider": r, "ETA": eta})

            # === ADDED: Appointment hard constraint ===
            if appt_latest_by_rider is not None:
                latest_ok = appt_latest_by_rider.get(r)
                if latest_ok is not None and eta > latest_ok:
                    return float('inf'), {}, {}, []

            # === ADDED: No-appointment max onboard constraint ===
            if max_onboard_seconds is not None:
                pick_eta = rider_pick_times.get(r)
                if pick_eta is not None:
                    onboard_sec = (eta - pick_eta).total_seconds()
                    # Only enforce when rider has NO appointment constraint
                    if (appt_latest_by_rider is None) or (appt_latest_by_rider.get(r) is None):
                        if onboard_sec > max_onboard_seconds:
                            return float('inf'), {}, {}, []

        curr_loc = next_loc
        step += 1

    return t_cum, rider_pick_times, rider_drop_times, itinerary
# ------------------ Group Route Optimization (Interleaving) ------------------
def optimize_route_for_group_with_interleaving(df_group: pd.DataFrame,
                                               gmaps_client,
                                               capacity: int,
                                               buffer_minutes: int = APPT_BUFFER_MINUTES,
                                               max_ride_minutes: int = MAX_RIDE_MINUTES):
    """
    For a single (Cluster, Time Group, Subgroup):
      - Builds pickup-and-delivery optimization with appointment hard constraints and no-appt onboard cap
      - If subgroup size <= MAX_EXACT_INTERLEAVE_SIZE → exact enumeration; else simple P..P D..D fallback
      - Returns:
          out_df,
          itinerary_df,
          capacity_ok (bool),
          max_onboard_seen (float minutes)
    """
    tg = df_group.reset_index(drop=False).rename(columns={"index": "_orig_idx"}).copy()
    tg = tg.sort_values('Pickup Datetime')
    tg['_rider_id'] = range(len(tg))
    n = len(tg)
    if n == 0:
        # empty group — return passthrough plus trivial diagnostics
        return df_group.copy(), pd.DataFrame(), True, 0.0

    # --- capacity sanity (should already be enforced by your pipeline split) ---
    capacity_ok = n <= capacity

    # Build locations
    pickup_locs = [ _coords_str(r['Pickup Latitude'], r['Pickup Longitude']) for _, r in tg.iterrows() ]
    drop_locs   = [ _coords_str(r['Dropoff Latitude'], r['Dropoff Longitude']) for _, r in tg.iterrows() ]
    locations = pickup_locs + drop_locs

    # Indices
    pickup_idx = {r: r for r in range(n)}
    drop_idx   = {r: r + n for r in range(n)}
    start_loc_idx = pickup_idx[0]  # start at earliest pickup location

    # Time matrix
    time_matrix = _build_time_matrix(locations, gmaps_client)

    # Feasible sequences
    if n <= MAX_EXACT_INTERLEAVE_SIZE:
        feasible = _enumerate_feasible_sequences(num_riders=n, capacity=capacity)
        if not feasible:
            feasible = [[('P', r) for r in range(n)] + [('D', r) for r in range(n)]]
    else:
        feasible = [[('P', r) for r in range(n)] + [('D', r) for r in range(n)]]

    # Departure time
    departure_time = tg.iloc[0]['Pickup Datetime']

    # Appointment latest times (Appointment - buffer) if present
    appt_latest_by_rider = {}
    if 'Appointment Datetime' in tg.columns:
        for _, row in tg.iterrows():
            r = int(row['_rider_id'])
            appt = row.get('Appointment Datetime')
            appt_latest_by_rider[r] = (appt - pd.to_timedelta(buffer_minutes, unit='m')) if pd.notna(appt) else None
    else:
        appt_latest_by_rider = {int(row['_rider_id']): None for _, row in tg.iterrows()}

    max_onboard_seconds_cap = max_ride_minutes * 60

    # Choose best sequence under constraints
    best_seq, best_score = None, float('inf')
    best_pick, best_drop, best_itin = {}, {}, []

    for seq in feasible:
        total_sec, p_times, d_times, itin = _score_sequence_and_timestamps(
            seq=seq,
            start_loc_idx=start_loc_idx,
            pickup_loc_idx=pickup_idx,
            drop_loc_idx=drop_idx,
            time_matrix=time_matrix,
            departure_time=departure_time,
            appt_latest_by_rider=appt_latest_by_rider,
            max_onboard_seconds=max_onboard_seconds_cap
        )
        if total_sec < best_score:
            best_seq, best_score = seq, total_sec
            best_pick, best_drop, best_itin = p_times, d_times, itin

    # If nothing feasible under constraints (very rare), fall back to simple order without violating capacity
    if best_seq is None or math.isinf(best_score):
        fallback = [('P', r) for r in range(n)] + [('D', r) for r in range(n)]
        total_sec, p_times, d_times, itin = _score_sequence_and_timestamps(
            seq=fallback,
            start_loc_idx=start_loc_idx,
            pickup_loc_idx=pickup_idx,
            drop_loc_idx=drop_idx,
            time_matrix=time_matrix,
            departure_time=departure_time,
            appt_latest_by_rider=appt_latest_by_rider,
            max_onboard_seconds=max_onboard_seconds_cap
        )
        # Even the fallback could be infeasible; if so, just write nothing for ETAs.
        if math.isinf(total_sec):
            out = df_group.copy()
            out['Estimated Pickup Time'] = pd.NaT
            out['Estimated Dropoff Time'] = pd.NaT
            out['Pickup Order'] = pd.NA
            out['Dropoff Order'] = pd.NA
            itinerary_df = pd.DataFrame(best_itin)
            return out, itinerary_df, capacity_ok, 0.0
        best_pick, best_drop, best_itin = p_times, d_times, itin

    # Write results back
    out = df_group.copy()
    for _, row in tg.iterrows():
        r, oi = row['_rider_id'], row['_orig_idx']
        if r in best_pick:
            out.loc[oi, 'Estimated Pickup Time'] = best_pick[r]
        if r in best_drop:
            out.loc[oi, 'Estimated Dropoff Time'] = best_drop[r]

    # Orders
    out['Pickup Order']  = out['Estimated Pickup Time'].rank(method='first').astype(int)
    out['Dropoff Order'] = out['Estimated Dropoff Time'].rank(method='first').astype(int)

    # Post-route on-time visibility (already respected during scoring)
    if 'Appointment Datetime' in out.columns:
        latest_ok = out['Appointment Datetime'] - pd.to_timedelta(buffer_minutes, unit='m')
        out['On Time?'] = (out['Appointment Datetime'].isna()) | (out['Estimated Dropoff Time'] <= latest_ok)

    # Itinerary (human-readable)
    rider_to_name = {int(row['_rider_id']): row['Client Name'] for _, row in tg.iterrows()}
    itin_rows = [
        {"Step": r["Step"], "Action": r["Action"], "Client Name": rider_to_name[int(r["Rider"])], "ETA": r["ETA"]}
        for r in best_itin
    ]
    itinerary_df = pd.DataFrame(itin_rows).sort_values('Step').reset_index(drop=True)

    # --- compute diagnostics: max onboard observed (minutes) ---
    max_onboard_seen = 0.0
    for r in best_pick:
        if r in best_drop:
            onboard_min = (best_drop[r] - best_pick[r]).total_seconds() / 60.0
            if onboard_min > max_onboard_seen:
                max_onboard_seen = onboard_min

    return out, itinerary_df, capacity_ok, max_onboard_seen

# ------------------ Pipeline: capacity split + grouping ------------------
def carpool_pipeline(df: pd.DataFrame, n_clusters: int = 4, vehicle_capacities: dict | None = None,
                     default_capacity: int = 4) -> pd.DataFrame:
    """
    Preprocess → Cluster → Time group → Split into subgroups by capacity → annotate appointment feasibility columns.
    """
    df = preprocess_manifest(df)
    df = validate_and_fix_coordinates(
        df,
        lat_cols=["Pickup Latitude", "Dropoff Latitude"],
        lon_cols=["Pickup Longitude", "Dropoff Longitude"],
        # set defaults if you prefer to coerce obviously-bad coords instead of dropping earlier
        default_lat=None,     # or a sensible fallback like 37.0
        default_lon=None      # or a sensible fallback like -121.9
    ) # Cleaning failsafe for coordinates
    carpool_df = apply_clustering(df.copy(), n_clusters=n_clusters)

    results = []
    for cluster_id in carpool_df['Cluster'].unique():
        cluster_df = carpool_df[carpool_df['Cluster'] == cluster_id].copy()
        cluster_df = assign_time_groups(cluster_df)
        vehicle_capacity = (vehicle_capacities.get(cluster_id, default_capacity)
                            if vehicle_capacities else default_capacity)

        for time_group_id in cluster_df['Time Group'].unique():
            tg_df = cluster_df[cluster_df['Time Group'] == time_group_id].copy()

            if len(tg_df) <= vehicle_capacity:
                tg_df = filter_with_optional_appointments(tg_df)
                tg_df['Subgroup'] = 0
                results.append(tg_df)
            else:
                tg_df = tg_df.sort_values("Pickup Datetime").reset_index(drop=True)
                tg_df['Subgroup'] = tg_df.index // vehicle_capacity
                for _, subgroup_df in tg_df.groupby('Subgroup'):
                    subgroup_df = filter_with_optional_appointments(subgroup_df)
                    results.append(subgroup_df)

    final_df = pd.concat(results, ignore_index=True)
    return final_df

# ------------------ Metrics (Direct travel, onboard, excess) ------------------
def estimate_direct_travel_time(df_group: pd.DataFrame, gmaps_client) -> pd.DataFrame:
    direct = []
    for _, row in df_group.iterrows():
        origin = f"{row['Pickup Latitude']},{row['Pickup Longitude']}"
        dest   = f"{row['Dropoff Latitude']},{row['Dropoff Longitude']}"
        try:
            res = gmaps_client.distance_matrix(origins=[origin], destinations=[dest], mode='driving')
            duration_min = res['rows'][0]['elements'][0]['duration']['value'] / 60.0
        except Exception as e:
            print(f"API error for {origin} -> {dest}: {e}")
            duration_min = None
        direct.append(duration_min)
        time.sleep(1)  # rate-limit
    out = df_group.copy()
    out['Direct Travel Time (min)'] = direct
    return out

def compute_onboard_and_excess_time(df_group: pd.DataFrame) -> pd.DataFrame:
    out = df_group.copy()
    out['Onboard Time (min)'] = (
        out['Estimated Dropoff Time'] - out['Estimated Pickup Time']
    ).dt.total_seconds() / 60
    out['Excess Ride Time (min)'] = out['Onboard Time (min)'] - out['Direct Travel Time (min)']
    return out

# ------------------ Efficiency quick check ------------------
def evaluate_carpool_efficiency(df_carpool: pd.DataFrame):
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

def calculate_on_time_performance(df: pd.DataFrame):
    if 'On Time?' not in df.columns:
        raise ValueError("'On Time?' column is missing in the DataFrame.")
    total_with_appt = df['Has Appointment'].sum() if 'Has Appointment' in df.columns else 0
    on_time_count = df[df.get('On Time?', False) & df.get('Has Appointment', False)].shape[0]
    if total_with_appt == 0:
        print("On-Time Performance: 100.00% (0 with appointments)")
        return 100.0
    pct = (on_time_count / total_with_appt) * 100.0
    print(f"On-Time Performance: {pct:.2f}% ({on_time_count} out of {total_with_appt} clients with appointments)")
    return pct

# ------------------ Build full schedule across all groups ------------------
def build_full_schedule(final_df: pd.DataFrame,
                        gmaps_client,
                        vehicle_capacities: dict,
                        buffer_minutes: int = APPT_BUFFER_MINUTES,
                        max_ride_minutes: int = MAX_RIDE_MINUTES):
    """
    Runs interleaving optimization for every (Cluster, Time Group, Subgroup).
    Returns:
      - full_out: per‑client schedule with Estimated Pickup/Dropoff, orders, etc.
      - trip_summary: one row per subgroup with capacity checks and counts.
    """
    full_out = []
    trip_rows = []

    # Ensure a Vehicle ID (simple mapping for now; can substitute a real fleet map later)
    base = final_df.copy()
    if 'Vehicle ID' not in base.columns:
        base['Vehicle ID'] = base['Cluster']

    group_keys = ['Cluster', 'Time Group', 'Subgroup']
    for (c, t, s), grp in base.groupby(group_keys, sort=True):
        capacity = vehicle_capacities.get(c, max(vehicle_capacities.values() or [4]))  # fallback
        # Optimize with constraints
        optimized, itin_df, capacity_ok, max_onboard_seen = optimize_route_for_group_with_interleaving(
            grp, gmaps_client, capacity, buffer_minutes=buffer_minutes, max_ride_minutes=max_ride_minutes
        )

        # Optional: add per‑rider direct travel + onboard/excess metrics
        optimized = estimate_direct_travel_time(optimized, gmaps_client)
        optimized = compute_onboard_and_excess_time(optimized)

        optimized['Vehicle ID'] = optimized['Vehicle ID'] if 'Vehicle ID' in optimized.columns else c
        optimized['Route Key'] = f"C{c}_T{t}_S{s}"

        full_out.append(optimized)

        trip_rows.append({
            "Route Key": f"C{c}_T{t}_S{s}",
            "Cluster": c,
            "Time Group": t,
            "Subgroup": s,
            "Vehicle ID": optimized['Vehicle ID'].iloc[0] if 'Vehicle ID' in optimized.columns and len(optimized) else c,
            "Capacity Limit": capacity,
            "Riders in Trip": len(optimized),
            "Max Onboard Observed": max_onboard_seen,
            "Capacity OK?": bool(capacity_ok),
            "Has Appt Riders": int(optimized['Has Appointment'].sum() if 'Has Appointment' in optimized.columns else 0),
            "Appt On-Time % (est.)": float(
                (optimized.loc[optimized['Has Appointment'], 'On Time?'].mean() * 100.0)
            ) if 'On Time?' in optimized.columns and 'Has Appointment' in optimized.columns and optimized['Has Appointment'].any()
            else None
        })

    full_out_df = pd.concat(full_out, ignore_index=True) if full_out else pd.DataFrame()
    trip_summary_df = pd.DataFrame(trip_rows).sort_values(['Cluster', 'Time Group', 'Subgroup']).reset_index(drop=True)
    return full_out_df, trip_summary_df

# ------------------ Demo / Driver ------------------
if __name__ == '__main__':
    # Load data
    df = pd.read_excel("Daily Manifest KST 2025.xlsx")

    # Build base groups with capacity split
    vehicle_capacities = {i: 4 for i in range(9)}   # dynamic per cluster; edit as needed
    final_df = carpool_pipeline(df, n_clusters=9, vehicle_capacities=vehicle_capacities)

    # Simple 1:1 Vehicle ID (Cluster) — you can replace with a real fleet assignment later
    final_df['Vehicle ID'] = final_df['Cluster']

    # Quick summaries
    evaluate_carpool_efficiency(final_df)
    calculate_on_time_performance(final_df)

    # -------- Single‑group demo (kept) --------
    cluster_id   = 0
    time_group_id = 1
    subgroup_id   = 0

    demo_group = final_df[
        (final_df['Cluster'] == cluster_id) &
        (final_df['Time Group'] == time_group_id) &
        (final_df['Subgroup'] == subgroup_id)
    ].copy()

    capacity_demo = vehicle_capacities.get(cluster_id, 4)
    demo_group, demo_itinerary, capacity_ok, max_onboard_seen = optimize_route_for_group_with_interleaving(
        demo_group, gmaps_client=gmaps, capacity=capacity_demo,
        buffer_minutes=APPT_BUFFER_MINUTES, max_ride_minutes=MAX_RIDE_MINUTES
    )
    demo_group = estimate_direct_travel_time(demo_group, gmaps)
    demo_group = compute_onboard_and_excess_time(demo_group)

    demo_cols = [
        'Client Name',
        'Pickup Address Full', 'Dropoff Address Full',
        'Pickup Datetime', 'Appointment Datetime',
        'Estimated Pickup Time', 'Estimated Dropoff Time',
        'Pickup Order', 'Dropoff Order',
        'Direct Travel Time (min)', 'Onboard Time (min)', 'Excess Ride Time (min)',
        'Cluster', 'Time Group', 'Subgroup', 'Vehicle ID'
    ]
    demo_available = [c for c in demo_cols if c in demo_group.columns]
    demo_group[demo_available].to_excel("single_group_eta_metrics.xlsx", index=False)
    demo_itinerary.to_excel("single_group_itinerary.xlsx", index=False)

    # -------- Full schedule across all groups --------
    full_schedule, trip_summary = build_full_schedule(
        final_df, gmaps_client=gmaps, vehicle_capacities=vehicle_capacities,
        buffer_minutes=APPT_BUFFER_MINUTES, max_ride_minutes=MAX_RIDE_MINUTES
    )

    # Minimal, clean export for the full dataset
    full_cols = [
        'Client Name',
        'Pickup Address Full', 'Dropoff Address Full',
        'Pickup Datetime', 'Appointment Datetime',
        'Estimated Pickup Time', 'Estimated Dropoff Time',
        'Pickup Order', 'Dropoff Order',
        'Direct Travel Time (min)', 'Onboard Time (min)', 'Excess Ride Time (min)',
        'Cluster', 'Time Group', 'Subgroup', 'Vehicle ID', 'Route Key',
        'Has Appointment', 'On Time?'
    ]
    full_available = [c for c in full_cols if c in full_schedule.columns]

    with pd.ExcelWriter("full_schedule.xlsx", engine="openpyxl") as xw:
        full_schedule[full_available].to_excel(xw, sheet_name="Schedule", index=False)
        trip_summary.to_excel(xw, sheet_name="Trip Summary", index=False)

    print("Exports complete:")
    print(" - single_group_eta_metrics.xlsx")
    print(" - single_group_itinerary.xlsx")
    print(" - full_schedule.xlsx  (Schedule + Trip Summary sheets)")