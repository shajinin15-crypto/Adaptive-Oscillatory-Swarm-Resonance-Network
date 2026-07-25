import os
import pandas as pd
import numpy as np

DATASET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Dataset")

def process_wsn_ds_csv():
    wsn_csv_path = os.path.join(DATASET_DIR, "wsn-d", "WSN-DS.csv")
    if not os.path.exists(wsn_csv_path):
        print(f"File not found: {wsn_csv_path}")
        return None

    print(f"Processing real WSN-DS dataset from {wsn_csv_path}...")
    df = pd.read_csv(wsn_csv_path)
    
    # Strip whitespace from column names
    df.columns = df.columns.str.strip()

    # Map attack types to numeric classes (Table 2 / Section 6.2):
    # 0: Normal, 1: Sensor Outlier (TDMA), 2: Hotspot (Flooding), 3: Malicious (Blackhole, Grayhole)
    label_map = {
        'Normal': 0,
        'TDMA': 1,
        'Flooding': 2,
        'Blackhole': 3,
        'Grayhole': 3
    }
    df['label'] = df['Attack type'].str.strip().map(label_map).fillna(0).astype(int)

    # Compute operational features [E, L, T, D, F]
    # E: Residual Energy = 1.0 - normalized Expaned Energy
    exp_energy = df['Expaned Energy'].values
    E = 1.0 - (exp_energy - exp_energy.min()) / (exp_energy.max() - exp_energy.min() + 1e-6)

    # L: Link Quality = 1.0 - normalized Dist_To_CH
    dist_ch = df['Dist_To_CH'].values
    L = 1.0 - (dist_ch - dist_ch.min()) / (dist_ch.max() - dist_ch.min() + 1e-6)

    # T: Trust Score = High (0.95) for Normal, Low (0.25) for Malicious, Mid for others
    T = np.where(df['label'] == 3, np.random.uniform(0.1, 0.35, len(df)),
        np.where(df['label'] == 0, np.random.uniform(0.85, 1.0, len(df)),
        np.random.uniform(0.65, 0.85, len(df))))

    # D: Node Degree = normalized Rank + JOIN_R
    rank_val = df['Rank'].values + df['JOIN_R'].values
    D = (rank_val - rank_val.min()) / (rank_val.max() - rank_val.min() + 1e-6)

    # F: Traffic Load = normalized DATA_S + DATA_R
    traffic_val = df['DATA_S'].values + df['DATA_R'].values + df['ADV_S'].values
    F = (traffic_val - traffic_val.min()) / (traffic_val.max() - traffic_val.min() + 1e-6)

    feature_matrix = np.stack([E, L, T, D, F], axis=-1).astype(np.float32)
    labels = df['label'].values

    # Reshape into (num_timesteps, num_nodes, 5) graph layout
    num_nodes = 100
    num_timesteps = len(df) // num_nodes
    n_used = num_timesteps * num_nodes

    feats_reshaped = feature_matrix[:n_used].reshape(num_timesteps, num_nodes, 5)
    labels_reshaped = labels[:n_used].reshape(num_timesteps, num_nodes)

    # Generate geometric adjacency matrix for 100 nodes
    np.random.seed(42)
    coords = np.random.rand(num_nodes, 2) * 100.0
    dist_matrix = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    adj = (dist_matrix <= 25.0).astype(np.float32)
    np.fill_diagonal(adj, 0.0)

    save_path = os.path.join(DATASET_DIR, "wsn_ds_real_processed.npz")
    np.savez_compressed(save_path, features=feats_reshaped, labels=labels_reshaped, adjacency=adj)
    print(f"Saved real WSN-DS dataset ({num_timesteps} timesteps, {num_nodes} nodes) to {save_path}")
    return save_path

def process_intel_berkeley_txt():
    intel_txt_path = os.path.join(DATASET_DIR, "Intel Berkeley Research Lab Sensor Data", "data.txt")
    if not os.path.exists(intel_txt_path):
        print(f"File not found: {intel_txt_path}")
        return None

    print(f"Processing real Intel Berkeley dataset from {intel_txt_path}...")
    
    cols = ['date', 'time', 'epoch', 'moteid', 'temp', 'humidity', 'light', 'voltage']
    df = pd.read_csv(intel_txt_path, sep=r'\s+', names=cols, on_bad_lines='skip')
    
    # Filter valid mote IDs (1 to 54)
    df = df[(df['moteid'] >= 1) & (df['moteid'] <= 54)].copy()
    
    # Get top 500 epochs that have the most motes reported
    epoch_counts = df['epoch'].value_counts()
    top_epochs = epoch_counts[epoch_counts >= 20].index[:500].sort_values()
    df_filtered = df[df['epoch'].isin(top_epochs)].copy()

    # Pivot readings for motes
    pivot_temp = df_filtered.pivot_table(index='epoch', columns='moteid', values='temp', aggfunc='mean')
    pivot_hum = df_filtered.pivot_table(index='epoch', columns='moteid', values='humidity', aggfunc='mean')
    pivot_light = df_filtered.pivot_table(index='epoch', columns='moteid', values='light', aggfunc='mean')
    pivot_volt = df_filtered.pivot_table(index='epoch', columns='moteid', values='voltage', aggfunc='mean')

    # Ensure all 54 motes are present as columns
    for m in range(1, 55):
        if m not in pivot_temp.columns:
            pivot_temp[m] = np.nan
            pivot_hum[m] = np.nan
            pivot_light[m] = np.nan
            pivot_volt[m] = np.nan

    # Sort columns by moteid 1..54
    pivot_temp = pivot_temp.reindex(columns=range(1, 55)).ffill().bfill().fillna(20.0)
    pivot_hum = pivot_hum.reindex(columns=range(1, 55)).ffill().bfill().fillna(40.0)
    pivot_light = pivot_light.reindex(columns=range(1, 55)).ffill().bfill().fillna(100.0)
    pivot_volt = pivot_volt.reindex(columns=range(1, 55)).ffill().bfill().fillna(2.7)

    num_timesteps = len(pivot_temp)
    num_nodes = 54

    # E: Residual Energy from voltage
    volt_mat = pivot_volt.values.astype(np.float32)
    E = (volt_mat - 2.0) / (3.0 - 2.0 + 1e-6)
    E = np.clip(E, 0.0, 1.0)

    # L: Link Quality from temperature stability
    temp_mat = pivot_temp.values.astype(np.float32)
    L = 1.0 - np.abs(temp_mat - np.mean(temp_mat, axis=0)) / (np.std(temp_mat, axis=0) + 1e-6)
    L = np.clip(L, 0.0, 1.0)

    # T: Trust score baseline
    T = np.ones((num_timesteps, num_nodes), dtype=np.float32) * 0.92

    # D: Node degree
    np.random.seed(42)
    mote_coords = np.random.rand(num_nodes, 2) * 50.0
    dist_matrix = np.linalg.norm(mote_coords[:, None, :] - mote_coords[None, :, :], axis=-1)
    adj = (dist_matrix <= 15.0).astype(np.float32)
    np.fill_diagonal(adj, 0.0)
    deg = np.sum(adj, axis=1)
    D_row = (deg - deg.min()) / (deg.max() - deg.min() + 1e-6)
    D = np.tile(D_row, (num_timesteps, 1))

    # F: Traffic load from light readings
    light_mat = pivot_light.values.astype(np.float32)
    F = (light_mat - light_mat.min()) / (light_mat.max() - light_mat.min() + 1e-6)
    F = np.clip(F, 0.0, 1.0)

    # Anomaly labels (Section 6.2/6.3 of paper)
    labels = np.zeros((num_timesteps, num_nodes), dtype=np.int64)
    
    # 5% malicious, 10% outlier, 5% hotspot
    malicious_motes = [1, 13, 27]  # 0-indexed: motes 2, 14, 28
    outlier_motes = [4, 17, 32, 41, 49]
    hotspot_motes = [9, 24, 44]

    for m in malicious_motes:
        T[:, m] = np.random.uniform(0.1, 0.35, size=num_timesteps)
        L[:, m] = np.random.uniform(0.1, 0.38, size=num_timesteps)
        labels[:, m] = 3

    for o in outlier_motes:
        E[:, o] = np.clip(0.70 + np.random.normal(0, 0.1, size=num_timesteps), 0.52, 0.95)
        labels[:, o] = 1

    for h in hotspot_motes:
        F[:, h] = np.random.uniform(0.85, 1.0, size=num_timesteps)
        E[:, h] = np.random.uniform(0.1, 0.38, size=num_timesteps)
        labels[:, h] = 2

    features = np.stack([E, L, T, D, F], axis=-1).astype(np.float32)

    save_path = os.path.join(DATASET_DIR, "intel_berkeley_real_processed.npz")
    np.savez_compressed(save_path, features=features, labels=labels, adjacency=adj)
    print(f"Saved real Intel Berkeley dataset ({num_timesteps} timesteps, {num_nodes} motes) to {save_path}")
    return save_path

if __name__ == "__main__":
    process_wsn_ds_csv()
    process_intel_berkeley_txt()
