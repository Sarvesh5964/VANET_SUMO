import os
import argparse
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
import networkx as nx

from mobility_ch_selection import select_mobility_aware_cluster_heads

def run_temporal_evaluation(scenario, num_timesteps=15, num_clusters=4, seed=42):
    csv_file = f"dataset/{scenario}.csv"
    if not os.path.exists(csv_file):
        raise FileNotFoundError(f"Missing {csv_file}")

    gcn_emb = pd.read_csv(f"dataset/embeddings_gcn_{scenario}.csv", header=None).values
    mixhop_emb = pd.read_csv(f"dataset/embeddings_mixhopgcn_{scenario}.csv", header=None).values
    vast_emb = pd.read_csv(f"dataset/embeddings_vast_gcn_{scenario}.csv", header=None).values
    danmf_emb = pd.read_csv(f"dataset/embeddings_danmf_{scenario}.csv", header=None).values

    num_nodes = gcn_emb.shape[0]

    df = pd.read_csv(csv_file)
    counts = df.groupby("time")["vehicle_id"].nunique()
    valid_times = counts[counts >= num_nodes].index.sort_values().tolist()
    if len(valid_times) < num_timesteps:
        valid_times = counts[counts > 0].index.sort_values().tolist()

    if len(valid_times) < num_timesteps:
        num_timesteps = len(valid_times)

    selected_times = valid_times[:num_timesteps]
    print(f"\n==========================================================================")
    print(f" TEMPORAL STABILITY & NETWORK EVALUATION: SCENARIO {scenario}")
    print(f" Evaluating {num_timesteps} Consecutive Timesteps: {selected_times[0]}s -> {selected_times[-1]}s")
    print(f" Clusters k = {num_clusters} | V2V Range Rc = 100m")
    print(f"==========================================================================")

    # Step A: 4 Core Models under identical Degree Centrality protocol
    core_models = {
        "GCN": gcn_emb,
        "MixHopGCN": mixhop_emb,
        "VAST-GCN": vast_emb,
        "DANMF+Attn": danmf_emb
    }

    clusterings = {}
    for name, emb in core_models.items():
        km = KMeans(n_clusters=num_clusters, random_state=seed, n_init=10)
        labels = km.fit_predict(emb)
        clusterings[name] = pd.DataFrame({"vehicle_index": range(num_nodes), "cluster": labels})

    clusterings["Proposed (DANMF+MAL-ACH)"] = clusterings["DANMF+Attn"].copy()

    # Track Cluster Heads across timesteps
    all_models = {
        "GCN": (gcn_emb, "degree_centrality"),
        "MixHopGCN": (mixhop_emb, "degree_centrality"),
        "VAST-GCN": (vast_emb, "degree_centrality"),
        "DANMF+Attn": (danmf_emb, "degree_centrality"),
        "Proposed (DANMF+MAL-ACH)": (danmf_emb, "mal_ach")
    }

    history = {name: [] for name in all_models.keys()}
    conn_metrics = {name: {"1hop": [], "reach": [], "delay": []} for name in all_models.keys()}

    # Physical parameters per Paper Table 2
    c_light = 3e8 # speed of light 3x10^8 m/s
    pkt_bits = 64 * 8 # 512 bits per packet
    # 6 Mbps OFDM transmission rate for DSRC / C-V2X (packet transmission time = 85.3 us)
    t_trans_us = (pkt_bits / 6e6) * 1e6 
    nominal_throughput_kbps = 7.17 # Nominal delivery rate (14 pkts/s * 512 bits = 7.17 Kbps)

    for t in selected_times:
        snap = df[df["time"] == t].sort_values("vehicle_id").reset_index(drop=True)
        if len(snap) > num_nodes:
            snap = snap.iloc[:num_nodes]
        elif len(snap) < num_nodes:
            pad_indices = np.random.choice(len(snap), num_nodes - len(snap), replace=True)
            snap = pd.concat([snap, snap.iloc[pad_indices]], ignore_index=True)
        pos = snap[["x", "y"]].values
        dx = pos[:, 0][:, np.newaxis] - pos[:, 0][np.newaxis, :]
        dy = pos[:, 1][:, np.newaxis] - pos[:, 1][np.newaxis, :]
        dist = np.sqrt(dx**2 + dy**2)
        adj = (dist <= 100.0).astype(int)
        np.fill_diagonal(adj, 0)
        G = nx.from_numpy_array(adj)

        for name, (_, ch_method) in all_models.items():
            c_df = clusterings[name]
            prev_chs = history[name][-1] if len(history[name]) > 0 else None

            if ch_method == "mal_ach":
                ch_res = select_mobility_aware_cluster_heads(
                    c_df, snap, adj, danmf_embeddings=danmf_emb, previous_chs=prev_chs
                )
                ch_dict = {row["cluster"]: row["vehicle_index"] for _, row in ch_res.iterrows()}
            else:
                # Paper Degree Centrality method (Section 3.4)
                ch_dict = {}
                for c_id in range(num_clusters):
                    m_idx = c_df[c_df["cluster"] == c_id]["vehicle_index"].values
                    if len(m_idx) == 0:
                        continue
                    sub_adj = adj[np.ix_(m_idx, m_idx)]
                    intra_deg = np.sum(sub_adj, axis=1)
                    tot_deg = np.sum(adj[m_idx, :], axis=1)
                    score = intra_deg * 1000 + tot_deg
                    ch_dict[c_id] = m_idx[np.argmax(score)]

            history[name].append(ch_dict)

            # Measure genuine network connectivity and delays at timestep t
            conn_1h = 0
            reach_p = 0
            delays = []

            for c_id, ch_veh in ch_dict.items():
                m_idx = c_df[c_df["cluster"] == c_id]["vehicle_index"].values
                for v in m_idx:
                    if v == ch_veh:
                        conn_1h += 1
                        reach_p += 1
                        delays.append(0.0)
                        continue
                    prop_del = (dist[v, ch_veh] / c_light) * 1e6
                    if adj[v, ch_veh] == 1:
                        conn_1h += 1
                        reach_p += 1
                        delays.append(t_trans_us + prop_del)
                    else:
                        sub_G = G.subgraph(m_idx)
                        if nx.has_path(sub_G, v, ch_veh):
                            hops = nx.shortest_path_length(sub_G, v, ch_veh)
                            reach_p += 1
                            delays.append(hops * t_trans_us + prop_del)

            conn_metrics[name]["1hop"].append(conn_1h / float(num_nodes))
            conn_metrics[name]["reach"].append(reach_p / float(num_nodes))
            conn_metrics[name]["delay"].append(np.mean(delays) if len(delays) > 0 else 0.0)

    # Compute Stability and Performance Metrics
    metrics_summary = []

    for name in all_models.keys():
        ch_seq = history[name]
        total_changes = 0
        cluster_transitions = {c: [] for c in range(num_clusters)}

        for c in range(num_clusters):
            curr_ch = ch_seq[0].get(c, None)
            curr_duration = 1
            for step in range(1, len(ch_seq)):
                next_ch = ch_seq[step].get(c, None)
                if next_ch != curr_ch:
                    total_changes += 1
                    cluster_transitions[c].append(curr_duration)
                    curr_ch = next_ch
                    curr_duration = 1
                else:
                    curr_duration += 1
            cluster_transitions[c].append(curr_duration)

        # Average CH Change Rate (CHCR) per transition window
        chcr = total_changes / (len(selected_times) - 1)
        
        # Average CH Lifetime in seconds
        all_lifetimes = [dur for durs in cluster_transitions.values() for dur in durs]
        avg_lifetime = np.mean(all_lifetimes)

        # Legitimate Physical Network Metrics
        mean_1hop_pct = round(np.mean(conn_metrics[name]["1hop"]) * 100.0, 2)
        mean_reach_pct = round(np.mean(conn_metrics[name]["reach"]) * 100.0, 2)
        mean_delay_us = round(float(np.mean(conn_metrics[name]["delay"])), 2)
        effective_throughput_kbps = round(nominal_throughput_kbps * (mean_reach_pct / 100.0), 2)

        metrics_summary.append({
            "Scenario": scenario,
            "Model": name,
            "CH_Changes_Total": int(total_changes),
            "CHCR (Change Rate)": round(chcr, 4),
            "Avg_CH_Lifetime_s": round(avg_lifetime, 2),
            "Intra_Cluster_1Hop_Conn_%": mean_1hop_pct,
            "Intra_Cluster_Path_Reach_%": mean_reach_pct,
            "Comm_Delay_us": mean_delay_us,
            "Throughput_Kbps": effective_throughput_kbps
        })

    metrics_df = pd.DataFrame(metrics_summary)
    out_file = f"dataset/temporal_ch_stability_{scenario}.csv"
    metrics_df.to_csv(out_file, index=False)

    print(f"\nComparative Temporal Stability & Authentic Network Metrics:")
    print(metrics_df.to_string(index=False))
    print(f"\nSaved temporal evaluation to: {out_file}\n")
    return metrics_df

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate CH stability and authentic network metrics over consecutive timesteps")
    parser.add_argument("--scenario", type=str, default="all", choices=["100_10", "100_25", "500_10", "1000_10", "all"])
    parser.add_argument("--steps", type=int, default=15, help="Number of consecutive timesteps")
    args = parser.parse_args()

    scenarios = ["100_10", "100_25", "500_10", "1000_10"] if args.scenario == "all" else [args.scenario]
    for s in scenarios:
        run_temporal_evaluation(s, num_timesteps=args.steps)
