import os
import argparse
import pandas as pd
import numpy as np
import torch
from sklearn.cluster import KMeans
from scipy.optimize import linear_sum_assignment
import networkx as nx

from gcn_model import GCN
from mixhop_model import MixHopGCN
from vast_gcn_model import VASTGCN
from danmf_model import DANMFWithAttention

def run_dynamic_cluster_stability(scenario, num_steps=15, k=4, seed=42):
    csv_file = f"dataset/{scenario}.csv"
    if not os.path.exists(csv_file):
        raise FileNotFoundError(f"Missing {csv_file}")

    emb_file = f"dataset/embeddings_gcn_{scenario}.csv"
    if os.path.exists(emb_file):
        num_nodes = pd.read_csv(emb_file, header=None).shape[0]
    else:
        num_nodes = 100

    df = pd.read_csv(csv_file)
    counts = df.groupby("time")["vehicle_id"].nunique()
    valid_times = counts[counts >= num_nodes].index.sort_values().tolist()
    if len(valid_times) < num_steps:
        valid_times = counts[counts > 0].index.sort_values().tolist()

    if len(valid_times) < num_steps:
        num_steps = len(valid_times)

    selected_times = valid_times[:num_steps]

    print(f"\n==========================================================================")
    print(f" DYNAMIC CLUSTERING & TEMPORAL STABILITY: SCENARIO {scenario}")
    print(f" Evaluating {num_steps} Consecutive Sliding Timesteps: {selected_times[0]}s -> {selected_times[-1]}s")
    print(f" Clusters k = {k} | Communication Range Rc = 100m | Nodes = {num_nodes}")
    print(f"==========================================================================")

    models = {
        "GCN": GCN(6, 16, 8),
        "MixHopGCN": MixHopGCN(6, 8, 8),
        "VAST-GCN": VASTGCN(6, 16, 16, 8),
        "DANMF+Attn": DANMFWithAttention(num_nodes, 6, [64, 32], 8)
    }

    for name, m in models.items():
        w_name = name.lower().replace("-", "_").replace("+attn", "")
        m.load_state_dict(torch.load(f"models/{w_name}_{scenario}.pth", weights_only=True))
        m.eval()

    from dataset_temporal import load_temporal_graph_data
    try:
        data_temp = load_temporal_graph_data(scenario, window_size=5)
        mean_feat = data_temp["mean"].reshape(1, 6)
        std_feat = data_temp["std"].reshape(1, 6)
    except Exception:
        mean_feat = np.zeros((1, 6))
        std_feat = np.ones((1, 6))

    c_light = 3e8
    pkt_bits = 512
    t_trans_us = (pkt_bits / 6e6) * 1e6
    nominal_throughput_kbps = 7.17

    results = {
        name: {
            "cluster_history": [],
            "ch_history": [],
            "conn_1hop": [],
            "reach_path": [],
            "delays": []
        }
        for name in models.keys()
    }

    step_feats = []
    prev_adj = None

    for t_idx, t in enumerate(selected_times):
        snap = df[df["time"] == t].sort_values("vehicle_id").reset_index(drop=True)
        if len(snap) > num_nodes:
            snap = snap.iloc[:num_nodes]
        elif len(snap) < num_nodes:
            pad_indices = np.random.choice(len(snap), num_nodes - len(snap), replace=True)
            snap = pd.concat([snap, snap.iloc[pad_indices]], ignore_index=True)

        pos = snap[["x", "y"]].values
        speeds = snap["speed"].values
        angles = snap["angle"].values

        if t_idx > 0:
            prev_snap = df[df["time"] == selected_times[t_idx - 1]].sort_values("vehicle_id").reset_index(drop=True)
            if len(prev_snap) > num_nodes:
                prev_snap = prev_snap.iloc[:num_nodes]
            elif len(prev_snap) < num_nodes:
                pad_indices = np.random.choice(len(prev_snap), num_nodes - len(prev_snap), replace=True)
                prev_snap = pd.concat([prev_snap, prev_snap.iloc[pad_indices]], ignore_index=True)
            dt = max(1.0, float(t - selected_times[t_idx - 1]))
            accel = (speeds - prev_snap["speed"].values) / dt
        else:
            accel = np.zeros_like(speeds)

        dx = pos[:, 0][:, np.newaxis] - pos[:, 0][np.newaxis, :]
        dy = pos[:, 1][:, np.newaxis] - pos[:, 1][np.newaxis, :]
        dist = np.sqrt(dx**2 + dy**2)
        adj = (dist <= 100.0).astype(int)
        np.fill_diagonal(adj, 0)

        if prev_adj is not None:
            n_changes = np.sum(np.abs(adj - prev_adj), axis=1)
        else:
            n_changes = np.zeros(num_nodes)
        prev_adj = adj

        raw_feat_6 = np.column_stack([pos[:, 0], pos[:, 1], speeds, angles, accel, n_changes])
        norm_feat = (raw_feat_6 - mean_feat) / std_feat
        step_feats.append(norm_feat)

        source, target = adj.nonzero()
        edge_index = torch.tensor(np.array([source, target]), dtype=torch.long)
        x_cur = torch.tensor(norm_feat, dtype=torch.float)
        G = nx.from_numpy_array(adj)

        # Sliding sequence for VAST-GCN: [num_nodes, 5, 6]
        seq_slice = step_feats[max(0, t_idx - 4) : t_idx + 1]
        while len(seq_slice) < 5:
            seq_slice.insert(0, seq_slice[0])
        seq_arr = np.transpose(np.array(seq_slice), (1, 0, 2))
        x_seq = torch.tensor(seq_arr, dtype=torch.float)

        raw_feat_4 = raw_feat_6[:, :4]

        for name, model in models.items():
            with torch.no_grad():
                if name == "VAST-GCN":
                    emb = model.encode(x_seq, edge_index).numpy()
                elif name == "DANMF+Attn":
                    emb, _ = model.encode(x_cur, adj, torch.tensor(raw_feat_4, dtype=torch.float))
                    emb = emb.numpy()
                else:
                    emb = model.encode(x_cur, edge_index).numpy()

            km = KMeans(n_clusters=k, random_state=seed, n_init=10)
            labels = km.fit_predict(emb)

            if t_idx > 0:
                prev_labels = results[name]["cluster_history"][-1]
                cost_matrix = np.zeros((k, k))
                for ci in range(k):
                    for cj in range(k):
                        cost_matrix[ci, cj] = -np.sum((prev_labels == ci) & (labels == cj))
                row_ind, col_ind = linear_sum_assignment(cost_matrix)
                mapping = {col: row for row, col in zip(row_ind, col_ind)}
                aligned_labels = np.array([mapping[l] for l in labels])
            else:
                aligned_labels = labels

            results[name]["cluster_history"].append(aligned_labels)

            # Degree Centrality CH Selection (Paper Algorithm 1)
            ch_dict = {}
            for c_id in range(k):
                m_idx = np.where(aligned_labels == c_id)[0]
                if len(m_idx) == 0:
                    continue
                sub_adj = adj[np.ix_(m_idx, m_idx)]
                intra_deg = np.sum(sub_adj, axis=1)
                tot_deg = np.sum(adj[m_idx, :], axis=1)
                score = intra_deg * 1000 + tot_deg
                ch_dict[c_id] = m_idx[np.argmax(score)]

            results[name]["ch_history"].append(ch_dict)

            # Connectivity & Reachability
            conn_1h = 0
            reach_p = 0
            delays = []
            for c_id, ch_veh in ch_dict.items():
                m_idx = np.where(aligned_labels == c_id)[0]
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

            results[name]["conn_1hop"].append(conn_1h / float(num_nodes))
            results[name]["reach_path"].append(reach_p / float(num_nodes))
            results[name]["delays"].append(np.mean(delays) if len(delays) > 0 else 0.0)

    summary = []
    for name in models.keys():
        cl_hist = results[name]["cluster_history"]
        ch_hist = results[name]["ch_history"]

        # Cluster Stability
        stability_list = []
        for t_i in range(1, len(cl_hist)):
            persisted = np.sum(cl_hist[t_i] == cl_hist[t_i - 1]) / float(num_nodes)
            stability_list.append(persisted)
        avg_cluster_stability = round(float(np.mean(stability_list) * 100.0), 2)

        # CH Changes & Lifetime
        total_ch_changes = 0
        lifetimes = []
        for c_id in range(k):
            cur_ch = ch_hist[0].get(c_id, None)
            dur = 1
            for t_i in range(1, len(ch_hist)):
                nxt_ch = ch_hist[t_i].get(c_id, None)
                if nxt_ch != cur_ch:
                    total_ch_changes += 1
                    lifetimes.append(dur)
                    cur_ch = nxt_ch
                    dur = 1
                else:
                    dur += 1
            lifetimes.append(dur)

        chcr = round(float(total_ch_changes / (num_steps - 1)), 4)
        avg_ch_lifetime = round(float(np.mean(lifetimes)), 2)

        mean_1hop = round(float(np.mean(results[name]["conn_1hop"]) * 100.0), 2)
        mean_reach = round(float(np.mean(results[name]["reach_path"]) * 100.0), 2)
        mean_del = round(float(np.mean(results[name]["delays"])), 2)
        eff_thr = round(float(nominal_throughput_kbps * (mean_reach / 100.0)), 2)

        summary.append({
            "Scenario": scenario,
            "Model": name,
            "Cluster_Stability_%": avg_cluster_stability,
            "CH_Changes_Total": int(total_ch_changes),
            "CHCR (Changes/step)": chcr,
            "Avg_CH_Lifetime_s": avg_ch_lifetime,
            "Intra_Cluster_1Hop_Conn_%": mean_1hop,
            "Intra_Cluster_Path_Reach_%": mean_reach,
            "Comm_Delay_us": mean_del,
            "Throughput_Kbps": eff_thr
        })

    sum_df = pd.DataFrame(summary)
    out_file = f"dataset/dynamic_temporal_stability_{scenario}.csv"
    sum_df.to_csv(out_file, index=False)
    print(f"\nDynamic Temporal Stability Results across {num_steps} timesteps:")
    print(sum_df.to_string(index=False))
    print(f"\nSaved to: {out_file}\n")
    return sum_df

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate dynamic temporal cluster & CH stability")
    parser.add_argument("--scenario", type=str, default="all", choices=["100_10", "100_25", "500_10", "1000_10", "all"])
    parser.add_argument("--steps", type=int, default=15, help="Number of consecutive timesteps")
    args = parser.parse_args()

    scenarios = ["100_10", "100_25", "500_10", "1000_10"] if args.scenario == "all" else [args.scenario]
    for s in scenarios:
        run_dynamic_cluster_stability(s, num_steps=args.steps)
