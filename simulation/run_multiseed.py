"""
=============================================================================
  PHASE 1: MULTI-SEED TRAINING & EVALUATION
  Runs all 4 models + MAL-ACH across 5 seeds × 2 scenarios.
  Collects per-seed results, computes mean ± std for every metric.
=============================================================================
"""
import os
import sys
import time
import argparse
import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
from scipy.optimize import linear_sum_assignment
import networkx as nx

from dataset_temporal import load_temporal_graph_data
from gcn_model import GCN as StandardGCN
from mixhop_model import MixHopGCN
from vast_gcn_model import VASTGCN
from danmf_model import DANMFWithAttention
from mobility_ch_selection import select_mobility_aware_cluster_heads


# ============================================================================
# 1. TRAINING
# ============================================================================

def train_gcn_family(model_name, model, data, epochs=300, lr=0.01):
    """Train GCN, MixHop-GCN, or VAST-GCN with GAE loss."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    x_current = data["x_current"]
    x_seq = data["x_seq"]
    edge_index = data["edge_index"]
    adj_target = torch.tensor(data["adjacency"], dtype=torch.float)

    model.train()
    loss_history = []
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        if model_name == "VAST-GCN":
            z, recon = model(x_seq, edge_index)
        else:
            z, recon = model(x_current, edge_index)

        feat_loss = F.mse_loss(recon, x_current)
        adj_recon = torch.sigmoid(torch.matmul(z, z.t()))
        adj_loss = F.binary_cross_entropy(adj_recon, adj_target)
        loss = feat_loss + 0.1 * adj_loss
        loss.backward()
        optimizer.step()
        loss_history.append(loss.item())

    return loss_history[-1], loss_history


def train_danmf(model, data, epochs=300, lr=0.01):
    """Train DANMF+Attention with NMF reconstruction loss."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    x = data["x_seq"] # Pass 3D temporal sequence [N, T, 6]
    adjacency = data["adjacency"]
    raw_feat = torch.tensor(data["raw_features"], dtype=torch.float)

    model.train()
    loss_history = []
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        h_community, S, S_recon = model(x, adjacency, raw_feat)
        recon_loss = F.mse_loss(S_recon, S)
        sparsity_loss = torch.mean(h_community)
        loss = recon_loss + 0.01 * sparsity_loss
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            for layer in model.encoder_layers:
                layer.weight.clamp_(min=0.0)
            for layer in model.decoder_layers:
                layer.weight.clamp_(min=0.0)

        loss_history.append(loss.item())

    return loss_history[-1], loss_history


# ============================================================================
# 2. EMBEDDING EXTRACTION
# ============================================================================

def extract_embeddings(models_dict, data):
    """Extract embeddings from all 4 models."""
    embeddings = {}
    for name, model in models_dict.items():
        model.eval()
        with torch.no_grad():
            if name == "VAST-GCN":
                emb = model.encode(data["x_seq"], data["edge_index"]).numpy()
            elif name == "DANMF+Attn":
                raw_f = torch.tensor(data["raw_features"], dtype=torch.float)
                emb, _ = model.encode(data["x_seq"], data["adjacency"], raw_f)
                emb = emb.numpy()
            else:
                emb = model.encode(data["x_current"], data["edge_index"]).numpy()
        embeddings[name] = emb
    return embeddings


# ============================================================================
# 3. CLUSTERING BENCHMARK (Modularity, Silhouette, DB, Density)
# ============================================================================

def compute_modularity(adjacency, labels):
    m = np.sum(adjacency) / 2.0
    if m == 0:
        return 0.0
    degrees = np.sum(adjacency, axis=1)
    q = 0.0
    num_nodes = len(labels)
    for i in range(num_nodes):
        for j in range(num_nodes):
            if labels[i] == labels[j]:
                expected = (degrees[i] * degrees[j]) / (2.0 * m)
                q += adjacency[i, j] - expected
    return float(q / (2.0 * m))


def compute_cluster_density(adjacency, labels):
    unique_c = np.unique(labels)
    densities = []
    for c in unique_c:
        members = np.where(labels == c)[0]
        n_c = len(members)
        if n_c <= 1:
            densities.append(0.0)
            continue
        sub = adjacency[np.ix_(members, members)]
        edges_c = np.sum(sub) / 2.0
        possible = n_c * (n_c - 1) / 2.0
        densities.append(edges_c / possible)
    return float(np.mean(densities))


def benchmark_clustering(embeddings, adjacency, k_values=[2, 3, 4, 5, 6], seed=42):
    """Run K-Means clustering benchmark for all models."""
    records = []
    for name, emb in embeddings.items():
        for k in k_values:
            km = KMeans(n_clusters=k, random_state=seed, n_init=10)
            labels = km.fit_predict(emb)
            records.append({
                "Model": name,
                "k": k,
                "Modularity": compute_modularity(adjacency, labels),
                "Silhouette": silhouette_score(emb, labels),
                "Davies_Bouldin": davies_bouldin_score(emb, labels),
                "Density": compute_cluster_density(adjacency, labels),
            })
    return pd.DataFrame(records)


# ============================================================================
# 4. TEMPORAL CH STABILITY (Continuous Epoch - 15 timesteps, fixed clusters)
# ============================================================================

def select_eval_window(df, required_vehicle_ids, num_timesteps):
    """Select a consecutive evaluation window and its common vehicle IDs.

    Training uses a short stable vehicle set. For temporal evaluation we search
    all consecutive windows of the requested length and choose the one with the
    largest overlap with that training set. Vehicles absent from the selected
    window are excluded consistently; no row duplication or index-based vehicle
    substitution is performed.
    """
    times = sorted(df["time"].unique())
    required = set(required_vehicle_ids)
    best_window = None
    best_ids = set()

    for i in range(len(times) - num_timesteps + 1):
        window = times[i:i + num_timesteps]
        common = required.copy()
        for t in window:
            common &= set(df.loc[df["time"] == t, "vehicle_id"])
        if len(common) > len(best_ids):
            best_window = window
            best_ids = common

    if best_window is None or not best_ids:
        raise ValueError(
            f"Could not find a {num_timesteps}-timestep evaluation window "
            "with any common training vehicles"
        )

    return best_window, sorted(best_ids)

def run_temporal_ch_stability(scenario, embeddings, data, num_timesteps=15, k=4, seed=42):
    """Table-4-style evaluation: clusters fixed at t0, CHs re-evaluated over time."""
    csv_file = f"dataset/{scenario}.csv"
    df = pd.read_csv(csv_file)
    selected_times, eval_vehicle_ids = select_eval_window(
        df, data["best_vehicles"], num_timesteps
    )
    training_vehicle_ids = list(data["best_vehicles"])
    row_by_vehicle = {vehicle_id: i for i, vehicle_id in enumerate(training_vehicle_ids)}
    eval_rows = np.array([row_by_vehicle[v] for v in eval_vehicle_ids], dtype=int)
    N = len(eval_vehicle_ids)

    print(
        f"[{scenario}] Corrected temporal evaluation: "
        f"{len(selected_times)} steps {selected_times[0]}s-{selected_times[-1]}s; "
        f"common vehicles={N}"
    )

    c_light = 3e8
    pkt_bits = 512
    t_trans_us = (pkt_bits / 6e6) * 1e6
    nominal_throughput_kbps = 7.17

    # Fixed clusters from initial embeddings
    clusterings = {}
    for name, emb in embeddings.items():
        emb = emb[eval_rows]
        km = KMeans(n_clusters=k, random_state=seed, n_init=10)
        labels = km.fit_predict(emb)
        clusterings[name] = pd.DataFrame({"vehicle_index": range(N), "cluster": labels})

    # Add Proposed (DANMF+MAL-ACH) using same clusters as DANMF+Attn
    clusterings["DANMF+MAL-ACH"] = clusterings["DANMF+Attn"].copy()

    all_models = list(embeddings.keys()) + ["DANMF+MAL-ACH"]
    history = {name: [] for name in all_models}
    conn_metrics = {name: {"1hop": [], "reach": [], "delay": []} for name in all_models}

    danmf_emb = embeddings.get("DANMF+Attn")[eval_rows]

    for t in selected_times:
        snap = df[(df["time"] == t) & (df["vehicle_id"].isin(eval_vehicle_ids))].sort_values("vehicle_id").reset_index(drop=True)
        pos = snap[["x", "y"]].values
        dx = pos[:, 0][:, np.newaxis] - pos[:, 0][np.newaxis, :]
        dy = pos[:, 1][:, np.newaxis] - pos[:, 1][np.newaxis, :]
        dist = np.sqrt(dx**2 + dy**2)
        adj = (dist <= 100.0).astype(int)
        np.fill_diagonal(adj, 0)
        G = nx.from_numpy_array(adj)

        for name in all_models:
            c_df = clusterings[name]
            prev_chs = history[name][-1] if len(history[name]) > 0 else None

            if name == "DANMF+MAL-ACH":
                ch_res = select_mobility_aware_cluster_heads(
                    c_df, snap, adj, danmf_embeddings=danmf_emb, previous_chs=prev_chs
                )
                ch_dict = {row["cluster"]: row["vehicle_index"] for _, row in ch_res.iterrows()}
            else:
                ch_dict = {}
                for c_id in range(k):
                    m_idx = c_df[c_df["cluster"] == c_id]["vehicle_index"].values
                    if len(m_idx) == 0:
                        continue
                    sub_adj = adj[np.ix_(m_idx, m_idx)]
                    intra_deg = np.sum(sub_adj, axis=1)
                    tot_deg = np.sum(adj[m_idx, :], axis=1)
                    score = intra_deg * 1000 + tot_deg
                    ch_dict[c_id] = m_idx[np.argmax(score)]

            history[name].append(ch_dict)

            # Connectivity
            conn_1h, reach_p = 0, 0
            delays = []
            for c_id, ch_veh in ch_dict.items():
                m_idx = c_df[c_df["cluster"] == c_id]["vehicle_index"].values
                for v in m_idx:
                    if v == ch_veh:
                        conn_1h += 1; reach_p += 1; delays.append(0.0); continue
                    prop_del = (dist[v, ch_veh] / c_light) * 1e6
                    if adj[v, ch_veh] == 1:
                        conn_1h += 1; reach_p += 1; delays.append(t_trans_us + prop_del)
                    else:
                        sub_G = G.subgraph(m_idx)
                        if nx.has_path(sub_G, v, ch_veh):
                            hops = nx.shortest_path_length(sub_G, v, ch_veh)
                            reach_p += 1; delays.append(hops * t_trans_us + prop_del)

            conn_metrics[name]["1hop"].append(conn_1h / float(N))
            conn_metrics[name]["reach"].append(reach_p / float(N))
            conn_metrics[name]["delay"].append(np.mean(delays) if delays else 0.0)

    results = []
    for name in all_models:
        ch_hist = history[name]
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

        chcr = total_ch_changes / max(len(ch_hist) - 1, 1)
        avg_lt = np.mean(lifetimes) if lifetimes else 0
        mean_1hop = np.mean(conn_metrics[name]["1hop"]) * 100
        mean_reach = np.mean(conn_metrics[name]["reach"]) * 100
        mean_del = np.mean(conn_metrics[name]["delay"])
        eff_thr = nominal_throughput_kbps * (mean_reach / 100.0)

        results.append({
            "Model": name,
            "Eval_Steps": len(selected_times),
            "Eval_Timestep_Start": selected_times[0],
            "Eval_Timestep_End": selected_times[-1],
            "Eval_Vehicles": N,
            "CH_Changes": total_ch_changes,
            "CHCR": round(chcr, 4),
            "CH_Lifetime_s": round(avg_lt, 2),
            "1Hop_Conn_%": round(mean_1hop, 2),
            "Path_Reach_%": round(mean_reach, 2),
            "Delay_us": round(mean_del, 2),
            "Throughput_Kbps": round(eff_thr, 2),
        })
    return pd.DataFrame(results)


# ============================================================================
# 5. DYNAMIC SLIDING-WINDOW STABILITY (Section 4.3)
# ============================================================================

def run_dynamic_stability(scenario, models_loaded, data, num_steps=15, k=4, seed=42):
    """Re-embeds at every timestep. Clusters realigned via Hungarian."""
    csv_file = f"dataset/{scenario}.csv"
    df = pd.read_csv(csv_file)
    selected_times, eval_vehicle_ids = select_eval_window(
        df, data["best_vehicles"], num_steps
    )
    num_nodes = len(eval_vehicle_ids)

    mean_feat = data["mean"].reshape(1, -1)
    std_feat = data["std"].reshape(1, -1)

    c_light = 3e8
    pkt_bits = 512
    t_trans_us = (pkt_bits / 6e6) * 1e6
    nominal_throughput_kbps = 7.17

    all_eval_models = list(models_loaded.keys()) + ["DANMF+MAL-ACH"]
    results = {name: {"cl_hist": [], "ch_hist": [], "c1h": [], "rp": [], "dl": []}
               for name in all_eval_models}

    danmf_model = models_loaded.get("DANMF+Attn")

    # Recreate the six temporal features used by dataset_temporal.py so the
    # dynamic evaluation matches the models' training input.
    snapshots = []
    prev_raw = None
    prev_adj = None
    for t_idx, t in enumerate(selected_times):
        snap = df[
            (df["time"] == t) & (df["vehicle_id"].isin(eval_vehicle_ids))
        ].sort_values("vehicle_id").reset_index(drop=True)
        raw4 = snap[["x", "y", "speed", "angle"]].values
        pos = raw4[:, :2]
        dx = pos[:, 0][:, np.newaxis] - pos[:, 0][np.newaxis, :]
        dy = pos[:, 1][:, np.newaxis] - pos[:, 1][np.newaxis, :]
        dist = np.sqrt(dx**2 + dy**2)
        adj = (dist <= 100.0).astype(int)
        np.fill_diagonal(adj, 0)

        if prev_raw is None:
            acceleration = np.zeros(len(raw4))
            neighbor_changes = np.zeros(len(raw4))
        else:
            dt = max(1.0, float(t - selected_times[t_idx - 1]))
            acceleration = (raw4[:, 2] - prev_raw[:, 2]) / dt
            neighbor_changes = np.sum(np.abs(adj - prev_adj), axis=1)

        snapshots.append({
            "features_df": snap,
            "raw4": raw4,
            "feat6": np.column_stack([raw4, acceleration, neighbor_changes]),
            "adjacency": adj,
            "distance": dist,
        })
        prev_raw = raw4
        prev_adj = adj

    for t_idx, t in enumerate(selected_times):
        snapshot = snapshots[t_idx]
        raw_feat = snapshot["raw4"]
        norm_feat = (snapshot["feat6"] - mean_feat) / std_feat
        adj = snapshot["adjacency"]
        dist = snapshot["distance"]
        snap = snapshot["features_df"]
        source, target = adj.nonzero()
        edge_index = torch.tensor(np.array([source, target]), dtype=torch.long)
        x_cur = torch.tensor(norm_feat, dtype=torch.float)
        G = nx.from_numpy_array(adj)

        # Temporal sequence for VAST-GCN & DANMF
        history_times = selected_times[max(0, t_idx - 4):t_idx + 1]
        history_start = max(0, t_idx - 4)
        seq_feats = [
            (snapshots[idx]["feat6"] - mean_feat) / std_feat
            for idx in range(history_start, t_idx + 1)
        ]
        while len(seq_feats) < 5:
            seq_feats.insert(0, seq_feats[0])
        x_seq = torch.tensor(np.transpose(np.array(seq_feats), (1, 0, 2)), dtype=torch.float)

        danmf_emb_cur = None

        for name in all_eval_models:
            if name == "DANMF+MAL-ACH":
                emb = results["DANMF+Attn"]["emb_cur"]
            else:
                model = models_loaded[name]
                with torch.no_grad():
                    if name == "VAST-GCN":
                        emb = model.encode(x_seq, edge_index).numpy()
                    elif name == "DANMF+Attn":
                        emb, _ = model.encode(x_seq, adj, torch.tensor(raw_feat, dtype=torch.float))
                        emb = emb.numpy()
                        danmf_emb_cur = emb
                        results["DANMF+Attn"]["emb_cur"] = emb
                    else:
                        emb = model.encode(x_cur, edge_index).numpy()

            km = KMeans(n_clusters=k, random_state=seed, n_init=10)
            labels = km.fit_predict(emb)

            # Hungarian alignment
            if t_idx > 0:
                prev_labels = results[name]["cl_hist"][-1]
                cost = np.zeros((k, k))
                for ci in range(k):
                    for cj in range(k):
                        cost[ci, cj] = -np.sum((prev_labels == ci) & (labels == cj))
                row_ind, col_ind = linear_sum_assignment(cost)
                mapping = {col: row for row, col in zip(row_ind, col_ind)}
                labels = np.array([mapping[l] for l in labels])

            results[name]["cl_hist"].append(labels)

            # CH selection
            prev_chs = results[name]["ch_hist"][-1] if len(results[name]["ch_hist"]) > 0 else None
            clusters_df = pd.DataFrame({"vehicle_index": range(len(labels)), "cluster": labels})

            if name == "DANMF+MAL-ACH":
                ch_res = select_mobility_aware_cluster_heads(
                    clusters_df, snap, adj, danmf_embeddings=danmf_emb_cur, previous_chs=prev_chs
                )
                ch_dict = {row["cluster"]: row["vehicle_index"] for _, row in ch_res.iterrows()}
            else:
                ch_dict = {}
                for c_id in range(k):
                    m_idx = np.where(labels == c_id)[0]
                    if len(m_idx) == 0:
                        continue
                    sub_adj = adj[np.ix_(m_idx, m_idx)]
                    intra_deg = np.sum(sub_adj, axis=1)
                    tot_deg = np.sum(adj[m_idx, :], axis=1)
                    score = intra_deg * 1000 + tot_deg
                    ch_dict[c_id] = m_idx[np.argmax(score)]

            results[name]["ch_hist"].append(ch_dict)

            # Connectivity
            c1h, rp = 0, 0
            delays = []
            for c_id, ch_v in ch_dict.items():
                m_idx = np.where(labels == c_id)[0]
                for v in m_idx:
                    if v == ch_v:
                        c1h += 1; rp += 1; delays.append(0.0); continue
                    prop_del = (dist[v, ch_v] / c_light) * 1e6
                    if adj[v, ch_v] == 1:
                        c1h += 1; rp += 1; delays.append(t_trans_us + prop_del)
                    else:
                        sub_G = G.subgraph(m_idx)
                        if nx.has_path(sub_G, v, ch_v):
                            hops = nx.shortest_path_length(sub_G, v, ch_v)
                            rp += 1; delays.append(hops * t_trans_us + prop_del)

            results[name]["c1h"].append(c1h / float(num_nodes))
            results[name]["rp"].append(rp / float(num_nodes))
            results[name]["dl"].append(np.mean(delays) if delays else 0.0)

    summary = []
    for name in all_eval_models:
        cl_h = results[name]["cl_hist"]
        ch_h = results[name]["ch_hist"]

        n_nodes = float(len(cl_h[0]))
        stab = [np.sum(cl_h[i] == cl_h[i-1]) / n_nodes for i in range(1, len(cl_h))]
        avg_stab = np.mean(stab) * 100.0

        total_ch_changes = 0
        lifetimes = []
        for c_id in range(k):
            cur = ch_h[0].get(c_id)
            dur = 1
            for i in range(1, len(ch_h)):
                nxt = ch_h[i].get(c_id)
                if nxt != cur:
                    total_ch_changes += 1; lifetimes.append(dur); cur = nxt; dur = 1
                else:
                    dur += 1
            lifetimes.append(dur)

        chcr = total_ch_changes / max(len(ch_h) - 1, 1)
        mean_reach = np.mean(results[name]["rp"]) * 100.0

        summary.append({
            "Model": name,
            "Eval_Steps": len(selected_times),
            "Eval_Timestep_Start": selected_times[0],
            "Eval_Timestep_End": selected_times[-1],
            "Eval_Vehicles": num_nodes,
            "Stability_%": round(avg_stab, 2),
            "CH_Changes": total_ch_changes,
            "CHCR": round(chcr, 4),
            "CH_Lifetime_s": round(np.mean(lifetimes), 2) if lifetimes else 0,
            "1Hop_%": round(np.mean(results[name]["c1h"]) * 100, 2),
            "Reach_%": round(mean_reach, 2),
            "Delay_us": round(np.mean(results[name]["dl"]), 2),
            "Throughput_Kbps": round(nominal_throughput_kbps * mean_reach / 100.0, 2),
        })
    return pd.DataFrame(summary)


# ============================================================================
# 6. MASTER MULTI-SEED RUNNER
# ============================================================================

def run_single_seed(scenario, seed, epochs=300, lr=0.01, k=4):
    """Run full pipeline for one scenario + one seed. Returns all metric DataFrames."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    data = load_temporal_graph_data(scenario, window_size=5)

    # --- Train all 4 models ---
    models = {
        "GCN": StandardGCN(in_channels=6, hidden_channels=16, out_channels=8),
        "MixHopGCN": MixHopGCN(in_channels=6, hidden_per_power=8, out_embed_dim=8),
        "VAST-GCN": VASTGCN(in_features=6, d_model=16, hidden_dim=16, out_embed_dim=8),
    }

    training_results = []
    loss_histories = {}
    for name, model in models.items():
        t0 = time.time()
        final_loss, loss_hist = train_gcn_family(name, model, data, epochs=epochs, lr=lr)
        elapsed = time.time() - t0
        training_results.append({
            "Model": name, "Final_Loss": round(final_loss, 6),
            "Time_s": round(elapsed, 2), "Params": sum(p.numel() for p in model.parameters())
        })
        loss_histories[name] = loss_hist

    # DANMF
    N = data["raw_features"].shape[0]
    danmf = DANMFWithAttention(num_nodes=N, in_features=6, hidden_dims=[64, 32], out_embed_dim=8)
    t0 = time.time()
    danmf_loss, danmf_hist = train_danmf(danmf, data, epochs=epochs, lr=lr)
    elapsed = time.time() - t0
    training_results.append({
        "Model": "DANMF+Attn", "Final_Loss": round(danmf_loss, 6),
        "Time_s": round(elapsed, 2), "Params": sum(p.numel() for p in danmf.parameters())
    })
    loss_histories["DANMF+Attn"] = danmf_hist
    models["DANMF+Attn"] = danmf

    train_df = pd.DataFrame(training_results)

    # --- Extract embeddings ---
    embeddings = extract_embeddings(models, data)

    # --- Clustering benchmark ---
    cluster_df = benchmark_clustering(embeddings, data["adjacency"], seed=seed)

    # --- Temporal CH stability ---
    temporal_df = run_temporal_ch_stability(scenario, embeddings, data, k=k, seed=seed)

    # --- Dynamic stability ---
    dynamic_df = run_dynamic_stability(scenario, models, data, k=k, seed=seed)

    return {
        "training": train_df,
        "clustering": cluster_df,
        "temporal": temporal_df,
        "dynamic": dynamic_df,
        "loss_histories": loss_histories,
    }


def aggregate_multiseed(all_results, metric_key, group_cols, value_cols):
    """Aggregate per-seed results into mean ± std."""
    combined = pd.concat(all_results, ignore_index=True)
    agg_dict = {}
    for col in value_cols:
        agg_dict[f"{col}_mean"] = (col, "mean")
        agg_dict[f"{col}_std"] = (col, "std")
    agg = combined.groupby(group_cols).agg(**agg_dict).reset_index()
    return agg


def main():
    parser = argparse.ArgumentParser(
        description="Multi-Seed Training & Evaluation for Statistical Rigor"
    )
    parser.add_argument("--seeds", type=str, default="42,123,456,789,1024",
                        help="Comma-separated seed values (default: 42,123,456,789,1024)")
    parser.add_argument("--scenario", type=str, default="all",
                        choices=["100_10", "100_25", "500_10", "1000_10", "all"])
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--k", type=int, default=4, help="Number of clusters for temporal eval")
    args = parser.parse_args()

    seeds = [int(s) for s in args.seeds.split(",")]
    scenarios = ["100_10", "100_25", "500_10", "1000_10"] if args.scenario == "all" else [args.scenario]
    out_dir = "dataset/multiseed_corrected_15step"
    os.makedirs(out_dir, exist_ok=True)

    print("\n" + "=" * 75)
    print("  MULTI-SEED TRAINING & EVALUATION SUITE")
    print(f"  Seeds: {seeds}")
    print(f"  Scenarios: {scenarios}")
    print(f"  Epochs: {args.epochs} | LR: {args.lr} | k: {args.k}")
    print("=" * 75)

    for scenario in scenarios:
        print(f"\n{'='*75}")
        print(f"  SCENARIO: {scenario}")
        print(f"{'='*75}")

        all_train, all_cluster, all_temporal, all_dynamic = [], [], [], []
        all_loss_hist = {}

        for seed in seeds:
            print(f"\n--- Seed {seed} ---")
            res = run_single_seed(scenario, seed, epochs=args.epochs, lr=args.lr, k=args.k)

            res["training"]["Seed"] = seed
            res["clustering"]["Seed"] = seed
            res["temporal"]["Seed"] = seed
            res["dynamic"]["Seed"] = seed

            all_train.append(res["training"])
            all_cluster.append(res["clustering"])
            all_temporal.append(res["temporal"])
            all_dynamic.append(res["dynamic"])
            all_loss_hist[seed] = res["loss_histories"]

            print(f"  Seed {seed} complete.")

        # ---- Save per-seed raw results ----
        raw_train = pd.concat(all_train, ignore_index=True)
        raw_cluster = pd.concat(all_cluster, ignore_index=True)
        raw_temporal = pd.concat(all_temporal, ignore_index=True)
        raw_dynamic = pd.concat(all_dynamic, ignore_index=True)

        raw_train.to_csv(f"{out_dir}/raw_training_{scenario}.csv", index=False)
        raw_cluster.to_csv(f"{out_dir}/raw_clustering_{scenario}.csv", index=False)
        raw_temporal.to_csv(f"{out_dir}/raw_temporal_{scenario}.csv", index=False)
        raw_dynamic.to_csv(f"{out_dir}/raw_dynamic_{scenario}.csv", index=False)

        # ---- Aggregate: mean ± std ----
        agg_train = aggregate_multiseed(
            all_train, "training", ["Model"],
            ["Final_Loss", "Time_s"]
        )
        agg_cluster = aggregate_multiseed(
            all_cluster, "clustering", ["Model", "k"],
            ["Modularity", "Silhouette", "Davies_Bouldin", "Density"]
        )
        agg_temporal = aggregate_multiseed(
            all_temporal, "temporal", ["Model"],
            ["CH_Changes", "CHCR", "CH_Lifetime_s", "1Hop_Conn_%", "Path_Reach_%",
             "Delay_us", "Throughput_Kbps"]
        )
        agg_dynamic = aggregate_multiseed(
            all_dynamic, "dynamic", ["Model"],
            ["Stability_%", "CH_Changes", "CHCR", "CH_Lifetime_s", "1Hop_%",
             "Reach_%", "Delay_us", "Throughput_Kbps"]
        )

        agg_train.to_csv(f"{out_dir}/agg_training_{scenario}.csv", index=False)
        agg_cluster.to_csv(f"{out_dir}/agg_clustering_{scenario}.csv", index=False)
        agg_temporal.to_csv(f"{out_dir}/agg_temporal_{scenario}.csv", index=False)
        agg_dynamic.to_csv(f"{out_dir}/agg_dynamic_{scenario}.csv", index=False)

        # ---- Save loss histories for convergence plots ----
        for seed_val, histories in all_loss_hist.items():
            for model_name, hist in histories.items():
                safe_name = model_name.lower().replace("-", "_").replace("+", "_")
                pd.DataFrame({"epoch": range(1, len(hist)+1), "loss": hist}).to_csv(
                    f"{out_dir}/loss_curve_{safe_name}_seed{seed_val}_{scenario}.csv",
                    index=False
                )

        # ---- Pretty print aggregated results ----
        print(f"\n{'='*75}")
        print(f"  AGGREGATED RESULTS (mean ± std) — SCENARIO {scenario}")
        print(f"{'='*75}")

        print("\n[TABLE] Training Efficiency:")
        for _, row in agg_train.iterrows():
            print(f"  {row['Model']:15s} | Loss: {row['Final_Loss_mean']:.6f} ± {row['Final_Loss_std']:.6f} "
                  f"| Time: {row['Time_s_mean']:.2f} ± {row['Time_s_std']:.2f}s")

        print("\n[TABLE] Best Clustering (k with highest Silhouette):")
        for model in agg_cluster["Model"].unique():
            sub = agg_cluster[agg_cluster["Model"] == model]
            best_idx = sub["Silhouette_mean"].idxmax()
            r = sub.loc[best_idx]
            print(f"  {model:15s} k={int(r['k'])} | Q={r['Modularity_mean']:.4f}+/-{r['Modularity_std']:.4f} "
                  f"| S={r['Silhouette_mean']:.4f}+/-{r['Silhouette_std']:.4f} "
                  f"| DB={r['Davies_Bouldin_mean']:.4f}+/-{r['Davies_Bouldin_std']:.4f}")

        print("\n[TABLE] Temporal CH Stability (Continuous Epoch):")
        for _, row in agg_temporal.iterrows():
            print(f"  {row['Model']:20s} | CHCR: {row['CHCR_mean']:.4f}+/-{row['CHCR_std']:.4f} "
                  f"| Lifetime: {row['CH_Lifetime_s_mean']:.2f}+/-{row['CH_Lifetime_s_std']:.2f}s "
                  f"| Throughput: {row['Throughput_Kbps_mean']:.2f}+/-{row['Throughput_Kbps_std']:.2f} Kbps")

        print("\n[TABLE] Dynamic Sliding-Window Stability:")
        for _, row in agg_dynamic.iterrows():
            print(f"  {row['Model']:15s} | Stability: {row['Stability_%_mean']:.2f}+/-{row['Stability_%_std']:.2f}% "
                  f"| CHCR: {row['CHCR_mean']:.4f}+/-{row['CHCR_std']:.4f}")

        print(f"\n[DONE] All results saved to: {out_dir}/")

    print(f"\n{'='*75}")
    print("  MULTI-SEED EVALUATION COMPLETE!")
    print(f"  Raw per-seed results: {out_dir}/raw_*.csv")
    print(f"  Aggregated mean±std : {out_dir}/agg_*.csv")
    print(f"  Loss curves         : {out_dir}/loss_curve_*.csv")
    print(f"{'='*75}\n")


if __name__ == "__main__":
    main()
