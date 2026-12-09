import os
import argparse
import pandas as pd
import numpy as np

def calculate_link_expiration_time(p1, v1, theta1, p2, v2, theta2, R_c=100.0, max_let=60.0):
    """
    Computes exact kinematic Link Expiration Time (LET) between two moving vehicles
    under 2D linear mobility within communication range R_c.
    """
    vx1 = v1 * np.cos(theta1)
    vy1 = v1 * np.sin(theta1)
    vx2 = v2 * np.cos(theta2)
    vy2 = v2 * np.sin(theta2)

    a = vx1 - vx2
    b = p1[0] - p2[0]
    c = vy1 - vy2
    d = p1[1] - p2[1]

    denom = a**2 + c**2
    if denom < 1e-6:
        return max_let

    delta = (a**2 + c**2) * (R_c**2) - (a * d - b * c)**2
    if delta < 0:
        return 0.0

    let = (-(a * b + c * d) + np.sqrt(delta)) / denom
    if let <= 0:
        return 0.0
    return min(float(let), max_let)

def select_mobility_aware_cluster_heads(clusters_df, features_df, adjacency, danmf_embeddings=None, 
                                        previous_chs=None, ch_lifetimes=None, hysteresis=0.15, R_c=100.0,
                                        disable_let=False, disable_hysteresis=False, degree_only=False):
    """
    Optimized Mobility-Aware Link-Stability Adaptive Cluster Head Selection (MAL-ACH)
    
    Composite Scoring Formula (User Optimized Protocol):
      Score = 0.35(LET) + 0.25(Connectivity) + 0.20(DANMF Community) + 0.10(Centrality) + 0.10(Lifetime)
      
    Hysteresis & Safety Protocol:
      - Adaptive hysteresis margin based on local mobility variance.
      - Minimum 80% member reachability constraint & max distance <= R_c.
      - Forced re-election if incumbent CH becomes unsuitable.
    """
    cluster_heads = []
    positions = features_df[["x", "y"]].values
    speeds = features_df["speed"].values
    angles = np.radians(features_df["angle"].values)

    if degree_only:
        w_let, w_conn, w_comm, w_cent, w_life = 0.0, 0.5, 0.0, 0.5, 0.0
    elif disable_let:
        w_let, w_conn, w_comm, w_cent, w_life = 0.0, 0.40, 0.30, 0.15, 0.15
    else:
        w_let, w_conn, w_comm, w_cent, w_life = 0.35, 0.25, 0.20, 0.10, 0.10

    for cluster_id in sorted(clusters_df["cluster"].unique()):
        member_indices = clusters_df[clusters_df["cluster"] == cluster_id]["vehicle_index"].values
        n_c = len(member_indices)

        if n_c == 1:
            idx = member_indices[0]
            cluster_heads.append({
                "cluster": cluster_id,
                "vehicle_index": int(idx),
                "speed": float(speeds[idx]),
                "intra_degree": 0,
                "ch_score": 1.0,
                "method": "MAL-ACH"
            })
            continue

        cluster_speeds = speeds[member_indices]
        cluster_speed_std = np.std(cluster_speeds)
        
        # Adaptive Hysteresis: larger margin during stable mobility, smaller during rapid changes
        if disable_hysteresis:
            adaptive_hysteresis = 0.0
        else:
            adaptive_hysteresis = 0.18 if cluster_speed_std <= 2.0 else 0.08

        sub_adj = adjacency[np.ix_(member_indices, member_indices)]
        tot_adj = np.sum(adjacency[member_indices, :], axis=1)

        scores = []
        for i, idx_i in enumerate(member_indices):
            # 1. Intra-cluster Connectivity
            intra_deg = np.sum(sub_adj[i])
            connectivity = intra_deg / float(n_c - 1)

            # 2. Overall Centrality
            total_deg = tot_adj[i]
            centrality = min(1.0, total_deg / 20.0)

            # 3. Link Expiration Time (LET)
            neighbors_in_cluster = np.where(sub_adj[i] == 1)[0]
            if len(neighbors_in_cluster) == 0:
                let_score = 0.0
            else:
                lets = []
                for j in neighbors_in_cluster:
                    idx_j = member_indices[j]
                    let_val = calculate_link_expiration_time(
                        positions[idx_i], speeds[idx_i], angles[idx_i],
                        positions[idx_j], speeds[idx_j], angles[idx_j],
                        R_c=R_c
                    )
                    lets.append(min(1.0, let_val / 60.0))
                let_score = np.mean(lets)

            # 4. DANMF Community Score
            if danmf_embeddings is not None:
                comm_val = danmf_embeddings[idx_i, cluster_id % danmf_embeddings.shape[1]]
                tot_comm = np.sum(danmf_embeddings[member_indices, cluster_id % danmf_embeddings.shape[1]]) + 1e-6
                comm_score = comm_val / tot_comm
            else:
                comm_score = 1.0 / n_c

            # 5. Tenure Lifetime Score
            if ch_lifetimes is not None and idx_i in ch_lifetimes:
                lifetime_score = min(1.0, ch_lifetimes[idx_i] / 15.0)
            else:
                lifetime_score = 0.0

            composite = (w_let * let_score + 
                         w_conn * connectivity + 
                         w_comm * comm_score + 
                         w_cent * centrality + 
                         w_life * lifetime_score)
            scores.append(composite)

        scores = np.array(scores)
        best_m_idx = np.argmax(scores)
        best_vehicle = member_indices[best_m_idx]

        # Apply Adaptive Hysteresis & Reachability Safety Constraints
        if previous_chs is not None and cluster_id in previous_chs:
            incumbent_veh = previous_chs[cluster_id]
            if incumbent_veh in member_indices:
                inc_m_idx = np.where(member_indices == incumbent_veh)[0][0]
                inc_score = scores[inc_m_idx]
                max_score = scores[best_m_idx]

                # 80% Reachability & Range Constraints
                inc_intra_deg = np.sum(sub_adj[inc_m_idx])
                inc_reachability = inc_intra_deg / float(n_c - 1) if n_c > 1 else 1.0

                inc_pos = positions[incumbent_veh]
                member_poss = positions[member_indices]
                max_dist = np.max(np.sqrt(np.sum((member_poss - inc_pos)**2, axis=1)))

                # Unsuitable if reachability < 80% or max distance > R_c (100m)
                is_unsuitable = (inc_reachability < 0.80) or (max_dist > R_c)

                if not is_unsuitable and (max_score - inc_score) < adaptive_hysteresis:
                    best_m_idx = inc_m_idx
                    best_vehicle = incumbent_veh

        cluster_heads.append({
            "cluster": cluster_id,
            "vehicle_index": int(best_vehicle),
            "speed": round(float(speeds[best_vehicle]), 2),
            "intra_degree": int(np.sum(sub_adj[best_m_idx])),
            "ch_score": round(float(scores[best_m_idx]), 4),
            "method": "MAL-ACH"
        })

    return pd.DataFrame(cluster_heads)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Mobility-Aware CH Selection")
    parser.add_argument("--scenario", type=str, default="100_10", choices=["100_10", "100_25", "500_10", "1000_10", "all"])
    args = parser.parse_args()

    s = args.scenario
    clusters = pd.read_csv(f"dataset/clusters_{s}.csv")
    features = pd.read_csv(f"dataset/features_{s}.csv")
    adjacency = pd.read_csv(f"dataset/adjacency_{s}.csv", header=None).values
    danmf_emb = pd.read_csv(f"dataset/embeddings_danmf_{s}.csv", header=None).values

    ch_df = select_mobility_aware_cluster_heads(clusters, features, adjacency, danmf_emb)
    print(f"\n========================================================")
    print(f" PROPOSED ENHANCEMENT: MAL-ACH CLUSTER HEAD SELECTION ({s})")
    print(f"========================================================")
    print(ch_df.to_string(index=False))
