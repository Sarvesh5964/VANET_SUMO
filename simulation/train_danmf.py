import os
import time
import argparse
import pandas as pd
import numpy as np
import torch
import torch.nn.functional as F

from dataset_temporal import load_temporal_graph_data
from danmf_model import DANMFWithAttention

def train_danmf_for_scenario(scenario, epochs=300, lr=0.01, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    os.makedirs("models", exist_ok=True)

    data = load_temporal_graph_data(scenario, window_size=5)
    x = data["x_seq"] # Pass 3D temporal feature sequence [N, T, 6]
    adjacency = data["adjacency"]
    raw_feat = torch.tensor(data["raw_features"], dtype=torch.float)
    num_nodes = data["x_current"].size(0)

    model = DANMFWithAttention(
        num_nodes=num_nodes,
        in_features=6,
        hidden_dims=[64, 32],
        out_embed_dim=8
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    print(f"\n========================================================")
    print(f" TRAINING DANMF + ATTENTION: SCENARIO {scenario}")
    print(f"========================================================")
    print(f"Nodes: {num_nodes} | Hidden Layers: [64, 32] | Out Embed: 8")
    print(f"Training for {epochs} epochs...")

    start_time = time.time()
    model.train()

    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()
        h_community, S, S_recon = model(x, adjacency, raw_feat)

        # Frobenius norm reconstruction loss
        recon_loss = F.mse_loss(S_recon, S)
        
        # Sparsity regularization on community embeddings
        sparsity_loss = torch.mean(h_community)
        
        loss = recon_loss + 0.01 * sparsity_loss
        loss.backward()
        optimizer.step()

        # Enforce non-negativity via projection clamp
        with torch.no_grad():
            for layer in model.encoder_layers:
                layer.weight.clamp_(min=0.0)
            for layer in model.decoder_layers:
                layer.weight.clamp_(min=0.0)

        if epoch % 50 == 0 or epoch == epochs:
            print(f"Epoch {epoch:03d} | Total Loss: {loss.item():.6f} (Recon: {recon_loss.item():.6f})")

    elapsed = time.time() - start_time
    save_path = f"models/danmf_{scenario}.pth"
    torch.save(model.state_dict(), save_path)

    # Generate and export embeddings
    model.eval()
    with torch.no_grad():
        embeddings, _ = model.encode(x, adjacency, raw_feat)
        emb_np = embeddings.cpu().numpy()

    out_csv = f"dataset/embeddings_danmf_{scenario}.csv"
    pd.DataFrame(emb_np).to_csv(out_csv, index=False, header=False)

    print(f"\n[DONE] DANMF + Attention training completed in {elapsed:.2f}s!")
    print(f"  Model saved to     : {save_path}")
    print(f"  Embeddings saved to: {out_csv} (shape: {emb_np.shape})\n")

    return {
        "Scenario": scenario,
        "Model": "DANMF+Attention",
        "Loss_after_300_Epochs": round(loss.item(), 6),
        "Training_Time_seconds": round(elapsed, 2)
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DANMF + Attention model")
    parser.add_argument("--scenario", type=str, default="all", choices=["100_10", "100_25", "500_10", "1000_10", "all"])
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=0.01)
    args = parser.parse_args()

    scenarios = ["100_10", "100_25", "500_10", "1000_10"] if args.scenario == "all" else [args.scenario]
    for s in scenarios:
        train_danmf_for_scenario(s, epochs=args.epochs, lr=args.lr)
