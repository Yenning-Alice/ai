import os
import math
import random
import numpy as np
import pandas as pd

import torch
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from Model.model import Classifier


SEED        = 42
HIDDEN_DIM  = 100
NUM_LAYERS  = 3
DROPOUT     = 0.3


def make_seed(seed):
    '''
    Set all random seeds (Python, NumPy, PyTorch) to ensure reproducible results.
    '''
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def inference_main():
    '''
    Run full inference pipeline:

    Steps:
        1. Load preprocessed graph (node features, edge_index, mapping).
        2. Build feature matrix for all accounts and standardize.
        3. Load trained GNN model and best threshold.
        4. Predict fraud probability for all nodes.
        5. Apply threshold to prediction accounts and generate
           "Results/submission.csv" with columns: acct, label.
    '''
    make_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    obj = torch.load("Cache/preprocessed_graph.pt", map_location="cpu", weights_only=False)
    feat_df    = obj["feat_df"].copy()
    edge_index = obj["edge_index"]
    mapping    = obj["mapping"]

    feat_df["acct"] = feat_df["acct"].astype(str)

    predict_df       = pd.read_csv("Dataset/acct_predict.csv")
    predict_acct_col = mapping.get("predict_acct", "acct")
    predict_accounts = set(predict_df[predict_acct_col].astype(str))

    print("[Load] Predict list...")
    predict_list = list(tqdm(predict_df[predict_acct_col].astype(str).tolist()))

    all_accounts    = pd.Index(feat_df["acct"].astype(str).unique())
    account_id_map  = {acct: i for i, acct in enumerate(all_accounts)}
    feature_cols    = [c for c in feat_df.columns if c != "acct"]

    X = (
        feat_df.set_index("acct")
        .loc[all_accounts][feature_cols]
        .astype(np.float32)
        .values
    )

    labeled_df = feat_df[
        (feat_df["is_esun"] == 1) & (~feat_df["acct"].isin(predict_accounts))
    ].copy()

    train_nodes = np.array(
        [account_id_map[a] for a in labeled_df["acct"].astype(str)],
        dtype=np.int64
    )

    # Standardize features using labeled nodes only
    scaler = StandardScaler()
    X[train_nodes] = scaler.fit_transform(X[train_nodes])
    mean  = scaler.mean_
    scale = getattr(scaler, "scale_", (scaler.var_ + 1e-9)**0.5)

    mask = ~np.isin(np.arange(len(X)), train_nodes)
    X[mask] = np.clip((X[mask] - mean) / (scale + 1e-12), -5, 5)

    X_t     = torch.from_numpy(X).to(device)
    edge_t  = edge_index.to(device)

    model = Classifier(X.shape[1], HIDDEN_DIM, NUM_LAYERS, DROPOUT).to(device)

    state = torch.load("Cache/best_model.pth", map_location=device)
    model.load_state_dict(state)
    model.eval()

    with open("Cache/best_threshold.txt", "r") as f:
        best_thr = float(f.read().strip())

    print(f"[Inference] Loaded threshold = {best_thr:.4f}")

    print("[Inference] Predicting full graph...")
    with torch.no_grad():
        logits   = model(X_t, edge_t)
        prob_all = torch.sigmoid(logits).cpu().numpy()

    print("[Output] Generating submission...")
    os.makedirs("Results", exist_ok=True)

    out_acct  = []
    out_label = []

    for acct in tqdm(predict_list):
        if acct in account_id_map:
            idx   = account_id_map[acct]
            label = int(prob_all[idx] >= best_thr)
        else:
            label = 0

        out_acct.append(acct)
        out_label.append(label)

    out_df = pd.DataFrame({"acct": out_acct, "label": out_label})
    out_df.to_csv("Results/submission.csv", index=False)

    print(f"[Inference] thr={best_thr:.4f}, Pred_pos={sum(out_label)}")
    print("Output saved to Results/submission.csv")


if __name__ == "__main__":
    inference_main()
