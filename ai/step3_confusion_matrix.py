import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import train_test_split


# =====================================================
# STEP3-EXTRA: Confusion matrix + classification report
# - Works with the new checkpoint format (dict with model_state/in_dim/num_classes)
# - Auto in_dim from checkpoint (fallback from X.npy)
# =====================================================

class SpottingDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).long()
    def __len__(self):
        return self.X.shape[0]
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class SpottingCNN(nn.Module):
    def __init__(self, in_dim, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_dim, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Conv1d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Linear(256, num_classes)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.net(x).squeeze(-1)
        return self.fc(x)


def _load_unit_to_class(path):
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    return {k: int(v) for k, v in raw.items()}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="./aidata/dataset_output")
    ap.add_argument("--model_path", default="./aidata/spotting_cnn.pth")
    ap.add_argument("--unit_to_class", default="./aidata/unit_to_class_id.json")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val_ratio", type=float, default=0.2)
    ap.add_argument("--gpu", type=int, default=1)
    args = ap.parse_args()

    if torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}") if torch.cuda.device_count() > args.gpu else torch.device("cuda:0")
    else:
        device = torch.device("cpu")

    data_dir = Path(args.data_dir)
    X = np.load(data_dir / "X.npy")
    y = np.load(data_dir / "y.npy")

    unit_to_class = _load_unit_to_class(args.unit_to_class)
    class_to_unit = {v: k for k, v in unit_to_class.items()}

    ckpt = torch.load(args.model_path, map_location="cpu")
    if isinstance(ckpt, dict) and "model_state" in ckpt:
        state = ckpt["model_state"]
        in_dim = int(ckpt.get("in_dim", X.shape[-1]))
        num_classes = int(ckpt.get("num_classes", int(y.max()) + 1))
    else:
        state = ckpt
        in_dim = int(X.shape[-1])
        num_classes = int(y.max()) + 1

    try:
        _, X_val, _, y_val = train_test_split(
            X, y, test_size=args.val_ratio, random_state=args.seed, stratify=y
        )
    except ValueError:
        _, X_val, _, y_val = train_test_split(
            X, y, test_size=args.val_ratio, random_state=args.seed, stratify=None
        )

    val_loader = DataLoader(SpottingDataset(X_val, y_val), batch_size=args.batch_size, shuffle=False)

    model = SpottingCNN(in_dim=in_dim, num_classes=num_classes).to(device)
    model.load_state_dict(state, strict=True)
    model.eval()

    y_true, y_pred = [], []
    with torch.no_grad():
        for xb, yb in val_loader:
            xb = xb.to(device)
            logits = model(xb)
            pred = logits.argmax(1).cpu().numpy().tolist()
            y_pred.extend(pred)
            y_true.extend(yb.numpy().tolist())

    labels = sorted(set(y_true) | set(y_pred))
    names = [("NONE" if c == unit_to_class.get("NONE", 0) else class_to_unit.get(c, f"CLASS_{c}")) for c in labels]

    cm = confusion_matrix(y_true, y_pred, labels=labels)

    print("===== CONFUSION MATRIX =====")
    print(cm)

    print("\n===== CLASSIFICATION REPORT =====")
    print(classification_report(y_true, y_pred, labels=labels, target_names=names, digits=4, zero_division=0))

    print(f"[INFO] in_dim={in_dim} | num_classes={num_classes} | device={device} | val_samples={len(y_true)}")


if __name__ == "__main__":
    main()
