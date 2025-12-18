import json
from pathlib import Path
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight


# =====================================================
# STEP3: Train 1D-CNN sign-spotting classifier
# - Auto in_dim from X.npy (no hard-coded 170/215)
# - num_classes = max(y)+1 (stable)
# - Saves checkpoint with in_dim/num_classes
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
        self.in_dim = int(in_dim)
        self.num_classes = int(num_classes)

        self.net = nn.Sequential(
            nn.Conv1d(self.in_dim, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),

            nn.Conv1d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),

            nn.AdaptiveAvgPool1d(1)
        )
        self.fc = nn.Linear(256, self.num_classes)

    def forward(self, x):
        # x: (B, W, D) -> (B, D, W)
        x = x.permute(0, 2, 1)
        x = self.net(x).squeeze(-1)
        return self.fc(x)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="./aidata/dataset_output")
    ap.add_argument("--model_out", default="./aidata/spotting_cnn.pth")

    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val_ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gpu", type=int, default=1, help="CUDA device index (e.g., 1 for cuda:1)")
    ap.add_argument("--num_workers", type=int, default=2)

    args = ap.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    if torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}") if torch.cuda.device_count() > args.gpu else torch.device("cuda:0")
    else:
        device = torch.device("cpu")

    data_dir = Path(args.data_dir)
    X = np.load(data_dir / "X.npy")
    y = np.load(data_dir / "y.npy")

    in_dim = int(X.shape[-1])
    num_classes = int(y.max()) + 1

    print(f"Loaded X: {X.shape}, y: {y.shape}")
    print(f"in_dim={in_dim} | num_classes={num_classes} | device={device}")

    # Stratified split if possible
    try:
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=args.val_ratio, random_state=args.seed, stratify=y
        )
    except ValueError:
        # If any class has too few samples for stratify
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=args.val_ratio, random_state=args.seed, stratify=None
        )

    train_ds = SpottingDataset(X_train, y_train)
    val_ds = SpottingDataset(X_val, y_val)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    # Class weights (robust to missing classes)
    present = np.unique(y_train)
    weights_present = compute_class_weight(class_weight="balanced", classes=present, y=y_train)
    w = np.ones((num_classes,), dtype=np.float32)
    for c, wc in zip(present, weights_present):
        w[int(c)] = float(wc)
    w = torch.tensor(w, dtype=torch.float32, device=device)

    model = SpottingCNN(in_dim=in_dim, num_classes=num_classes).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss(weight=w)

    best_val_acc = 0.0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        # ---- train ----
        model.train()
        train_correct, train_total = 0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            train_correct += (logits.argmax(1) == yb).sum().item()
            train_total += yb.size(0)

        train_acc = train_correct / max(train_total, 1)

        # ---- val ----
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device, non_blocking=True), yb.to(device, non_blocking=True)
                logits = model(xb)
                val_correct += (logits.argmax(1) == yb).sum().item()
                val_total += yb.size(0)
        val_acc = val_correct / max(val_total, 1)

        print(f"[Epoch {epoch:03d}] Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    ckpt = {
        "model_state": best_state if best_state is not None else {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "in_dim": in_dim,
        "num_classes": num_classes,
        "best_val_acc": float(best_val_acc),
        "train_class_counts": dict(Counter(map(int, y_train.tolist()))),
        "val_class_counts": dict(Counter(map(int, y_val.tolist()))),
    }

    out_path = Path(args.model_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, out_path)

    print("===== TRAINING COMPLETED =====")
    print(f"Best Val Acc: {best_val_acc:.4f}")
    print(f"Saved model to: {out_path}")


if __name__ == "__main__":
    main()
