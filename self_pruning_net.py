"""
Self-Pruning Neural Network on CIFAR-10
Case Study Submission - Tredence AI Engineering Internship

Approach: Each weight in every linear layer has a learnable "gate" scalar.
Gates go through sigmoid so they stay in [0,1]. L1 penalty on gates
encourages them to collapse toward 0, effectively pruning those weights.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import numpy as np
import argparse
import os

# ── reproducibility ──────────────────────────────────────────────────────────
torch.manual_seed(42)
np.random.seed(42)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")


# ─────────────────────────────────────────────────────────────────────────────
# Part 1 – PrunableLinear
# ─────────────────────────────────────────────────────────────────────────────

class PrunableLinear(nn.Module):
    """
    Drop-in replacement for nn.Linear that multiplies each weight by a
    learnable gate (sigmoid of a raw score). A gate near 0 means the
    corresponding weight contributes almost nothing → effectively pruned.
    
    Gradient flow:
        dL/d(gate_scores) = dL/d(output) · x^T · weight  ·  σ'(gate_scores)
        dL/d(weight)      = dL/d(output) · x^T · gates
    Both paths are handled automatically by autograd since we only use
    standard differentiable ops (sigmoid, element-wise mul, F.linear).
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # standard weight + bias
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias   = nn.Parameter(torch.zeros(out_features))

        # one gate score per weight, same shape
        # initialise near 1 so gates start open (network trains normally at first)
        self.gate_scores = nn.Parameter(torch.ones(out_features, in_features))

        nn.init.kaiming_uniform_(self.weight, a=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gates         = torch.sigmoid(self.gate_scores)          # ∈ (0, 1)
        pruned_weight = self.weight * gates                       # element-wise mask
        return F.linear(x, pruned_weight, self.bias)

    def get_gates(self) -> torch.Tensor:
        """Return current gate values (detached, for logging)."""
        with torch.no_grad():
            return torch.sigmoid(self.gate_scores).cpu()

    def sparsity_loss(self) -> torch.Tensor:
        """L1 norm of gates for this layer."""
        return torch.sigmoid(self.gate_scores).sum()

    def extra_repr(self) -> str:
        return f"in={self.in_features}, out={self.out_features}"


# ─────────────────────────────────────────────────────────────────────────────
# Network definition
# ─────────────────────────────────────────────────────────────────────────────

class PrunableNet(nn.Module):
    """
    Simple 3-hidden-layer MLP on CIFAR-10 (3072 → 512 → 256 → 128 → 10).
    Every linear layer is prunable. BatchNorm and ReLU stay standard.
    """

    def __init__(self):
        super().__init__()
        self.fc1  = PrunableLinear(3072, 512)
        self.bn1  = nn.BatchNorm1d(512)
        self.fc2  = PrunableLinear(512, 256)
        self.bn2  = nn.BatchNorm1d(256)
        self.fc3  = PrunableLinear(256, 128)
        self.bn3  = nn.BatchNorm1d(128)
        self.fc4  = PrunableLinear(128, 10)
        self.drop = nn.Dropout(0.3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)              # flatten 3×32×32
        x = self.drop(F.relu(self.bn1(self.fc1(x))))
        x = self.drop(F.relu(self.bn2(self.fc2(x))))
        x = F.relu(self.bn3(self.fc3(x)))
        return self.fc4(x)

    def prunable_layers(self):
        return [m for m in self.modules() if isinstance(m, PrunableLinear)]

    def total_sparsity_loss(self) -> torch.Tensor:
        return sum(layer.sparsity_loss() for layer in self.prunable_layers())

    def sparsity_level(self, threshold: float = 1e-2) -> float:
        """% of weights whose gate < threshold (i.e. effectively pruned)."""
        all_gates = torch.cat([l.get_gates().flatten() for l in self.prunable_layers()])
        pruned    = (all_gates < threshold).sum().item()
        return 100.0 * pruned / all_gates.numel()

    def all_gate_values(self) -> np.ndarray:
        all_gates = torch.cat([l.get_gates().flatten() for l in self.prunable_layers()])
        return all_gates.numpy()


# ─────────────────────────────────────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────────────────────────────────────

def get_cifar10(batch_size: int = 256):
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2023, 0.1994, 0.2010)

    train_tf = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    train_ds = torchvision.datasets.CIFAR10(root="./data", train=True,  download=True, transform=train_tf)
    test_ds  = torchvision.datasets.CIFAR10(root="./data", train=False, download=True, transform=test_tf)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=2, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)
    return train_loader, test_loader


# ─────────────────────────────────────────────────────────────────────────────
# Part 3 – Training loop
# ─────────────────────────────────────────────────────────────────────────────

def train_one_epoch(model, loader, optimizer, lam, scaler=None):
    model.train()
    total_loss = total_cls = total_sp = correct = seen = 0

    for imgs, labels in loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()

        if scaler is not None:
            with torch.cuda.amp.autocast():
                logits  = model(imgs)
                cls_loss = F.cross_entropy(logits, labels)
                sp_loss  = model.total_sparsity_loss()
                loss     = cls_loss + lam * sp_loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits   = model(imgs)
            cls_loss = F.cross_entropy(logits, labels)
            sp_loss  = model.total_sparsity_loss()
            loss     = cls_loss + lam * sp_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        total_loss += loss.item()  * imgs.size(0)
        total_cls  += cls_loss.item() * imgs.size(0)
        total_sp   += sp_loss.item()  * imgs.size(0)
        preds       = logits.argmax(dim=1)
        correct    += (preds == labels).sum().item()
        seen       += imgs.size(0)

    n = seen
    return total_loss/n, total_cls/n, total_sp/n, correct/n


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    correct = seen = 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        preds  = model(imgs).argmax(dim=1)
        correct += (preds == labels).sum().item()
        seen    += imgs.size(0)
    return correct / seen


def run_experiment(lam: float, epochs: int = 30, batch_size: int = 256):
    print(f"\n{'='*55}")
    print(f"  λ = {lam}   |   {epochs} epochs")
    print(f"{'='*55}")

    train_loader, test_loader = get_cifar10(batch_size)
    model     = PrunableNet().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler    = torch.cuda.amp.GradScaler() if DEVICE == "cuda" else None

    for epoch in range(1, epochs + 1):
        tr_loss, cls_l, sp_l, tr_acc = train_one_epoch(model, train_loader, optimizer, lam, scaler)
        scheduler.step()

        if epoch % 5 == 0 or epoch == 1:
            test_acc = evaluate(model, test_loader)
            sparsity = model.sparsity_level()
            print(f"  epoch {epoch:3d} | loss {tr_loss:.4f} "
                  f"(cls {cls_l:.4f} sp {sp_l:.4f}) "
                  f"| train {tr_acc*100:.1f}% | test {test_acc*100:.1f}% "
                  f"| sparsity {sparsity:.1f}%")

    final_test  = evaluate(model, test_loader)
    final_spars = model.sparsity_level()
    gate_vals   = model.all_gate_values()

    print(f"\n  ✓ Final → test acc: {final_test*100:.2f}%  |  sparsity: {final_spars:.2f}%")
    return final_test, final_spars, gate_vals, model


# ─────────────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────────────

def plot_gate_distributions(results: dict, save_path: str = "gate_distributions.png"):
    """
    For each lambda, plot a histogram of gate values.
    A good result = big spike near 0, smaller cluster elsewhere.
    """
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4), sharey=False)
    if n == 1:
        axes = [axes]

    for ax, (lam, (acc, sparsity, gate_vals, _)) in zip(axes, results.items()):
        ax.hist(gate_vals, bins=80, color="#4A90D9", edgecolor="none", alpha=0.85)
        ax.set_title(f"λ = {lam}\nacc={acc*100:.1f}%  sparsity={sparsity:.1f}%", fontsize=11)
        ax.set_xlabel("Gate value")
        ax.set_ylabel("Count")
        ax.axvline(x=0.01, color="red", linestyle="--", linewidth=1, label="prune threshold")
        ax.legend(fontsize=8)

    fig.suptitle("Gate Value Distributions – Self-Pruning Network", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"\nPlot saved → {save_path}")
    plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs",     type=int,   default=30)
    parser.add_argument("--batch_size", type=int,   default=256)
    parser.add_argument("--lambdas",    type=float, nargs="+", default=[1e-5, 1e-4, 5e-4])
    args = parser.parse_args()

    results = {}
    for lam in args.lambdas:
        results[lam] = run_experiment(lam, epochs=args.epochs, batch_size=args.batch_size)

    # summary table
    print("\n" + "="*55)
    print(f"{'Lambda':<12} {'Test Acc (%)':>14} {'Sparsity (%)':>14}")
    print("-"*42)
    for lam, (acc, sparsity, _, _) in results.items():
        print(f"{lam:<12} {acc*100:>14.2f} {sparsity:>14.2f}")
    print("="*55)

    # pick the model with highest sparsity that still > 45% accuracy for the plot
    best_lam = max(
        results,
        key=lambda l: results[l][1] if results[l][0] > 0.45 else -1
    )
    print(f"\nBest tradeoff model: λ = {best_lam}")
    plot_gate_distributions(results)
