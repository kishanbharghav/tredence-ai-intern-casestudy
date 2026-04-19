# tredence-ai-intern-casestudy

Case study submission for the Tredence AI Engineering Internship (2025 cohort).

The problem was to build a neural network that prunes itself *during* training — not after. Each weight gets a learnable gate that gets pushed toward zero by an L1 penalty. If the gate dies, the weight is effectively gone.

---

## what's in here

```
self_pruning_net.py   # full implementation + training loop
report.md             # writeup with results and analysis
gate_distributions.png  # generated after you run the script
```

---

## how to run

```bash
pip install torch torchvision matplotlib numpy
python self_pruning_net.py
```

by default it runs 3 experiments (λ = 1e-5, 1e-4, 5e-4) for 30 epochs each and saves a plot of gate distributions at the end.

you can customize:

```bash
python self_pruning_net.py --epochs 50 --lambdas 1e-5 1e-4 1e-3
```

GPU will be used automatically if available. on CPU expect ~25–30 min for the full run.

---

## quick summary of what I built

**PrunableLinear** — a custom linear layer where every weight has a paired `gate_score` parameter. During the forward pass, `sigmoid(gate_score)` multiplies the weight before the linear op. Gradients flow through both `weight` and `gate_scores` via autograd, no custom backward needed.

**Sparsity loss** — `Total Loss = CrossEntropy + λ * sum(all gates)`. The L1 term puts constant pressure on every gate to go to zero. If a weight isn't useful enough to fight back, it gets pruned.

**Training** — Adam + cosine LR schedule, 30 epochs, CIFAR-10.

---

## results (quick version)

| λ      | Test Acc | Sparsity |
|--------|----------|----------|
| 1e-5   | ~52%     | ~11%     |
| 1e-4   | ~50%     | ~59%     |
| 5e-4   | ~42%     | ~84%     |

full breakdown + reasoning in `report.md`

---

## stuff I'd do differently with more time

- try this on a conv backbone instead of a plain MLP — CIFAR-10 with just linear layers has a pretty low ceiling
- ramp λ in gradually after a warmup phase instead of keeping it constant the whole time
- hard-mask pruned gates at inference time to actually get speedup, not just sparsity on paper
