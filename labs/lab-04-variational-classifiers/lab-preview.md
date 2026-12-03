[Download the Jupyter notebook](lab.ipynb)

# Lab 4 · Variational Quantum Classifiers
Daniel Justice · Carnegie Mellon University · 17-620 Quantum Machine Learning · Fall 2026

**Ungraded guided practice. No submission or Canvas upload is required.**

In Lab 3, you used a fixed quantum circuit to measure similarity, then trained an SVM on those similarities. In this lab, you’ll use the labels to train the circuit angles themselves. Follow one point through the classifier, then compare what the trained circuit and a small multilayer perceptron (MLP) learn from the same data.

**Before class, run the imports cell.** Use a Python 3.11 or 3.12 Jupyter kernel. If an import fails, run `%pip install "pennylane>=0.43,<0.46" "torch>=2.5,<3" scikit-learn matplotlib` and restart the kernel. Allow time for the first PyTorch download. The lab uses PennyLane’s local CPU simulator.

```python
import matplotlib.pyplot as plt
import numpy as np
import pennylane as qml
import torch
from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn

torch.set_num_threads(1)
```

```python
def make_data(split_seed):
    features, labels = make_moons(n_samples=240, noise=0.22, random_state=120)
    train, holdout = train_test_split(
        np.arange(len(labels)), test_size=0.40, stratify=labels, random_state=split_seed
    )
    valid, test = train_test_split(
        holdout, test_size=0.50, stratify=labels[holdout], random_state=split_seed
    )
    scaler = StandardScaler().fit(features[train])

    def tensors(rows):
        x = torch.tensor(scaler.transform(features[rows]), dtype=torch.float64)
        y = torch.tensor(labels[rows], dtype=torch.float64)
        return x, y

    return tensors(train), tensors(valid), tensors(test)
```

## 1. Inspect the data (10 min)

Plot the training points. Where would a straight line struggle to separate the two moons?

We reserve 60% of the points for training, 20% for validation, and 20% for testing. We fit the scaler on the training points and apply it to all three sets. The circuit uses each point’s two standardized features as rotation angles in radians.

```python
train, valid, test = make_data(split_seed=42)
x, y = train
plt.scatter(x[:, 0], x[:, 1], c=y, cmap="coolwarm", s=20)
plt.xlabel("Standardized feature 0")
plt.ylabel("Standardized feature 1")
plt.show()
```

## 2. Build and inspect a classifier (20 min)

The circuit applies the same sequence of gates twice. In each block, it uses one $R_Y$ gate per wire to encode the input, then applies trainable $R_Z$ and $R_Y$ rotations to each wire. A CNOT from wire 0 to wire 1 closes the block. The second block encodes the same input with its own trainable angles.

Complete the QNode by returning the expectation of Pauli Z on wire 1. That expectation, $m=\langle Z_1\rangle$, lies in $[-1,1]$. The classical readout learns a gain $g$ and a bias $b$ and uses them to compute the logit $gm+b$. The classifier predicts class 1 when the logit is zero or positive.

```python
def make_circuit(depth):
    device = qml.device("default.qubit", wires=2)

    @qml.qnode(device, interface="torch", diff_method="backprop")
    def circuit(x, angles):
        for layer in range(depth):
            for wire in range(2):
                qml.RY(x[..., wire], wires=wire)
                qml.RZ(angles[layer, wire, 0], wires=wire)
                qml.RY(angles[layer, wire, 1], wires=wire)
            qml.CNOT(wires=[0, 1])

        # TODO: Return the expectation of Pauli Z on wire 1.
        raise NotImplementedError("Add the measurement on wire 1.")

    return circuit
```

```python
class VQC(nn.Module):
    def __init__(self, depth):
        super().__init__()
        self.circuit = make_circuit(depth)
        self.angles = nn.Parameter(0.3 * torch.randn(depth, 2, 2, dtype=torch.float64))
        self.gain = nn.Parameter(torch.tensor(2.0, dtype=torch.float64))
        self.bias = nn.Parameter(torch.tensor(0.0, dtype=torch.float64))

    def forward(self, x):
        return self.gain * self.circuit(x, self.angles) + self.bias


def make_mlp():
    return nn.Sequential(nn.Linear(2, 4), nn.Tanh(), nn.Linear(4, 1), nn.Flatten(0)).double()


def parameter_count(model):
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
```

### Follow one point through the model

Run the next cell. Find the first training point’s two feature values in the blue columns of both blocks. Then find the trainable rotations in orange, the two CNOTs, and the final measurement. Use the numbers below the diagram to trace the expectation through the logit to the predicted class.

The point belongs to class 1. Before you take one optimizer step, predict which way its logit should move. Could the loss decrease while the predicted class stays the same? Check your prediction against both plots.

```python
torch.manual_seed(8)
probe = VQC(depth=2)
example_x, example_y = train[0][0], train[1][0]
with torch.no_grad():
    expectation = probe.circuit(example_x, probe.angles).item()
    logit = probe(example_x).item()

fig, ax = qml.draw_mpl(probe.circuit, decimals=2)(example_x, probe.angles)
# Each block occupies four drawing columns: input, RZ, RY, CNOT.
for block in range(2):
    start = 4 * block
    ax.axvspan(start - 0.38, start + 0.38, color="#2674bf", alpha=0.16, zorder=-1)
    ax.axvspan(start + 0.62, start + 2.38, color="#d38228", alpha=0.18, zorder=-1)
    ax.text(start + 1.5, 1.08, f"Block {block + 1}", ha="center",
            transform=ax.get_xaxis_transform(), fontweight="bold")
ax.text(8, 1.08, "Readout", ha="center", transform=ax.get_xaxis_transform())
ax.text(0, -0.03,
        "Blue columns: input RY     Orange columns: trainable RZ and RY",
        transform=ax.transAxes, va="top")
ax.text(0, -0.13,
        f"Expectation {expectation:+.3f}  →  logit {logit:+.3f}  →  "
        f"class {int(logit >= 0)}    (true class {int(example_y.item())})",
        transform=ax.transAxes, va="top")
plt.show()
```

```python
optimizer = torch.optim.Adam(probe.parameters(), lr=0.05)
example_loss = nn.BCEWithLogitsLoss()
before = {name: parameter.detach().clone() for name, parameter in probe.named_parameters()}
optimizer.zero_grad()
logit_before = probe(example_x)
loss_before = example_loss(logit_before, example_y)
loss_before.backward()
for name, parameter in probe.named_parameters():
    assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
    print(f"{name}: gradient norm {parameter.grad.norm().item():.3f}")
optimizer.step()
with torch.no_grad():
    logit_after = probe(example_x)
    loss_after = example_loss(logit_after, example_y)
    for name, parameter in probe.named_parameters():
        print(f"{name}: change norm {(parameter - before[name]).norm().item():.3f}")

fig, axes = plt.subplots(1, 2, figsize=(8, 3), constrained_layout=True)
stages = ["Before", "After one step"]
axes[0].plot(stages, [logit_before.item(), logit_after.item()], "o-", color="tab:blue")
axes[0].axhline(0, color="0.4", linestyle="--", label="Class threshold")
axes[0].set_ylabel("Logit")
axes[0].legend()
axes[1].plot(stages, [loss_before.item(), loss_after.item()], "o-", color="tab:orange")
axes[1].set_ylabel("Loss on this example")
plt.show()
```

## 3. Train and compare (25 min)

Complete the training loop. In three lines, compute the loss from the logits and labels, backpropagate, and take an optimizer step. PennyLane differentiates the simulated circuit. The MLP takes the same two features, passes them through four tanh units, and returns one logit. Both models pass their raw logits to the same binary cross-entropy loss.

Train both models from fresh initializations on the same training rows and evaluate them on the same validation rows. Before running the comparison, predict which model will have lower validation loss after 60 updates. Which curves tell you whether a drop in training loss carries over to validation? The horizontal axis counts updates. Each model can take a different amount of time per update.

```python
loss_fn = nn.BCEWithLogitsLoss()


@torch.no_grad()
def evaluate(model, dataset):
    x, y = dataset
    logits = model(x)
    accuracy = ((logits >= 0) == y.bool()).double().mean().item()
    return loss_fn(logits, y).item(), accuracy


def fit(model, train, valid, epochs=60, lr=0.05):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    x, y = train
    history = []
    for _ in range(epochs):
        optimizer.zero_grad()
        logits = model(x)

        # TODO: Compute BCE from logits and labels, call backward(), then take an optimizer step.
        raise NotImplementedError("Complete the three training lines.")
        history.append((evaluate(model, train)[0], evaluate(model, valid)[0]))
    return np.array(history)
```

```python
torch.manual_seed(8)
models = {"VQC (2 blocks)": VQC(2), "MLP": make_mlp()}
fig, ax = plt.subplots(figsize=(7, 4))
model_colors = {"VQC (2 blocks)": "tab:blue", "MLP": "tab:orange"}
for label, model in models.items():
    history = fit(model, train, valid)
    ax.plot(np.arange(1, len(history) + 1), history[:, 0], "--", color=model_colors[label], label=f"{label} train")
    ax.plot(np.arange(1, len(history) + 1), history[:, 1], color=model_colors[label], label=f"{label} validation")
    print(f"{label}: {parameter_count(model)} parameters; validation accuracy {evaluate(model, valid)[1]:.3f}")
ax.set(xlabel="Optimizer update", ylabel="Binary cross-entropy")
ax.legend()
plt.tight_layout()
plt.show()
```

### Compare the decision boundaries

The background shows each model’s predicted class across the feature plane. The boundary marks where the logit crosses zero. The points show the training examples and their true labels.

Find a region where the models predict different classes. How many training points do you see there? Could both models score the same on the test set even though their boundaries differ?

```python
x, y = train
grid_x, grid_y = np.meshgrid(
    np.linspace(x[:, 0].min().item() - 0.4, x[:, 0].max().item() + 0.4, 100),
    np.linspace(x[:, 1].min().item() - 0.4, x[:, 1].max().item() + 0.4, 100),
)
grid = torch.tensor(np.column_stack([grid_x.ravel(), grid_y.ravel()]), dtype=torch.float64)
fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharex=True, sharey=True, constrained_layout=True)
for ax, (label, model) in zip(axes, models.items()):
    with torch.no_grad():
        logits = model(grid).numpy().reshape(grid_x.shape)
    ax.contourf(grid_x, grid_y, logits >= 0, levels=[-0.5, 0.5, 1.5],
                colors=["#b5cff2", "#f4b8a9"], alpha=0.65)
    if logits.min() < 0 < logits.max():
        ax.contour(grid_x, grid_y, logits, levels=[0], colors="0.2", linewidths=1.4)
    for class_id, color, marker in [(0, "#24538b", "o"), (1, "#9b372b", "^")]:
        points = x[y == class_id]
        ax.scatter(points[:, 0], points[:, 1], c=color, marker=marker, s=16, label=f"Class {class_id}")
    ax.set(title=label, xlabel="Standardized feature 0", aspect="equal")
axes[0].set_ylabel("Standardized feature 1")
axes[1].legend(loc="upper right")
plt.show()
```

## 4. Evaluate the frozen models (15 min)

Keep both trained models and their settings fixed. Evaluate them once on the held-out test set. Compare their accuracies and the number of examples each model gets right.

Would you expect the same result on a different split? What would you need to measure before claiming that a QPU would run this workload faster or at lower cost?

```python
for label, model in models.items():
    _, accuracy = evaluate(model, test)
    print(f"{label}: held-out accuracy {accuracy:.3f} ({round(accuracy * len(test[1]))}/{len(test[1])})")

with torch.no_grad():
    vqc_prediction = (models["VQC (2 blocks)"](test[0]) >= 0).numpy()
    mlp_prediction = (models["MLP"](test[0]) >= 0).numpy()
test_labels = test[1].bool().numpy()

```

### What does accuracy hide? (5 min within Part 4)

The two prediction arrays and the label array put the same test examples in the same order. In each array, `True` means class 1.

Compare the arrays element by element. Use `&` to combine Boolean comparisons and build three masks. Mark the rows where the models disagree, the rows where only the VQC is wrong, and the rows where only the MLP is wrong. Count each mask and look up the test row indices for the two kinds of error.

Use those counts to explain how two models can earn the same accuracy while getting different examples wrong.

```python
# TODO: Replace each blank with a Boolean comparison or combination.
# disagree = ...
# vqc_only_wrong = ...
# mlp_only_wrong = ...
raise NotImplementedError("Complete the three Boolean masks, then remove this line.")

print(f"Disagreements: {disagree.sum()} of {len(test_labels)}")
print("Only VQC wrong, test row indices:", np.flatnonzero(vqc_only_wrong))
print("Only MLP wrong, test row indices:", np.flatnonzero(mlp_only_wrong))
```

### Exit question

What did the accuracy scores hide? Point to a disagreement or use your counts to support your answer. Then name one quantity the VQC learned from the training labels.

## Optional extension · Sample the readout (5 min)

Keep the trained VQC fixed. For each example, use its exact expectation to generate ideal Z measurement outcomes with 32 shots, then with 256 shots. Repeat each shot budget 100 times and count how often the sampled prediction differs from the exact prediction.

Which points flip most often? Use their distance from the class threshold to explain what you see.

```python
model = models["VQC (2 blocks)"]
with torch.no_grad():
    measurement = model.circuit(test[0], model.angles).numpy()
    p_zero = np.clip((1 + measurement) / 2, 0, 1)
    exact_logits = model(test[0]).numpy()
    ideal = exact_logits >= 0
    gain, bias = model.gain.item(), model.bias.item()

rng = np.random.default_rng(5)
fig, ax = plt.subplots(figsize=(7, 3), constrained_layout=True)
for shots, marker in [(32, "o"), (256, "x")]:
    zero_counts = rng.binomial(shots, p_zero, size=(100, len(p_zero)))
    estimates = 2 * zero_counts / shots - 1
    sampled = gain * estimates + bias >= 0
    disagreement = np.mean(sampled != ideal, axis=0)
    ax.scatter(np.abs(exact_logits), disagreement, marker=marker, alpha=0.7, label=f"{shots} shots")
    print(f"{shots} shots: mean prediction disagreement = {disagreement.mean():.3f}")
ax.set(xlabel="Distance from class threshold (absolute exact logit)",
       ylabel="Fraction of predictions flipped")
ax.legend()
plt.show()
```
