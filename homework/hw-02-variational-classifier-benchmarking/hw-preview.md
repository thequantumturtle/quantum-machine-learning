[Download the Jupyter notebook](hw.ipynb)

# Homework 2 · Benchmarking Variational Quantum Classifiers
Daniel Justice · Carnegie Mellon University · 17-620 Quantum Machine Learning · Fall 2026

**100 points.** Submit this executed notebook to Canvas with source code, visible outputs, and written answers in Markdown cells. Restart the kernel and run all cells before uploading. See Canvas for the due date.

**Question.** Does adding a second circuit block improve validation performance, and how does the selected VQC compare with the classical MLP on held-out data? You will also measure how finite-shot readout changes the selected model’s predictions.

Use a Python 3.11 or 3.12 Jupyter kernel with PennyLane, PyTorch, scikit-learn, and matplotlib. In a fresh kernel, install missing packages with `%pip install "pennylane>=0.43,<0.46" "torch>=2.5,<3" scikit-learn matplotlib`, then restart the kernel. The notebook runs on CPU with PennyLane's local simulator.

Use splits 11, 22, and 33. Within each split use the supplied training, validation, and test partitions for every model, 60 full-batch Adam steps, learning rate 0.05, and initialization seed `100 + split_seed` reset before constructing each model. Keep the supplied preprocessing, loss, and MLP architecture. Use validation accuracy after the 60th update to choose VQC depth *within each split*, breaking ties in favor of depth one. Freeze all choices before the test evaluation. These are three repeated splits of the same dataset, not three independent datasets.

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

## A. Implement and explain the VQC (25 points)
Complete the QNode with exactly this block: for each wire apply input $R_Y$, then trainable $R_Z$ and $R_Y$. Apply CNOT with wire 0 as control and wire 1 as target. Repeat the entire block according to the depth argument and return the expectation of $Z$ on wire 1. Keep the classical affine readout. Draw the two-block circuit for one example. Verify the logit batch shape and print the norm of the gradient with respect to the circuit angles for one training batch. Check that all entries in that gradient are finite. Explain which angles depend on the data, which parameters get trained, and why the output of the quantum circuit differs from the logit.

```python
def make_circuit(depth):
    device = qml.device("default.qubit", wires=2)

    @qml.qnode(device, interface="torch", diff_method="backprop")
    def circuit(x, angles):
        # TODO: Add the blocks and measured observable.
        # x[..., wire] supports a single row or a batch.
        raise NotImplementedError("Implement the circuit.")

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

```python
train, valid, test = make_data(11)
# TODO: Draw a circuit and check the logit shape and a finite circuit gradient.
```

**Explanation.** Write your answer here.

## B. Train and select using validation data (30 points)
Complete the training loop and experiment. Train depth-one VQC, depth-two VQC, and the provided MLP on each split. For all nine runs, report parameter count and validation accuracy after the 60th update. Record training and validation loss after each update so the curves use the same weights. Plot training and validation loss for the three candidates on split 11. List the selected depth for each split and explain the tie rule. Use the parameter counts to explain one limitation of interpreting this as a capacity-matched or equally tuned comparison.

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
        raise NotImplementedError("Complete the optimization step and record both losses.")
    return np.array(history)
```

```python
# TODO: Fit each candidate on each split, log validation results, select depth, and plot split 11.
```

**Interpretation.** Write your answer here.

## C. Evaluate and interpret (30 points)
For each split report test accuracy and the number correct out of 48 for the selected VQC and the MLP. Report each model’s mean and range across splits. Describe whether the accuracy gap favors the same model on every split. Explain why the three test scores are dependent, and name one follow-up experiment that could strengthen a claim about generalization. State what additional measurements would be needed to claim a hardware speedup.

```python
# TODO: Evaluate the frozen models, then summarize the test scores.
```

**Interpretation.** Write your answer here.

## D. Measure finite-shot sensitivity (15 points)
On split 11, retain the frozen selected VQC. Simulate ideal $Z_1$ measurements at 32 and 256 shots per test example using 100 repeats per budget. Use a binomial sampler with NumPy seed 5. Convert the exact expectation $m$ to the probability of a +1 outcome, convert each sampled count back to an expectation, then apply the trained gain, bias, and threshold. Report mean disagreement with exact predictions for both budgets, and briefly explain what this measures and one hardware effect the experiment leaves out.

```python
# TODO: Simulate ideal readout with a binomial sampler and report disagreement.
```

**Interpretation.** Write your answer here.
