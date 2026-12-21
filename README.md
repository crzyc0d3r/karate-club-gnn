# Karate Club GNN

How far can four labeled members take you in a network of 34 people?
Inspect the built-in [PyTorch Geometric](https://github.com/pyg-team/pytorch_geometric)
[KarateClub dataset](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.datasets.KarateClub.html)
and optionally train a graph convolutional network (GCN) to predict communities.
The inspector shows how graph storage, connected components and training masks
relate to one another. The classifier is an independent example that builds on
the inspection.

## Run

Use Python 3.11–3.13 in a virtual environment. All data comes with PyG.
Once the packages are installed, the commands run offline on CPU.

```sh
python -m pip install -r requirements.txt
python -B karate.py
python -B karate.py --train
python -B karate.py --train --epochs 100 --seed 42 --json > results.json
python -B -m unittest -v
```

The default command inspects the graph. Add `--json` to either mode for
machine-readable output including degrees, mask membership and, when trained,
predicted classes. Arrays ending in `_by_node` use zero-based node IDs as indices.

```mermaid
flowchart LR
    A[KarateClub] --> B[First graph]
    B --> C[NetworkX inspection]
    B --> D[Features and edges]
    B --> E[Four training labels]
    D --> F[Two GCN layers]
    E -->|Cross entropy| F
    F --> G[Final predictions]
    B --> H[Thirty held-out labels]
    H --> I[Score once]
    G --> I
    C --> J[Text or JSON]
    I --> J
```

## Reading the results

- The dataset contains **one graph**. Traversing the edges separately finds
  **one connected component**. The tests isolate one member to show that
  a single graph can have multiple components.
- The edge index has shape `[2, 156]`. Each of the **78 friendships** appears
  in both directions. Node 33 has the highest degree, with 17 neighbors.
- Each row of the 34 × 34 identity matrix identifies one member. The four
  target classes represent communities derived from graph structure.
- The supplied `train_mask` selects nodes 0, 4, 8 and 24, one per class.
  The **transductive** model uses every node's features and connections.
  Only those four labels enter training. Their complement defines the holdout.

The classifier stacks two [GCNConv layers](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.nn.conv.GCNConv.html)
with 16 hidden units and a ReLU between them. Adam minimizes cross entropy
with a learning rate of 0.02 and weight decay of 0.0005. The epoch count is
fixed before fitting. A test replaces every held-out label with an invalid value
and checks that the loss and predictions stay identical.

With Python 3.13, the pinned libraries, seed 42 and 100 epochs, one CPU run
scored **4/4** on training and **24/30** on the holdout. The result describes
one small graph and one split. Results may vary across platforms. Choosing a
seed or epoch count based on the holdout would bias the reported score.

## Code map

| File | Responsibility |
| --- | --- |
| `karate.py` | Loads the graph, computes topology and mask statistics, optionally fits and scores the GCN, then prints text or JSON. |
| `test_karate.py` | Checks graph structure, split integrity, training isolation, reproducibility, score arithmetic and CLI behavior. |
| `requirements.txt` | Pins PyTorch, PyTorch Geometric and NetworkX. |
| `.gitignore` | Excludes virtual environments, caches, data, model weights and generated reports. |
