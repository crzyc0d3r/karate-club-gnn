"""Inspect a built-in social graph and optionally train a CPU node classifier."""

import argparse
import json

import networkx as nx
import torch
from torch import nn
from torch_geometric.datasets import KarateClub
from torch_geometric.nn import GCNConv
from torch_geometric.utils import to_networkx


def inspect_graph(data):
    """Count friendships and components from the edges of one graph."""
    graph = to_networkx(data, to_undirected=True)
    degrees = [graph.degree[i] for i in range(data.num_nodes)]
    highest = max(degrees)
    sizes = sorted(map(len, nx.connected_components(graph)), reverse=True)
    return {
        "nodes": data.num_nodes,
        "edge_index_shape": list(data.edge_index.shape),
        "undirected_edges": graph.number_of_edges(),
        "symmetric": data.is_undirected(),
        "self_loops": nx.number_of_selfloops(graph),
        "components": len(sizes),
        "component_sizes": sizes,
        "feature_shape": list(data.x.shape),
        "identity_features": torch.equal(data.x, torch.eye(data.num_nodes)),
        "degree_by_node": degrees,
        "mean_degree": sum(degrees) / len(degrees),
        "hubs": [i for i, d in enumerate(degrees) if d == highest],
        "train_nodes": data.train_mask.nonzero().flatten().tolist(),
        "holdout_nodes": (~data.train_mask).nonzero().flatten().tolist(),
    }


class Classifier(nn.Module):
    def __init__(self, features, classes):
        super().__init__()
        self.hidden = GCNConv(features, 16, cached=True)
        self.output = GCNConv(16, classes, cached=True)

    def forward(self, x, edge_index):
        hidden = self.hidden(x, edge_index).relu()
        return self.output(hidden, edge_index)


def fit(x, edges, mask, labels, epochs, seed):
    """Only the labels for masked nodes enter this function."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model = Classifier(x.size(1), int(labels.max()) + 1)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.02, weight_decay=5e-4)
        criterion = nn.CrossEntropyLoss()
        for step in range(epochs):
            optimizer.zero_grad()
            loss = criterion(model(x, edges)[mask], labels)
            if step == 0:
                first_loss = loss.item()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            logits = model(x, edges)
            final_loss = criterion(logits[mask], labels).item()
            return logits.argmax(dim=1), first_loss, final_loss


def train_and_score(data, epochs=100, seed=42):
    """Fixed-length training followed by a single holdout evaluation."""
    if epochs < 1:
        raise ValueError("epochs must be positive")
    mask = data.train_mask
    if mask.dtype != torch.bool or mask.shape != data.y.shape or not mask.any() or mask.all():
        raise ValueError("expected a boolean mask with train and holdout nodes")
    prediction, first, last = fit(
        data.x, data.edge_index, mask, data.y[mask], epochs, seed
    )

    def score(selected):
        n = int(selected.sum())
        k = int((prediction[selected] == data.y[selected]).sum())
        return {"correct": k, "total": n, "accuracy": k / n}

    return {
        "seed": seed,
        "epochs": epochs,
        "initial_train_loss": first,
        "final_train_loss": last,
        "train": score(mask),
        "holdout": score(~mask),
        "prediction_by_node": prediction.tolist(),
    }


def print_summary(report):
    g = report["graph"]
    print(f"{report['graphs']} graph | {g['nodes']} nodes | {report['classes']} classes")
    print(f"Features {g['feature_shape']} | identity = {g['identity_features']}")
    print(f"Edge index {g['edge_index_shape']} | {g['undirected_edges']} friendships")
    print(f"Components {g['components']} | sizes {g['component_sizes']}")
    print(f"Mean degree {g['mean_degree']:.2f} | highest degree {max(g['degree_by_node'])}"
          f" at node(s) {g['hubs']}")
    print(f"Training nodes {g['train_nodes']} | {len(g['holdout_nodes'])} held out")
    if "gcn" in report:
        gcn = report["gcn"]
        print(f"GCN on CPU | {gcn['epochs']} epochs | seed {gcn['seed']}")
        print(f"Training loss {gcn['initial_train_loss']:.4f} -> {gcn['final_train_loss']:.4f}")
        for split in ("train", "holdout"):
            s = gcn[split]
            print(f"{split} accuracy {s['correct']}/{s['total']} ({s['accuracy']:.1%})")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="fit a two-layer GCN")
    parser.add_argument("--epochs", type=int, default=100, help="training steps (default 100)")
    parser.add_argument("--seed", type=int, default=42, help="CPU initialization seed (default 42)")
    parser.add_argument("--json", action="store_true", help="emit a JSON report on stdout")
    args = parser.parse_args(argv)
    if args.epochs < 1 or not 0 <= args.seed < 2**64:
        parser.error("epochs must be positive and seed must be an unsigned 64-bit integer")
    torch.set_num_threads(1)
    dataset = KarateClub()
    data = dataset[0]
    report = {"graphs": len(dataset), "classes": dataset.num_classes, "graph": inspect_graph(data)}
    if args.train:
        report["gcn"] = train_and_score(data, args.epochs, args.seed)
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        print_summary(report)


if __name__ == "__main__":
    main()
