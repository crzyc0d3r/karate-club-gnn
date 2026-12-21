"""Offline integration checks against the real PyG graph and GCN layers."""

import io
import json
import unittest
from contextlib import redirect_stderr, redirect_stdout

import torch
from torch_geometric.datasets import KarateClub

from karate import inspect_graph, main, train_and_score


class ClubTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.data = KarateClub()[0]
        cls.stats = inspect_graph(cls.data)
        cls.baseline = train_and_score(cls.data)

    def test_topology(self):
        g = self.stats
        self.assertEqual(g["nodes"], 34)
        self.assertEqual(g["edge_index_shape"], [2, 156])
        self.assertEqual(g["undirected_edges"], 78)
        self.assertTrue(g["symmetric"])
        self.assertEqual(g["self_loops"], 0)
        self.assertEqual(g["component_sizes"], [34])
        self.assertEqual(sum(g["degree_by_node"]), 2 * g["undirected_edges"])
        self.assertEqual(g["hubs"], [33])

    def test_components_measured_from_edges(self):
        changed = self.data.clone()
        changed.edge_index = changed.edge_index[:, (changed.edge_index != 11).all(dim=0)]
        graph = inspect_graph(changed)
        self.assertEqual(graph["components"], 2)
        self.assertEqual(graph["component_sizes"], [33, 1])

    def test_identity_and_split(self):
        self.assertTrue(self.stats["identity_features"])
        self.assertEqual(self.stats["feature_shape"], [34, 34])
        train = self.stats["train_nodes"]
        holdout = self.stats["holdout_nodes"]
        self.assertEqual(train, [0, 4, 8, 24])
        self.assertEqual(sorted(self.data.y[train].tolist()), [0, 1, 2, 3])
        self.assertEqual(sorted(train + holdout), list(range(34)))

    def test_scores_from_predictions(self):
        r = self.baseline
        self.assertLess(r["final_train_loss"], r["initial_train_loss"])
        pred = torch.tensor(r["prediction_by_node"])
        for name in ("train", "holdout"):
            nodes = self.stats[name + "_nodes"]
            hits = int((pred[nodes] == self.data.y[nodes]).sum())
            self.assertEqual(r[name]["total"], len(nodes))
            self.assertEqual(r[name]["correct"], hits)
            self.assertAlmostEqual(r[name]["accuracy"], hits / len(nodes))

    def test_holdout_labels_cannot_change_training(self):
        changed = self.data.clone()
        changed.y[~changed.train_mask] = -1
        other = train_and_score(changed)
        self.assertEqual(other["holdout"]["correct"], 0)
        for key in ("prediction_by_node", "train", "initial_train_loss", "final_train_loss"):
            self.assertEqual(other[key], self.baseline[key])

    def test_invalid_masks(self):
        for mask in (self.data.train_mask.long(), torch.zeros(34, dtype=torch.bool),
                     torch.ones(34, dtype=torch.bool)):
            changed = self.data.clone()
            changed.train_mask = mask
            with self.assertRaises(ValueError):
                train_and_score(changed)

    def test_default_cli_inspection(self):
        with redirect_stdout(io.StringIO()) as output:
            main(["--json"])
        report = json.loads(output.getvalue())
        self.assertNotIn("gcn", report)
        self.assertEqual(report["graphs"], 1)
        self.assertEqual(report["classes"], 4)
        self.assertEqual(report["graph"], self.stats)

    def test_reproducible_cli_training(self):
        with redirect_stdout(io.StringIO()) as output:
            main(["--json", "--train", "--seed", "42", "--epochs", "100"])
        self.assertEqual(json.loads(output.getvalue())["gcn"], self.baseline)

    def test_invalid_cli_input(self):
        for args in (["--epochs", "0"], ["--seed", "-1"]):
            with self.assertRaises(SystemExit) as err, redirect_stderr(io.StringIO()):
                main(args)
            self.assertEqual(err.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
