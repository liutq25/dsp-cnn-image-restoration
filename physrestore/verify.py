"""Offline check: split, trained models, paired statistics and predictions. No downloads."""
from collections import Counter
import csv
import unittest
import warnings

import numpy as np
import torch

from .prepare import read, digest, OUT, ROOT, load
from .predict import load_model, forward, restore
from .priors import prior_channels
from .evaluate import METHODS, ARMS, DEST, summarize


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_split(self):
        data = read(DEST/"split.json")
        groups = {"train": set(), "test": set()}
        hashes = {"train": set(), "test": set()}
        for r in data["rows"]:
            if r["group"] in {"rifle", "vdmoire", "bricker"}:
                groups[r["split"]].add((r["group"], r["family"]))
            hashes[r["split"]].update((r["input_sha256"], r["target_sha256"]))
        self.assertFalse(groups["train"] & groups["test"])
        self.assertFalse(hashes["train"] & hashes["test"])
        counts = Counter(r["split"]+"_"+r["group"] for r in data["rows"])
        self.assertEqual(dict(counts), data["counts"])
        self.assertFalse(counts["train_dcid"])

    def test_weights_and_stream(self):
        x = np.random.default_rng(46).random((2, 67, 83, 3), dtype=np.float32)
        streams = set()
        counts = []
        for arm in ARMS:
            model = load_model(arm, "cpu")
            cfg = read(DEST/(arm+".json"))
            streams.add((cfg["seed"], cfg["steps"], cfg["batch"], cfg["stream_sha256"]))
            self.assertEqual(sum(p.numel() for p in model.parameters()), cfg["parameters"])
            counts.append(cfg["parameters"])
            out = forward(model, x, [False, True])
            self.assertEqual(out.shape, x.shape)
            self.assertTrue(np.isfinite(out).all())
            np.testing.assert_allclose(out[1], forward(model, x[1:], [True])[0], atol=1e-5)
        self.assertEqual(len(streams), 1)
        self.assertEqual(counts[::2], counts[1::2])

    def test_routes(self):
        model = load_model("phys-nafnet", "cpu")
        with warnings.catch_warnings():
            warnings.filterwarnings("error", category=RuntimeWarning)
            for v in (0., 1.):
                x = np.full((81, 97, 3), v, dtype=np.float32)
                self.assertEqual(prior_channels(torch.from_numpy(x).movedim(-1, 0)).shape, (7, 81, 97))
                out, info = restore(model, x, "auto")
                self.assertEqual(info["selected"], "screen")
                self.assertTrue(np.isfinite(out).all())
        x = load(ROOT/"paper_v3/results/exp9/example/observed.png").astype(np.float32)/255
        out, info = restore(model, x, "periodic")
        self.assertEqual(out.shape, x.shape)
        self.assertTrue(np.isfinite(out).all())
        self.assertGreater(info["periodic_components"], 0)
        crop = x[:65, :85]
        for mode in ("screen", "flicker"):
            _, info = restore(model, crop, mode)
            self.assertEqual(info["selected"], mode)

    def test_scores(self):
        log = read(DEST/"benchmark.json")
        self.assertEqual(digest(DEST/"scores.csv"), log["scores_sha256"])
        for a in ARMS:
            self.assertEqual(log["trials"][a], digest(OUT/"weights"/(a+".pt")))
        table = {k: [] for k in METHODS}
        records = []
        with (DEST/"scores.csv").open(encoding="utf8", newline="") as stream:
            for i, row in enumerate(csv.DictReader(stream)):
                k = row.pop("method")
                self.assertEqual(k, METHODS[i % len(METHODS)])
                data = dict(group=row.pop("group"), id=row.pop("id"))
                if k == "input":
                    records.append(data)
                self.assertEqual(data, records[-1])
                table[k].append({key: float(v) for key, v in row.items() if v})
        self.assertEqual(len(records), log["n"])
        self.assertEqual(len({(r["group"],r["id"]) for r in records}), log["n"])
        def compare(a, b):
            if isinstance(a, dict):
                self.assertEqual(a.keys(), b.keys())
                for k in a:
                    compare(a[k], b[k])
            else:
                np.testing.assert_allclose(a, b, atol=1e-8, rtol=0)
        compare(summarize(records, table), log["results"])
        for arm, scenarios in read(DEST/"diagnostics.json")["results"].items():
            for group, values in scenarios["standard"].items():
                self.assertAlmostEqual(values["mae255"], log["results"][group]["methods"][arm]["mae255"], places=4)

    def test_ablation_and_native(self):
        trials = read(DEST/"diagnostics.json")
        ids = [x["id"] for x in trials["decisions"] if x["group"] == "compound"]
        for arm in ARMS:
            a, b = [[r for r in trials["mixed"] if r["arm"] == arm and r["scenario"] == scenario]
                    for scenario in ("standard", "explicit")]
            self.assertEqual([r["id"] for r in a], ids)
            self.assertEqual([r["id"] for r in b], ids)
            diff = [y["psnr"]-x["psnr"] for x, y in zip(a, b, strict=True)]
            self.assertAlmostEqual(np.mean(diff), trials["explicit_minus_standard"][arm]["mean_db"])
        native = read(DEST/"native.json")
        for group, summary in native["results"].items():
            records = [r for r in native["records"] if r["group"] == group]
            self.assertEqual(len(records), read(DEST/"split.json")["counts"]["test_"+group])
            for method, values in summary.items():
                for key, mean in values.items():
                    self.assertAlmostEqual(np.mean([r["scores"][method][key] for r in records]), mean)

    def test_demo_and_team(self):
        m = load_model("phys-restormer", "cpu")
        image = load(DEST/"example.png").astype(np.float32)/255
        restored, info = restore(m, image, "flicker", fit_periodic=True)
        self.assertTrue(info["periodic_components"])
        self.assertLess(np.abs(restored*255-load(DEST/"restored.png")).mean(), 0.6)
        for original, row in zip(read(OUT/"team.json"), read(DEST/"team.json"), strict=True):
            self.assertEqual(int(row["id"]), original["id"])
            for arm in ARMS:
                self.assertEqual(row["methods"][arm]["weight"], digest(OUT/"weights"/(arm+".pt")))


if __name__ == "__main__":
    unittest.main()
