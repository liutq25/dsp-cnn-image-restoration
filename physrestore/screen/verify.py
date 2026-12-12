"""Offline checks for the native-resolution study. No training data, network or MATLAB."""

import unittest
from collections import Counter

import numpy as np
import torch

from ..prepare import OUT, read, digest
from ..predict import load_model, restore, forward
from . import DATA, WEIGHTS
from .analyze import summarize, load_scores, METRICS
from .crops import boxes, validate
from .data import selection
from .inference import checkpoint
from .train import schedule


class Study(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.train, cls.cfg = validate()

    def test_separation(self):
        new, old = selection()
        self.assertEqual(len(new), 32)
        self.assertEqual(Counter(r["group"] for r in old), {"uhdm": 20, "vdmoire": 20, "dcid": 119})
        self.assertTrue(all("/train/" in r["input"] and "/train/" in r["target"] for r in self.train))
        self.assertTrue(all(r["input"].startswith("test/test/") for r in new))
        self.assertEqual(len({r["family"] for r in self.train if r["group"] == "vdmoire"}), 82)
        ids = read(DATA / "inputs.json")
        for name, rows in (("confirmation", new), ("transfer", old)):
            self.assertEqual([{k: r[k] for k in ("id", "family", "group")} for r in rows], ids[name]["rows"])
        self.assertEqual(len(ids["clean"]["rows"]), 48)

    def test_crops_and_weights(self):
        from hashlib import sha256

        rng = np.random.default_rng(self.cfg["base_seed"])
        coords = [list(boxes(*r["size"][::-1], self.cfg["side"], self.cfg["crops"], rng)) for r in self.train]
        self.assertEqual(
            sha256(np.array(coords, dtype="<i4").tobytes()).hexdigest(),
            read(DATA / "crops.json")["coordinates"],
        )
        logs = read(DATA / "run.json")["weights"]
        for seed in self.cfg["seeds"]:
            sig = schedule(self.train, self.cfg, seed)[-1]
            starts = set()
            for arm in self.cfg["arms"]:
                key = f"{arm}_{seed}"
                log = read(WEIGHTS / (key + ".json"))
                self.assertEqual(sig, log["schedule_sha256"])
                self.assertEqual(log["weight_sha256"], logs[key])
                starts.add(log["init_sha256"])
                net = checkpoint(arm, seed, "cpu")
                self.assertEqual(sum(p.numel() for p in net.parameters()), 2066630)
                self.assertEqual(log["history"][-1]["step"], self.cfg["steps"])
            self.assertEqual(len(starts), 1)

    def test_statistics(self):
        _, rows, scores = load_scores(DATA)
        self.assertEqual(len(rows), 239)
        stats = summarize(DATA)
        reference = read(DATA / "summary.json")
        for g, summary in stats.items():
            self.assertEqual(summary["units"], reference[g]["units"])
            for key, rec in summary["native_minus"].items():
                target = reference[g]["native_minus"][key]
                self.assertEqual(rec["wins"], target["wins"])
                self.assertEqual(rec["losses"], target["losses"])
                for m in METRICS:
                    self.assertAlmostEqual(rec["mean"][m], target["mean"][m], places=8)
                    np.testing.assert_allclose(rec["bootstrap95"][m], target["bootstrap95"][m], atol=1.0e-9)
        self.assertEqual(stats["vdmoire"]["units"], 10)
        self.assertEqual(stats["dcid"]["units"], 9)
        for row in read(OUT / "results/native.json")["records"]:
            for metric, key in enumerate(METRICS[:4]):
                self.assertAlmostEqual(
                    row["scores"]["input"][key], scores[row["id"]]["input", None][metric], places=6
                )

    def test_screen_inference(self):
        rng = np.random.default_rng(56)
        for arm in ("screen-native", "screen-rgb"):
            model = load_model(arm, "cpu")
            x = rng.random((65, 97, 3), dtype=np.float32)
            np.testing.assert_array_equal(restore(model, x, "screen")[0], forward(model, x[None], [False])[0])
            for mode in ("auto", "flicker", "periodic"):
                with self.assertRaises(ValueError):
                    restore(model, x, mode)
            with self.assertRaises(ValueError):
                restore(model, x, "screen", fit_periodic=True)
            odd = rng.random((25, 317, 3), dtype=np.float32)
            pred, _ = restore(model, odd, "screen")
            self.assertEqual(pred.shape, odd.shape)
            self.assertTrue(np.isfinite(pred).all() and 0 <= pred.min() <= pred.max() <= 1)

    def test_gallery(self):
        gallery = read(DATA / "team.json")
        self.assertEqual(len(gallery), 8)
        for item, old in zip(gallery, read(OUT / "results/team.json")[:8], strict=True):
            self.assertEqual(item["crop"], old["methods"]["input"]["crop"])
            self.assertEqual(item["id"], old["id"])
            self.assertEqual(item["seed"], self.cfg["seeds"][0])
            self.assertEqual(digest(DATA / (item["id"] + ".png")), item["figure_sha256"])

    def test_guard_and_replay(self):
        from .guard import calibration
        from .safety import summarize as guard_table

        config = read(DATA / "guard.json")
        self.assertEqual(config["calibration_ids"], [r["id"] for r in self.train if calibration(r)])
        self.assertEqual(config["fit_pairs"], 190)
        self.assertEqual(config["default"], "99")
        guard = read(DATA / "safety.json")
        self.assertEqual(guard["guard_sha256"], digest(DATA / "guard.json"))
        self.assertEqual(len({r["id"] for r in guard["samples"]}), 239)
        for key, tab in guard_table(config, guard).items():
            for g in ("confirmation", "uhdm", "vdmoire", "dcid", "clean"):
                for k in ("used", "wins", "losses"):
                    self.assertEqual(tab[g][k], guard["summary"][key][g][k])
        model = load_model("screen-guarded", "cpu")
        x = np.full((117, 300, 3), 0.5, dtype=np.float32)
        y, meta = restore(model, x, "screen")
        self.assertTrue(meta["abstained"])
        np.testing.assert_array_equal(y, x)

    def test_fresh_pairs(self):
        from .audit import verify, table

        data = read(DATA / "audit_results.json")
        rows = verify()
        self.assertEqual(data["protocol"], digest(DATA / "audit_protocol.json"))
        self.assertEqual([r["id"] for r in data["records"]], [r["id"] for r in rows])
        threshold = read(DATA / "guard.json")["thresholds"]["99"]
        for role in ("input", "target"):
            for record in data["records"]:
                row = record[role]
                self.assertEqual(row["used"], row["center_score"] > threshold)
                self.assertEqual(row["full"], row["full_score"] > threshold)
                self.assertEqual(row["guarded"], row["native" if row["used"] else "input"])
            stats = table(data["records"])[role]
            self.assertEqual(stats["center_accepted"], data["summary"][role]["center_accepted"])
            self.assertAlmostEqual(stats["guarded"]["delta"], data["summary"][role]["guarded"]["delta"])


if __name__ == "__main__":
    unittest.main()
