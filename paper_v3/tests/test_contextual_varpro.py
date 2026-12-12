from hashlib import sha256
import json
import unittest

from PIL import Image  # Load Pillow before torch on the native Windows CUDA runtime.
import numpy as np
import torch

from paper_v3.src.contextual_varpro import (
    ContextConfig, background_spread, estimate_contextual_varpro, fit_context, subtract_context,
)
from paper_v3.experiments.exp5_real import ROOT, esd_predictions, scene_pairs


class ContextualVarproTest(unittest.TestCase):
    def test_color_evidence_is_independent_of_planar_shading(self):
        y, x = np.mgrid[:83, :97]
        plane = 0.5 + x[..., None] * np.array([0.001, -0.002, 0.0]) + y[..., None] * [0.0, 0.001, -0.001]
        self.assertLess(background_spread(plane, np.ones_like(y)), 1e-10)
        self.assertEqual(background_spread(plane, np.zeros_like(y)), 0.0)

    def test_same_carrier_on_print_and_structured_background(self):
        y, x = np.mgrid[:128, :128]
        wave = (np.cos(2*np.pi*(x/11 + y/17))[..., None] * [0.09, -0.08, 0.02]).astype(np.float32)
        config = ContextConfig(0.10, evidence_scale="fine", min_background_spread=0.025)
        smooth = np.full_like(wave, 0.48)
        textured = smooth + (0.15*np.cos(x/6) + 0.08*np.sin(y/7))[..., None].astype(np.float32)
        for base, should_keep in ((smooth, False), (textured, True)):
            observation = base + wave
            fields, evidence = fit_context(observation, [wave])
            result, keep = subtract_context(observation, fields, evidence, config)
            self.assertEqual(keep, [should_keep])
            if should_keep:
                self.assertLess(float(((result-base)**2).mean()), float((wave**2).mean()) / 3)
            else:
                np.testing.assert_array_equal(result, observation)

    def test_empty_or_duplicate_candidates_are_well_defined(self):
        small = np.full((23, 41, 3), 0.4, dtype=np.float32)
        out, peaks, details = estimate_contextual_varpro(small, device="cpu")
        np.testing.assert_array_equal(out, small)
        self.assertEqual((peaks, details["applied"]), ([], []))
        wave = np.random.default_rng(52).normal(0,0.05,size=(53,61,3)).astype(np.float32)
        fields, records = fit_context(0.5 + wave, [wave, wave])
        self.assertTrue(np.isfinite(fields).all())
        self.assertTrue(np.isfinite([r["background_spread"] for r in records]).all())

    def test_real_ensemble_restores_orientation_and_scene_split_is_disjoint(self):
        class Identity(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.bias = torch.nn.Parameter(torch.zeros(()))

            def forward(self, tensor):
                return (tensor + self.bias,)

        obs = np.random.default_rng(12).random((32, 64, 3), dtype=np.float32)
        predictions, _ = esd_predictions(Identity(), obs)
        for restored in predictions.values():
            np.testing.assert_allclose(restored, obs, atol=1e-6, rtol=0)
        # A source ZIP contains the manifests but not the licensed UHDM photos.
        # Check the IDs against the archived protocol even without reading pixels.
        protocol = ROOT / "paper_v3/results/exp5/real_calibration_protocol.json"
        splits = json.loads(protocol.read_bytes())["ids"]
        manifest = ROOT / "data/paired_moire/uhdm/manifest.json"
        ids = json.loads(manifest.read_bytes())["pairs"]
        ordered = sorted(ids, key=lambda k: sha256(f"exp5-real-v1/{k}".encode()).digest())
        self.assertEqual(ordered[:12], splits["validation"])
        self.assertEqual(ordered[12:] + ["0000", "0001", "0002"], splits["confirmation"])
        folder = ROOT / "data/uhdm_screen_test"
        if all((folder / f"{k}_{role}.jpg").is_file()
               for k in ("0000", "0001", "0002") for role in ("moire", "gt")):
            self.assertEqual(scene_pairs()[1], splits)
        self.assertFalse(set(splits["validation"]).intersection(splits["confirmation"]))
        self.assertEqual((len(splits["validation"]), len(splits["confirmation"])), (12,21))


if __name__ == "__main__":
    unittest.main()
