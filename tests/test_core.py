"""Synthetic checks of ASTA, both encoders and the two training stages."""

import io
import json
import math
from contextlib import redirect_stdout
from pathlib import Path
import unittest

import torch
from torch import nn

from asta import ASTA, View, augmentation_terms
from main import demo
from model import IceCL, spectrum
from pretrain import Pretrainer


class CoreTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        torch.set_num_threads(1)
        self.x = torch.rand(8, 32, 26)

    def test_complementary_views_and_ste(self):
        gate = ASTA(26)
        v = gate(self.x)
        self.assertTrue(((v.mask == 0) | (v.mask == 1)).all())
        first = self.x * v.mask
        torch.testing.assert_close(first + v.complement, self.x)
        expected = gate.informative(first).sigmoid() + gate.irrelevant(v.complement).sigmoid()
        torch.testing.assert_close(v.augmented, expected)
        v.mask.sum().backward()
        grad = gate.mask_factor.weight.grad
        self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)
        gate.eval()
        hard = (gate.mask_logits(self.x) >= math.log(1.1)).float()
        torch.testing.assert_close(gate(self.x).mask, hard)

    def test_batch_mean_discrepancies_and_per_window_count(self):
        raw = torch.tensor([[[1., 0.], [1., 0.]], [[0., 2.], [0., 2.]]])
        mask = torch.tensor([[[1., 1.], [0., 0.]], [[1., 0.], [0., 0.]]])
        comp = raw * (1 - mask)
        # The two batches have identical means but different individual samples.
        v = View(raw.flip(0), comp, comp + 1, mask)
        terms = augmentation_terms(nn.Flatten(), raw, v)
        self.assertEqual(terms.preservation.item(), 0.)
        self.assertEqual(terms.sparsity.item(), 1.5)
        self.assertEqual(terms.diversity.item(), -4.)
        self.assertAlmostEqual(terms.total(.05, .1).item(), -.325, places=6)

    def test_phase_preservation_and_lengths(self):
        for steps in (31, 32):
            model = IceCL(steps=steps)
            x = self.x[:, :steps]
            magnitude, phase = spectrum(x)
            altered = ASTA(26)(magnitude).augmented
            restored = model.spectral.reconstruct(altered, phase)
            self.assertEqual(restored.shape, x.shape)
            unit = torch.fft.rfft(restored, dim=1).sgn()
            source = torch.fft.rfft(x, dim=1).sgn()
            torch.testing.assert_close(unit, source, atol=2e-5, rtol=1e-5)
            self.assertEqual(model.encode(x).shape, (8, 256))

    def test_four_independent_bands_and_six_scales(self):
        model = IceCL()
        self.assertEqual([c.dilation[0] for c in model.temporal.dilated], [1, 2, 4, 8, 16, 32])
        shapes = []
        hooks = [layer.register_forward_hook(
            lambda layer, args, output: shapes.append(output.shape[-1])
        ) for layer in model.spectral.bands]
        model(self.x)
        for hook in hooks:
            hook.remove()
        self.assertEqual(shapes, [5, 4, 4, 4])
        for branch in (model.temporal, model.spectral):
            self.assertEqual([c.kernel_size[0] for c in branch.parallel], [1, 2, 4, 8, 16, 32])

    def test_pretraining_is_label_free_and_does_not_update_the_head(self):
        model = IceCL()
        trainer = Pretrainer(model, batch_size=8)
        head = [p.detach().clone() for p in model.head.parameters()]
        self.x.requires_grad_(True)
        for batch in range(2):
            stats = trainer.step(self.x, torch.arange(8) + 8 * batch)
            self.assertTrue(all(math.isfinite(v) for v in stats.values()))
        self.assertIsNone(self.x.grad)
        for pool in trainer.pools:
            self.assertEqual(len(pool), 2)
            self.assertFalse(pool.keys.requires_grad)
        self.assertIsNot(trainer.pools[0], trainer.pools[1])
        for p, saved in zip(model.head.parameters(), head):
            self.assertIsNone(p.grad)
            torch.testing.assert_close(p, saved)
        for module in [*trainer.encoders, *trainer.augmenters]:
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                for p in module.parameters()))
            self.assertTrue(any(p.grad.abs().sum() > 0 for p in module.parameters()))
        trainer.start_epoch()
        self.assertTrue(all(len(pool) == 0 for pool in trainer.pools))

    def test_fine_tuning_and_inference(self):
        for outputs in (1, 4):
            model = IceCL(outputs=outputs)
            y = torch.arange(8) % max(2, outputs)
            loss = model.supervised_loss(self.x, y)
            loss.backward()
            for layer in (model.temporal.input_fc, model.spectral.input_fc, model.head[-1]):
                self.assertGreater(layer.weight.grad.abs().sum().item(), 0)
            prob = model.predict_proba(self.x)
            self.assertEqual(prob.shape, (8, outputs))
            if outputs == 1:
                torch.testing.assert_close(prob, model(self.x).sigmoid())
                torch.testing.assert_close(loss, nn.BCELoss()(prob[:, 0], y.float()))
            else:
                torch.testing.assert_close(prob.sum(1), torch.ones(8))
            self.assertFalse(any(isinstance(m, ASTA) for m in model.modules()))

    def test_main_settings_and_input_validation(self):
        model = IceCL()
        trainer = Pretrainer(model)
        self.assertEqual(trainer.m, 13)
        self.assertEqual([(p.k, p.capacity) for p in trainer.pools], [(8, 256), (8, 256)])
        with self.assertRaises(ValueError):
            trainer.step(self.x, torch.arange(8))
        with self.assertRaises(ValueError):
            model(self.x.transpose(1, 2))

    def test_synthetic_demo(self):
        path = Path(__file__).resolve().parents[1] / "configs" / "paper.json"
        config = json.loads(path.read_text())
        config["pretraining"]["batch_size"] = 8
        with redirect_stdout(io.StringIO()):
            predictions = demo(config, "cpu", 0)
        self.assertEqual(predictions.shape, (4, 1))
        self.assertTrue(((predictions >= 0) & (predictions <= 1)).all())
