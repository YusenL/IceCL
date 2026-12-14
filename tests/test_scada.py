"""Synthetic checks for the archived SCADA protocol."""

import unittest

import torch

from scada import SCADA_COLUMNS, prepare_scada, stratified_indices


class ScadaTests(unittest.TestCase):
    @staticmethod
    def records(n):
        time = torch.arange(n, dtype=torch.float32)
        x = time[:, None].repeat(1, 26)
        x[:, 1] = 5.0
        x[:, 2] = -time
        return x, torch.zeros(n)

    def test_archived_scaling_guard_and_labels(self):
        self.assertEqual(len(set(SCADA_COLUMNS)), 26)
        self.assertEqual(SCADA_COLUMNS[2], "active_power")
        self.assertEqual(SCADA_COLUMNS[18], "ambient_temperature")
        x, y = self.records(1000)
        y[[7, 599, 800]] = 1
        splits = prepare_scada(x.double(), y)
        self.assertEqual(set(splits), {"train", "val", "test"})
        for name, start, count in (("train", 0, 34), ("val", 632, 7), ("test", 832, 9)):
            windows, targets = splits[name]
            self.assertEqual(windows.shape, (count, 32, 26))
            self.assertEqual(targets.shape, (count,))
            times = start + 16 * torch.arange(count)[:, None] + torch.arange(32)
            torch.testing.assert_close(windows[:, :, 0], times / 999)
            torch.testing.assert_close(windows[:, :, 2], (999 - times) / 999)
            self.assertTrue((windows[:, :, 1] == 0).all())
            self.assertEqual(targets.sum().item(), int(name == "train"))
        self.assertEqual(splits["train"][1][0].item(), 1)

    def test_events_shift_cuts_to_either_edge(self):
        x, y = self.records(200)
        y[115:124] = 1
        y[158:163] = 1
        splits = prepare_scada(x, y, window=10, stride=1, guard=0)
        # The nearest event edges move 120 to 124 and 160 to 158.
        for name, count in (("train", 115), ("val", 25), ("test", 33)):
            self.assertEqual(len(splits[name][0]), count)
        self.assertTrue(splits["train"][1][-1])
        self.assertFalse(splits["val"][1].any())
        self.assertTrue(splits["test"][1][0])

    def test_reject_invalid_windows_and_measurements(self):
        x, y = self.records(1000)
        for options in (dict(stride=0), dict(guard=-1), dict(window=999)):
            with self.assertRaises(ValueError):
                prepare_scada(x, y, **options)
        for invalid_x, invalid_y in (
            (x[:, :-1], y), (x, y[:, None]), (x, y + 2), (x, y + 1),
        ):
            with self.assertRaises(ValueError):
                prepare_scada(invalid_x, invalid_y)
        x[500, 0] = float("nan")
        with self.assertRaises(ValueError):
            prepare_scada(x, y)

    def test_stratified_training_subset(self):
        y = torch.zeros(1000)
        y[::10] = 1
        selected = stratified_indices(y, 0.05, seed=9)
        self.assertTrue(torch.equal(selected, stratified_indices(y, 0.05, seed=9)))
        self.assertEqual(len(selected), 50)
        self.assertEqual(len(selected.unique()), 50)
        self.assertEqual(y[selected].sum().item(), 5)
        self.assertTrue(torch.equal(stratified_indices(y, 1).sort().values, torch.arange(1000)))
        tiny = stratified_indices(y, 0.001)
        self.assertEqual(len(tiny), 2)
        self.assertEqual(y[tiny].sum().item(), 1)
        with self.assertRaises(ValueError):
            stratified_indices(y, 5)
