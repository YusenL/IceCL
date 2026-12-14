import math
import unittest

import torch

from npcl import NegativePool, candidate_scores, contrastive_loss


class TestNPCL(unittest.TestCase):
    def test_cv_and_cosine_sum_excluding_self(self):
        x = torch.tensor([
            [[0., 2., 8.], [2., 2., 8.]],
            [[0., 2., 8.], [0., 2., 8.]],
            [[2., 0., 8.], [2., 0., 8.]],
        ], requires_grad=True)
        scores, channels = candidate_scores(x, 2)
        self.assertEqual(channels.tolist(), [0, 1])
        torch.testing.assert_close(scores, torch.tensor([3., 2., 1.]) / math.sqrt(5))
        self.assertFalse(scores.requires_grad)

    def test_cv_includes_within_window_variation_and_handles_zeros(self):
        x = torch.tensor([[[0., 0.], [0., 2.]], [[0., 0.], [0., 2.]]])
        scores, channels = candidate_scores(x, 1)
        self.assertEqual(channels.tolist(), [1])
        torch.testing.assert_close(scores, torch.ones(2))
        scores, _ = candidate_scores(torch.zeros_like(x), 2)
        torch.testing.assert_close(scores, torch.zeros(2))

    def test_sequential_replacement_partial_capacity_and_ties(self):
        pool = NegativePool(capacity=5, k=3)
        reference = []
        for step, values in enumerate([[6, 3, 2, 5], [4, 4, 5, 6], [4, 4], [3, 0, 1]]):
            ids = torch.arange(len(values)) + 10 * step
            scores = torch.tensor(values, dtype=torch.float32)
            z = torch.stack((ids.float(), scores), dim=1).requires_grad_()
            pool.update(z, scores, ids)
            # Algorithm 1, breaking score ties in favor of the earlier entry.
            for candidate in sorted(zip(values, ids.tolist()))[:pool.k]:
                if len(reference) < pool.capacity:
                    reference.append(candidate)
                elif candidate[0] < max(reference)[0]:
                    reference.remove(max(reference))
                    reference.append(candidate)
            self.assertEqual(list(zip(pool.scores.tolist(), pool.ids.tolist())), sorted(reference))
            self.assertFalse(pool.keys.requires_grad)
            torch.testing.assert_close(pool.keys[:, 0], pool.ids.float())
            torch.testing.assert_close(pool.keys[:, 1], pool.scores)
        pool.reset()
        self.assertEqual(len(pool), 0)

    def test_cached_embeddings_are_snapshots(self):
        z = torch.tensor([[7., 2.], [3., 9.]])
        scores = torch.tensor([4., 3.])
        pool = NegativePool(capacity=1, k=1)
        pool.update(z, scores, torch.tensor([21, 45]))
        z.zero_()
        scores.zero_()
        self.assertEqual(pool.keys.tolist(), [[3., 9.]])
        self.assertEqual(pool.scores.tolist(), [3.])

    def test_exact_loss_with_two_pool_hits_and_gradients(self):
        z = torch.tensor([[2., 0.], [0., 3.]], requires_grad=True)
        positive = torch.tensor([[0., 5.], [3., 0.]], requires_grad=True)
        ids = torch.tensor([12, 45])
        pool = NegativePool(capacity=4, k=2)
        pool.update(z, torch.zeros(2), ids)
        loss = contrastive_loss(z, positive, ids, pool, temperature=0.5)
        # Each row has a positive logit 0, a batch negative 2, and a pool
        # negative 0. The anchor's own pooled copy is excluded.
        self.assertAlmostEqual(loss.item(), 2 * math.log(2 + math.exp(2)), places=5)
        loss.backward()
        for tensor in (z, positive):
            self.assertTrue(torch.isfinite(tensor.grad).all())
            self.assertGreater(tensor.grad.abs().sum().item(), 0)

    def test_all_same_id_copies_are_excluded(self):
        pool = NegativePool(capacity=4, k=2)
        z = torch.eye(2)
        ids = torch.tensor([9, 9])
        for _ in range(2):
            pool.update(z, torch.zeros(2), ids)
        self.assertEqual(contrastive_loss(z, z, ids, pool).item(), 0)
        with self.assertRaises(ValueError):
            contrastive_loss(z, z, ids, pool, temperature=0)


if __name__ == "__main__":
    unittest.main()
