import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from models.FDP import FDP
from utils.funcs_coreset import kmeans


def make_config(**overrides):
    values = dict(
        device='cpu',
        k=4,
        mk=12,
        pri_dim=8,
        aux_dim=8,
        cls_token_dim=8,
        L=2,
        dropout=0.0,
        num_heads=2,
        reconstruction_temperature=0.0001,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


class FDPTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.config = make_config()
        self.bank = torch.randn(12, 24)

    def test_forward_backward_and_shapes(self):
        model = FDP(self.config, self.bank)
        features = torch.randn(2, 16, 4, 4)
        cls_token = torch.randn(2, 8)
        query, reconstruction = model(features, cls_token)
        self.assertEqual(query.shape, (2, 16, 4, 4))
        self.assertEqual(reconstruction.shape, (2, 16, 4, 4))
        self.assertTrue(torch.isfinite(query).all())
        self.assertTrue(torch.isfinite(reconstruction).all())
        loss = (1 - F.cosine_similarity(query.flatten(2), reconstruction.flatten(2), dim=1)).mean()
        loss.backward()
        self.assertIsNotNone(model.proj.weight.grad)

    def test_learnable_queries_are_optimized(self):
        model = FDP(self.config, self.bank)
        trainable = model.trainable_parameters()
        trainable_ids = [id(parameter) for parameter in trainable]
        self.assertIn(id(model.queries), trainable_ids)
        self.assertEqual(len(trainable_ids), len(set(trainable_ids)))
        self.assertEqual(set(trainable_ids), {id(parameter) for parameter in model.parameters()})
        optimizer = torch.optim.SGD(trainable, lr=0.1)
        features = torch.randn(2, 16, 4, 4)
        cls_token = torch.randn(2, 8)
        initial_queries = model.queries.detach().clone()
        for _ in range(2):
            query, reconstruction = model(features, cls_token)
            loss = (query - reconstruction).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        self.assertGreater((model.queries.detach() - initial_queries).abs().max().item(), 0)

    def test_prototype_bank_is_a_nonpersistent_buffer(self):
        model = FDP(self.config, self.bank)
        buffer_names = {name for name, _ in model.named_buffers()}
        self.assertIn('mixed_prototype_bank_values', buffer_names)
        self.assertNotIn('mixed_prototype_bank_values', model.state_dict())

    def test_invalid_bank_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Expected prototype bank shape'):
            FDP(self.config, torch.randn(12, 23))
        with self.assertRaisesRegex(ValueError, 'exceeds prototype bank size'):
            FDP(make_config(k=13), self.bank)


class KMeansTests(unittest.TestCase):
    def test_memory_bounded_kmeans(self):
        torch.manual_seed(7)
        patches = torch.randn(40, 24)
        centers = kmeans(patches, k=4, dim_range=(0, 8), max_iter=3, chunk_size=7)
        self.assertEqual(centers.shape, (4, 24))
        self.assertTrue(torch.isfinite(centers).all())

    def test_invalid_k_is_rejected(self):
        with self.assertRaisesRegex(ValueError, '1 <= k'):
            kmeans(torch.randn(3, 4), k=4, dim_range=(0, 2), max_iter=1)


if __name__ == '__main__':
    unittest.main()
