import unittest

import torch

from medsam_mica.repair import CausalRoutingAdapter, FeatureSteerer, FeatureSteeringRule
from medsam_mica.sparse_autoencoder import TopKSparseAutoencoder


class RepairTests(unittest.TestCase):
    def test_adapter_gate_can_disable_update(self):
        torch.manual_seed(0)
        adapter = CausalRoutingAdapter(hidden_dim=4, rank=2)
        hidden = torch.randn(2, 4)
        adapter.set_gate(0.0)
        no_update = adapter(hidden)
        adapter.set_gate(1.0)
        with_update = adapter(hidden)
        self.assertTrue(torch.allclose(no_update, hidden, atol=1e-6))
        self.assertFalse(torch.allclose(with_update, hidden, atol=1e-6))

    def test_feature_steering_adds_decoded_delta(self):
        torch.manual_seed(0)
        sae = TopKSparseAutoencoder(input_dim=4, dictionary_size=4, topk=4)
        with torch.no_grad():
            sae.encoder.weight.copy_(torch.eye(4))
            sae.encoder.bias.zero_()
            sae.decoder.weight.copy_(torch.eye(4))
        steerer = FeatureSteerer(sae, [FeatureSteeringRule(feature_index=1, strength=2.0)])
        hidden = torch.zeros(1, 4)
        steered = steerer(hidden)
        self.assertAlmostEqual(float(steered[0, 1].item()), 2.0, places=5)


if __name__ == "__main__":
    unittest.main()
