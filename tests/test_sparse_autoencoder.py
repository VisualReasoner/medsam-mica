import unittest

import torch

from medsam_mica.sparse_autoencoder import TopKSparseAutoencoder


class SparseAutoencoderTests(unittest.TestCase):
    def test_topk_encoding_is_sparse(self):
        sae = TopKSparseAutoencoder(input_dim=4, dictionary_size=8, topk=2)
        hidden = torch.randn(3, 4)
        latent = sae.encode(hidden)
        non_zero = (latent > 0).sum(dim=-1)
        self.assertTrue(torch.all(non_zero <= 2))

    def test_fit_batch_reduces_loss_signal(self):
        torch.manual_seed(0)
        sae = TopKSparseAutoencoder(input_dim=4, dictionary_size=8, topk=2)
        optimizer = torch.optim.Adam(sae.parameters(), lr=1e-2)
        hidden = torch.randn(16, 4)
        before_recon, before_latent = sae(hidden)
        before = sae.losses(hidden, before_recon, before_latent).total.item()
        for _ in range(25):
            sae.fit_batch(hidden, optimizer)
        after_recon, after_latent = sae(hidden)
        after = sae.losses(hidden, after_recon, after_latent).total.item()
        self.assertLess(after, before)


if __name__ == "__main__":
    unittest.main()
