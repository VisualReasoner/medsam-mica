import tempfile
import unittest
from pathlib import Path

from medsam_mica.paper_datasets import _iter_flare_pairs


class PaperDatasetTests(unittest.TestCase):
    def test_flare_pairing_matches_image_suffix_to_mask(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir) / "flare22_ct" / "FLARE22Train"
            images = root / "images"
            labels = root / "labels"
            images.mkdir(parents=True, exist_ok=True)
            labels.mkdir(parents=True, exist_ok=True)

            (images / "FLARE22_Tr_0001_0000.nii.gz").touch()
            (labels / "FLARE22_Tr_0001.nii.gz").touch()
            (images / "FLARE22_Tr_0002_0000.nii.gz").touch()

            pairs = list(_iter_flare_pairs(root.parent))
            self.assertEqual(len(pairs), 1)
            self.assertEqual(pairs[0][0].name, "FLARE22_Tr_0001_0000.nii.gz")
            self.assertEqual(pairs[0][1].name, "FLARE22_Tr_0001.nii.gz")


if __name__ == "__main__":
    unittest.main()
