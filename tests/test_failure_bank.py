import unittest

from medsam_mica.config import FailureBankConfig, SegmentationCase
from medsam_mica.failure_bank import build_failure_bank


class FailureBankTests(unittest.TestCase):
    def test_matches_same_anatomy_different_modality(self):
        cases = [
            SegmentationCase(case_id="clean", dice=0.92, anatomy="liver", modality="CT"),
            SegmentationCase(case_id="fail", dice=0.1, anatomy="liver", modality="MRI"),
            SegmentationCase(case_id="other", dice=0.05, anatomy="kidney", modality="CT"),
        ]
        bank = build_failure_bank(
            cases,
            FailureBankConfig(
                success_threshold=0.8,
                failure_threshold=0.2,
                match_on=("anatomy",),
                contrast_on=("modality",),
            ),
        )
        pairs = bank.matched_pairs()
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs[0].clean_case.case_id, "clean")
        self.assertEqual(pairs[0].corrupt_case.case_id, "fail")
        self.assertEqual(pairs[0].contrast_axes["modality"], "CT->MRI")


if __name__ == "__main__":
    unittest.main()
