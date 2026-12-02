"""Offline tests for the pinned canonical contract."""
import unittest

from source_snapshot import EXPECTED, load_contract, verify


class CanonicalContractTests(unittest.TestCase):
    def test_contract(self) -> None:
        self.assertEqual(len(load_contract()), 4)
        self.assertEqual(len(EXPECTED), 4)

    def test_reject_wrong_bytes(self) -> None:
        with self.assertRaisesRegex(ValueError, "mismatch"):
            verify("manifest.json", b"unreviewed data")
