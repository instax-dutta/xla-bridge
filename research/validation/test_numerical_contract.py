# SPDX-License-Identifier: Apache-2.0
"""CPU self-checks for the TorchTPU numerical-contract verifier."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from verify_numerical_contract import (  # noqa: E402
    EXPECTED_HIGH_PRECISION,
    verify_values,
)


class NumericalContractTests(unittest.TestCase):
    def test_medium_probe_passes_only_for_bf16_result(self) -> None:
        self.assertTrue(verify_values("medium", 1.0, 1.0)["passed"])
        self.assertFalse(
            verify_values("medium", EXPECTED_HIGH_PRECISION, 1.0)["passed"]
        )

    def test_highest_probe_detects_stale_compiled_program(self) -> None:
        self.assertTrue(
            verify_values(
                "highest", EXPECTED_HIGH_PRECISION, EXPECTED_HIGH_PRECISION
            )["passed"]
        )
        self.assertFalse(
            verify_values("highest", EXPECTED_HIGH_PRECISION, 1.0)["passed"]
        )

    def test_unknown_mode_fails(self) -> None:
        with self.assertRaises(ValueError):
            verify_values("invalid", 1.0, 1.0)


if __name__ == "__main__":
    unittest.main()
