import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "reliability_model"))
from predict_single_with_ae import requested_solvents, solvent_panel


class SolventPanelTest(unittest.TestCase):
    def test_empty_input_uses_frequency_order(self):
        self.assertEqual(solvent_panel([], {"O": 3, "CO": 2, "CCO": 4}), ["CCO", "O", "CO"])

    def test_custom_solvents_come_first_and_canonical_duplicates_only_move(self):
        counts = {"ClCCl": 3, "CCO": 2, "O": 1}
        requested = requested_solvents([" C(C)O\nCC(C)=O ", "CCO", "", "O"])
        self.assertEqual(solvent_panel(requested, counts), ["CCO", "CC(C)=O", "O", "ClCCl"])

    def test_ties_are_deterministic_and_limit_is_ten(self):
        counts = {f"solvent_{i:02d}": 1 for i in reversed(range(12))}
        self.assertEqual(solvent_panel([], counts), [f"solvent_{i:02d}" for i in range(10)])

    def test_invalid_input_has_a_clear_error(self):
        with self.assertRaisesRegex(ValueError, "Invalid solvent SMILES"):
            requested_solvents(["not-a-smiles"])
