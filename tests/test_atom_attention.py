import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "reliability_model"))
from atom_attention import MoleculePair, summarize_attention, write_attention_map


class AtomAttentionTest(unittest.TestCase):
    def test_shares_use_one_denominator_and_follow_canonical_atom_order(self):
        pair = MoleculePair.from_smiles("OCC", "O")
        # Two folds, two heads, then [CLS], three solute atoms and one solvent atom.
        weights = np.array([
            [[0.10, 0.20, 0.10, 0.20, 0.40], [0.10, 0.10, 0.20, 0.20, 0.40]],
            [[0.20, 0.05, 0.05, 0.10, 0.60], [0.20, 0.05, 0.05, 0.10, 0.60]],
        ])
        report = summarize_attention(pair, weights)
        self.assertEqual(report["solute"]["canonical_smiles"], "CCO")
        self.assertEqual([a["element"] for a in report["solute"]["atoms"]], ["C", "C", "O"])
        self.assertEqual([a["index"] for a in report["solute"]["atoms"]], [1, 2, 3])
        np.testing.assert_allclose(
            [report["shares_percent"][key] for key in ("cls", "solute", "solvent")],
            [15, 35, 50],
        )
        self.assertAlmostEqual(report["solvent_share_of_atom_attention_percent"], 100 * 50 / 85)
        self.assertAlmostEqual(report["solvent"]["atoms"][0]["fold_sd_percentage_points"], 10)

    def test_fixed_scale_writes_png_with_a_single_atom_solvent(self):
        pair = MoleculePair.from_smiles("CCO", "O")
        weights = np.array([[[0.10, 0.20, 0.10, 0.20, 0.40]]])
        report = summarize_attention(pair, weights, scale_max_percent=25)
        self.assertEqual(report["color_scale_max_percent"], 25)
        self.assertTrue(report["color_scale_clips"])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "maps" / "attention.png"
            write_attention_map(pair, report, path)
            with Image.open(path) as image:
                self.assertEqual(image.format, "PNG")
                image.verify()

    def test_invalid_input_identifies_the_molecule(self):
        with self.assertRaisesRegex(ValueError, "Invalid solvent SMILES"):
            MoleculePair.from_smiles("CCO", "not-a-smiles")


if __name__ == "__main__":
    unittest.main()
