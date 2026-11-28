# FLAIR single-molecule prediction

Enter a solute SMILES and a solvent SMILES to predict absorption and emission
wavelengths (nm), photoluminescence quantum yield (fraction), and the base-10
logarithm of the molar extinction coefficient. The predictor averages the five
FLAIR v7 deployment checkpoints. Extra Trees trial 52 estimates the absolute
error (`pre_AE`) for each property. Use PreAE to assess expected error size.

## Set up the v7 runtime

Use Python 3.11 or newer. With PyTorch installed, install the remaining
dependencies and the matching PyG `torch-scatter` wheel. The installer uses the
active PyTorch version and works in Colab.

```bash
python scripts/install_colab_dependencies.py
python scripts/colab_setup.py --archive /path/to/flair-v7-et-runtime.zip --sha256 YOUR_ARCHIVE_SHA256
python scripts/04_predict_single.py --check
```

For a Google Drive copy of the same ZIP, use `--file-id` in place of
`--archive`. Use the SHA-256 supplied with the matching archive. The ZIP
contains the five deployment checkpoints, MORE, ET trial 52, the deployment
reference and the ET calibration features. The first run builds the reference
cache under `data/cache/`.

## Predict and draw atom attention

```bash
python scripts/04_predict_single.py --smiles "CCO" --solvent "O" --attention-map outputs/attention.png
```

Both molecules use the same color scale. The attention shares sum to 100%
across solute atoms, solvent atoms and the CLS token. The source is the last fusion layer's
outgoing CLS attention, averaged over all heads and the five deployment folds.
It describes the model's internal attention in a single prediction.

- Add `--json` for predictions, PreAE, canonical SMILES, group shares, the
  solvent share among molecular atoms, and per-atom attention with the
  standard deviation across fold means. Atom indices are 1-based and match
  the figure.
- Set `--attention-max-percent 20` (or another common upper limit) across runs
  to compare colors between figures. The upper tick carries a `+` if values reach
  beyond the scale. JSON keeps the full values.
- Omit `--attention-map` for the prediction table alone.

## Display the figure in Colab

Run this cell from the updated repository after installing dependencies and
assets.

```python
import subprocess
import sys
from IPython.display import Image, display

solute_smiles = "CCO"  # @param {type:"string"}
solvent_smiles = "O"  # @param {type:"string"}
output = "outputs/attention.png"
subprocess.run(
    [
        sys.executable, "scripts/04_predict_single.py",
        "--smiles", solute_smiles, "--solvent", solvent_smiles,
        "--attention-map", output,
    ],
    check=True,
)
display(Image(filename=output))
```
