# FLAIR v7 solvent panel

Enter one solute SMILES to predict absorption and emission wavelengths (nm), photoluminescence quantum yield (fraction), and log10 molar extinction coefficient. FLAIR averages five deployment checkpoints and estimates PreAE with Extra Trees trial 52.

## Run in Colab

1. Upload the matching `flair-v7-colab-en.zip` to the root of My Drive.
2. [Open FLAIR in Colab](https://colab.research.google.com/github/YCKevinZhao/OnlineModel-Predict/blob/main/FLAIR_Colab.ipynb) and run cell 1 once per runtime. Select CPU. Approve the Drive prompt if Colab asks.
3. Edit the SMILES in cell 2 for a prediction table or cell 3 for heatmaps. Put one solvent SMILES per line between the triple quotes. In cell 2, leave the quotes empty to predict the default panel.

The setup cell accepts either the ZIP or the matching `flair-v7-colab-en-parts` folder in My Drive. It also accepts the ZIP at `/content/flair-v7-colab-en.zip` through Colab's Files upload. The deployment bundle contains the source code and the verified v7 runtime archive.

## Predict a solvent panel

```bash
python scripts/04_predict_single.py --smiles "CCO"
python scripts/04_predict_single.py --smiles "CCO" --solvent "O" --solvent "CC(C)=O"
```

The defaults are the 10 most frequent canonical solvents in the v7 deployment training reference. Counts use one row per recorded observation. A frequency tie uses alphabetical SMILES order. Explicit solvents appear first in input order. Equivalent SMILES share one row. Every nonduplicate solvent outside the default panel adds a row.

## Draw atom attention

```bash
python scripts/04_predict_single.py --smiles "CCO" --solvent "O" --solvent "ClCCl" --attention-dir outputs/maps
```

The map command draws one PNG per explicit solvent. The images in a request use a common color scale and show the attention shares for solute atoms, solvent atoms and the CLS token. The weights come from the last fusion layer's outgoing CLS attention, averaged over heads and deployment folds. They describe the model's internal attention.

- Add `--json` to either command for machine-readable results.
- Set `--attention-max-percent 20` to reuse the same color scale across different requests.

## Use the CLI locally

Use Python 3.11 or newer with PyTorch. Install the Python dependencies and matching PyG extension with `python scripts/install_colab_dependencies.py`. Run `scripts/colab_setup.py --archive` with the v7 runtime archive and its SHA-256 to install the assets. An existing copy can be checked with `python scripts/04_predict_single.py --check`. The first prediction builds the Reliability cache under `data/cache/`.
