# FLAIR solvent panel

Enter one solute SMILES to predict absorption and emission wavelengths (nm), photoluminescence quantum yield (fraction), and log10 molar extinction coefficient. FLAIR averages five deployment checkpoints and estimates PreAE with Extra Trees trial 52.

## Colab user guide

1. [Open FLAIR in Colab](https://colab.research.google.com/github/YCKevinZhao/OnlineModel-Predict/blob/main/FLAIR_Colab.ipynb) and sign in to a Google account. If Colab warns that the notebook comes from GitHub, check the source and follow the prompt to run it.
2. Enter a solute SMILES in `solute_smiles` in the **Predict FLAIR properties** cell. For example, `CCOC(=O)C1=[N+]2C(=Cc3c(C)cc(C)n3[B-]2(F)F)C2=C1CCCC2`. Enter a SMILES string, not a molecule name.
3. Leave `solvent_smiles` blank or enter one solvent SMILES, such as `O` for water or `ClCCl` for dichloromethane.
4. Click **▶** on the left of the cell. The first run downloads about 351 MB of model and reference files, installs dependencies, and downloads a prebuilt reliability cache. This may take several minutes. No file upload or Google Drive mount is needed. A CPU runtime is sufficient.
5. Once the table appears, change the inputs and click **▶** again to make another prediction. Files are reused in the same runtime; setup must run again if the runtime is reset or released.

If the solvent field is blank, the table shows the 10 most frequent solvents in the training reference. An entered solvent appears first and the default solvents remain in the table. A solvent outside the default list adds one row. Equivalent SMILES for the same solvent are combined.

Each row represents a prediction for the current solute in one solvent. `Abs (nm)` and `Emi (nm)` are the absorption and emission wavelengths; `PLQY` is photoluminescence quantum yield as a fraction; and `log10(epsilon)` is the base-10 logarithm of the molar extinction coefficient. `Deployment count` is the number of records for the solvent in the training reference, not the number of experiments for the current molecule. Each `PreAE` is an estimate of absolute prediction error in the same units as its property. It is not the actual error or a guaranteed range. Validate predictions and PreAE with experiments or other methods when needed.

### Attention maps

Run the prediction cell first. In the **Draw atom attention maps** cell, enter the solute in the `solute_smiles` input box and enter one or more solvents in the `solvent_smiles` input box, separated by commas. For example, `O, ClCCl` requests maps for water and dichloromethane. Enter at least one solvent.

Click **▶** in that cell. One map appears per entered solvent; maps from the same run share a color scale. The output gives the PNG folder, and files can be downloaded from Colab's Files panel on the left. The maps show the model's internal attention allocation and should not be interpreted directly as causal contributions to experimental results.

If a SMILES is invalid, check its spelling, parentheses, and charges. If a map reports an undefined variable, run the prediction cell successfully first. If downloading or installation fails, check the network and error output, then rerun the cell; restart the Colab runtime and try again if needed. The notebook also contains this guide and result descriptions.

## Predict a solvent panel

```bash
python scripts/04_predict_single.py --smiles "CCOC(=O)C1=[N+]2C(=Cc3c(C)cc(C)n3[B-]2(F)F)C2=C1CCCC2"
python scripts/04_predict_single.py --smiles "CCOC(=O)C1=[N+]2C(=Cc3c(C)cc(C)n3[B-]2(F)F)C2=C1CCCC2" --solvent "O" --solvent "CC(C)=O"
```

The defaults are the 10 most frequent canonical solvents in the deployment training reference. Counts use one row per recorded observation. A frequency tie uses alphabetical SMILES order. Explicit solvents appear first in input order. Equivalent SMILES share one row. Every nonduplicate solvent outside the default panel adds a row.

## Draw atom attention

```bash
python scripts/04_predict_single.py --smiles "CCOC(=O)C1=[N+]2C(=Cc3c(C)cc(C)n3[B-]2(F)F)C2=C1CCCC2" --solvent "O" --solvent "ClCCl" --attention-dir outputs/maps
```

The map command draws one PNG per explicit solvent. The images in a request use a common color scale and show the attention shares for solute atoms, solvent atoms and the CLS token. The weights come from the last fusion layer's outgoing CLS attention, averaged over heads and deployment folds. They describe the model's internal attention.

- Add `--json` to either command for machine-readable results.
- Set `--attention-max-percent 20` to reuse the same color scale across different requests.

## Use the CLI locally

Use Python 3.11 or newer with PyTorch. Install the Python dependencies and matching PyG extension with `python scripts/install_colab_dependencies.py`. Run `scripts/colab_setup.py --archive` with the runtime archive and its SHA-256 to install the assets. An existing copy can be checked with `python scripts/04_predict_single.py --check`. The first prediction builds the Reliability cache under `data/cache/`.
