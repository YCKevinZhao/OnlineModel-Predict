# FLAIR solvent panel

Enter one solute SMILES to predict absorption and emission wavelengths (nm), photoluminescence quantum yield (fraction), and log10 molar extinction coefficient. FLAIR averages five deployment checkpoints and estimates PreAE with Extra Trees trial 52.

## Colab 详细使用教程

1. [打开 FLAIR Colab](https://colab.research.google.com/github/YCKevinZhao/OnlineModel-Predict/blob/main/FLAIR_Colab.ipynb)，并登录 Google 账号。若 Colab 提示笔记本来自 GitHub，请检查来源后按提示运行。
2. 在 **Predict FLAIR properties** 单元格的 `solute_smiles` 中输入溶质 SMILES，例如 `CCO`。不要输入分子名称。
3. `solvent_smiles` 可留空，或填写一个溶剂 SMILES，例如 `O`（水）或 `ClCCl`（二氯甲烷）。
4. 点击单元格左侧的 **▶**。第一次运行会下载约 351 MB 的模型和参考数据、安装依赖并建立可靠性缓存，可能需要几分钟。无需上传文件或挂载 Google Drive，使用 CPU 即可。
5. 表格出现后，修改输入并再次点击 **▶** 即可预测其他分子。同一运行环境会复用安装文件；运行环境重置或被释放后需要重新下载和安装。

留空溶剂时，结果显示训练参考集中出现次数最多的 10 种溶剂。填写溶剂后，它会排在结果前面，默认溶剂仍会显示；如果不在默认列表中，结果会多一行。等价的溶剂 SMILES 会合并。

每行代表当前溶质在一种溶剂中的预测：`Abs (nm)` 和 `Emi (nm)` 分别是吸收和发射波长，`PLQY` 是以小数表示的光致发光量子产率，`log10(epsilon)` 是摩尔消光系数的常用对数。`Deployment count` 是该溶剂在训练参考数据中的记录数，不是当前分子的实验次数。每项后的 `PreAE` 是该性质预测绝对误差的估计值，单位与对应性质相同；它不是实际误差或保证范围。预测值和 PreAE 均需结合实验或其他方法验证。

### 注意力图

先运行预测单元格，再在 **Draw atom attention maps** 单元格中修改 `solute_smiles`，并在 `solvent_smiles` 的三引号内每行输入一个溶剂，例如：

```python
solute_smiles = "CCO"
solvent_smiles = '''O
ClCCl'''
```

点击该单元格的 **▶** 后，每个输入的溶剂显示一张图，同次运行的图共用颜色尺度。PNG 文件夹会在输出中显示，可从 Colab 左侧文件面板下载。注意力图反映模型内部注意力分配，不应直接解释为对实验结果的因果贡献。

如果 SMILES 报错，请检查拼写、括号和电荷。注意力图提示变量未定义时，请先成功运行预测单元格。下载或安装失败时，可检查网络和报错并重新运行；必要时重启 Colab 运行环境后重试。笔记本内也包含上述教程和结果说明。

## Predict a solvent panel

```bash
python scripts/04_predict_single.py --smiles "CCO"
python scripts/04_predict_single.py --smiles "CCO" --solvent "O" --solvent "CC(C)=O"
```

The defaults are the 10 most frequent canonical solvents in the deployment training reference. Counts use one row per recorded observation. A frequency tie uses alphabetical SMILES order. Explicit solvents appear first in input order. Equivalent SMILES share one row. Every nonduplicate solvent outside the default panel adds a row.

## Draw atom attention

```bash
python scripts/04_predict_single.py --smiles "CCO" --solvent "O" --solvent "ClCCl" --attention-dir outputs/maps
```

The map command draws one PNG per explicit solvent. The images in a request use a common color scale and show the attention shares for solute atoms, solvent atoms and the CLS token. The weights come from the last fusion layer's outgoing CLS attention, averaged over heads and deployment folds. They describe the model's internal attention.

- Add `--json` to either command for machine-readable results.
- Set `--attention-max-percent 20` to reuse the same color scale across different requests.

## Use the CLI locally

Use Python 3.11 or newer with PyTorch. Install the Python dependencies and matching PyG extension with `python scripts/install_colab_dependencies.py`. Run `scripts/colab_setup.py --archive` with the runtime archive and its SHA-256 to install the assets. An existing copy can be checked with `python scripts/04_predict_single.py --check`. The first prediction builds the Reliability cache under `data/cache/`.
