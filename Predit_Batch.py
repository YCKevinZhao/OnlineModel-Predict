from __future__ import annotations

import argparse
import importlib
import os
import sys
import tempfile
from pathlib import Path
from typing import Iterable, List, Tuple

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
AE_DIR = ROOT / "ae_offline_features_clean"
MAIN_MODEL_ROOT = ROOT / "code_final"
BEST_DIR = MAIN_MODEL_ROOT / "Final_HPO30_T030_AE_5fold"
DEFAULT_INPUT_CSV = ROOT / "Predit_Batch.csv"
DEFAULT_OUTPUT_CSV = ROOT / "Predit_Batch_Result.csv"

PROPERTY_ORDER = ["abs", "emi", "plqy", "em"]

SMILES_CANDIDATES = [
    "smiles",
    "std_smiles",
    "solute_smiles",
    "solute",
    "canonical_smiles",
    "can_smiles",
]
SOLVENT_CANDIDATES = [
    "solvent",
    "std_solvent",
    "solvent_smiles",
    "solvent_smi",
]


def install_numpy_module_aliases() -> None:
    """Map NumPy 2.x private module paths to NumPy 1.x paths when needed."""
    aliases = {
        "numpy._core": "numpy.core",
        "numpy._core.multiarray": "numpy.core.multiarray",
        "numpy._core._multiarray_umath": "numpy.core._multiarray_umath",
        "numpy._core.numeric": "numpy.core.numeric",
        "numpy._core.fromnumeric": "numpy.core.fromnumeric",
        "numpy._core.umath": "numpy.core.umath",
    }
    for alias, target in aliases.items():
        if alias not in sys.modules:
            sys.modules[alias] = importlib.import_module(target)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Lightweight batch predictor. Read a CSV, auto-detect SMILES/solvent columns, "
            "and write the original input columns plus four prediction columns to a separate result CSV."
        )
    )
    parser.add_argument(
        "csv",
        nargs="?",
        default=str(DEFAULT_INPUT_CSV),
        help="Input CSV path. Defaults to Predit_Batch.csv in this folder.",
    )
    parser.add_argument(
        "--output_csv",
        default=str(DEFAULT_OUTPUT_CSV),
        help="Output CSV path. Defaults to Predit_Batch_Result.csv in this folder.",
    )
    parser.add_argument("--smiles_col", default=None, help="SMILES column name. Auto-detected if omitted.")
    parser.add_argument("--solvent_col", default=None, help="Solvent SMILES column name. Auto-detected if omitted.")
    parser.add_argument("--batch_size", type=int, default=256, help="Batch size for each main-model fold.")
    parser.add_argument("--split", choices=["ae", "random", "scaffold"], default="ae")
    parser.add_argument("--best_dir", default=str(BEST_DIR))
    parser.add_argument(
        "--multi_solvent",
        choices=["error", "first"],
        default="error",
        help="How to handle cells like 'O; CO'. Default: mark the row as an error.",
    )
    parser.add_argument("--dry_run", action="store_true", help="Check files/columns without running prediction.")
    return parser.parse_args()


def setup_imports() -> None:
    os.environ["MAIN_MODEL_ROOT"] = str(MAIN_MODEL_ROOT)
    os.environ["MODEL_CODE_ROOT"] = str(MAIN_MODEL_ROOT)
    for path in [str(MAIN_MODEL_ROOT), str(AE_DIR)]:
        if path not in sys.path:
            sys.path.insert(0, path)


def required_files(args: argparse.Namespace) -> List[Path]:
    files = [
        AE_DIR / "predict_single_with_ae.py",
        MAIN_MODEL_ROOT / "data_loading.py",
        MAIN_MODEL_ROOT / "model_factory.py",
        MAIN_MODEL_ROOT / "trainer.py",
    ]
    for fold in range(1, 6):
        files.append(Path(args.best_dir) / f"AE_{fold}" / "best_by_val_r2.pt")
    return files


def detect_column(columns: Iterable[str], explicit: str | None, candidates: List[str], label: str) -> str:
    columns = list(columns)
    if explicit:
        if explicit not in columns:
            raise ValueError(f"{label} column not found: {explicit}")
        return explicit

    by_lower = {str(col).strip().lower(): col for col in columns}
    for candidate in candidates:
        found = by_lower.get(candidate.lower())
        if found is not None:
            return found

    raise ValueError(
        f"Cannot auto-detect {label} column. Tried: {', '.join(candidates)}. "
        f"Use --{label}_col to specify it."
    )


def clean_text(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip()


def solvent_for_prediction(raw_solvent: str, mode: str) -> Tuple[str, str | None]:
    if ";" not in raw_solvent:
        return raw_solvent, None
    if mode == "first":
        first = raw_solvent.split(";", 1)[0].strip()
        return first, f"multi-solvent cell used first solvent: {first}"
    return "", "multi-solvent cell; use --multi_solvent first or split the row manually"


def make_query_csv(rows: pd.DataFrame) -> str:
    query = pd.DataFrame(
        {
            "smiles": rows["_predict_smiles"].astype(str),
            "solvent": rows["_predict_solvent"].astype(str),
            "abs": 0.0,
            "emi": 0.0,
            "plqy": 0.0,
            "em": 0.0,
        }
    )
    tmp = tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, newline="")
    query.to_csv(tmp.name, index=False)
    tmp.close()
    return tmp.name


def load_main_predictions(single, valid_rows: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    if valid_rows.empty:
        return pd.DataFrame()

    query_csv = make_query_csv(valid_rows)
    rows = []
    try:
        loaded_main = single.load_main_models(args.split, args.best_dir, args.batch_size)
        from ae_from_pt import predict_csv_with_checkpoint

        for item in loaded_main:
            pred_df = predict_csv_with_checkpoint(item["model"], query_csv, output_csv=None, batch_size=args.batch_size)
            fold_df = pd.DataFrame({"_row_index": valid_rows.index.to_numpy(), "fold": int(item["fold"])})
            for prop in PROPERTY_ORDER:
                fold_df[prop] = pred_df[f"pred_{prop}"].to_numpy(dtype=float)
            rows.append(fold_df)
    finally:
        try:
            os.unlink(query_csv)
        except OSError:
            pass

    return pd.concat(rows, ignore_index=True)


def prepare_dataframe(df: pd.DataFrame, smiles_col: str, solvent_col: str, multi_solvent: str) -> pd.DataFrame:
    work = df.copy()
    work["_predict_smiles"] = work[smiles_col].map(clean_text)
    raw_solvents = work[solvent_col].map(clean_text)
    solvents = []
    errors = []
    warnings = []
    for raw in raw_solvents:
        solvent, warning = solvent_for_prediction(raw, multi_solvent)
        solvents.append(solvent)
        errors.append(warning if warning and multi_solvent == "error" else "")
        warnings.append(warning if warning and multi_solvent != "error" else "")
    work["_predict_solvent"] = solvents
    work["_predict_prepare_error"] = errors
    work["_prediction_warning"] = warnings
    missing_smiles = work["_predict_smiles"].eq("")
    missing_solvent = work["_predict_solvent"].eq("")
    work.loc[missing_smiles, "_predict_prepare_error"] = "missing SMILES"
    work.loc[missing_solvent & work["_predict_prepare_error"].eq(""), "_predict_prepare_error"] = "missing solvent"
    return work


def write_output(df: pd.DataFrame, path: Path) -> None:
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".csv", dir=str(path.parent), delete=False, newline="") as tmp:
        tmp_path = Path(tmp.name)
        df.to_csv(tmp.name, index=False)
    os.replace(tmp_path, path)


def main() -> None:
    install_numpy_module_aliases()
    args = parse_args()
    csv_path = Path(args.csv).expanduser().resolve()
    output_path = Path(args.output_csv).expanduser().resolve()
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")
    if output_path == csv_path:
        raise ValueError("Output CSV must be different from the input CSV.")

    missing = [path for path in required_files(args) if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required files:\n" + "\n".join(f"  - {p}" for p in missing))

    df = pd.read_csv(csv_path, comment="#")
    smiles_col = detect_column(df.columns, args.smiles_col, SMILES_CANDIDATES, "smiles")
    solvent_col = detect_column(df.columns, args.solvent_col, SOLVENT_CANDIDATES, "solvent")
    print(f"[05] input: {csv_path}")
    print(f"[05] output: {output_path}")
    print(f"[05] columns: smiles={smiles_col!r}, solvent={solvent_col!r}")

    work = prepare_dataframe(df, smiles_col, solvent_col, args.multi_solvent)
    valid_mask = work["_predict_prepare_error"].eq("")
    valid_rows = work.loc[valid_mask].copy()
    print(f"[05] rows: total={len(work)}, valid={len(valid_rows)}, skipped={len(work) - len(valid_rows)}")

    if args.dry_run:
        print("[05] dry run passed; prediction not started.")
        return

    setup_imports()
    import predict_single_with_ae as single

    prediction_cols = ["λ_abs", "λ_emi", "Φ_PLQY", "ε"]
    result_df = df.copy()
    for col in prediction_cols:
        result_df[col] = np.nan

    if not valid_rows.empty:
        fold_predictions = load_main_predictions(single, valid_rows, args)
        grouped = {row_index: sub.sort_values("fold") for row_index, sub in fold_predictions.groupby("_row_index")}

        for pos, row_index in enumerate(valid_rows.index, start=1):
            try:
                fold_df = grouped[row_index]
                result_df.loc[row_index, "λ_abs"] = float(np.mean(fold_df["abs"].to_numpy(dtype=float)))
                result_df.loc[row_index, "λ_emi"] = float(np.mean(fold_df["emi"].to_numpy(dtype=float)))
                result_df.loc[row_index, "Φ_PLQY"] = float(np.mean(fold_df["plqy"].to_numpy(dtype=float)))
                result_df.loc[row_index, "ε"] = float(np.mean(fold_df["em"].to_numpy(dtype=float)))
            except Exception as exc:
                print(f"[05] row {row_index} failed: {type(exc).__name__}: {exc}")
            if pos == 1 or pos == len(valid_rows) or pos % 50 == 0:
                print(f"[05] rows: {pos}/{len(valid_rows)}")

    write_output(result_df, output_path)
    print(f"[05] saved: {output_path}")
    print("[05] done")


if __name__ == "__main__":
    main()
