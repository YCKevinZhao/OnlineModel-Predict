from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys
import tempfile
from contextlib import nullcontext, redirect_stdout
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(variable, "1")

import numpy as np
import pandas as pd

import config
from ae_from_pt import MyPredictionModel, log, predict_csv_with_checkpoint
from atom_attention import MoleculePair, predict_fold_with_attention, summarize_attention, write_attention_map
from data_utils import (
    build_solvent_tanimoto_reference,
    build_unique_tanimoto_reference,
    canonical_smiles,
    get_morgan_fingerprint,
    get_scaffold_smiles,
    mol_from_smiles,
    scaffold_novelty,
    scaffold_similarity,
    solvent_reference_features,
    standardize_columns,
    tanimoto_neighborhood_features,
)

ROOT = Path(__file__).resolve().parents[2]
DEPLOYMENT_CSV = ROOT / "data" / "splits" / "deployment" / "deployment.csv"
ET_MODEL = ROOT / "models" / "reliability_model" / "ET_trial52.pkl"
CALIBRATION_CSV = ROOT / "results" / "intermediate" / "calibration_features_ae_pre.csv"
DEPLOY_CACHE = ROOT / "data" / "cache" / "prediction_deploy_cache_et.pkl"
PROPERTIES = ("abs", "emi", "plqy", "em")
BASE_PREDICTION_TYPE = "mean_of_5_base_models_before_ae_prediction"
FOLD_COUNT = 5
DEFAULT_SOLVENT_COUNT = 10


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict optical properties and ET trial 52 PreAE.")
    parser.add_argument("--smiles", help="Solute SMILES. Prompted for when omitted.")
    parser.add_argument("--solvent", action="append", default=[],
                        help="Solvent SMILES. Repeat this option or enter one SMILES per line.")
    parser.add_argument("--split", choices=["ae"], default="ae")
    parser.add_argument("--best_dir", type=Path, default=ROOT / "models" / "main_model")
    parser.add_argument("--ae_model", type=Path, default=ET_MODEL)
    parser.add_argument("--offline_csv", type=Path, default=CALIBRATION_CSV)
    parser.add_argument("--deploy_cache", type=Path, default=DEPLOY_CACHE)
    parser.add_argument("--build_cache_only", action="store_true")
    parser.add_argument("--rebuild_cache", action="store_true")
    maps = parser.add_mutually_exclusive_group()
    maps.add_argument("--attention-map", type=Path, metavar="PNG")
    maps.add_argument("--attention-dir", type=Path, metavar="DIR")
    parser.add_argument("--attention-max-percent", type=float)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.attention_map and args.attention_map.suffix.lower() != ".png":
        parser.error("--attention-map expects a .png path.")
    if (args.attention_map or args.attention_dir) and args.build_cache_only:
        parser.error("Attention output requires a prediction.")
    if args.attention_max_percent is not None:
        if not (args.attention_map or args.attention_dir) or not 0 < args.attention_max_percent <= 100:
            parser.error("--attention-max-percent requires attention output and a value in (0, 100].")
    if not args.build_cache_only and args.smiles is None:
        args.smiles = input("Solute SMILES: ").strip()
    return args


def content_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_latest_rank_ensemble_cache(
    offline_csv: Path,
    train_and_val_csv: Path,
) -> dict:
    if not offline_csv.exists():
        raise FileNotFoundError(f"Missing offline feature CSV: {offline_csv}")
    if not train_and_val_csv.exists():
        raise FileNotFoundError(f"Missing TrainAndVal CSV: {train_and_val_csv}")

    ref_df = standardize_columns(pd.read_csv(train_and_val_csv))
    ref_mols = [mol_from_smiles(smi) for smi in ref_df[config.SMILES_COLUMN].astype(str).tolist()]
    valid_mols = [mol for mol in ref_mols if mol is not None]
    neighbor_smiles_column = (
        "_canonical_smiles" if "_canonical_smiles" in ref_df.columns else config.SMILES_COLUMN
    )
    ref_fps, ref_scaffolds = build_unique_tanimoto_reference(ref_df[neighbor_smiles_column])
    solvent_tanimoto_reference = build_solvent_tanimoto_reference(
        ref_df[config.SOLVENT_COLUMN].tolist()
    )
    scaffold_set = set()
    scaffold_fps = []
    train_and_val_scaffold_counts: dict[str, int] = {}
    for mol in valid_mols:
        scaffold = get_scaffold_smiles(mol)
        if not scaffold:
            continue
        scaffold_set.add(scaffold)
        train_and_val_scaffold_counts[scaffold] = train_and_val_scaffold_counts.get(scaffold, 0) + 1
        scaffold_fps.append(get_morgan_fingerprint(mol_from_smiles(scaffold)))

    df = pd.read_csv(offline_csv)
    keys = ["property", "row_index"]
    group_sizes = df.groupby(keys, sort=False).size()
    if not (group_sizes == FOLD_COUNT).all():
        raise ValueError(
            "Ensemble deployment cache requires five base-model rows per sample/property. "
            f"Found {group_sizes.value_counts().to_dict()}"
        )
    constant_columns = ["split", "smiles", "solvent", "y_true"]
    for column in constant_columns:
        if (df.groupby(keys, sort=False)[column].nunique(dropna=False) != 1).any():
            raise ValueError(f"Column {column} is inconsistent across base-model rows.")
    grouped = df.groupby(keys, as_index=False, sort=False)
    sample = grouped[constant_columns].first()
    prediction = grouped["base_prediction"].mean()
    df = sample.merge(prediction, on=keys, how="left", validate="one_to_one")
    df["abs_error"] = np.abs(
        df["base_prediction"].to_numpy(dtype=float) - df["y_true"].to_numpy(dtype=float)
    )
    scaffold_by_smiles: dict[str, str] = {}

    def scaffold_for_smiles(smiles: object) -> str:
        key = "" if pd.isna(smiles) else str(smiles).strip()
        if not key:
            return ""
        if key not in scaffold_by_smiles:
            scaffold_by_smiles[key] = get_scaffold_smiles(mol_from_smiles(key))
        return scaffold_by_smiles[key]

    df["_direct_scaffold"] = df["smiles"].map(scaffold_for_smiles)
    stats_by_property = {}
    for prop in config.PROPERTIES:
        sub = df[(df["split"] == "calibration") & (df["property"] == prop)].copy()
        global_stats = {
            "mean": float(sub["abs_error"].mean()),
            "median": float(sub["abs_error"].median()),
            "max": float(sub["abs_error"].max()),
            "std": float(sub["abs_error"].std(ddof=0)),
        }
        scaffold_stats = sub.groupby("_direct_scaffold")["abs_error"].agg(
            count="count",
            mean="mean",
            median="median",
            max="max",
            std=lambda values: float(values.std(ddof=0)),
        )
        scaffold_solvent_stats = sub.groupby(["_direct_scaffold", "solvent"])["abs_error"].agg(
            ["count", "mean"]
        )
        stats_by_property[prop] = {
            "global": global_stats,
            "scaffold": scaffold_stats,
            "scaffold_solvent": scaffold_solvent_stats,
        }

    return {
        "version": "single_predict_rank_ensemble_cache_v6",
        "base_prediction_type": BASE_PREDICTION_TYPE,
        "offline_csv": str(offline_csv),
        "offline_csv_sha256": content_sha256(offline_csv),
        "train_and_val_csv": str(train_and_val_csv),
        "train_and_val_csv_sha256": content_sha256(train_and_val_csv),
        "reference": {
            "mols": valid_mols,
            "fps": ref_fps,
            "neighbor_scaffolds": ref_scaffolds,
            "scaffold_set": scaffold_set,
            "scaffold_fps": scaffold_fps,
            "scaffold_counts": train_and_val_scaffold_counts,
            "solvent_tanimoto_reference": solvent_tanimoto_reference,
        },
        "calibration_stats_by_property": stats_by_property,
    }


def load_or_build_latest_rank_ensemble_cache(
    *,
    offline_csv: Path,
    train_and_val_csv: Path,
    deploy_cache_path: Path,
    rebuild: bool,
) -> dict:
    if deploy_cache_path.exists() and not rebuild:
        log(f"[Deploy Cache] loading latest rank-ensemble cache: {deploy_cache_path}")
        with open(deploy_cache_path, "rb") as f:
            cache = pickle.load(f)
        cache_matches_inputs = (
            cache.get("version") == "single_predict_rank_ensemble_cache_v6"
            and cache.get("base_prediction_type") == BASE_PREDICTION_TYPE
            and cache.get("offline_csv_sha256") == content_sha256(offline_csv)
            and cache.get("train_and_val_csv_sha256") == content_sha256(train_and_val_csv)
        )
        if cache_matches_inputs:
            return cache
        log("[Deploy Cache] cache version or source content changed; rebuilding")

    cache = build_latest_rank_ensemble_cache(offline_csv, train_and_val_csv)
    deploy_cache_path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(dir=deploy_cache_path.parent, prefix=".et-cache-", delete=False)
    temporary = Path(handle.name)
    try:
        with handle:
            pickle.dump(cache, handle)
        temporary.replace(deploy_cache_path)
    finally:
        temporary.unlink(missing_ok=True)
    log(f"[Deploy Cache] saved latest rank-ensemble cache: {deploy_cache_path}")
    return cache


def solute_features(smiles: str, cache: dict) -> tuple[str, dict[str, float]]:
    reference = cache["reference"]
    mol = mol_from_smiles(smiles)
    scaffold = get_scaffold_smiles(mol)
    scaffold_count = float(reference["scaffold_counts"].get(scaffold, 0))
    row = {
        "solute_scaffold_novel": (
            scaffold_novelty(mol, reference["scaffold_set"]) if mol is not None else 1.0
        ),
        "solute_scaffold_similarity": (
            scaffold_similarity(mol, reference["scaffold_fps"]) if mol is not None else 0.0
        ),
        "solute_scaffold_in_train_and_val": 1.0 if scaffold_count > 0 else 0.0,
        "solute_scaffold_train_and_val_count": scaffold_count,
        "solute_scaffold_train_and_val_count_log1p": float(np.log1p(scaffold_count)),
        "solute_scaffold_train_and_val_count_sqrt": float(np.sqrt(scaffold_count)),
        "solute_scaffold_rare_in_train_and_val": 1.0 if 0 < scaffold_count <= 2 else 0.0,
        "solute_scaffold_common_in_train_and_val": 1.0 if scaffold_count >= 10 else 0.0,
    }
    row.update(
        tanimoto_neighborhood_features(
            mol,
            reference["fps"],
            reference["neighbor_scaffolds"],
        )
    )
    return scaffold, row


def property_feature_row(
    scaffold: str, solvent: str, prop: str, fold_values: np.ndarray, cache: dict,
) -> dict[str, float]:
    row = {
        "base_prediction": float(np.mean(fold_values)),
        "base_prediction_fold_std": float(np.std(fold_values, ddof=0)),
        "base_prediction_fold_range": float(np.max(fold_values) - np.min(fold_values)),
    }
    stats = cache["calibration_stats_by_property"][prop]
    global_stats = stats["global"]
    scaffold_stats = stats["scaffold"]
    scaffold_solvent_stats = stats["scaffold_solvent"]
    if scaffold in scaffold_stats.index:
        row["calibration_same_scaffold_count"] = float(scaffold_stats.loc[scaffold, "count"])
        row["calibration_same_scaffold_mean_abs_error"] = float(
            scaffold_stats.loc[scaffold, "mean"]
        )
        row["calibration_same_scaffold_median_abs_error"] = float(
            scaffold_stats.loc[scaffold, "median"]
        )
        row["calibration_same_scaffold_max_abs_error"] = float(scaffold_stats.loc[scaffold, "max"])
        std_error = float(scaffold_stats.loc[scaffold, "std"])
        row["calibration_same_scaffold_std_abs_error"] = (
            std_error if np.isfinite(std_error) else float(global_stats["std"])
        )
    else:
        row["calibration_same_scaffold_count"] = 0.0
        row["calibration_same_scaffold_mean_abs_error"] = float(global_stats["mean"])
        row["calibration_same_scaffold_median_abs_error"] = float(global_stats["median"])
        row["calibration_same_scaffold_max_abs_error"] = float(global_stats["max"])
        row["calibration_same_scaffold_std_abs_error"] = float(global_stats["std"])

    solvent_key = (scaffold, solvent)
    if solvent_key in scaffold_solvent_stats.index:
        row["calibration_same_scaffold_solvent_count"] = float(
            scaffold_solvent_stats.loc[solvent_key, "count"]
        )
        row["calibration_same_scaffold_solvent_mean_abs_error"] = float(
            scaffold_solvent_stats.loc[solvent_key, "mean"]
        )
    else:
        row["calibration_same_scaffold_solvent_count"] = 0.0
        row["calibration_same_scaffold_solvent_mean_abs_error"] = float(global_stats["mean"])
    return row


def load_et_bundle(path: Path) -> dict:
    with path.open("rb") as handle:
        bundle = pickle.load(handle)
    if (
        bundle.get("model_family") != "extratrees"
        or bundle.get("base_prediction_type") != BASE_PREDICTION_TYPE
        or len(bundle.get("members", ())) != 1
    ):
        raise ValueError(f"Expected the v7 ensemble-base Extra Trees model at {path}.")
    return bundle


def requested_solvents(entries: list[str]) -> list[str]:
    solvents = {}
    for entry in entries:
        for line in entry.splitlines():
            text = line.strip()
            if not text:
                continue
            canonical = canonical_smiles(text)
            if not canonical:
                raise ValueError(f"Invalid solvent SMILES: {text!r}")
            solvents[canonical] = None
    return list(solvents)


def solvent_panel(requested: list[str], counts: dict[str, int]) -> list[str]:
    ranked = sorted(counts, key=lambda solvent: (-counts[solvent], solvent))
    return list(dict.fromkeys([*requested, *ranked[:DEFAULT_SOLVENT_COUNT]]))


def predict_main_models(smiles, solvents, best_dir, *, pairs=()):
    predictions = []
    attention = [[] for _ in pairs]
    frame = pd.DataFrame({config.SMILES_COLUMN: smiles, config.SOLVENT_COLUMN: solvents})
    for prop in PROPERTIES:
        frame[prop] = 0.0

    with tempfile.TemporaryDirectory(prefix="flair-query-") as folder:
        query = Path(folder) / "query.csv"
        if pairs:
            queries = []
            for i in range(len(solvents)):
                path = Path(folder) / f"pair-{i + 1:02d}.csv"
                frame.iloc[[i]].to_csv(path, index=False)
                queries.append(path)
        else:
            frame.to_csv(query, index=False)

        for fold in range(1, FOLD_COUNT + 1):
            checkpoint = best_dir / f"fold_{fold:02d}" / "best_model.pt"
            log(f"[FLAIR] loading main model fold {fold}/{FOLD_COUNT}")
            model = MyPredictionModel.load(
                str(checkpoint), train_csv_override=str(DEPLOYMENT_CSV), cv_fold_override=fold,
            )
            if pairs:
                fold_rows = []
                for i, (path, pair) in enumerate(zip(queries, pairs, strict=True)):
                    predicted, weights = predict_fold_with_attention(model, str(path), pair)
                    fold_rows.append(predicted)
                    attention[i].append(weights)
                predicted = pd.concat(fold_rows, ignore_index=True)
            else:
                # Individual graph forwards keep results independent of panel order and size.
                predicted = predict_csv_with_checkpoint(model, str(query), batch_size=1)
            if predicted[config.SOLVENT_COLUMN].tolist() != solvents:
                raise ValueError("The model could not build all requested solute–solvent graphs.")
            predictions.append(predicted[[f"pred_{prop}" for prop in PROPERTIES]].to_numpy(dtype=float))
            del model
    return np.stack(predictions, axis=1), attention


def predict_properties(
    smiles: str, solvents: list[str], bundle: dict, cache: dict, predictions: np.ndarray,
) -> list[dict]:
    member, = bundle["members"]
    scaffold, shared = solute_features(smiles, cache)
    reference = cache["reference"]["solvent_tanimoto_reference"]
    solvent_features = [solvent_reference_features(solvent, reference) for solvent in solvents]
    results = [{} for _ in solvents]
    for i, prop in enumerate(PROPERTIES):
        rows = [
            {**shared, **solvent_row, **property_feature_row(scaffold, solvent, prop, fold, cache)}
            for solvent, solvent_row, fold in zip(
                solvents, solvent_features, predictions[:, :, i], strict=True,
            )
        ]
        features = pd.DataFrame(rows).reindex(columns=bundle["feature_columns"], fill_value=0.0)
        estimator = bundle["models"][member]["models"][prop]
        log_errors = estimator.predict(features.to_numpy(dtype=float))
        errors = np.maximum(np.exp(log_errors) - bundle["epsilon_by_property"][prop], 0)
        for result, row, error in zip(results, rows, errors, strict=True):
            result[prop] = {"prediction": row["base_prediction"], "pre_AE": float(error)}
    return results


def attention_outputs(args, pairs, weights) -> list[dict]:
    reports = [
        summarize_attention(pair, np.stack(fold_weights), args.attention_max_percent)
        for pair, fold_weights in zip(pairs, weights, strict=True)
    ]
    scale = max(report["color_scale_max_percent"] for report in reports)
    for i, (pair, report) in enumerate(zip(pairs, reports, strict=True), start=1):
        path = args.attention_map or args.attention_dir / f"attention-{i:02d}.png"
        report["color_scale_max_percent"] = scale
        write_attention_map(pair, report, path)
        report["image"] = str(path)
    return reports


def predict_request(args: argparse.Namespace) -> dict:
    requested = requested_solvents(args.solvent)
    if not args.build_cache_only and not canonical_smiles(args.smiles):
        raise ValueError(f"Invalid solute SMILES: {args.smiles!r}")

    if args.attention_dir or args.attention_map:
        if not requested:
            raise ValueError("Enter at least one solvent SMILES for attention maps.")
        if args.attention_map and len(requested) != 1:
            raise ValueError("Use --attention-dir to plot multiple solvents.")
        pairs = [MoleculePair.from_smiles(args.smiles, solvent) for solvent in requested]
        predictions, weights = predict_main_models(args.smiles, requested, args.best_dir, pairs=pairs)
        reports = attention_outputs(args, pairs, weights)
        if args.attention_dir:
            return {
                "smiles": args.smiles,
                "results": [{"solvent": solvent, "attention": report}
                            for solvent, report in zip(requested, reports, strict=True)],
            }

    bundle = load_et_bundle(args.ae_model)
    cache = load_or_build_latest_rank_ensemble_cache(
        offline_csv=args.offline_csv, train_and_val_csv=DEPLOYMENT_CSV,
        deploy_cache_path=args.deploy_cache, rebuild=args.rebuild_cache,
    )
    if args.build_cache_only:
        return {
            "status": "cache_built",
            "split": args.split,
            "deploy_cache_path": str(args.deploy_cache),
            "reference_cache_folds": len(cache.get("reference_infos", [])),
            "knn_properties": sorted(cache.get("knn_by_property", {}).keys()),
            "model_name": bundle["model_name"],
            "base_prediction_type": BASE_PREDICTION_TYPE,
        }
    if args.attention_map:
        properties, = predict_properties(args.smiles, requested, bundle, cache, predictions)
        return {"smiles": args.smiles, "solvent": requested[0], "properties": properties,
                "attention": reports[0]}

    counts = cache["reference"]["solvent_tanimoto_reference"]["counts"]
    solvents = solvent_panel(requested, counts)
    predictions, _ = predict_main_models(args.smiles, solvents, args.best_dir)
    return {
        "smiles": args.smiles,
        "results": [
            {"solvent": solvent, "deployment_count": counts.get(solvent, 0), "properties": properties}
            for solvent, properties in zip(
                solvents, predict_properties(args.smiles, solvents, bundle, cache, predictions), strict=True,
            )
        ],
    }


def print_human_readable(result: dict) -> None:
    if result.get("status") == "cache_built":
        print(f"Deployment cache: {result['deploy_cache_path']}")
        return
    print(f"Solute: {result['smiles']}")
    for row in result.get("results", [result]):
        print(f"\nSolvent: {row['solvent']}")
        if "properties" in row:
            print(f"{'Property':<8} {'Prediction':>14} {'pre_AE':>14}")
            for prop, item in row["properties"].items():
                print(f"{prop:<8} {item['prediction']:>14.6g} {item['pre_AE']:>14.6g}")
        if "attention" in row:
            print(f"Attention map: {row['attention']['image']}")


def main() -> None:
    json_mode = "--json" in sys.argv[1:]
    try:
        with redirect_stdout(sys.stderr) if json_mode else nullcontext():
            args = parse_args()
            result = predict_request(args)
    except ValueError as exc:
        raise SystemExit(f"Prediction failed: {exc}") from exc
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    else:
        print_human_readable(result)


if __name__ == "__main__":
    main()
