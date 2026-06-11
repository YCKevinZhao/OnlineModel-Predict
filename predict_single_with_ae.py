from __future__ import annotations

import argparse
import importlib
import json
import os
import pickle
import tempfile
import warnings
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("PYTHONWARNINGS", "ignore")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

warnings.simplefilter("ignore")

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

import config
from ae_from_pt import (
    MyPredictionModel,
    auto_dataset_paths,
    build_reference_info,
    inverse_log_error,
    log,
    predict_csv_with_checkpoint,
)
from data_utils import (
    extract_features_for_error_model,
    extract_solute_ecfp_features,
    extract_solvent_ecfp_features,
    get_morgan_fingerprint,
    get_scaffold_smiles,
    max_tanimoto_to_train_set,
    mol_from_smiles,
    records_from_dataframe,
    scaffold_novelty,
    scaffold_similarity,
    standardize_columns,
)

PROPERTY_DISPLAY_ORDER = ["abs", "emi", "plqy", "em"]
VARIANCE_COLUMNS = [
    "ensemble_pred_mean",
    "ensemble_pred_std",
    "ensemble_pred_range",
    "ensemble_pred_mad",
    "ensemble_pred_cv",
    "ensemble_base_to_mean_abs",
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
        if alias not in os.sys.modules:
            os.sys.modules[alias] = importlib.import_module(target)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict Abs/Emi/Plqy/Em and AE for one solute/solvent pair using 5 .pt models and the AE .pkl model."
    )
    parser.add_argument("--smiles", default=None, help="Solute SMILES. If omitted, the script will ask interactively.")
    parser.add_argument("--solvent", default=None, help="Solvent SMILES. If omitted, the script will ask interactively.")
    parser.add_argument("--split", choices=["random", "scaffold", "ae"], default="ae")
    parser.add_argument("--best_dir", default="../code_final/Final_HPO30_T030_AE_5fold")
    parser.add_argument(
        "--ae_model",
        default="models/ae_spearman_optimized_solute_ecfp_from_offline_features_ae.pkl",
        help="AE pkl model path.",
    )
    parser.add_argument("--offline_csv", default=None, help="Offline AE feature CSV used to build kNN error cache.")
    parser.add_argument("--deploy_cache", default=None, help="Deployment cache path. Created automatically if missing.")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--rebuild_cache", action="store_true", help="Rebuild deployment cache even if it already exists.")
    parser.add_argument("--build_cache_only", action="store_true", help="Only build deployment cache and exit.")
    parser.add_argument("--json", action="store_true", help="Print compact JSON only.")
    return parser.parse_args()


def fill_interactive_inputs(args: argparse.Namespace) -> argparse.Namespace:
    if args.build_cache_only:
        args.smiles = args.smiles or "CCO"
        args.solvent = args.solvent or "O"
        return args

    if args.smiles is None or str(args.smiles).strip() == "":
        args.smiles = input(" solute SMILES: ").strip()
    if args.solvent is None or str(args.solvent).strip() == "":
        args.solvent = input(" solvent SMILES: ").strip()

    if not args.smiles:
        raise ValueError("Solute SMILES cannot be empty.")
    if not args.solvent:
        raise ValueError("Solvent SMILES cannot be empty.")
    return args


def resolve_path(path: str | None, default: str | None = None) -> Path:
    raw = path or default
    if raw is None:
        raise ValueError("Missing path.")
    p = Path(raw)
    if not p.is_absolute():
        p = Path(__file__).resolve().parent / p
    return p.resolve()


def discover_checkpoints(best_dir: str, split: str = "ae", expected: int = 5) -> List[str]:
    root = Path(best_dir)
    if not root.is_absolute():
        root = Path(__file__).resolve().parent / root
    if not root.exists():
        raise FileNotFoundError(f"Missing checkpoint directory: {root}")
    prefix = "AE" if split.lower() == "ae" else split
    paths = []
    for fold in range(1, expected + 1):
        path = root / f"{prefix}_{fold}" / "best_by_val_r2.pt"
        if not path.exists():
            raise FileNotFoundError(f"Missing checkpoint: {path}")
        paths.append(str(path.resolve()))
    return paths


def make_query_csv(smiles: str, solvent: str) -> str:
    row = {
        config.SMILES_COLUMN: smiles,
        config.SOLVENT_COLUMN: solvent,
        "abs": 0.0,
        "emi": 0.0,
        "plqy": 0.0,
        "em": 0.0,
    }
    tmp = tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, newline="")
    pd.DataFrame([row]).to_csv(tmp.name, index=False)
    tmp.close()
    return tmp.name


def load_main_models(split: str, best_dir: str, batch_size: int):
    checkpoints = discover_checkpoints(best_dir, split=split, expected=5)
    loaded = []
    for fold_idx, checkpoint in enumerate(checkpoints, start=1):
        try:
            paths = auto_dataset_paths(checkpoint, extra_roots=[".", Path(__file__).resolve().parent])
        except FileNotFoundError:
            paths = {"reference_csv": None, "calibration_csv": None, "ae_test_csv": None}
        log(f"[Single Predict] loading main model fold {fold_idx}/5")
        model = MyPredictionModel.load(checkpoint, train_csv_override=paths["reference_csv"])
        loaded.append(
            {
                "fold": fold_idx,
                "checkpoint": checkpoint,
                "paths": paths,
                "model": model,
            }
        )
    return loaded


def predict_main_models(loaded_models: List[Dict], smiles: str, solvent: str, batch_size: int) -> pd.DataFrame:
    query_csv = make_query_csv(smiles, solvent)
    rows = []
    try:
        for item in loaded_models:
            fold = item["fold"]
            pred_df = predict_csv_with_checkpoint(item["model"], query_csv, output_csv=None, batch_size=batch_size)
            row = {"fold": fold}
            for prop in PROPERTY_DISPLAY_ORDER:
                row[prop] = float(pred_df.loc[0, f"pred_{prop}"])
            rows.append(row)
    finally:
        try:
            os.unlink(query_csv)
        except OSError:
            pass
    return pd.DataFrame(rows)


def build_deploy_cache(
    *,
    split: str,
    best_dir: str,
    offline_csv: Path,
    ae_feature_columns: List[str],
    knn_cache_path: Path | None = None,
    rebuild_reference: bool = False,
) -> Dict:
    log("[Deploy Cache] building deployment cache")
    if not offline_csv.exists():
        raise FileNotFoundError(f"Missing offline feature CSV: {offline_csv}")
    needs_solute_ecfp = any(col.startswith("solute_ecfp_") for col in ae_feature_columns)

    checkpoints = discover_checkpoints(best_dir, split=split, expected=5)
    reference_infos = []
    for fold_idx, checkpoint in enumerate(checkpoints, start=1):
        paths = auto_dataset_paths(checkpoint, extra_roots=[".", Path(__file__).resolve().parent])
        reference_infos.append(
            load_or_build_fold_reference(
                split=split,
                fold_idx=fold_idx,
                checkpoint=checkpoint,
                paths=paths,
                rebuild=rebuild_reference,
            )
        )

    if knn_cache_path is not None and knn_cache_path.exists():
        log(f"[Deploy Cache] loading prebuilt kNN cache: {knn_cache_path}")
        with open(knn_cache_path, "rb") as f:
            knn_cache = pickle.load(f)
        base_feature_columns = knn_cache["base_feature_columns"]
        cache_has_solute_ecfp = any(col.startswith("solute_ecfp_") for col in base_feature_columns)
        if cache_has_solute_ecfp == needs_solute_ecfp:
            knn_by_property = knn_cache["knn_by_property"]
            k_values = knn_cache["k_values"]
        else:
            log("[Deploy Cache] prebuilt kNN cache feature set mismatches AE model; rebuilding kNN cache")
            knn_by_property = None
            base_feature_columns = None
            k_values = None
    else:
        knn_by_property = None
        base_feature_columns = None
        k_values = None

    if knn_by_property is None:
        compare = importlib.import_module("03_compare_ae_tree_models")
        log(f"[Deploy Cache] loading offline features for kNN cache: {offline_csv}")
        df = pd.read_csv(offline_csv)
        df = compare.append_live_solvent_ecfp(df)
        if needs_solute_ecfp:
            df = compare.append_live_solute_ecfp(df)
        base_feature_columns = compare.feature_columns(df)
        max_k = 30
        k_values = [5, 10, 30]
        knn_by_property = {}
        for prop in config.PROPERTIES:
            sub = df[(df["split"] == "calibration") & (df["property"] == prop)].copy()
            if len(sub) <= max_k:
                raise ValueError(f"Too few calibration rows for {prop}.")
            X = sub[base_feature_columns].to_numpy(dtype=float)
            y_log = sub["log_abs_error"].to_numpy(dtype=float)
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            nbrs = NearestNeighbors(n_neighbors=max_k, metric="euclidean", algorithm="auto", n_jobs=-1)
            nbrs.fit(X_scaled)
            knn_by_property[prop] = {
                "scaler": scaler,
                "nbrs": nbrs,
                "target_log_error": y_log,
                "base_feature_columns": base_feature_columns,
                "n_calibration": int(len(sub)),
            }
            log(f"[Deploy Cache] kNN cache {prop}: n={len(sub)}")

    return {
        "version": "single_predict_deploy_cache_v1",
        "split": split,
        "reference_infos": reference_infos,
        "knn_by_property": knn_by_property,
        "base_feature_columns": base_feature_columns,
        "ae_feature_columns": ae_feature_columns,
        "k_values": k_values,
    }


def reference_cache_path(split: str, fold_idx: int) -> Path:
    return Path(__file__).resolve().parent / "models" / f"reference_cache_{split}_fold{fold_idx}.pkl"


def load_or_build_fold_reference(
    *,
    split: str,
    fold_idx: int,
    checkpoint: str,
    paths: Dict,
    rebuild: bool,
) -> Dict:
    path = reference_cache_path(split, fold_idx)
    if path.exists() and not rebuild:
        log(f"[Deploy Cache] loading reference cache fold {fold_idx}/5: {path.name}")
        with open(path, "rb") as f:
            return pickle.load(f)

    log(f"[Deploy Cache] building reference cache fold {fold_idx}/5")
    reference = build_reference_info(paths["reference_csv"])
    reference["solvent_cache"] = None
    item = {
        "fold": fold_idx,
        "checkpoint": checkpoint,
        "reference_csv": paths["reference_csv"],
        "reference_info": reference,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".tmp")
    with open(tmp_path, "wb") as f:
        pickle.dump(item, f)
    os.replace(tmp_path, path)
    log(f"[Deploy Cache] saved reference cache fold {fold_idx}/5: {path}")
    return item


def load_or_build_deploy_cache(
    *,
    split: str,
    best_dir: str,
    offline_csv: Path,
    ae_feature_columns: List[str],
    deploy_cache_path: Path,
    rebuild: bool,
) -> Dict:
    if deploy_cache_path.exists() and not rebuild:
        log(f"[Deploy Cache] loading: {deploy_cache_path}")
        with open(deploy_cache_path, "rb") as f:
            cache = pickle.load(f)
        if list(cache.get("ae_feature_columns", [])) == list(ae_feature_columns):
            return cache
        log("[Deploy Cache] existing deployment cache feature set mismatches AE model; rebuilding")

    cache = build_deploy_cache(
        split=split,
        best_dir=best_dir,
        offline_csv=offline_csv,
        ae_feature_columns=ae_feature_columns,
        knn_cache_path=Path(__file__).resolve().parent / f"models/knn_local_error_deploy_cache_{split}.pkl",
        rebuild_reference=rebuild,
    )
    deploy_cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(deploy_cache_path, "wb") as f:
        pickle.dump(cache, f)
    log(f"[Deploy Cache] saved: {deploy_cache_path}")
    return cache


def knn_local_error_features(row: pd.DataFrame, prop: str, cache: Dict) -> Dict[str, float]:
    item = cache["knn_by_property"][prop]
    base_cols = item["base_feature_columns"]
    X = row[base_cols].to_numpy(dtype=float)
    X_scaled = item["scaler"].transform(X)
    distances, indices = item["nbrs"].kneighbors(X_scaled, n_neighbors=30, return_distance=True)
    target = item["target_log_error"]
    out: Dict[str, float] = {}
    eps = 1e-8
    for k in [5, 10, 30]:
        idx_k = indices[:, :k]
        dist_k = distances[:, :k]
        vals = target[idx_k]
        weights = 1.0 / (dist_k + eps)
        out[f"local_error_knn{k}_log_error_mean"] = float(np.mean(vals, axis=1)[0])
        out[f"local_error_knn{k}_log_error_median"] = float(np.median(vals, axis=1)[0])
        out[f"local_error_knn{k}_log_error_p75"] = float(np.quantile(vals, 0.75, axis=1)[0])
        out[f"local_error_knn{k}_log_error_p90"] = float(np.quantile(vals, 0.90, axis=1)[0])
        out[f"local_error_knn{k}_log_error_weighted_mean"] = float((np.sum(vals * weights, axis=1) / np.sum(weights, axis=1))[0])
        out[f"local_error_knn{k}_distance_mean"] = float(np.mean(dist_k, axis=1)[0])
        out[f"local_error_knn{k}_distance_min"] = float(np.min(dist_k, axis=1)[0])
    return out


def solute_feature_row(reference_info: Dict, smiles: str, solvent: str) -> Dict[str, float | str]:
    query_df = standardize_columns(pd.DataFrame([{config.SMILES_COLUMN: smiles, config.SOLVENT_COLUMN: solvent}]))
    rec = records_from_dataframe(query_df)[0]
    features, names = extract_features_for_error_model(
        solute_mol=rec.get("solute_mol"),
        solute_cache=reference_info["solute_cache"],
        solvent_mol=None,
        solvent_cache=None,
        fold_variance=0.0,
        base_prediction=None,
    )
    row = {name: float(value) for name, value in zip(names, features)}

    solvent_features, solvent_names = extract_solvent_ecfp_features(mol_from_smiles(solvent))
    row.update({name: float(value) for name, value in zip(solvent_names, solvent_features)})

    solute_features, solute_names = extract_solute_ecfp_features(mol_from_smiles(smiles))
    row.update({name: float(value) for name, value in zip(solute_names, solute_features)})
    return row


def ensemble_stats(values: np.ndarray, base_value: float) -> Dict[str, float]:
    values = np.asarray(values, dtype=float)
    mean = float(np.mean(values))
    std = float(np.std(values, ddof=0))
    return {
        "ensemble_pred_mean": mean,
        "ensemble_pred_std": std,
        "ensemble_pred_range": float(np.max(values) - np.min(values)),
        "ensemble_pred_mad": float(np.mean(np.abs(values - mean))),
        "ensemble_pred_cv": float(std / (abs(mean) + 1e-8)),
        "ensemble_base_to_mean_abs": float(abs(base_value - mean)),
    }


def build_latest_rank_ensemble_cache(offline_csv: Path, train_and_val_csv: Path) -> Dict:
    if not offline_csv.exists():
        raise FileNotFoundError(f"Missing offline feature CSV: {offline_csv}")
    if not train_and_val_csv.exists():
        raise FileNotFoundError(f"Missing TrainAndVal CSV: {train_and_val_csv}")

    ref_df = standardize_columns(pd.read_csv(train_and_val_csv))
    ref_mols = [mol_from_smiles(smi) for smi in ref_df[config.SMILES_COLUMN].astype(str).tolist()]
    valid_mols = [mol for mol in ref_mols if mol is not None]
    ref_fps = [get_morgan_fingerprint(mol) for mol in valid_mols]
    scaffold_set = set()
    scaffold_fps = []
    train_and_val_scaffold_counts: Dict[str, int] = {}
    for mol in valid_mols:
        scaffold = get_scaffold_smiles(mol)
        if not scaffold:
            continue
        scaffold_set.add(scaffold)
        train_and_val_scaffold_counts[scaffold] = train_and_val_scaffold_counts.get(scaffold, 0) + 1
        scaffold_fps.append(get_morgan_fingerprint(mol_from_smiles(scaffold)))

    df = pd.read_csv(offline_csv)
    df = df.copy()
    scaffold_by_smiles: Dict[str, str] = {}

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
        scaffold_stats = sub.groupby("_direct_scaffold")["abs_error"].agg(["count", "mean", "median", "max", "std"])
        scaffold_solvent_stats = sub.groupby(["_direct_scaffold", "solvent"])["abs_error"].agg(["count", "mean"])
        stats_by_property[prop] = {
            "global": global_stats,
            "scaffold": scaffold_stats,
            "scaffold_solvent": scaffold_solvent_stats,
        }

    return {
        "version": "single_predict_rank_ensemble_cache_v1",
        "offline_csv": str(offline_csv),
        "train_and_val_csv": str(train_and_val_csv),
        "reference": {
            "mols": valid_mols,
            "fps": ref_fps,
            "scaffold_set": scaffold_set,
            "scaffold_fps": scaffold_fps,
            "scaffold_counts": train_and_val_scaffold_counts,
        },
        "calibration_stats_by_property": stats_by_property,
    }


def load_or_build_latest_rank_ensemble_cache(
    *,
    offline_csv: Path,
    train_and_val_csv: Path,
    deploy_cache_path: Path,
    rebuild: bool,
) -> Dict:
    if deploy_cache_path.exists() and not rebuild:
        log(f"[Deploy Cache] loading latest rank-ensemble cache: {deploy_cache_path}")
        with open(deploy_cache_path, "rb") as f:
            cache = pickle.load(f)
        if cache.get("version") == "single_predict_rank_ensemble_cache_v1":
            return cache
        log("[Deploy Cache] cache version mismatches latest rank-ensemble model; rebuilding")

    cache = build_latest_rank_ensemble_cache(offline_csv, train_and_val_csv)
    deploy_cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(deploy_cache_path, "wb") as f:
        pickle.dump(cache, f)
    log(f"[Deploy Cache] saved latest rank-ensemble cache: {deploy_cache_path}")
    return cache


def latest_rank_ensemble_feature_row(
    *,
    smiles: str,
    solvent: str,
    prop: str,
    base_value: float,
    fold_values: np.ndarray,
    cache: Dict,
) -> Dict[str, float]:
    reference = cache["reference"]
    mol = mol_from_smiles(smiles)
    scaffold = get_scaffold_smiles(mol)
    scaffold_count = float(reference["scaffold_counts"].get(scaffold, 0))
    row = {
        "solute_max_tanimoto": max_tanimoto_to_train_set(mol, reference["mols"], reference["fps"]) if mol is not None else 0.0,
        "solute_scaffold_novel": scaffold_novelty(mol, reference["scaffold_set"]) if mol is not None else 1.0,
        "solute_scaffold_similarity": scaffold_similarity(mol, reference["scaffold_fps"]) if mol is not None else 0.0,
        "base_prediction": float(base_value),
        "solute_scaffold_in_train_and_val": 1.0 if scaffold_count > 0 else 0.0,
        "solute_scaffold_train_and_val_count": scaffold_count,
        "solute_scaffold_train_and_val_count_log1p": float(np.log1p(scaffold_count)),
        "solute_scaffold_train_and_val_count_sqrt": float(np.sqrt(scaffold_count)),
        "solute_scaffold_rare_in_train_and_val": 1.0 if 0 < scaffold_count <= 2 else 0.0,
        "solute_scaffold_common_in_train_and_val": 1.0 if scaffold_count >= 10 else 0.0,
        "base_prediction_fold_std": float(np.std(fold_values, ddof=0)),
        "base_prediction_fold_range": float(np.max(fold_values) - np.min(fold_values)),
    }
    stats = cache["calibration_stats_by_property"][prop]
    global_stats = stats["global"]
    scaffold_stats = stats["scaffold"]
    scaffold_solvent_stats = stats["scaffold_solvent"]
    if scaffold in scaffold_stats.index:
        row["calibration_same_scaffold_count"] = float(scaffold_stats.loc[scaffold, "count"])
        row["calibration_same_scaffold_mean_abs_error"] = float(scaffold_stats.loc[scaffold, "mean"])
        row["calibration_same_scaffold_median_abs_error"] = float(scaffold_stats.loc[scaffold, "median"])
        row["calibration_same_scaffold_max_abs_error"] = float(scaffold_stats.loc[scaffold, "max"])
        std_error = float(scaffold_stats.loc[scaffold, "std"])
        row["calibration_same_scaffold_std_abs_error"] = std_error if np.isfinite(std_error) else float(global_stats["std"])
    else:
        row["calibration_same_scaffold_count"] = 0.0
        row["calibration_same_scaffold_mean_abs_error"] = float(global_stats["mean"])
        row["calibration_same_scaffold_median_abs_error"] = float(global_stats["median"])
        row["calibration_same_scaffold_max_abs_error"] = float(global_stats["max"])
        row["calibration_same_scaffold_std_abs_error"] = float(global_stats["std"])

    solvent_key = (scaffold, solvent)
    if solvent_key in scaffold_solvent_stats.index:
        row["calibration_same_scaffold_solvent_count"] = float(scaffold_solvent_stats.loc[solvent_key, "count"])
        row["calibration_same_scaffold_solvent_mean_abs_error"] = float(scaffold_solvent_stats.loc[solvent_key, "mean"])
    else:
        row["calibration_same_scaffold_solvent_count"] = 0.0
        row["calibration_same_scaffold_solvent_mean_abs_error"] = float(global_stats["mean"])
    return row


def predict_member_ae(ae_bundle: Dict, prop: str, feature_df: pd.DataFrame) -> List[Dict[str, float | str]]:
    out = []
    for member in ae_bundle["members"]:
        model = ae_bundle["models"][member]["models"][prop]
        pred_log = float(model.predict(feature_df.to_numpy(dtype=float))[0])
        pred_ae = float(inverse_log_error(np.asarray([pred_log]), prop)[0])
        out.append({"member": member, "predicted_log_ae": pred_log, "predicted_ae": pred_ae})
    return out


def predict_single(args: argparse.Namespace) -> Dict:
    root = Path(__file__).resolve().parent
    ae_model_path = resolve_path(args.ae_model)
    offline_csv = resolve_path(args.offline_csv, f"results/offline_ae_features_{args.split}.csv")
    deploy_cache_path = resolve_path(args.deploy_cache, f"models/single_predict_deploy_cache_{args.split}.pkl")

    if not ae_model_path.exists():
        raise FileNotFoundError(f"Missing AE pkl: {ae_model_path}")
    install_numpy_module_aliases()
    with open(ae_model_path, "rb") as f:
        ae_bundle = pickle.load(f)

    is_rank_ensemble = ae_bundle.get("model_name") == "rank_ensemble_top3" or str(ae_bundle.get("version", "")).startswith(
        "ae_pre_rank_ensemble_top3"
    )
    if is_rank_ensemble:
        train_and_val_csv = root / "results" / "TrainAndVal.csv"
        deploy_cache = load_or_build_latest_rank_ensemble_cache(
            offline_csv=offline_csv,
            train_and_val_csv=train_and_val_csv,
            deploy_cache_path=deploy_cache_path,
            rebuild=args.rebuild_cache,
        )
    else:
        deploy_cache = load_or_build_deploy_cache(
            split=args.split,
            best_dir=args.best_dir,
            offline_csv=offline_csv,
            ae_feature_columns=ae_bundle["feature_columns"],
            deploy_cache_path=deploy_cache_path,
            rebuild=args.rebuild_cache,
        )

    if args.build_cache_only:
        return {
            "status": "cache_built",
            "split": args.split,
            "deploy_cache_path": str(deploy_cache_path),
            "reference_cache_folds": len(deploy_cache.get("reference_infos", [])),
            "knn_properties": sorted(deploy_cache.get("knn_by_property", {}).keys()),
            "model_name": str(ae_bundle.get("model_name", "AE model")),
        }

    loaded_main = load_main_models(args.split, args.best_dir, args.batch_size)
    main_pred_df = predict_main_models(loaded_main, args.smiles, args.solvent, args.batch_size)

    output = {
        "smiles": args.smiles,
        "solvent": args.solvent,
        "split": args.split,
        "main_model_predictions_by_fold": main_pred_df.to_dict(orient="records"),
        "properties": {},
        "ae_model_path": str(ae_model_path),
        "ae_model_name": str(ae_bundle.get("model_name", "AE model")),
        "deploy_cache_path": str(deploy_cache_path),
    }

    for prop in PROPERTY_DISPLAY_ORDER:
        fold_values = main_pred_df[prop].to_numpy(dtype=float)
        pred_mean = float(np.mean(fold_values))
        pred_std = float(np.std(fold_values, ddof=0))
        ae_rows = []
        ae_values = []
        ae_log_values = []
        for fold_pos in range(len(main_pred_df)):
            base_value = float(main_pred_df.loc[fold_pos, prop])
            if is_rank_ensemble:
                row = latest_rank_ensemble_feature_row(
                    smiles=args.smiles,
                    solvent=args.solvent,
                    prop=prop,
                    base_value=base_value,
                    fold_values=fold_values,
                    cache=deploy_cache,
                )
                feature_df = pd.DataFrame([row]).reindex(columns=ae_bundle["feature_columns"], fill_value=0.0)
                member_rows = predict_member_ae(ae_bundle, prop, feature_df)
                pred_log = float(np.mean([float(item["predicted_log_ae"]) for item in member_rows]))
                calibrated_ae = float(np.mean([float(item["predicted_ae"]) for item in member_rows]))
                ae_rows.append(
                    {
                        "fold": int(main_pred_df.loc[fold_pos, "fold"]),
                        "base_prediction": base_value,
                        "predicted_log_ae": pred_log,
                        "predicted_ae_raw": calibrated_ae,
                        "predicted_ae": calibrated_ae,
                        "calibration_applied": False,
                        "member_predictions": member_rows,
                    }
                )
            else:
                item = deploy_cache["reference_infos"][fold_pos]
                row = solute_feature_row(item["reference_info"], args.smiles, args.solvent)
                row["base_prediction"] = base_value
                row.update(ensemble_stats(fold_values, base_value))

                base_df = pd.DataFrame([row])
                row.update(knn_local_error_features(base_df, prop, deploy_cache))
                feature_df = pd.DataFrame([row]).reindex(columns=ae_bundle["feature_columns"], fill_value=0.0)
                pred_log = float(ae_bundle["models"][prop].predict(feature_df.to_numpy(dtype=float))[0])
                pred_ae = float(inverse_log_error(np.asarray([pred_log]), prop)[0])
                calibrated_ae = pred_ae
                calibrators = ae_bundle.get("ae_calibrators") or {}
                if prop in calibrators:
                    raw_calibrated_ae = float(calibrators[prop].predict(np.asarray([pred_ae], dtype=float))[0])
                    apply_min_by_property = ae_bundle.get("calibration_apply_min_ae_by_property") or {}
                    apply_min = apply_min_by_property.get(prop, ae_bundle.get("calibration_apply_min_ae"))
                    if apply_min is None or pred_ae >= float(apply_min):
                        calibrated_ae = raw_calibrated_ae
                ae_rows.append(
                    {
                        "fold": int(item["fold"]),
                        "base_prediction": base_value,
                        "predicted_log_ae": pred_log,
                        "predicted_ae_raw": pred_ae,
                        "predicted_ae": calibrated_ae,
                        "calibration_applied": bool(prop in calibrators and calibrated_ae != pred_ae),
                    }
                )
            ae_log_values.append(pred_log)
            ae_values.append(calibrated_ae)

        output["properties"][prop] = {
            "prediction_mean": pred_mean,
            "prediction_std_across_5pt": pred_std,
            "prediction_min_across_5pt": float(np.min(fold_values)),
            "prediction_max_across_5pt": float(np.max(fold_values)),
            "prediction_by_fold": [
                {"fold": int(row["fold"]), "prediction": float(row[prop])}
                for row in main_pred_df[["fold", prop]].to_dict(orient="records")
            ],
            "predicted_ae_mean": float(np.mean(ae_values)),
            "predicted_ae_std": float(np.std(ae_values, ddof=0)),
            "predicted_log_ae_mean": float(np.mean(ae_log_values)),
            "ae_calibration_applied": bool(prop in (ae_bundle.get("ae_calibrators") or {})),
            "ae_by_fold_feature_row": ae_rows,
        }
    return output


def print_human_readable(result: Dict) -> None:
    print("\n=== Single Molecule Prediction ===")
    print(f"solute : {result['smiles']}")
    print(f"solvent: {result['solvent']}")
    print("\nProperty predictions are the mean of 5 .pt main models.")
    model_name = result.get("ae_model_name") or "AE model"
    print(f"AE is the mean AE predicted by {model_name} over 5 fold-style feature rows.\n")
    print(f"{'Property':<8} {'Pred_mean':>14} {'Pred_std':>12} {'Pred_min':>12} {'Pred_max':>12} {'Pred_AE':>14} {'AE_std':>12}")
    for prop in PROPERTY_DISPLAY_ORDER:
        item = result["properties"][prop]
        print(
            f"{prop:<8} "
            f"{item['prediction_mean']:>14.6g} "
            f"{item['prediction_std_across_5pt']:>12.6g} "
            f"{item['prediction_min_across_5pt']:>12.6g} "
            f"{item['prediction_max_across_5pt']:>12.6g} "
            f"{item['predicted_ae_mean']:>14.6g} "
            f"{item['predicted_ae_std']:>12.6g}"
        )
    print("\nModel/cache:")
    print(f"AE model   : {result.get('ae_model_name', 'AE model')}")
    print(f"AE pkl      : {result['ae_model_path']}")
    print(f"deploy cache: {result['deploy_cache_path']}")


if __name__ == "__main__":
    parsed = fill_interactive_inputs(parse_args())
    result = predict_single(parsed)
    if parsed.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print_human_readable(result)
