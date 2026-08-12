from __future__ import annotations

import argparse
import hashlib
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
    build_solvent_tanimoto_reference,
    build_unique_tanimoto_reference,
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
    solvent_reference_features,
    standardize_columns,
    tanimoto_neighborhood_features,
)

import importlib

offline = importlib.import_module("01_generate_offline_features")


PROPERTY_DISPLAY_ORDER = ["abs", "emi", "plqy", "em"]
VARIANCE_COLUMNS = [
    "ensemble_pred_mean",
    "ensemble_pred_std",
    "ensemble_pred_range",
    "ensemble_pred_mad",
    "ensemble_pred_cv",
    "ensemble_base_to_mean_abs",
]


def content_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def uses_calibration_feature_cache(ae_bundle: Dict) -> bool:
    model_name = str(ae_bundle.get("model_name", ""))
    version = str(ae_bundle.get("version", ""))
    return (
        model_name in {
            "rank_ensemble_top3",
            "rf_150_leaf1_sqrt_oob",
            "rf_property_specific_hpo100_24f_ensemble_base",
        }
        or version.startswith("ae_pre_rank_ensemble_top3")
        or version.startswith("ae_pre_rf_leaf1_sqrt_oob")
        or version.startswith("ae_pre_rf_property_specific_hpo100")
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict Abs/Emi/Plqy/Em and numeric pre_AE for one solute/solvent pair."
    )
    parser.add_argument("--smiles", default=None, help="Solute SMILES. If omitted, the script will ask interactively.")
    parser.add_argument("--solvent", default=None, help="Solvent SMILES. If omitted, the script will ask interactively.")
    parser.add_argument("--split", choices=["random", "scaffold", "ae"], default="ae")
    parser.add_argument("--best_dir", default="../../models/main_model")
    parser.add_argument(
        "--ae_model",
        default="../../models/reliability_model/reliability_rf_property_specific_hpo100_32features_solvent.pkl",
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
        raise ValueError("solute SMILES 。")
    if not args.solvent:
        raise ValueError("solvent SMILES 。")
    return args


def resolve_path(path: str | None, default: str | None = None) -> Path:
    raw = path or default
    if raw is None:
        raise ValueError("Missing path.")
    p = Path(raw)
    if not p.is_absolute():
        p = Path(__file__).resolve().parent / p
    return p.resolve()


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
    checkpoints = offline.discover_checkpoints(best_dir, split=split, expected=5)
    loaded = []
    for fold_idx, checkpoint in enumerate(checkpoints, start=1):
        paths = auto_dataset_paths(checkpoint, extra_roots=[".", Path(__file__).resolve().parent])
        log(f"[Single Predict] loading main model fold {fold_idx}/5")
        model = MyPredictionModel.load(
            checkpoint,
            train_csv_override=paths["reference_csv"],
            cv_fold_override=paths["reference_fold"],
        )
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

    checkpoints = offline.discover_checkpoints(best_dir, split=split, expected=5)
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
    return Path(__file__).resolve().parents[2] / "results" / "intermediate" / f"reference_cache_{split}_fold{fold_idx}.pkl"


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
    reference = build_reference_info(
        paths["reference_csv"],
        cv_fold=paths["reference_fold"],
        fold_role="train" if paths["reference_fold"] is not None else None,
    )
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
        knn_cache_path=Path(__file__).resolve().parents[2] / "results" / "intermediate" / f"knn_local_error_deploy_cache_{split}.pkl",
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


def build_latest_rank_ensemble_cache(
    offline_csv: Path,
    train_and_val_csv: Path,
    *,
    ensemble_base: bool,
) -> Dict:
    if not offline_csv.exists():
        raise FileNotFoundError(f"Missing offline feature CSV: {offline_csv}")
    if not train_and_val_csv.exists():
        raise FileNotFoundError(f"Missing TrainAndVal CSV: {train_and_val_csv}")

    ref_df = standardize_columns(pd.read_csv(train_and_val_csv))
    ref_mols = [mol_from_smiles(smi) for smi in ref_df[config.SMILES_COLUMN].astype(str).tolist()]
    valid_mols = [mol for mol in ref_mols if mol is not None]
    neighbor_smiles_column = "_canonical_smiles" if "_canonical_smiles" in ref_df.columns else config.SMILES_COLUMN
    ref_fps, ref_scaffolds = build_unique_tanimoto_reference(ref_df[neighbor_smiles_column])
    solvent_tanimoto_reference = build_solvent_tanimoto_reference(ref_df[config.SOLVENT_COLUMN].tolist())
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
    if ensemble_base:
        keys = ["property", "row_index"]
        group_sizes = df.groupby(keys, sort=False).size()
        if not (group_sizes == 5).all():
            raise ValueError(
                "Ensemble deployment cache requires five base-model rows per sample/property; "
                f"found {group_sizes.value_counts().to_dict()}"
            )
        constant_columns = ["split", "smiles", "solvent", "y_true"]
        for column in constant_columns:
            if (df.groupby(keys, sort=False)[column].nunique(dropna=False) != 1).any():
                raise ValueError(f"Column {column} is inconsistent across base-model rows.")
        grouped = df.groupby(keys, as_index=False, sort=False)
        sample = grouped[constant_columns].first()
        prediction = grouped["base_prediction"].mean().rename(columns={"base_prediction": "base_prediction"})
        df = sample.merge(prediction, on=keys, how="left", validate="one_to_one")
        df["abs_error"] = np.abs(
            df["base_prediction"].to_numpy(dtype=float) - df["y_true"].to_numpy(dtype=float)
        )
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
        scaffold_stats = sub.groupby("_direct_scaffold")["abs_error"].agg(
            count="count",
            mean="mean",
            median="median",
            max="max",
            std=lambda values: float(values.std(ddof=0)),
        )
        scaffold_solvent_stats = sub.groupby(["_direct_scaffold", "solvent"])["abs_error"].agg(["count", "mean"])
        stats_by_property[prop] = {
            "global": global_stats,
            "scaffold": scaffold_stats,
            "scaffold_solvent": scaffold_solvent_stats,
        }

    return {
        "version": "single_predict_rank_ensemble_cache_v6",
        "base_prediction_type": (
            "mean_of_5_base_models_before_ae_prediction" if ensemble_base else "individual_base_model"
        ),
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
    ensemble_base: bool,
) -> Dict:
    expected_base_type = (
        "mean_of_5_base_models_before_ae_prediction" if ensemble_base else "individual_base_model"
    )
    if deploy_cache_path.exists() and not rebuild:
        log(f"[Deploy Cache] loading latest rank-ensemble cache: {deploy_cache_path}")
        with open(deploy_cache_path, "rb") as f:
            cache = pickle.load(f)
        cache_matches_inputs = (
            cache.get("version") == "single_predict_rank_ensemble_cache_v6"
            and cache.get("base_prediction_type") == expected_base_type
            and cache.get("offline_csv_sha256") == content_sha256(offline_csv)
            and cache.get("train_and_val_csv_sha256") == content_sha256(train_and_val_csv)
        )
        if cache_matches_inputs:
            return cache
        log("[Deploy Cache] cache version or source content changed; rebuilding")

    cache = build_latest_rank_ensemble_cache(
        offline_csv,
        train_and_val_csv,
        ensemble_base=ensemble_base,
    )
    deploy_cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = deploy_cache_path.with_suffix(deploy_cache_path.suffix + ".tmp")
    with open(tmp_path, "wb") as f:
        pickle.dump(cache, f)
    os.replace(tmp_path, deploy_cache_path)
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
    row.update(
        tanimoto_neighborhood_features(
            mol,
            reference["fps"],
            reference["neighbor_scaffolds"],
        )
    )
    row.update(solvent_reference_features(solvent, reference["solvent_tanimoto_reference"]))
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


def predict_member_ae(ae_bundle: Dict, prop: str, feature_df: pd.DataFrame) -> List[float]:
    predictions = []
    for member in ae_bundle["members"]:
        model = ae_bundle["models"][member]["models"][prop]
        pred_log = float(model.predict(feature_df.to_numpy(dtype=float))[0])
        pred_ae = float(inverse_log_error(np.asarray([pred_log]), prop)[0])
        predictions.append(pred_ae)
    return predictions


def predict_single(args: argparse.Namespace) -> Dict:
    root = Path(__file__).resolve().parent
    ae_model_path = resolve_path(args.ae_model)
    deploy_cache_path = resolve_path(args.deploy_cache, f"../../models/reliability_model/prediction_deploy_cache_{args.split}.pkl")

    if not ae_model_path.exists():
        raise FileNotFoundError(f"Missing AE pkl: {ae_model_path}")
    with open(ae_model_path, "rb") as f:
        ae_bundle = pickle.load(f)

    uses_calibration_features = uses_calibration_feature_cache(ae_bundle)
    base_prediction_type = str(ae_bundle.get("base_prediction_type", "individual_base_model"))
    ensemble_base = base_prediction_type == "mean_of_5_base_models_before_ae_prediction"
    offline_default = (
        ae_bundle.get("calibration_features_csv")
        if uses_calibration_features
        else f"../../results/intermediate/offline_ae_features_{args.split}.csv"
    )
    offline_csv = resolve_path(args.offline_csv, offline_default)
    if uses_calibration_features:
        train_and_val_csv = root.parents[1] / "data" / "splits" / "deployment" / "deployment.csv"
        deploy_cache = load_or_build_latest_rank_ensemble_cache(
            offline_csv=offline_csv,
            train_and_val_csv=train_and_val_csv,
            deploy_cache_path=deploy_cache_path,
            rebuild=args.rebuild_cache,
            ensemble_base=ensemble_base,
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
            "base_prediction_type": base_prediction_type,
        }

    loaded_main = load_main_models(args.split, args.best_dir, args.batch_size)
    main_pred_df = predict_main_models(loaded_main, args.smiles, args.solvent, args.batch_size)

    output = {
        "smiles": args.smiles,
        "solvent": args.solvent,
        "properties": {},
    }

    for prop in PROPERTY_DISPLAY_ORDER:
        fold_values = main_pred_df[prop].to_numpy(dtype=float)
        pred_mean = float(np.mean(fold_values))
        ae_values = []
        feature_positions = [None] if ensemble_base else list(range(len(main_pred_df)))
        for fold_pos in feature_positions:
            if fold_pos is None:
                base_value = pred_mean
            else:
                base_value = float(main_pred_df.loc[fold_pos, prop])
            if uses_calibration_features:
                row = latest_rank_ensemble_feature_row(
                    smiles=args.smiles,
                    solvent=args.solvent,
                    prop=prop,
                    base_value=base_value,
                    fold_values=fold_values,
                    cache=deploy_cache,
                )
                feature_df = pd.DataFrame([row]).reindex(columns=ae_bundle["feature_columns"], fill_value=0.0)
                calibrated_ae = float(np.mean(predict_member_ae(ae_bundle, prop, feature_df)))
            else:
                if fold_pos is None:
                    raise ValueError("Ensemble-base AE models require the calibration-feature deployment path.")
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
            ae_values.append(calibrated_ae)

        output["properties"][prop] = {
            "prediction": pred_mean,
            "pre_AE": float(np.mean(ae_values)),
        }
    return output


def print_human_readable(result: Dict) -> None:
    print("\n=== Single Molecule Prediction ===")
    print(f"solute : {result['smiles']}")
    print(f"solvent: {result['solvent']}")
    print(f"\n{'Property':<8} {'Prediction':>14} {'pre_AE':>14}")
    for prop in PROPERTY_DISPLAY_ORDER:
        item = result["properties"][prop]
        print(
            f"{prop:<8} "
            f"{item['prediction']:>14.6g} "
            f"{item['pre_AE']:>14.6g}"
        )


if __name__ == "__main__":
    parsed = fill_interactive_inputs(parse_args())
    result = predict_single(parsed)
    if parsed.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print_human_readable(result)
