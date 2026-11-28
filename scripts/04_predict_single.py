from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
AE_DIR = ROOT / "src" / "reliability_model"
PREDICT_SCRIPT = AE_DIR / "predict_single_with_ae.py"
MAIN_MODEL_ROOT = ROOT / "src" / "main_model"
BEST_DIR = ROOT / "models" / "main_model"
AE_MODEL = ROOT / "models" / "reliability_model" / "ET_trial52.pkl"
DEPLOY_CACHE = ROOT / "data" / "cache" / "prediction_deploy_cache_et.pkl"
OFFLINE_FEATURE_CSV = ROOT / "results" / "intermediate" / "calibration_features_ae_pre.csv"


def prediction_python() -> Path:
    # Prefer the interpreter used to launch this wrapper.  This makes the
    # release portable across arbitrary Conda environment names (for example
    # Pytorch, MORE, or FLAIR) instead of requiring a workstation-specific
    # environment name.
    candidates = [Path(sys.executable)]

    conda_exe = os.environ.get("CONDA_EXE")
    if conda_exe:
        envs_root = Path(conda_exe).resolve().parents[1] / "envs"
        candidates.extend(envs_root / name / "bin" / "python" for name in ("Pytorch", "MORE", "FLAIR"))

    for conda_root in (
        Path("/opt/anaconda3"),
        Path.home() / "anaconda3",
        Path.home() / "miniconda3",
        Path.home() / "miniforge3",
    ):
        candidates.extend(conda_root / "envs" / name / "bin" / "python" for name in ("Pytorch", "MORE", "FLAIR"))
    checked: set[Path] = set()
    for candidate in candidates:
        # Resolving a venv symlink would make the probe run in the base Python.
        candidate = candidate.absolute()
        if candidate in checked or not candidate.exists():
            continue
        checked.add(candidate)
        probe = subprocess.run(
            [str(candidate), "-c", "import torch, torch_geometric, torch_scatter, rdkit, sklearn, PIL"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if probe.returncode == 0:
            return candidate
    raise RuntimeError(
        "No compatible Python environment was found. See the README for the runtime dependencies."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Predict Abs/Emi/Plqy/log10(epsilon) from the mean of five main models "
            "and report the Extra Trees pre_AE for each property."
        )
    )
    parser.add_argument("--smiles", default=None, help="Solute SMILES. If omitted, the inner script asks interactively.")
    parser.add_argument("--solvent", action="append", default=[],
                        help="Solvent SMILES. Repeat this option or put one SMILES per line.")
    parser.add_argument("--build_cache_only", action="store_true", help="Build deployment cache and exit.")
    parser.add_argument("--rebuild_cache", action="store_true", help="Rebuild deployment cache even if it already exists.")
    parser.add_argument("--deploy-cache", type=Path, default=DEPLOY_CACHE, help="Deployment cache path.")
    maps = parser.add_mutually_exclusive_group()
    maps.add_argument("--attention-map", type=Path, metavar="PNG", help="Save one attention map with prediction.")
    maps.add_argument("--attention-dir", type=Path, metavar="DIR",
                      help="Save an attention map for each explicitly requested solvent.")
    parser.add_argument("--attention-max-percent", type=float, metavar="PERCENT",
                        help="Set the same color scale across runs. Defaults to an automatic scale.")
    parser.add_argument("--json", action="store_true", help="Print JSON to stdout.")
    parser.add_argument("--check", action="store_true", help="Only check required files and print the command.")
    return parser.parse_args()


def required_files(*, maps_only: bool = False) -> list[Path]:
    files = [
        PREDICT_SCRIPT,
        MAIN_MODEL_ROOT / "data_loading.py",
        MAIN_MODEL_ROOT / "model_factory.py",
        MAIN_MODEL_ROOT / "trainer.py",
        ROOT / "data" / "splits" / "deployment" / "deployment.csv",
        ROOT / "models" / "pretrained" / "MORE.pth",
    ]
    if not maps_only:
        files.extend([AE_MODEL, OFFLINE_FEATURE_CSV])
    for fold in range(1, 6):
        files.append(BEST_DIR / f"fold_{fold:02d}" / "best_model.pt")
    return files


def main() -> None:
    args = parse_args()
    missing = [path for path in required_files(maps_only=args.attention_dir is not None) if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing required files. Install the FLAIR v7 ET runtime assets before predicting.\n"
            + "\n".join(f"  - {p}" for p in missing)
        )
    runtime_python = prediction_python()

    cmd = [
        str(runtime_python),
        str(PREDICT_SCRIPT),
        "--split",
        "ae",
        "--best_dir",
        str(BEST_DIR),
        "--ae_model",
        str(AE_MODEL),
        "--deploy_cache",
        str(args.deploy_cache.expanduser().resolve()),
        "--offline_csv",
        str(OFFLINE_FEATURE_CSV),
    ]
    if args.smiles is not None:
        cmd.extend(["--smiles", args.smiles])
    for solvent in args.solvent:
        cmd.extend(["--solvent", solvent])
    if args.build_cache_only:
        cmd.append("--build_cache_only")
    if args.rebuild_cache:
        cmd.append("--rebuild_cache")
    if args.attention_map:
        cmd.extend(["--attention-map", str(args.attention_map.expanduser().resolve())])
    if args.attention_dir:
        cmd.extend(["--attention-dir", str(args.attention_dir.expanduser().resolve())])
    if args.attention_max_percent is not None:
        cmd.extend(["--attention-max-percent", str(args.attention_max_percent)])
    if args.json:
        cmd.append("--json")

    if args.check:
        print("[Predict] cwd:", AE_DIR)
        print("[Predict] Python runtime:", runtime_python)
        print("[Predict] main model code:", MAIN_MODEL_ROOT)
        print("[Predict] command:", " ".join(cmd))
        print("[Predict] check passed; prediction not started.")
        return
    env = dict(os.environ)
    env["MAIN_MODEL_ROOT"] = str(MAIN_MODEL_ROOT)
    env["MODEL_CODE_ROOT"] = str(MAIN_MODEL_ROOT)
    completed = subprocess.run(cmd, cwd=AE_DIR, env=env, check=False)
    if completed.returncode:
        raise SystemExit(completed.returncode)


if __name__ == "__main__":
    main()
