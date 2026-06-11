from __future__ import annotations

import argparse
import ctypes
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent
AE_DIR = ROOT / "ae_offline_features_clean"
PREDICT_SCRIPT = AE_DIR / "predict_single_with_ae.py"
MAIN_MODEL_ROOT = ROOT / "code_final"
BEST_DIR = ROOT / "code_final" / "Final_HPO30_T030_AE_5fold"
AE_MODEL = AE_DIR / "models" / "ae_spearman_optimized_solute_ecfp_from_offline_features_ae.pkl"
DEPLOY_CACHE = AE_DIR / "models" / "single_predict_deploy_cache_ae_solute_ecfp.pkl"
OFFLINE_FEATURE_CSV = AE_DIR / "results" / "offline_ae_features_ae_pre.csv"


def configure_console_encoding() -> None:
    if os.name == "nt":
        try:
            ctypes.windll.kernel32.SetConsoleOutputCP(65001)
            ctypes.windll.kernel32.SetConsoleCP(65001)
        except Exception:
            pass
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict Abs/Emi/Plqy/Em and AE for one solute/solvent pair using the final rank-ensemble log-AE model."
    )
    parser.add_argument("--smiles", default=None, help="Solute SMILES. If omitted, the inner script asks interactively.")
    parser.add_argument("--solvent", default=None, help="Solvent SMILES. If omitted, the inner script asks interactively.")
    parser.add_argument("--build_cache_only", action="store_true", help="Build deployment cache and exit.")
    parser.add_argument("--rebuild_cache", action="store_true", help="Rebuild deployment cache even if it already exists.")
    parser.add_argument("--json", action="store_true", help="Print compact JSON only.")
    parser.add_argument("--check", action="store_true", help="Only check required files and print the command.")
    return parser.parse_args()


def prompt_for_inputs(args: argparse.Namespace) -> argparse.Namespace:
    if args.build_cache_only or args.check:
        return args
    if args.smiles is None or not str(args.smiles).strip():
        args.smiles = input("Input solute SMILES: ").strip()
    if args.solvent is None or not str(args.solvent).strip():
        args.solvent = input("Input solvent SMILES: ").strip()
    if not args.smiles:
        raise ValueError("Solute SMILES cannot be empty.")
    if not args.solvent:
        raise ValueError("Solvent SMILES cannot be empty.")
    return args


def required_files(args: argparse.Namespace) -> list[Path]:
    files = [PREDICT_SCRIPT, MAIN_MODEL_ROOT / "data_loading.py", MAIN_MODEL_ROOT / "model_factory.py", MAIN_MODEL_ROOT / "trainer.py", AE_MODEL]
    if args.rebuild_cache or args.build_cache_only or not DEPLOY_CACHE.exists():
        files.append(OFFLINE_FEATURE_CSV)
    for fold in range(1, 6):
        files.append(BEST_DIR / f"AE_{fold}" / "best_by_val_r2.pt")
    return files


def render_progress(percent: int, label: str) -> None:
    percent = max(0, min(100, int(percent)))
    columns = shutil.get_terminal_size((80, 20)).columns
    width = min(24, max(10, columns - 36))
    label_width = min(22, max(8, columns - width - 14))
    filled = int(width * percent / 100)
    bar = "#" * filled + "-" * (width - filled)
    safe_label = label[:label_width]
    line = f"[{bar}] {percent:3d}% {safe_label:<{label_width}}"
    line = line[: max(1, columns - 1)]
    last_len = getattr(render_progress, "_last_len", 0)
    try:
        print("\r" + line.ljust(last_len), end="", flush=True)
    except OSError:
        pass
    render_progress._last_len = len(line)


def progress_from_line(line: str, current: int) -> tuple[int, str]:
    if "[Deploy Cache]" in line:
        if "loading" in line:
            return max(current, 8), "Loading deploy cache"
        if "building" in line:
            return max(current, 10), "Building deploy cache"
        if "saved" in line:
            return max(current, 18), "Deploy cache ready"

    match = re.search(r"loading main model fold\s+(\d+)/5", line, flags=re.IGNORECASE)
    if match:
        fold = int(match.group(1))
        return max(current, 10 + fold * 12), f"Loading main model {fold}/5"

    if "checkpoint ready" in line:
        return max(current, min(74, current + 4)), "Main model loaded"

    match = re.search(r"batch\s+(\d+)/(\d+)", line, flags=re.IGNORECASE)
    if match:
        batch_idx = int(match.group(1))
        batch_total = max(1, int(match.group(2)))
        return max(current, 70 + int(20 * batch_idx / batch_total)), "Running prediction"

    if line.lstrip().startswith("{"):
        return max(current, 96), "Formatting result"

    return current, ""


def extract_json_payload(output: str) -> dict:
    starts = [m.start() for m in re.finditer(r"(?m)^\{", output)]
    last_error: Exception | None = None
    for start in reversed(starts):
        try:
            return json.loads(output[start:])
        except Exception as exc:
            last_error = exc
    raise ValueError(f"Could not parse prediction JSON from child output: {last_error}")


def print_result_table(result: dict) -> None:
    display_names = {
        "abs": "λ_abs",
        "emi": "λ_emi",
        "plqy": "Φ",
        "em": "log ε",
    }

    def reliability(prop: str, predicted_ae: float) -> str:
        if prop in {"abs", "emi"}:
            if predicted_ae < 10:
                return "Very High"
            if predicted_ae < 20:
                return "High"
            if predicted_ae < 40:
                return "Medium"
            if predicted_ae <= 80:
                return "Low"
            return "Out of applicability domain"
        if prop == "plqy":
            if predicted_ae < 0.08:
                return "High"
            if predicted_ae < 0.15:
                return "Medium"
            if predicted_ae <= 0.20:
                return "Low"
            return "Out of applicability domain"
        if prop == "em":
            if predicted_ae < 0.20:
                return "High"
            if predicted_ae < 0.40:
                return "Medium"
            if predicted_ae <= 0.60:
                return "Low"
            return "Out of applicability domain"
        return "Unknown"

    print("\n=== Single Molecule Prediction ===")
    print(f"solute : {result['smiles']}")
    print(f"solvent: {result['solvent']}")
    print()
    print(f"{'Property':<14} {'Prediction':>14} {'Predicted AE':>14} {'Reliability':>20}")
    for prop in ["abs", "emi", "plqy", "em"]:
        item = result["properties"][prop]
        predicted_ae = float(item["predicted_ae_mean"])
        print(
            f"{display_names[prop]:<14} "
            f"{item['prediction_mean']:>14.6g} "
            f"{predicted_ae:>14.6g} "
            f"{reliability(prop, predicted_ae):>20}"
        )


def run_with_single_progress_bar(cmd: list[str], env: dict[str, str], *, output_json: bool) -> None:
    child_cmd = [*cmd]
    if "--json" not in child_cmd:
        child_cmd.append("--json")

    process = subprocess.Popen(
        child_cmd,
        cwd=AE_DIR,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )

    output_lines: list[str] = []
    percent = 3
    label = "Starting"
    spinner = "|/-\\"
    spinner_index = 0
    render_progress(percent, label)
    line_queue: queue.Queue[str | None] = queue.Queue()

    def read_child_output() -> None:
        assert process.stdout is not None
        try:
            for child_line in process.stdout:
                line_queue.put(child_line)
        finally:
            line_queue.put(None)

    reader = threading.Thread(target=read_child_output, daemon=True)
    reader.start()

    reader_done = False
    while not reader_done:
        try:
            line = line_queue.get(timeout=0.5)
        except queue.Empty:
            line = None

        if line is None:
            if process.poll() is not None and line_queue.empty():
                reader_done = True
            else:
                spinner_index = (spinner_index + 1) % len(spinner)
                render_progress(percent, f"{label} {spinner[spinner_index]}")
            continue

        output_lines.append(line)
        new_percent, new_label = progress_from_line(line, percent)
        if new_percent != percent or (new_label and new_label != label):
            percent = new_percent
            if new_label:
                label = new_label
            render_progress(percent, label)

    return_code = process.wait()
    output = "".join(output_lines)
    if return_code != 0:
        render_progress(100, "Failed")
        print("\nPrediction failed. Hidden process output:\n")
        print(output)
        raise subprocess.CalledProcessError(return_code, child_cmd)

    render_progress(100, "Done")
    print()

    result = extract_json_payload(output)
    if output_json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print_result_table(result)


def main() -> None:
    configure_console_encoding()
    args = prompt_for_inputs(parse_args())
    missing = [path for path in required_files(args) if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing required files. Run Steps 1-3 before single-molecule prediction.\n"
            + "\n".join(f"  - {p}" for p in missing)
        )

    cmd = [
        sys.executable,
        str(PREDICT_SCRIPT),
        "--split",
        "ae",
        "--best_dir",
        str(BEST_DIR),
        "--ae_model",
        str(AE_MODEL),
        "--deploy_cache",
        str(DEPLOY_CACHE),
        "--offline_csv",
        str(OFFLINE_FEATURE_CSV),
    ]
    if args.smiles:
        cmd.extend(["--smiles", args.smiles])
    if args.solvent:
        cmd.extend(["--solvent", args.solvent])
    if args.build_cache_only:
        cmd.append("--build_cache_only")
    if args.rebuild_cache:
        cmd.append("--rebuild_cache")
    if args.json:
        cmd.append("--json")

    if args.check:
        print("[Predict] check passed; prediction not started.")
        return
    env = dict(os.environ)
    env["MAIN_MODEL_ROOT"] = str(MAIN_MODEL_ROOT)
    env["MODEL_CODE_ROOT"] = str(MAIN_MODEL_ROOT)
    run_with_single_progress_bar(cmd, env, output_json=args.json)


if __name__ == "__main__":
    main()
