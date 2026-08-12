from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


def run(*args: str) -> None:
    subprocess.run([sys.executable, "-m", "pip", *args], check=True)


def main() -> None:
    run("install", "--quiet", "-r", str(ROOT / "requirements-colab.txt"))

    import torch

    torch_version = torch.__version__.split("+", 1)[0]
    cuda_suffix = "cpu"
    if torch.version.cuda:
        cuda_suffix = "cu" + str(torch.version.cuda).replace(".", "")
    wheel_page = f"https://data.pyg.org/whl/torch-{torch_version}+{cuda_suffix}.html"
    run(
        "install",
        "--quiet",
        "torch-scatter",
        "--find-links",
        wheel_page,
        "--only-binary=:all:",
        "--no-index",
    )

    import rdkit
    import sklearn
    import torch_geometric
    import torch_scatter

    print("Dependencies ready")
    print("Python:", sys.version.split()[0])
    print("PyTorch:", torch.__version__)
    print("scikit-learn:", sklearn.__version__)
    print("RDKit:", getattr(rdkit, "__version__", "unknown"))
    print("PyG:", torch_geometric.__version__)
    print("torch-scatter:", torch_scatter.__version__)


if __name__ == "__main__":
    main()
