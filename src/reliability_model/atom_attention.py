"""Read the final fusion layer's CLS attention on the input molecular graphs."""

from __future__ import annotations

import io
import tempfile
from dataclasses import dataclass
from math import ceil
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

from ae_from_pt import predict_csv_with_checkpoint


@dataclass(frozen=True)
class MoleculePair:
    solute: Chem.Mol
    solvent: Chem.Mol

    @classmethod
    def from_smiles(cls, solute: str, solvent: str) -> MoleculePair:
        return cls(_canonical_molecule(solute, "solute"), _canonical_molecule(solvent, "solvent"))

    @property
    def token_count(self) -> int:
        return 1 + self.solute.GetNumAtoms() + self.solvent.GetNumAtoms()


def _canonical_molecule(smiles: str, name: str) -> Chem.Mol:
    molecule = Chem.MolFromSmiles(smiles.strip())
    if molecule is None or molecule.GetNumAtoms() == 0:
        raise ValueError(f"Invalid {name} SMILES: {smiles!r}")
    # The data loader reparses canonical SMILES before building each atom graph.
    return Chem.MolFromSmiles(Chem.MolToSmiles(molecule, canonical=True))


@torch.no_grad()
def predict_fold_with_attention(model, query_csv: str, pair: MoleculePair):
    if not model.system.use_fusion_self_attention or model.system.fusion_encoder.output_mode != "cls":
        raise ValueError("Atom maps require a CLS-readout fusion checkpoint.")
    encoder = model.system.fusion_encoder.encoder
    inputs = []

    def capture(_module, args, kwargs):
        inputs.append((args[0], kwargs["src_key_padding_mask"]))

    with encoder.register_forward_pre_hook(capture, with_kwargs=True):
        prediction = predict_csv_with_checkpoint(model, query_csv, batch_size=1)
    if len(inputs) != 1:
        raise ValueError("Expected fusion attention for one solute–solvent pair.")
    tokens, padding = inputs[0]
    if tokens.shape[:2] != (1, pair.token_count) or padding.any().item():
        raise ValueError("Fusion tokens do not match the canonical molecular graphs.")

    # Replay the fusion layers for the weights while retaining the original prediction.
    for layer in encoder.layers[:-1]:
        tokens = layer(tokens, src_key_padding_mask=padding)
    last = encoder.layers[-1]
    query = last.norm1(tokens) if last.norm_first else tokens
    _, weights = last.self_attn(
        query, query, query, key_padding_mask=padding, need_weights=True, average_attn_weights=False,
    )
    return prediction, weights[0, :, 0, :].detach().cpu().numpy()


def summarize_attention(pair: MoleculePair, weights, scale_max_percent: float | None = None) -> dict:
    weights = np.asarray(weights, dtype=float)
    if (
        weights.ndim != 3 or not all(weights.shape[:2]) or weights.shape[2] != pair.token_count
        or not np.isfinite(weights).all() or (weights < 0).any()
        or not np.allclose(weights.sum(axis=-1), 1, rtol=0, atol=1e-5)
    ):
        raise ValueError("Expected one normalized CLS attention row per fold and head.")
    fold_means = 100 * weights.mean(axis=1)
    means = fold_means.mean(axis=0)
    spread = fold_means.std(axis=0)
    solvent_start = 1 + pair.solute.GetNumAtoms()
    shares = {
        "solute": float(means[1:solvent_start].sum()),
        "solvent": float(means[solvent_start:].sum()),
        "cls": float(means[0]),
    }
    atom_share = shares["solute"] + shares["solvent"]
    peak = float(means[1:].max())
    scale = min(100, max(1, 5 * ceil(peak / 5))) if scale_max_percent is None else scale_max_percent
    if not 0 < scale <= 100:
        raise ValueError("The attention color scale maximum must be in (0, 100].")
    return {
        "method": "Final fusion layer: outgoing CLS attention",
        "folds": weights.shape[0],
        "heads_per_fold": weights.shape[1],
        "shares_percent": shares,
        "solvent_share_of_atom_attention_percent": (100 * shares["solvent"] / atom_share
                                                     if atom_share else None),
        "solute": _molecule_summary(pair.solute, means[1:solvent_start], spread[1:solvent_start]),
        "solvent": _molecule_summary(pair.solvent, means[solvent_start:], spread[solvent_start:]),
        "color_scale_max_percent": scale,
        "color_scale_clips": peak > scale,
    }


def _molecule_summary(molecule: Chem.Mol, means: np.ndarray, spread: np.ndarray) -> dict:
    return {
        "canonical_smiles": Chem.MolToSmiles(molecule, canonical=True),
        "atoms": [
            {
                "index": i + 1,
                "element": atom.GetSymbol(),
                "attention_percent": float(means[i]),
                "fold_sd_percentage_points": float(spread[i]),
            }
            for i, atom in enumerate(molecule.GetAtoms())
        ],
    }


_PALE = (224, 237, 249)
_BLUE = (29, 93, 157)
_INK = (26, 39, 56)
_MUTED = (69, 86, 106)
_SHARE_COLORS = ((55, 114, 173), (1, 124, 108), (194, 202, 212))


def _heat_color(fraction: float) -> tuple[int, int, int]:
    return tuple(round(a + (b - a) * min(1, fraction)) for a, b in zip(_PALE, _BLUE))


def _molecule_image(molecule: Chem.Mol, atoms: list[dict], scale: float, width: int) -> Image.Image:
    molecule = Chem.Mol(molecule)
    rdDepictor.Compute2DCoords(molecule)
    colors = {}
    for i, atom in enumerate(atoms):
        molecule.GetAtomWithIdx(i).SetProp("atomNote", str(atom["index"]))
        colors[i] = tuple(channel / 255 for channel in _heat_color(atom["attention_percent"] / scale))
    drawer = rdMolDraw2D.MolDraw2DCairo(width, 325)
    options = drawer.drawOptions()
    options.useBWAtomPalette()
    options.annotationFontScale = 0.65
    options.highlightRadius = 0.28
    options.maxFontSize = 40
    options.padding = 0.10
    drawer.DrawMolecule(molecule, highlightAtoms=list(colors), highlightBonds=[], highlightAtomColors=colors)
    drawer.FinishDrawing()
    with Image.open(io.BytesIO(drawer.GetDrawingText())) as image:
        return image.convert("RGB")


def _label(draw, at, text, size, *, color=_INK):
    draw.text(at, text, fill=color, font=ImageFont.load_default(size=size), anchor="mt")


def write_attention_map(pair: MoleculePair, report: dict, path: Path) -> None:
    scale = report["color_scale_max_percent"]
    canvas = Image.new("RGB", (1320, 665), "white")
    draw = ImageDraw.Draw(canvas)
    _label(draw, (660, 21), "Solute and solvent atom attention", 45)
    _label(
        draw, (660, 78),
        f"Final fusion layer [CLS]  |  {report['heads_per_fold']} heads per fold  |  {report['folds']} folds",
        25, color=_MUTED,
    )
    for name, molecule, left, width in (
        ("solute", pair.solute, 20, 740),
        ("solvent", pair.solvent, 760, 540),
    ):
        canvas.paste(_molecule_image(molecule, report[name]["atoms"], scale, width), (left, 154))
        _label(draw, (left + width // 2, 122), name.capitalize(), 33)

    start, end = 440, 880
    for x in range(start, end + 1):
        draw.line((x, 484, x, 504), fill=_heat_color((x - start) / (end - start)))
    for x, value in ((start, 0), (660, scale / 2), (end, scale)):
        tick = f"{value:g}%"
        if x == end and report["color_scale_clips"]:
            tick += "+"
        _label(draw, (x, 512), tick, 20)
    _label(draw, (660, 544), "Attention per atom · shared color scale", 23, color=_MUTED)

    shares = report["shares_percent"]
    left, width = 150, 1020
    for value, color in zip((shares["solute"], shares["solvent"], shares["cls"]), _SHARE_COLORS):
        right = left + width * value / 100
        if round(right) > round(left):
            draw.rectangle((round(left), 593, round(right) - 1, 614), fill=color)
        left = right
    for x, text, key, color in zip(
        (320, 660, 1000), ("Solute", "Solvent", "CLS self-attention"), ("solute", "solvent", "cls"),
        (*_SHARE_COLORS[:2], _MUTED),
    ):
        _label(draw, (x, 626), f"{text} {shares[key]:.2f}%", 24, color=color)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(dir=path.parent, prefix=".attention-", delete=False)
    temporary = Path(handle.name)
    try:
        with handle:
            canvas.save(handle, format="PNG")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
