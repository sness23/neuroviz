"""Convert a HeadVis ``data/`` tree into a set of partial neuroviz bundles.

HeadVis (https://github.com/anthropics/headvis) stores per-(layer, head)
JSON files listing top-activating sequences with sparse-COO attention.
This adapter reorganizes that data **by sequence** — for each unique sequence
appearing across head files, it assembles a partial neuroviz bundle whose
``blocks.{i}.attn.hook_pattern`` tensors contain whatever attention HeadVis
recorded for that sequence (across the heads that flagged it interesting).

Limitations:

- HeadVis does not store residual streams, MLP outputs, or logit-lens data.
  Imported bundles therefore have **only attention patterns** — the volumetric
  view and the residual / MLP DAW tracks will be empty for these bundles.
- Attention coverage is sparse and uneven: a given (sequence, layer, head)
  cell is present only if HeadVis decile-sampled that sequence for that head.
  Missing cells are filled with a "uniform attention" fallback (1/seq_len)
  so the tensor is well-formed, with a metadata flag indicating coverage.
- Sequences in HeadVis are typically much longer than the 8-15 tokens of a
  hand-crafted prompt.  Imported bundles may have seq_len up to ~512; the
  viewer handles this but the volumetric view becomes very flat.

Format reference: github.com/anthropics/headvis/blob/main/data_pipeline.py
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from rich.console import Console
from safetensors.torch import save_file

from neuroviz import __version__

console = Console()


# ---------------------------------------------------------------------------
# HeadVis side: parsing
# ---------------------------------------------------------------------------


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def _iter_head_files(data_dir: Path) -> Iterable[tuple[int, int, Path]]:
    """Yield (layer, head, path) for every ``data/heads/L{l}H{h}.json``."""
    heads_dir = data_dir / "heads"
    if not heads_dir.is_dir():
        return
    pat = re.compile(r"^L(\d+)H(\d+)\.json$")
    for path in sorted(heads_dir.glob("L*H*.json")):
        m = pat.match(path.name)
        if not m:
            continue
        yield int(m.group(1)), int(m.group(2)), path


def _densify(indices: list[int], values: list[float], seq_len: int) -> np.ndarray:
    """Sparse COO → dense (seq_len, seq_len) f32 attention matrix.

    HeadVis uses flat indices: ``index = q * seq_len + k``.
    """
    dense = np.zeros((seq_len, seq_len), dtype=np.float32)
    if not indices:
        return dense
    arr_i = np.asarray(indices, dtype=np.int64)
    arr_v = np.asarray(values, dtype=np.float32)
    q = arr_i // seq_len
    k = arr_i % seq_len
    dense[q, k] = arr_v
    return dense


# ---------------------------------------------------------------------------
# neuroviz side: bundle assembly
# ---------------------------------------------------------------------------


def _slugify(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def _bundle_run_id(model_name: str, sequence_id: int, seq_len: int) -> str:
    h = hashlib.sha256(f"headvis|{model_name}|{sequence_id}|{seq_len}".encode())
    return h.hexdigest()[:8]


def import_headvis(
    data_dir: Path,
    out_root: Path,
    max_bundles: int | None = None,
    min_heads_per_sequence: int = 1,
) -> list[Path]:
    """Convert a HeadVis ``data/`` tree into neuroviz bundles.

    Parameters
    ----------
    data_dir
        Path to the HeadVis ``data/`` directory (contains ``config.json``,
        ``heads/``, ``umap/`` etc.).
    out_root
        Where to write the converted bundles. One bundle per HeadVis sequence
        ends up at ``out_root / <model_slug>-headvis / run_<hash> /``.
    max_bundles
        If given, stop after writing this many bundles (useful for testing).
    min_heads_per_sequence
        Skip sequences that appear in fewer than this many heads. Default 1.

    Returns
    -------
    List of bundle directories written.
    """
    data_dir = Path(data_dir)
    out_root = Path(out_root)
    if not (data_dir / "config.json").exists():
        raise FileNotFoundError(f"no config.json in {data_dir}")

    config = _read_json(data_dir / "config.json")
    model_name = config.get("model_name", "headvis")
    n_layers = int(config.get("n_layers", 0))
    n_heads = int(config.get("n_heads", 0))
    if n_layers == 0 or n_heads == 0:
        raise ValueError("config.json missing n_layers or n_heads")

    # Optional token lookup shared across heads.
    token_lookup: dict[int, list[str]] = {}
    seq_path = data_dir / "umap" / "sequences.json"
    if seq_path.exists():
        raw = _read_json(seq_path)
        token_lookup = {int(k): v for k, v in raw.items()}

    # Group all sequence-level attention by (sequence_id, layer, head).
    # We hold dense matrices in memory; tractable while we have one bundle
    # in flight at a time. For very large HeadVis dumps you'd stream this.
    by_seq: dict[int, dict[tuple[int, int], np.ndarray]] = defaultdict(dict)
    seq_tokens: dict[int, list[str]] = {}
    seq_lens: dict[int, int] = {}

    console.print(f"[bold]Scanning[/bold] HeadVis head files in {data_dir / 'heads'}...")
    head_count = 0
    for layer, head, path in _iter_head_files(data_dir):
        head_count += 1
        try:
            payload = _read_json(path)
        except json.JSONDecodeError:
            console.print(f"[yellow]skip[/yellow] unreadable {path}")
            continue
        for seq in payload.get("sequences", []):
            sid = int(seq["sequence_id"])
            seq_len = int(seq.get("seq_len", 0))
            if seq_len <= 0:
                continue
            indices = seq.get("attention_indices", [])
            values = seq.get("attention_values", [])
            attn = _densify(list(indices), list(values), seq_len)
            by_seq[sid][(layer, head)] = attn
            if sid not in seq_tokens:
                # Prefer the lookup file if present; else the sequence's own tokens.
                if sid in token_lookup:
                    seq_tokens[sid] = token_lookup[sid][:seq_len]
                else:
                    seq_tokens[sid] = list(seq.get("tokens", []))[:seq_len]
                seq_lens[sid] = seq_len

    console.print(
        f"  read [cyan]{head_count}[/cyan] head files, "
        f"collected [cyan]{len(by_seq)}[/cyan] unique sequences"
    )

    eligible = sorted(
        (sid for sid, cells in by_seq.items() if len(cells) >= min_heads_per_sequence),
        key=lambda s: -len(by_seq[s]),
    )
    if max_bundles is not None:
        eligible = eligible[:max_bundles]

    written: list[Path] = []
    model_dir = out_root / f"{_slugify(model_name)}-headvis"
    model_dir.mkdir(parents=True, exist_ok=True)

    for sid in eligible:
        cells = by_seq[sid]
        seq_len = seq_lens[sid]
        tokens = seq_tokens[sid] or [f"⟨t{i}⟩" for i in range(seq_len)]
        if len(tokens) < seq_len:
            tokens = tokens + [f"⟨t{i}⟩" for i in range(len(tokens), seq_len)]

        # Pack dense attention per layer: shape (n_heads, seq_len, seq_len).
        # Missing heads get a uniform-attention fallback (1/seq_len per row).
        uniform = np.full((seq_len, seq_len), 1.0 / max(1, seq_len), dtype=np.float32)
        tensors: dict[str, torch.Tensor] = {}
        coverage_by_layer: dict[int, list[int]] = {}
        for layer in range(n_layers):
            pat = np.stack(
                [cells.get((layer, h), uniform) for h in range(n_heads)],
                axis=0,
            )  # (n_heads, seq_len, seq_len)
            tensors[f"blocks.{layer}.attn.hook_pattern"] = torch.from_numpy(pat).to(torch.float16)
            coverage_by_layer[layer] = [int((layer, h) in cells) for h in range(n_heads)]

        run_id = _bundle_run_id(model_name, sid, seq_len)
        bundle_dir = model_dir / f"run_{run_id}"
        bundle_dir.mkdir(parents=True, exist_ok=True)
        (bundle_dir / "precomputed").mkdir(exist_ok=True)

        save_file(
            tensors,
            str(bundle_dir / "activations.safetensors"),
            metadata={"neuroviz_schema": "0.2", "source": "headvis"},
        )

        manifest = {
            "neuroviz_schema": "0.2",
            "neuroviz_version": __version__,
            "run_id": run_id,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
            "model": {
                "id": f"{model_name}-headvis",
                "library": "headvis-import",
                "n_layers": n_layers,
                "n_heads": n_heads,
                "d_model": 0,        # unknown — HeadVis doesn't ship d_model
                "d_head": 0,
                "d_mlp": 0,
                "n_ctx": seq_len,
                "d_vocab": 0,
                "dtype": "float16",
            },
            "prompt": {
                "text": "".join(tokens),
                "n_tokens": seq_len,
                "tokens": tokens,
                "token_ids": [0] * seq_len,         # HeadVis doesn't ship token IDs
                "char_offsets": [None] * seq_len,
            },
            "capture": {
                "hooks": [f"blocks.{l}.attn.hook_pattern" for l in range(n_layers)],
                "tensor_dtype": "float16",
                "device": "cpu",
                "n_layers_captured": n_layers,
            },
            "precomputed": {"logit_lens": None, "umap_resid": None},
            "extra_panels": [],
            "headvis_import": {
                "source_dir": str(data_dir),
                "sequence_id": sid,
                "n_heads_with_data": len(cells),
                "coverage_by_layer": coverage_by_layer,
            },
        }
        (bundle_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
        size_kb = sum(f.stat().st_size for f in bundle_dir.rglob("*") if f.is_file()) / 1024
        console.print(
            f"[green]Wrote[/green] {bundle_dir.relative_to(out_root)} "
            f"([dim]seq#{sid}, {len(cells)} heads w/ data, {size_kb:.1f} KB[/dim])"
        )
        written.append(bundle_dir)

    # Rebuild the bundle index so the viewer's picker sees the new entries.
    from neuroviz.extractor import build_index
    build_index(out_root)
    console.print(f"[bold]Wrote {len(written)} bundles[/bold] under {model_dir}")
    return written
