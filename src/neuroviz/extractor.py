"""Activation extraction → bundle writer. See docs/bundle-schema.md."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import torch
from rich.console import Console
from rich.table import Table
from safetensors.torch import save_file

from neuroviz import __version__

console = Console()

# Hooks to capture for the v1 first-sprint artifacts (DAW + Volumetric Residual Stream).
DEFAULT_HOOK_PATTERNS = (
    "blocks.{i}.hook_resid_pre",
    "blocks.{i}.hook_resid_mid",
    "blocks.{i}.hook_resid_post",
    "blocks.{i}.attn.hook_pattern",
    "blocks.{i}.attn.hook_z",
    "blocks.{i}.hook_mlp_out",
)


def model_info(model_id: str) -> None:
    """Load a model via TransformerLens and print architecture summary."""
    from transformer_lens import HookedTransformer

    console.print(f"[bold]Loading[/bold] {model_id} via TransformerLens...")
    model = HookedTransformer.from_pretrained(model_id)
    cfg = model.cfg

    table = Table(title=f"{model_id} architecture")
    table.add_column("field")
    table.add_column("value", justify="right")
    table.add_row("n_layers", str(cfg.n_layers))
    table.add_row("n_heads", str(cfg.n_heads))
    table.add_row("d_model", str(cfg.d_model))
    table.add_row("d_head", str(cfg.d_head))
    table.add_row("d_mlp", str(cfg.d_mlp))
    table.add_row("n_ctx", str(cfg.n_ctx))
    table.add_row("d_vocab", str(cfg.d_vocab))
    console.print(table)
    console.print(f"[dim]{len(list(model.hook_dict.keys()))} hookable points available[/dim]")


@dataclass
class CaptureSpec:
    model_id: str
    prompt: str
    hook_patterns: tuple[str, ...] = DEFAULT_HOOK_PATTERNS
    tensor_dtype: str = "float16"  # storage dtype
    logit_lens_top_k: int = 10
    device: str | None = None  # auto if None


def _slugify(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def _run_id(spec: CaptureSpec) -> str:
    payload = json.dumps(
        {
            "model": spec.model_id,
            "prompt": spec.prompt,
            "hooks": list(spec.hook_patterns),
            "dtype": spec.tensor_dtype,
            "k": spec.logit_lens_top_k,
            "neuroviz_version": __version__,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:8]


def _hook_names(patterns: Iterable[str], n_layers: int) -> list[str]:
    return [p.format(i=i) for i in range(n_layers) for p in patterns]


def _token_offsets(tokenizer, text: str, token_ids: list[int]) -> list[tuple[int, int] | None]:
    """Return char-offset spans for each token, or None if not recoverable."""
    try:
        enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
        offsets = enc["offset_mapping"]
        if len(offsets) == len(token_ids):
            return [tuple(o) if o != (0, 0) or i == 0 else None for i, o in enumerate(offsets)]
    except (TypeError, ValueError, NotImplementedError):
        pass
    return [None] * len(token_ids)


def _torch_dtype(name: str) -> torch.dtype:
    return {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}[name]


def capture(spec: CaptureSpec, out_root: Path) -> Path:
    """Run the prompt through the model with hooks; write a bundle to disk.

    Returns the bundle directory path.
    """
    from transformer_lens import HookedTransformer

    device = spec.device or ("cuda" if torch.cuda.is_available() else "cpu")
    console.print(f"[bold]Loading[/bold] {spec.model_id} on {device}...")
    model = HookedTransformer.from_pretrained(spec.model_id, device=device)
    model.eval()

    cfg = model.cfg
    hook_names = _hook_names(spec.hook_patterns, cfg.n_layers)
    hook_set = set(hook_names)

    console.print(f"Tokenizing prompt ({len(spec.prompt)} chars)...")
    tokens = model.to_tokens(spec.prompt)  # shape (1, n_tokens), includes BOS
    token_ids: list[int] = tokens[0].tolist()
    token_strs: list[str] = [model.tokenizer.decode([t]) for t in token_ids]
    char_offsets = _token_offsets(model.tokenizer, spec.prompt, token_ids)

    console.print(f"Running forward pass, capturing {len(hook_set)} hooks...")
    with torch.no_grad():
        logits, cache = model.run_with_cache(
            tokens,
            names_filter=lambda n: n in hook_set,
            return_type="logits",
        )

    store_dtype = _torch_dtype(spec.tensor_dtype)
    tensors: dict[str, torch.Tensor] = {}
    for name in hook_names:
        t = cache[name]
        # Squeeze the singleton batch dim.
        if t.shape[0] == 1:
            t = t.squeeze(0)
        tensors[name] = t.to(dtype=store_dtype, device="cpu").contiguous()

    # Logit lens precompute: top-k token predictions from resid_post @ W_U at each layer.
    logit_lens_ids = None
    logit_lens_probs = None
    if spec.logit_lens_top_k > 0:
        console.print(f"Precomputing logit lens (top-{spec.logit_lens_top_k})...")
        W_U = model.W_U  # (d_model, d_vocab)
        ln_final = model.ln_final
        per_layer_ids: list[torch.Tensor] = []
        per_layer_probs: list[torch.Tensor] = []
        for i in range(cfg.n_layers):
            resid = cache[f"blocks.{i}.hook_resid_post"].squeeze(0)  # (n_tokens, d_model)
            normed = ln_final(resid)
            layer_logits = normed @ W_U  # (n_tokens, d_vocab)
            probs = layer_logits.softmax(dim=-1)
            top_probs, top_ids = probs.topk(spec.logit_lens_top_k, dim=-1)
            per_layer_ids.append(top_ids.to(torch.int32).cpu())
            per_layer_probs.append(top_probs.to(torch.float16).cpu())
        logit_lens_ids = torch.stack(per_layer_ids, dim=0).contiguous()  # (L, T, k)
        logit_lens_probs = torch.stack(per_layer_probs, dim=0).contiguous()

    # Write bundle to disk.
    run_id = _run_id(spec)
    bundle_dir = out_root / _slugify(spec.model_id) / f"run_{run_id}"
    bundle_dir.mkdir(parents=True, exist_ok=True)
    (bundle_dir / "precomputed").mkdir(exist_ok=True)

    save_file(
        tensors,
        str(bundle_dir / "activations.safetensors"),
        metadata={"neuroviz_schema": "0.1", "hook_count": str(len(tensors))},
    )

    precomp_info: dict = {"logit_lens": None, "umap_resid": None}
    if logit_lens_ids is not None and logit_lens_probs is not None:
        save_file(
            {"logit_lens.top_k_ids": logit_lens_ids, "logit_lens.top_k_probs": logit_lens_probs},
            str(bundle_dir / "precomputed" / "logit_lens.safetensors"),
            metadata={"top_k": str(spec.logit_lens_top_k)},
        )
        # Decoded strings sidecar: [layer][position][k] strings, so the viewer
        # can render lens predictions without shipping a 50k-row vocab file.
        L, T, K = logit_lens_ids.shape
        strings: list[list[list[str]]] = []
        for li in range(L):
            layer_rows: list[list[str]] = []
            for ti in range(T):
                row = [model.tokenizer.decode([int(logit_lens_ids[li, ti, ki])]) for ki in range(K)]
                layer_rows.append(row)
            strings.append(layer_rows)
        (bundle_dir / "precomputed" / "logit_lens_strings.json").write_text(
            json.dumps({"n_layers": L, "n_tokens": T, "top_k": K, "strings": strings})
        )
        precomp_info["logit_lens"] = {
            "file": "precomputed/logit_lens.safetensors",
            "strings_file": "precomputed/logit_lens_strings.json",
            "top_k": spec.logit_lens_top_k,
            "stages": ["resid_post"],
        }

    manifest = {
        "neuroviz_schema": "0.2",
        "neuroviz_version": __version__,
        "run_id": run_id,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "model": {
            "id": spec.model_id,
            "library": "transformer-lens",
            "n_layers": cfg.n_layers,
            "n_heads": cfg.n_heads,
            "d_model": cfg.d_model,
            "d_head": cfg.d_head,
            "d_mlp": cfg.d_mlp,
            "n_ctx": cfg.n_ctx,
            "d_vocab": cfg.d_vocab,
            "dtype": str(cfg.dtype).replace("torch.", ""),
        },
        "prompt": {
            "text": spec.prompt,
            "n_tokens": len(token_ids),
            "tokens": token_strs,
            "token_ids": token_ids,
            "char_offsets": [list(o) if o is not None else None for o in char_offsets],
        },
        "capture": {
            "hooks": hook_names,
            "tensor_dtype": spec.tensor_dtype,
            "device": str(device),
            "n_layers_captured": cfg.n_layers,
        },
        "precomputed": precomp_info,
        "extra_panels": [],
    }
    (bundle_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    size_bytes = sum(f.stat().st_size for f in bundle_dir.rglob("*") if f.is_file())
    console.print(
        f"[green]Wrote bundle[/green] {bundle_dir} "
        f"([dim]{size_bytes/1024:.1f} KB across {sum(1 for _ in bundle_dir.rglob('*') if _.is_file())} files[/dim])"
    )

    # Keep bundles/index.json fresh so the web viewer's picker can discover bundles.
    build_index(out_root)
    return bundle_dir


def build_index(out_root: Path) -> Path:
    """Scan out_root for bundle directories and write bundles/index.json.

    The index is what the web viewer reads to populate its bundle picker.
    """
    out_root = Path(out_root)
    if not out_root.is_dir():
        return out_root / "index.json"

    entries: list[dict] = []
    for manifest_path in sorted(out_root.glob("*/run_*/manifest.json")):
        try:
            m = json.loads(manifest_path.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        rel = manifest_path.parent.relative_to(out_root).as_posix()
        entries.append(
            {
                "path": rel,
                "run_id": m.get("run_id", ""),
                "model": m.get("model", {}).get("id", ""),
                "prompt": m.get("prompt", {}).get("text", ""),
                "n_tokens": m.get("prompt", {}).get("n_tokens", 0),
                "created_at": m.get("created_at", ""),
                "neuroviz_schema": m.get("neuroviz_schema", ""),
            }
        )
    entries.sort(key=lambda e: e["created_at"], reverse=True)

    index = {
        "neuroviz_index_schema": "0.1",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "neuroviz_version": __version__,
        "n_bundles": len(entries),
        "bundles": entries,
    }
    index_path = out_root / "index.json"
    index_path.write_text(json.dumps(index, indent=2))
    return index_path
