"""`neuroviz inspect <bundle-dir>` — print a human summary of a bundle."""

from __future__ import annotations

import json
from pathlib import Path

from rich.console import Console
from rich.table import Table

console = Console()


def _fmt_bytes(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def inspect_bundle(bundle_dir: Path) -> None:
    bundle_dir = bundle_dir.resolve()
    if not bundle_dir.is_dir():
        console.print(f"[red]not a directory:[/red] {bundle_dir}")
        raise SystemExit(1)

    manifest_path = bundle_dir / "manifest.json"
    if not manifest_path.exists():
        console.print(f"[red]no manifest.json in[/red] {bundle_dir}")
        raise SystemExit(1)

    manifest = json.loads(manifest_path.read_text())

    # Header
    console.print(f"[bold]bundle[/bold] {bundle_dir}")
    console.print(
        f"  schema [cyan]{manifest['neuroviz_schema']}[/cyan]  "
        f"neuroviz [cyan]{manifest['neuroviz_version']}[/cyan]  "
        f"run_id [cyan]{manifest['run_id']}[/cyan]  "
        f"created [dim]{manifest['created_at']}[/dim]"
    )

    # Model
    m = manifest["model"]
    console.print(
        f"\n[bold]model[/bold] {m['id']} ({m['library']})  "
        f"L={m['n_layers']} H={m['n_heads']} d_model={m['d_model']} d_head={m['d_head']} d_mlp={m['d_mlp']}"
    )

    # Prompt
    p = manifest["prompt"]
    console.print(f"\n[bold]prompt[/bold] {p['n_tokens']} tokens — {p['text']!r}")
    tokens_inline = " · ".join(t.replace("\n", "\\n") for t in p["tokens"])
    console.print(f"  [dim]{tokens_inline}[/dim]")

    # Capture
    c = manifest["capture"]
    console.print(
        f"\n[bold]capture[/bold] dtype={c['tensor_dtype']} device={c['device']} "
        f"hooks={len(c['hooks'])} across {c['n_layers_captured']} layers"
    )

    # Tensor inventory
    from safetensors import safe_open

    files: list[tuple[str, Path]] = []
    if (bundle_dir / "activations.safetensors").exists():
        files.append(("activations", bundle_dir / "activations.safetensors"))
    precomp = manifest.get("precomputed") or {}
    for name, info in precomp.items():
        if info and (bundle_dir / info["file"]).exists():
            files.append((f"precomputed/{name}", bundle_dir / info["file"]))

    for label, path in files:
        size = path.stat().st_size
        console.print(f"\n[bold]{label}[/bold] [dim]{path.name} · {_fmt_bytes(size)}[/dim]")
        table = Table(show_header=True, header_style="dim")
        table.add_column("tensor", overflow="fold")
        table.add_column("shape")
        table.add_column("dtype")
        table.add_column("bytes", justify="right")
        with safe_open(str(path), framework="pt") as f:
            keys = sorted(f.keys())
            # Show first 6 + last 2 if there are many, with a row indicating elision.
            display_keys = keys if len(keys) <= 12 else keys[:6] + ["…"] + keys[-2:]
            shown = 0
            for k in display_keys:
                if k == "…":
                    table.add_row(f"… ({len(keys) - 8} more)", "", "", "")
                    continue
                t = f.get_tensor(k)
                shape = "×".join(str(d) for d in t.shape)
                table.add_row(k, shape, str(t.dtype).replace("torch.", ""), _fmt_bytes(t.element_size() * t.nelement()))
                shown += 1
        console.print(table)

    # Extra panels
    panels = manifest.get("extra_panels") or []
    if panels:
        console.print(f"\n[bold]extra_panels[/bold] ({len(panels)})")
        for panel in panels:
            console.print(f"  [cyan]{panel['key']}[/cyan]  {panel['label']}  [dim]({panel['type']}, {panel['file']})[/dim]")
    else:
        console.print("\n[dim]extra_panels: none[/dim]")

    # Total
    total = sum(f.stat().st_size for f in bundle_dir.rglob("*") if f.is_file())
    console.print(f"\n[bold]total[/bold] {_fmt_bytes(total)} across {sum(1 for _ in bundle_dir.rglob('*') if _.is_file())} files")
