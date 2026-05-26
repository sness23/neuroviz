"""neuroviz CLI — entry point for the extractor."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console

from neuroviz import __version__

app = typer.Typer(
    add_completion=False,
    help="Pre-render LLM activations into asset bundles for the web viewer.",
)
console = Console()


@app.command()
def version() -> None:
    """Print the neuroviz version."""
    console.print(f"neuroviz {__version__}")


@app.command()
def info(model: str = typer.Option("gpt2", help="HuggingFace model id")) -> None:
    """Load a model and report basic architecture info (smoke test)."""
    from neuroviz.extractor import model_info

    model_info(model)


@app.command()
def capture(
    prompt: str = typer.Argument(..., help="Prompt to run the model on"),
    model: str = typer.Option("gpt2", help="HuggingFace / TransformerLens model id"),
    out: Path = typer.Option(Path("bundles"), help="Output root directory"),
    dtype: str = typer.Option("float16", help="Storage dtype: float16 | float32 | bfloat16"),
    top_k: int = typer.Option(10, help="Logit-lens top-k (0 to skip)"),
    device: str = typer.Option(None, help="Device override (e.g. cuda:0, cpu)"),
) -> None:
    """Run a forward pass with hooks and write a neuroviz bundle to disk."""
    from neuroviz.extractor import CaptureSpec, capture as do_capture

    spec = CaptureSpec(
        model_id=model,
        prompt=prompt,
        tensor_dtype=dtype,
        logit_lens_top_k=top_k,
        device=device,
    )
    do_capture(spec, out_root=out)


@app.command()
def inspect(
    bundle: Path = typer.Argument(..., help="Path to a bundle directory"),
) -> None:
    """Print a human summary of a bundle: manifest, tensor shapes, sizes."""
    from neuroviz.inspect import inspect_bundle

    inspect_bundle(bundle)


@app.command()
def reindex(
    out: Path = typer.Option(Path("bundles"), help="Bundles root directory"),
) -> None:
    """Rebuild bundles/index.json from all manifests under <out>."""
    from neuroviz.extractor import build_index

    path = build_index(out)
    console.print(f"[green]Wrote[/green] {path}")


@app.command("import-headvis")
def import_headvis_cmd(
    data_dir: Path = typer.Argument(..., help="Path to a HeadVis data/ directory"),
    out: Path = typer.Option(Path("bundles"), help="Output bundles root"),
    max_bundles: int = typer.Option(0, help="Limit number of bundles written (0 = no limit)"),
    min_heads: int = typer.Option(1, help="Skip sequences with fewer than this many heads' data"),
) -> None:
    """Convert a HeadVis data/ tree into partial neuroviz bundles (attention only)."""
    from neuroviz.import_headvis import import_headvis

    written = import_headvis(
        data_dir=data_dir,
        out_root=out,
        max_bundles=max_bundles if max_bundles > 0 else None,
        min_heads_per_sequence=min_heads,
    )
    console.print(f"[green]Imported[/green] {len(written)} bundles")


if __name__ == "__main__":
    app()
