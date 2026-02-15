from __future__ import annotations

from pathlib import Path

import click

from ._types import DeviceType, OutputFormat


@click.group()
def main() -> None:
    """mlsharp - Single-image to 3D Gaussian Splat using Apple's SHARP."""


@main.command()
@click.option("-i", "--input", "input_path", required=True, type=click.Path(exists=True), help="Input image or directory.")
@click.option("-o", "--output", "output_dir", required=True, type=click.Path(), help="Output directory.")
@click.option("-f", "--format", "fmt", type=click.Choice(["ply", "spz"]), default="ply", help="Output format.")
@click.option("-d", "--device", type=click.Choice(["auto", "cpu", "mps", "cuda"]), default="auto", help="Compute device.")
@click.option("-c", "--checkpoint", type=click.Path(exists=True), default=None, help="Model checkpoint path.")
@click.option("-v", "--verbose", is_flag=True, help="Verbose output.")
def predict(
    input_path: str,
    output_dir: str,
    fmt: str,
    device: str,
    checkpoint: str | None,
    verbose: bool,
) -> None:
    """Predict 3D Gaussian Splat from image(s)."""
    from .predictor import Predictor

    p = Path(input_path)
    output_format = OutputFormat(fmt)
    device_type = DeviceType(device)

    predictor = Predictor(device=device_type, checkpoint=checkpoint)

    if verbose:
        click.echo(f"Device: {predictor.device}")
        click.echo("Loading model...")

    if p.is_file():
        result = predictor.predict(p, output_dir, output_format)
        click.echo(f"Saved {result.output_path} ({result.elapsed_seconds:.2f}s)")
    elif p.is_dir():
        batch = predictor.predict_batch(p, output_dir, output_format)
        click.echo(f"Processed {batch.succeeded}/{batch.total} images.")
        for path, err in batch.errors:
            click.echo(f"  Error: {path.name}: {err}", err=True)
    else:
        raise click.BadParameter(f"Not a file or directory: {p}")


@main.command()
@click.option("-i", "--input", "input_path", required=True, type=click.Path(exists=True), help="Input PLY file or directory.")
@click.option("-o", "--output", "output_path", type=click.Path(), default=None, help="Output SPZ path (default: same name, .spz).")
def convert(input_path: str, output_path: str | None) -> None:
    """Convert PLY to SPZ format."""
    from .converter import ply_to_spz

    p = Path(input_path)

    if p.is_file():
        out = ply_to_spz(p, output_path)
        click.echo(f"Converted: {out}")
    elif p.is_dir():
        plys = sorted(p.glob("*.ply"))
        if not plys:
            click.echo("No PLY files found.")
            return
        for ply in plys:
            out = ply_to_spz(ply)
            click.echo(f"Converted: {out}")
    else:
        raise click.BadParameter(f"Not a file or directory: {p}")


@main.command()
@click.option("-d", "--directory", required=True, type=click.Path(exists=True), help="Directory to serve.")
@click.option("-p", "--port", default=8080, type=int, help="Port number.")
@click.option("--host", default="0.0.0.0", help="Host to bind to.")
def serve(directory: str, port: int, host: str) -> None:
    """Start HTTP server for Vision Pro file delivery."""
    from .server import serve_directory

    serve_directory(directory, host=host, port=port)
