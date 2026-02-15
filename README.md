# mlsharp-wrapper

Python wrapper for [Apple's ml-sharp](https://github.com/apple/ml-sharp) (SHARP: single-image to 3D Gaussian Splat in <1 second), with output compatible with [MetalSplatter](https://github.com/scier/MetalSplatter) on Apple Vision Pro.

## Installation

```bash
# Basic install
uv sync

# With SPZ support (PLY -> SPZ conversion, ~10x smaller files)
uv sync --extra spz

# Development
uv sync --extra dev
```

## Quick Start

### Python API

```python
from mlsharp_wrapper import Predictor, OutputFormat

predictor = Predictor()  # auto-selects MPS > CUDA > CPU
result = predictor.predict("photo.jpg", "output/")
print(result.output_path)  # output/photo.ply
```

### CLI

```bash
# Single image -> PLY
mlsharp predict -i photo.jpg -o output/

# Single image -> SPZ (requires --extra spz)
mlsharp predict -i photo.jpg -o output/ -f spz

# Batch processing
mlsharp predict -i photos/ -o output/ -v

# Convert existing PLY to SPZ
mlsharp convert -i output/scene.ply

# Serve files to Vision Pro over local network
mlsharp serve -d output/ -p 8080
```

## Commands

| Command | Description |
|---------|-------------|
| `mlsharp predict` | Generate 3D Gaussian Splat from image(s) |
| `mlsharp convert` | Convert PLY files to SPZ format |
| `mlsharp serve` | HTTP server for Vision Pro file delivery |

### predict

```
mlsharp predict -i <image_or_dir> -o <output_dir> [OPTIONS]

Options:
  -f, --format [ply|spz]    Output format (default: ply)
  -d, --device [auto|cpu|mps|cuda]  Compute device (default: auto)
  -c, --checkpoint PATH     Custom model checkpoint
  -v, --verbose             Verbose output
```

### convert

```
mlsharp convert -i <ply_file_or_dir> [-o <output_path>]
```

### serve

```
mlsharp serve -d <directory> [-p <port>] [--host <host>]
```

## Notes

- The model (~5GB) downloads automatically on first use and is cached at `~/.cache/torch/hub/checkpoints/`
- Device auto-detection prioritizes MPS (Apple Silicon) > CUDA > CPU
- SPZ files are ~10x smaller than PLY with no quality loss, ideal for Vision Pro delivery
- MetalSplatter supports PLY, SPZ, and .splat formats

## Development

```bash
uv sync --extra dev
uv run pytest -v
```
