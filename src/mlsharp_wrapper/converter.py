from __future__ import annotations

from pathlib import Path


def ply_to_spz(
    input_path: str | Path,
    output_path: str | Path | None = None,
) -> Path:
    try:
        import spz
    except ImportError:
        raise ImportError(
            "The 'spz' package is required for PLY->SPZ conversion. "
            "Install it with: uv sync --extra spz"
        )

    input_path = Path(input_path)
    if output_path is None:
        output_path = input_path.with_suffix(".spz")
    else:
        output_path = Path(output_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    unpack_opts = spz.UnpackOptions()
    unpack_opts.coordinate_system = spz.CoordinateSystem.RDF
    cloud = spz.load_splat_from_ply(str(input_path), unpack_opts)

    pack_opts = spz.PackOptions()
    pack_opts.coordinate_system = spz.CoordinateSystem.RDF
    spz.save_spz(cloud, pack_opts, str(output_path))

    return output_path
