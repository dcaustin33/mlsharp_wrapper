from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest


def test_ply_to_spz_import_error():
    """ply_to_spz raises helpful ImportError when spz is not installed."""
    with patch.dict("sys.modules", {"spz": None}):
        # Re-import to pick up the patched module
        import importlib
        import mlsharp_wrapper.converter as conv_mod

        importlib.reload(conv_mod)

        with pytest.raises(ImportError, match="spz"):
            conv_mod.ply_to_spz("dummy.ply")


def test_ply_to_spz_default_output():
    mock_spz = MagicMock()
    mock_spz.CoordinateSystem.RDF = "RDF"

    with patch.dict("sys.modules", {"spz": mock_spz}):
        import importlib
        import mlsharp_wrapper.converter as conv_mod

        importlib.reload(conv_mod)

        result = conv_mod.ply_to_spz("/tmp/claude/test.ply")
        assert result == Path("/tmp/claude/test.spz")
        mock_spz.load_splat_from_ply.assert_called_once()
        mock_spz.save_spz.assert_called_once()


def test_ply_to_spz_custom_output(tmp_path):
    mock_spz = MagicMock()
    mock_spz.CoordinateSystem.RDF = "RDF"

    with patch.dict("sys.modules", {"spz": mock_spz}):
        import importlib
        import mlsharp_wrapper.converter as conv_mod

        importlib.reload(conv_mod)

        out = tmp_path / "custom.spz"
        result = conv_mod.ply_to_spz("/tmp/claude/test.ply", out)
        assert result == out
