from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from mlsharp_wrapper.cli import main
from mlsharp_wrapper._types import OutputFormat, PredictionResult, BatchResult


@pytest.fixture
def runner():
    return CliRunner()


def test_main_group(runner):
    result = runner.invoke(main, ["--help"])
    assert result.exit_code == 0
    assert "predict" in result.output
    assert "convert" in result.output
    assert "serve" in result.output


@patch("mlsharp_wrapper.predictor.Predictor")
def test_predict_single_file(MockPredictor, runner, test_image):
    mock_pred = MockPredictor.return_value
    mock_pred.device = "cpu"
    mock_pred.predict.return_value = PredictionResult(
        input_path=test_image,
        output_path=Path("/tmp/claude/out.ply"),
        format=OutputFormat.PLY,
        device="cpu",
        elapsed_seconds=0.5,
    )

    result = runner.invoke(main, ["predict", "-i", str(test_image), "-o", "/tmp/claude/out"])
    assert result.exit_code == 0, result.output
    assert "out.ply" in result.output


@patch("mlsharp_wrapper.predictor.Predictor")
def test_predict_directory(MockPredictor, runner, tmp_path):
    input_dir = tmp_path / "images"
    input_dir.mkdir()
    (input_dir / "a.jpg").touch()

    mock_pred = MockPredictor.return_value
    mock_pred.device = "cpu"
    mock_pred.predict_batch.return_value = BatchResult(
        results=[
            PredictionResult(
                input_path=input_dir / "a.jpg",
                output_path=tmp_path / "out" / "a.ply",
                format=OutputFormat.PLY,
                device="cpu",
                elapsed_seconds=0.3,
            )
        ]
    )

    result = runner.invoke(main, ["predict", "-i", str(input_dir), "-o", str(tmp_path / "out")])
    assert result.exit_code == 0, result.output
    assert "1/1" in result.output


@patch("mlsharp_wrapper.converter.ply_to_spz")
def test_convert_single_file(mock_convert, runner, tmp_path):
    ply = tmp_path / "scene.ply"
    ply.touch()
    mock_convert.return_value = ply.with_suffix(".spz")

    result = runner.invoke(main, ["convert", "-i", str(ply)])
    assert result.exit_code == 0
    assert "Converted" in result.output


def test_convert_no_plys(runner, tmp_path):
    d = tmp_path / "empty"
    d.mkdir()

    result = runner.invoke(main, ["convert", "-i", str(d)])
    assert result.exit_code == 0
    assert "No PLY" in result.output


@patch("mlsharp_wrapper.server.serve_directory")
def test_serve(mock_serve, runner, tmp_path):
    d = tmp_path / "serve"
    d.mkdir()

    result = runner.invoke(main, ["serve", "-d", str(d), "-p", "9999"])
    assert result.exit_code == 0
    mock_serve.assert_called_once_with(str(d), host="0.0.0.0", port=9999)
