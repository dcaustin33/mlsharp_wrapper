from pathlib import Path
from unittest.mock import MagicMock, patch, PropertyMock
from collections import namedtuple

import pytest
import torch

from mlsharp_wrapper._types import DeviceType, OutputFormat
from mlsharp_wrapper.predictor import Predictor, resolve_device, IMAGE_EXTENSIONS


# --- resolve_device tests ---


def test_resolve_device_cpu():
    assert resolve_device(DeviceType.CPU) == torch.device("cpu")


def test_resolve_device_explicit_mps():
    assert resolve_device(DeviceType.MPS) == torch.device("mps")


def test_resolve_device_explicit_cuda():
    assert resolve_device(DeviceType.CUDA) == torch.device("cuda")


@patch("torch.backends.mps.is_available", return_value=True)
def test_resolve_device_auto_prefers_mps(mock_mps):
    assert resolve_device(DeviceType.AUTO) == torch.device("mps")


@patch("torch.backends.mps.is_available", return_value=False)
@patch("torch.cuda.is_available", return_value=True)
def test_resolve_device_auto_falls_back_to_cuda(mock_cuda, mock_mps):
    assert resolve_device(DeviceType.AUTO) == torch.device("cuda")


@patch("torch.backends.mps.is_available", return_value=False)
@patch("torch.cuda.is_available", return_value=False)
def test_resolve_device_auto_falls_back_to_cpu(mock_cuda, mock_mps):
    assert resolve_device(DeviceType.AUTO) == torch.device("cpu")


# --- Predictor tests (mocked model) ---


Gaussians3D = namedtuple(
    "Gaussians3D", ["mean_vectors", "singular_values", "quaternions", "colors", "opacities"]
)


def _make_mock_model():
    model = MagicMock()
    model.internal_resolution = 1536

    gaussians = Gaussians3D(
        mean_vectors=torch.randn(100, 3),
        singular_values=torch.randn(100, 3),
        quaternions=torch.randn(100, 4),
        colors=torch.rand(100, 3),
        opacities=torch.rand(100),
    )
    model.return_value = gaussians
    return model, gaussians


@patch("mlsharp_wrapper.predictor.Predictor.load_model")
def test_predictor_lazy_load(mock_load):
    p = Predictor(device=DeviceType.CPU)
    assert p._model is None
    mock_load.return_value = None
    p._model = MagicMock()
    _ = p.model
    assert p._model is not None


@patch("sharp.utils.io.load_rgb")
@patch("sharp.utils.gaussians.save_ply")
def test_predictor_predict(mock_save_ply, mock_load_rgb, test_image, tmp_output):
    import numpy as np

    mock_load_rgb.return_value = (np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8), None, 500.0)
    model, gaussians = _make_mock_model()

    predictor = Predictor(device=DeviceType.CPU)
    predictor._model = model

    result = predictor.predict(test_image, tmp_output, OutputFormat.PLY)

    assert result.format == OutputFormat.PLY
    assert result.device == "cpu"
    assert result.elapsed_seconds > 0
    mock_save_ply.assert_called_once()


@patch("sharp.utils.io.load_rgb")
@patch("sharp.utils.gaussians.save_ply")
def test_predictor_predict_batch(mock_save_ply, mock_load_rgb, tmp_path, tmp_output):
    import numpy as np

    mock_load_rgb.return_value = (np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8), None, 500.0)
    model, _ = _make_mock_model()

    input_dir = tmp_path / "images"
    input_dir.mkdir()
    for name in ["a.jpg", "b.png", "c.txt"]:
        (input_dir / name).touch()

    predictor = Predictor(device=DeviceType.CPU)
    predictor._model = model

    batch = predictor.predict_batch(input_dir, tmp_output, OutputFormat.PLY)
    assert batch.succeeded == 2
    assert batch.failed == 0


def test_image_extensions():
    assert ".jpg" in IMAGE_EXTENSIONS
    assert ".png" in IMAGE_EXTENSIONS
    assert ".heic" in IMAGE_EXTENSIONS
