from __future__ import annotations

import time
from pathlib import Path

import torch

from ._types import BatchResult, DeviceType, OutputFormat, PredictionResult

DEFAULT_CHECKPOINT_URL = (
    "https://ml-site.cdn-apple.com/models/sharp/sharp_2572gikvuh.pt"
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp"}


def resolve_device(device_type: DeviceType = DeviceType.AUTO) -> torch.device:
    if device_type == DeviceType.AUTO:
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(device_type.value)


class Predictor:
    def __init__(
        self,
        device: DeviceType = DeviceType.AUTO,
        checkpoint: str | Path | None = None,
    ) -> None:
        self.device = resolve_device(device)
        self.checkpoint = checkpoint
        self._model = None

    def load_model(self) -> None:
        from sharp.models import PredictorParams, create_predictor

        predictor = create_predictor(PredictorParams())

        if self.checkpoint is not None:
            state_dict = torch.load(
                str(self.checkpoint), map_location=self.device, weights_only=True
            )
        else:
            state_dict = torch.hub.load_state_dict_from_url(
                DEFAULT_CHECKPOINT_URL, progress=True, map_location=self.device
            )

        predictor.load_state_dict(state_dict)
        predictor.eval()
        predictor.to(self.device)
        self._model = predictor

    @property
    def model(self):
        if self._model is None:
            self.load_model()
        return self._model

    def predict(
        self,
        image_path: str | Path,
        output_dir: str | Path,
        output_format: OutputFormat = OutputFormat.PLY,
    ) -> PredictionResult:
        from sharp.utils.gaussians import save_ply
        from sharp.utils.io import load_rgb

        image_path = Path(image_path)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        t0 = time.perf_counter()

        image, _icc, f_px = load_rgb(image_path)
        h, w = image.shape[:2]

        image_tensor = torch.from_numpy(image.copy()).float().div(255.0)
        image_tensor = image_tensor.permute(2, 0, 1).unsqueeze(0).to(self.device)

        internal_res = self.model.internal_resolution
        if callable(internal_res):
            internal_res = internal_res()
        image_tensor = torch.nn.functional.interpolate(
            image_tensor,
            size=(internal_res, internal_res),
            mode="bilinear",
            align_corners=False,
        )

        with torch.no_grad():
            disparity_factor = torch.tensor([1.0], device=self.device)
            gaussians = self.model(image=image_tensor, disparity_factor=disparity_factor, depth=None)

        ply_path = output_dir / f"{image_path.stem}.ply"
        save_ply(gaussians, f_px, (h, w), ply_path)

        final_path = ply_path
        fmt = OutputFormat.PLY

        if output_format == OutputFormat.SPZ:
            from .converter import ply_to_spz

            spz_path = output_dir / f"{image_path.stem}.spz"
            ply_to_spz(ply_path, spz_path)
            ply_path.unlink()
            final_path = spz_path
            fmt = OutputFormat.SPZ

        elapsed = time.perf_counter() - t0

        return PredictionResult(
            input_path=image_path,
            output_path=final_path,
            format=fmt,
            device=str(self.device),
            elapsed_seconds=elapsed,
        )

    def predict_batch(
        self,
        input_dir: str | Path,
        output_dir: str | Path,
        output_format: OutputFormat = OutputFormat.PLY,
    ) -> BatchResult:
        input_dir = Path(input_dir)
        result = BatchResult()

        images = sorted(
            p for p in input_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS
        )

        for img in images:
            try:
                r = self.predict(img, output_dir, output_format)
                result.results.append(r)
            except Exception as e:
                result.errors.append((img, str(e)))

        return result
