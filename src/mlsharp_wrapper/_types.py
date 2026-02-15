from __future__ import annotations

import enum
from dataclasses import dataclass, field
from pathlib import Path


class OutputFormat(enum.Enum):
    PLY = "ply"
    SPZ = "spz"


class DeviceType(enum.Enum):
    AUTO = "auto"
    CPU = "cpu"
    MPS = "mps"
    CUDA = "cuda"


@dataclass
class PredictionResult:
    input_path: Path
    output_path: Path
    format: OutputFormat
    device: str
    elapsed_seconds: float


@dataclass
class BatchResult:
    results: list[PredictionResult] = field(default_factory=list)
    errors: list[tuple[Path, str]] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.results) + len(self.errors)

    @property
    def succeeded(self) -> int:
        return len(self.results)

    @property
    def failed(self) -> int:
        return len(self.errors)
