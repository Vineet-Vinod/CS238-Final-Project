import ctypes
from contextlib import AbstractContextManager
from pathlib import Path
from types import TracebackType
from typing import Self, cast

from pydantic import FiniteFloat, TypeAdapter

from racing.options import ROOT, Evaluation

Points = list[tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat]]
POINTS = TypeAdapter(Points)


class Simulator(AbstractContextManager["Simulator"]):
    def __init__(self, data: Path) -> None:
        self._library = ctypes.CDLL(str(ROOT / "build/racing/libphysics.so"))
        self._library.ff_open.argtypes = [ctypes.c_char_p]
        self._library.ff_open.restype = ctypes.c_void_p
        self._library.ff_close.argtypes = [ctypes.c_void_p]
        self._library.ff_close.restype = None
        self._library.ff_error.argtypes = []
        self._library.ff_error.restype = ctypes.c_char_p
        self._library.ff_samples.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self._library.ff_samples.restype = ctypes.c_char_p
        self._library.ff_touches.argtypes = [ctypes.c_void_p, *([ctypes.c_float] * 4)]
        self._library.ff_touches.restype = ctypes.c_int
        self._library.ff_line.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int, ctypes.c_float]
        self._library.ff_line.restype = ctypes.c_char_p
        self._library.ff_positions.argtypes = [ctypes.c_void_p]
        self._library.ff_positions.restype = ctypes.c_char_p
        self._library.ff_surface.argtypes = [ctypes.c_void_p, *([ctypes.c_float] * 4)]
        self._library.ff_surface.restype = ctypes.c_float
        self._library.ff_evaluate.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p]
        self._library.ff_evaluate.restype = ctypes.c_char_p
        self._handle = cast(int | None, self._library.ff_open(str(data.resolve()).encode()))
        if self._handle is None:
            raise RuntimeError(self._error())

    def _error(self) -> str:
        return cast(bytes, self._library.ff_error()).decode()

    def _text(self, value: bytes | None) -> str:
        if value is None:
            raise RuntimeError(self._error())
        return value.decode()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None,
                 traceback: TracebackType | None) -> None:
        self._library.ff_close(self._handle)

    def samples(self, count: int) -> Points:
        return POINTS.validate_json(self._text(self._library.ff_samples(self._handle, count)))

    def touches(self, x: float, y: float, across_x: float, across_y: float) -> bool:
        return bool(self._library.ff_touches(self._handle, x, y, across_x, across_y))

    def normalize(self, text: str, sweeps: int = 0, distance_weight: float = 0.0) -> str:
        return self._text(self._library.ff_line(self._handle, text.encode(), sweeps, distance_weight))

    def positions(self) -> Points:
        return POINTS.validate_json(self._text(self._library.ff_positions(self._handle)))

    def surface(self, x: float, y: float, tangent_x: float, tangent_y: float) -> float:
        return cast(float, self._library.ff_surface(self._handle, x, y, tangent_x, tangent_y))

    def evaluate(self, text: str, telemetry: Path | None) -> Evaluation:
        result = self._text(self._library.ff_evaluate(
            self._handle, text.encode(), str(telemetry.resolve()).encode() if telemetry else b""))
        return Evaluation.model_validate_json(result)
