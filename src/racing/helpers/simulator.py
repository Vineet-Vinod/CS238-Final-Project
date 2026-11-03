import ctypes
from contextlib import AbstractContextManager
from pathlib import Path
from types import TracebackType
from typing import Self, cast

from pydantic import FiniteFloat, TypeAdapter

from racing.helpers.config import ROOT, Evaluation
from racing.helpers.racing_dataclasses import Action, CarState

Points = list[tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat]]
POINTS = TypeAdapter(Points)
PLAN = TypeAdapter(list[tuple[float, float, float]])
TUNING = TypeAdapter(dict[str, float | list[float]])
STATE_FIELDS = 40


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
        self._library.ff_reset.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_float]
        self._library.ff_reset.restype = ctypes.c_int
        self._library.ff_step.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)]
        self._library.ff_step.restype = ctypes.c_int
        self._library.ff_state.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)]
        self._library.ff_state.restype = None
        self._library.ff_plan.argtypes = [ctypes.c_void_p]
        self._library.ff_plan.restype = ctypes.c_char_p
        self._library.ff_tuning.argtypes = [ctypes.c_void_p]
        self._library.ff_tuning.restype = ctypes.c_char_p
        self._state = (ctypes.c_double * STATE_FIELDS)()
        self._closed = False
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
        self.close()

    def close(self) -> None:
        if not self._closed:
            self._library.ff_close(self._handle)
            self._closed = True
            self._handle = None

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("Simulator is closed")

    def samples(self, count: int) -> Points:
        self._require_open()
        return POINTS.validate_json(self._text(self._library.ff_samples(self._handle, count)))

    def touches(self, x: float, y: float, across_x: float, across_y: float) -> bool:
        self._require_open()
        return bool(self._library.ff_touches(self._handle, x, y, across_x, across_y))

    def normalize(self, text: str, sweeps: int = 0, distance_weight: float = 0.0) -> str:
        self._require_open()
        return self._text(self._library.ff_line(self._handle, text.encode(), sweeps, distance_weight))

    def positions(self) -> Points:
        self._require_open()
        return POINTS.validate_json(self._text(self._library.ff_positions(self._handle)))

    def surface(self, x: float, y: float, tangent_x: float, tangent_y: float) -> float:
        self._require_open()
        return cast(float, self._library.ff_surface(self._handle, x, y, tangent_x, tangent_y))

    def evaluate(self, text: str, telemetry: Path | None) -> Evaluation:
        from racing.algorithms.hill_climb.evaluation import evaluate

        return evaluate(self, text, telemetry)

    def reference_evaluate(self, text: str, telemetry: Path | None = None) -> Evaluation:
        self._require_open()
        result = self._text(self._library.ff_evaluate(
            self._handle, text.encode(), str(telemetry.resolve()).encode() if telemetry else b""))
        return Evaluation.model_validate_json(result)

    def reset(self, station: float = 0.01, lane: float = 0.0) -> CarState:
        self._require_open()
        if not self._library.ff_reset(self._handle, station, lane):
            raise RuntimeError(self._error())
        return self.state()

    def step(self, action: Action) -> CarState:
        self._require_open()
        values = (ctypes.c_double * 6)(action.steer, action.throttle, action.brake,
                                      action.automatic, action.shift_up, action.shift_down)
        if not self._library.ff_step(self._handle, values):
            raise RuntimeError(self._error())
        return self.state()

    def snapshot(self) -> bytes:
        self._require_open()
        self._library.ff_state(self._handle, self._state)
        return bytes(self._state)

    def state(self) -> CarState:
        self.snapshot()
        s = self._state
        return CarState(s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], s[8], int(s[9]),
                        s[10], s[11], s[12], bool(s[13]), s[14], s[15], s[16], s[17],
                        s[18], s[19], s[20], bool(s[21]), bool(s[22]), bool(s[23]), int(s[24]), int(s[25]),
                        s[26], s[27], s[28], s[29], bool(s[30]), bool(s[31]), bool(s[32]), bool(s[33]),
                        s[34], s[35], s[36], s[37], s[38], s[39])

    def plan(self) -> list[tuple[float, float, float]]:
        self._require_open()
        return PLAN.validate_json(self._text(self._library.ff_plan(self._handle)))

    def tuning(self) -> dict[str, float | list[float]]:
        self._require_open()
        return TUNING.validate_json(self._text(self._library.ff_tuning(self._handle)))
