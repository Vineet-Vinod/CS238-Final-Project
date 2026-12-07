import ctypes
import weakref
from typing import cast

import numpy as np

from racing.algorithms.online_mcts.online_mcts_dataclasses import (
    Bank,
    Decision,
    FloatArray,
)
from racing.algorithms.online_mcts.options import (
    DECISION_SECONDS,
    DOWNFORCE_GAIN,
    LATERAL_ACCELERATION,
    LEADER_PACES,
    LEADER_SPEED_RAMP_SECONDS,
    MIN_LINE_CHANGE_SECONDS,
    OPPONENT_SWITCH_RATE,
    PASS_CLEARANCE_M,
    Options,
)
from racing.helpers.config import ROOT
from racing.helpers.racing_dataclasses import CarState

DoublePointer = ctypes.POINTER(ctypes.c_double)
IntPointer = ctypes.POINTER(ctypes.c_int)


class NativePlanner:
    """Settings follow the Setting enum in planner.hpp; NumPy owns the shared model tables."""

    def __init__(self, bank: Bank, options: Options) -> None:
        self.bank = bank
        self.brake_action = len(bank.offsets) + len(LEADER_PACES)
        self.state_width = 26
        tuning = {name: value for name, value in bank.tuning.items() if isinstance(value, float)}
        self.node_scales = np.array([node.speed_scale for node in bank.policy.nodes])
        self.lane_bounds = np.array([(-node.right, node.left) for node in bank.policy.nodes])
        self.settings = np.array(
            [
                bank.policy.lap_length,
                len(bank.offsets),
                bank.offsets.shape[1],
                DECISION_SECONDS,
                options.budget_ms,
                tuning["brakeDeceleration"] / 17 * bank.policy.controller.braking_safety,
                tuning["brakeLowSpeedScale"],
                tuning["brakeFullEffectSpeed"],
                tuning["brakeSpeedCurveExponent"],
                tuning["maxForwardSpeed"] / 17,
                tuning["engineAcceleration"] / 17,
                tuning["rollingResistance"] / 17,
                tuning["aerodynamicDrag"] * 17,
                LATERAL_ACCELERATION * bank.policy.controller.lateral_safety,
                DOWNFORCE_GAIN,
                bank.policy.controller.speed_gain,
                options.normal_speed_kmh / 3.6,
                options.boost_speed_kmh / 3.6,
                OPPONENT_SWITCH_RATE,
                PASS_CLEARANCE_M,
                LEADER_SPEED_RAMP_SECONDS,
                MIN_LINE_CHANGE_SECONDS,
            ],
            dtype=np.float64,
        )
        library = ROOT / "Binaries/libmcts.so"
        self._library = ctypes.CDLL(str(library))
        try:
            self._library.mcts_abi_version.argtypes = []
            self._library.mcts_abi_version.restype = ctypes.c_int
            if self._library.mcts_abi_version() != 43:
                raise RuntimeError("Incompatible MCTS library; run make mcts-build")
        except AttributeError as error:
            raise RuntimeError("MCTS library is stale; run make mcts-build") from error
        self.traffic_preview = self._library.mcts_traffic_preview
        self.traffic_preview.argtypes = [ctypes.c_double] * 3
        self.traffic_preview.restype = ctypes.c_double
        self.traffic_brake = self._library.mcts_traffic_brake
        self.traffic_brake.argtypes = [ctypes.c_double] * 6
        self.traffic_brake.restype = ctypes.c_double
        self._motion_type = ctypes.c_double * 7
        self._library.mcts_swept_brake.argtypes = [
            ctypes.c_double, DoublePointer, DoublePointer, ctypes.c_double, ctypes.c_double,
        ]
        self._library.mcts_swept_brake.restype = ctypes.c_double
        self._library.mcts_create.argtypes = [DoublePointer, ctypes.c_int, *([DoublePointer] * 13)]
        self._library.mcts_create.restype = ctypes.c_void_p
        self._library.mcts_destroy.argtypes = [ctypes.c_void_p]
        self._library.mcts_destroy.restype = None
        self._library.mcts_continue.argtypes = [ctypes.c_void_p, DoublePointer, ctypes.c_int,
                                                IntPointer]
        self._library.mcts_continue.restype = ctypes.c_int
        self._library.mcts_search.argtypes = [
            ctypes.c_void_p,
            DoublePointer,
            ctypes.c_int,
            DoublePointer,
            ctypes.c_uint64,
            DoublePointer,
        ]
        self._library.mcts_search.restype = ctypes.c_int
        self._library.mcts_predict_contact.argtypes = [
            ctypes.c_void_p, DoublePointer, ctypes.c_int, IntPointer, ctypes.c_int, ctypes.c_int,
        ]
        self._library.mcts_predict_contact.restype = ctypes.c_int
        self._library.mcts_error.argtypes = []
        self._library.mcts_error.restype = ctypes.c_char_p
        arrays = [
            bank.positions,
            bank.speeds,
            bank.model_positions,
            bank.model_offsets,
            bank.model_speeds,
            bank.station_factors,
            bank.curvature,
            bank.centre,
            self.node_scales,
            bank.validated_laps,
            bank.tracking_errors,
            bank.offsets,
            self.lane_bounds,
        ]
        self._handle = cast(
            int | None,
            self._library.mcts_create(self.settings.ctypes.data_as(DoublePointer), len(self.settings),
                                      *(array.ctypes.data_as(DoublePointer) for array in arrays)),
        )
        if self._handle is None:
            raise RuntimeError(self.error())
        self._finalizer = weakref.finalize(self, self._library.mcts_destroy, self._handle)

    def error(self) -> str:
        return cast(bytes, self._library.mcts_error()).decode()

    def swept_brake(self, gap: float, ego: CarState, other: CarState, brake: float, acceleration: float) -> float:
        own_motion = self._motion_type(ego.x, ego.y, ego.vx, ego.vy, ego.heading, ego.yaw_rate, ego.speed)
        other_motion = self._motion_type(other.x, other.y, other.vx, other.vy, other.heading, other.yaw_rate, other.speed)
        return float(self._library.mcts_swept_brake(gap, own_motion, other_motion, brake, acceleration))

    def search(self, state: FloatArray, probabilities: FloatArray, seed: int) -> Decision:
        if (
            state.ndim != 2
            or state.shape[1] != self.state_width
            or not 1 <= len(state) <= 16
            or not np.all(np.isfinite(state))
        ):
            raise ValueError(f"Expected finite car states with {self.state_width} fields")
        if (
            probabilities.shape != (max(1, len(state) - 1), len(self.bank.offsets))
            or not np.all(np.isfinite(probabilities))
            or np.any(probabilities < 0)
        ):
            raise ValueError("Expected a categorical distribution per opponent")
        if len(state) > 1 and np.any(np.sum(probabilities, axis=1) <= 0):
            raise ValueError("Opponent probabilities must have positive mass")
        state = np.ascontiguousarray(state)
        probabilities = np.ascontiguousarray(probabilities)
        output = np.zeros(3)
        if not self._library.mcts_search(
            self._handle,
            state.ctypes.data_as(DoublePointer),
            len(state),
            probabilities.ctypes.data_as(DoublePointer),
            seed,
            output.ctypes.data_as(DoublePointer),
        ):
            raise RuntimeError(self.error())
        return Decision(action=int(output[0]), seconds=float(output[1]), attack_distance=float(output[2]))

    def continuation(self, state: FloatArray, probabilities: FloatArray) -> int:
        if state.ndim != 2 or state.shape[1] != self.state_width:
            raise ValueError(f"Expected car states with {self.state_width} fields")
        state = np.ascontiguousarray(state)
        intents = self.likely_intents(state, probabilities)
        action = self._library.mcts_continue(
            self._handle, state.ctypes.data_as(DoublePointer), len(state), intents,
        )
        if action < 0:
            raise RuntimeError(self.error())
        return int(action)

    def predicts_contact(self, state: FloatArray, probabilities: FloatArray, line: int, steps: int) -> bool:
        state = np.ascontiguousarray(state)
        intents = self.likely_intents(state, probabilities)
        contact = self._library.mcts_predict_contact(
            self._handle, state.ctypes.data_as(DoublePointer), len(state), intents, line, steps,
        )
        if contact < 0:
            raise RuntimeError(self.error())
        return bool(contact)

    @staticmethod
    def likely_intents(state: FloatArray, probabilities: FloatArray) -> ctypes.Array[ctypes.c_int]:
        intents = (ctypes.c_int * len(state))()
        if len(state) > 1:
            intents[1:] = np.argmax(probabilities, axis=1).tolist()
        return intents
