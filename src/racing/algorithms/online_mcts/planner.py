import ctypes
import hashlib
import weakref
from typing import cast

import numpy as np

from racing.algorithms.discrete_trajectories.bank import DOWNFORCE_GAIN, LATERAL_ACCELERATION
from racing.algorithms.online_mcts.online_mcts_dataclasses import (
    Bank,
    Decision,
    FloatArray,
    IntArray,
    PolicyComparison,
)
from racing.algorithms.online_mcts.options import Options
from racing.helpers.config import ROOT


class NativePlanner:
    """Settings follow the Setting enum in planner.hpp; NumPy owns the shared model tables."""

    def __init__(self, bank: Bank, options: Options) -> None:
        self.bank = bank
        self.options = options
        tuning = {name: value for name, value in bank.tuning.items() if isinstance(value, float)}
        self.node_scales = np.array([node.speed_scale for node in bank.policy.nodes])
        self.settings = np.array(
            [
                bank.policy.lap_length,
                len(bank.offsets),
                bank.offsets.shape[1],
                options.decision_seconds,
                round(options.horizon_seconds / options.decision_seconds),
                options.iterations,
                options.budget_ms,
                options.exploration,
                options.pass_reward,
                options.collision_penalty,
                options.switch_cost,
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
                options.boost_distance_m,
                options.opponent_switch_rate,
                options.normal_speed_penalty_kmh / 3.6,
                0.04,
                12,
                6.5,
                0.2,
                options.loss_penalty,
                round(options.planning_step_seconds / options.decision_seconds),
                int(options.passing_prior),
            ],
            dtype=np.float64,
        )
        library = ROOT / "Binaries/libmcts.so"
        self.library_hash = hashlib.sha256(library.read_bytes()).hexdigest()
        self._library = ctypes.CDLL(str(library))
        try:
            self._library.mcts_abi_version.argtypes = []
            self._library.mcts_abi_version.restype = ctypes.c_int
            if self._library.mcts_abi_version() != 8:
                raise RuntimeError("Incompatible MCTS library; run make mcts-build")
        except AttributeError as error:
            raise RuntimeError("MCTS library is stale; run make mcts-build") from error
        double_pointer = ctypes.POINTER(ctypes.c_double)
        self._library.mcts_create.argtypes = [double_pointer] * 12
        self._library.mcts_create.restype = ctypes.c_void_p
        self._library.mcts_destroy.argtypes = [ctypes.c_void_p]
        self._library.mcts_destroy.restype = None
        self._library.mcts_search.argtypes = [
            ctypes.c_void_p,
            double_pointer,
            ctypes.c_int,
            double_pointer,
            ctypes.c_uint64,
            double_pointer,
        ]
        self._library.mcts_search.restype = ctypes.c_int
        self._library.mcts_predict.argtypes = [
            ctypes.c_void_p,
            double_pointer,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            double_pointer,
        ]
        self._library.mcts_predict.restype = ctypes.c_int
        self._library.mcts_compare.argtypes = [
            ctypes.c_void_p,
            double_pointer,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int,
            ctypes.c_uint64,
            double_pointer,
        ]
        self._library.mcts_compare.restype = ctypes.c_int
        self._library.mcts_error.argtypes = []
        self._library.mcts_error.restype = ctypes.c_char_p
        arrays = [
            self.settings,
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
        ]
        self._handle = cast(
            int | None, self._library.mcts_create(*(array.ctypes.data_as(double_pointer) for array in arrays))
        )
        if self._handle is None:
            raise RuntimeError(self.error())
        self._finalizer = weakref.finalize(self, self._library.mcts_destroy, self._handle)

    def error(self) -> str:
        return cast(bytes, self._library.mcts_error()).decode()

    def search(self, state: FloatArray, probabilities: FloatArray, seed: int) -> Decision:
        if (
            state.ndim != 2
            or state.shape[1] != 11
            or not 1 <= len(state) <= 16
            or not np.all(np.isfinite(state))
        ):
            raise ValueError("Expected finite car states with eleven fields")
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
        actions = len(self.bank.offsets) * 2
        output = np.zeros(11 + actions * 4)
        pointer = ctypes.POINTER(ctypes.c_double)
        if not self._library.mcts_search(
            self._handle,
            state.ctypes.data_as(pointer),
            len(state),
            probabilities.ctypes.data_as(pointer),
            seed,
            output.ctypes.data_as(pointer),
        ):
            raise RuntimeError(self.error())
        return Decision(
            int(output[0]),
            int(output[1]),
            int(output[2]),
            int(output[5]),
            float(output[3]),
            output[6 : 6 + actions].copy(),
            output[6 + actions : 6 + actions * 2].astype(np.int64),
            output[6 + actions * 2 : 6 + actions * 3].astype(np.int64),
            bool(output[4]),
            float(output[6 + actions * 3]),
            int(output[7 + actions * 3]),
            int(output[8 + actions * 3]),
            output[9 + actions * 3 : 9 + actions * 4].copy(),
            output[-2:].astype(np.int64),
        )

    def predict(
        self, state: FloatArray, intents: IntArray, action: int, steps: int = 1, follow_policy: bool = False
    ) -> FloatArray:
        if (
            state.ndim != 2
            or state.shape[1] != 11
            or not 1 <= len(state) <= 16
            or not np.all(np.isfinite(state))
        ):
            raise ValueError("Expected finite car states with eleven fields")
        if intents.shape != (len(state),) or np.any(intents < 0) or np.any(intents >= len(self.bank.offsets)):
            raise ValueError("Expected valid latent trajectory IDs")
        state = np.ascontiguousarray(state)
        if not 0 <= action < len(self.bank.offsets) * 2:
            raise ValueError("Invalid action")
        if not 1 <= steps <= 1000:
            raise ValueError("Invalid prediction length")
        output = np.zeros(len(state) * 3 + 2)
        integer_intents = intents.astype(np.int32)
        pointer = ctypes.POINTER(ctypes.c_double)
        if not self._library.mcts_predict(
            self._handle,
            state.ctypes.data_as(pointer),
            len(state),
            integer_intents.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            action,
            steps,
            int(follow_policy),
            output.ctypes.data_as(pointer),
        ):
            raise RuntimeError(self.error())
        return output

    def compare(self, state: FloatArray, intents: IntArray, action: int, seed: int = 7) -> PolicyComparison:
        if (
            state.ndim != 2
            or state.shape[1] != 11
            or not 1 <= len(state) <= 16
            or not np.all(np.isfinite(state))
        ):
            raise ValueError("Expected finite car states with eleven fields")
        if intents.shape != (len(state),) or np.any(intents < 0) or np.any(intents >= len(self.bank.offsets)):
            raise ValueError("Expected valid latent trajectory IDs")
        if not 0 <= action < len(self.bank.offsets) * 2:
            raise ValueError("Invalid comparison action")
        state = np.ascontiguousarray(state)
        integer_intents = intents.astype(np.int32)
        output = np.zeros(3)
        pointer = ctypes.POINTER(ctypes.c_double)
        if not self._library.mcts_compare(
            self._handle,
            state.ctypes.data_as(pointer),
            len(state),
            integer_intents.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            action,
            seed,
            output.ctypes.data_as(pointer),
        ):
            raise RuntimeError(self.error())
        return PolicyComparison(int(output[0]), float(output[1]), float(output[2]))
