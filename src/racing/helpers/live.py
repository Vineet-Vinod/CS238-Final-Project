import hashlib
import os
import secrets
import socket
import struct
import subprocess
import time
from contextlib import AbstractContextManager
from types import TracebackType
from typing import Self

from racing.helpers.config import ROOT, HumanInput, RaceConfig
from racing.helpers.environment import RaceEnvironment
from racing.helpers.racing_dataclasses import ExchangeTimings

MAGIC = 0x46465243
VERSION = 1
HEADER = struct.Struct("<8I")
INPUT = struct.Struct("<7d")
NAME_BYTES = 32
LIVE_SOURCES = ("src/racing/helpers/bridge.cpp", "src/racing/helpers/bridge.hpp", "Source/FormulaForge/FFGame.cpp",
                "Source/FormulaForge/FFGame.h", "Source/FormulaForge/FFTrialHUD.cpp")


def receive_exact(connection: socket.socket, count: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < count:
        part = connection.recv(count - len(chunks))
        if not part:
            raise ConnectionError("Unreal disconnected")
        chunks.extend(part)
    return bytes(chunks)


def encode_frame(environment: RaceEnvironment, focus: int) -> bytes:
    header = HEADER.pack(MAGIC, VERSION, len(environment.racers), focus, environment.config.laps,
                         int(environment.done), environment.steps, int(environment.racers[focus].algorithm == "human"))
    cars = []
    for racer in environment.racers:
        label = f"{racer.name[:27]} DNF" if racer.failure else racer.name
        cars.append(label.encode("ascii").ljust(NAME_BYTES, b"\0") + racer.simulator.snapshot())
    return header + b"".join(cars)


def decode_input(data: bytes) -> HumanInput:
    steer, throttle, brake, automatic, shift_up, shift_down, paused = INPUT.unpack(data)
    if any(value not in (0.0, 1.0) for value in (automatic, shift_up, shift_down, paused)):
        raise ValueError("Invalid boolean in Unreal input")
    return HumanInput(steer=steer, throttle=throttle, brake=brake, automatic=bool(automatic),
                      shift_up=bool(shift_up), shift_down=bool(shift_down), paused=bool(paused))


class FramePacer:
    def __init__(self) -> None:
        self.deadline: float | None = None

    def wait(self) -> tuple[float, float]:
        began = time.monotonic()
        deadline = began if self.deadline is None else self.deadline
        if began < deadline:
            time.sleep(deadline - began)
        now = time.monotonic()
        late = max(0.0, now - deadline)
        self.deadline = now + 1 / 30 if late >= 1 / 30 else deadline + 1 / 30
        return (now - began) * 1000, late * 1000


class LiveSession(AbstractContextManager["LiveSession"]):
    def __init__(self, config: RaceConfig) -> None:
        self.config = config
        self.listener: socket.socket | None = None
        self.connection: socket.socket | None = None
        self.process: subprocess.Popen[bytes] | None = None
        self._log = (config.output / "unreal-launch.log").open("wb")
        self._started = time.monotonic()
        self._frames = 0
        self._pacer = FramePacer()
        self._last_send: float | None = None
        self._last_reply: float | None = None
        self.last_timing = ExchangeTimings()
        names = [racer.name for racer in config.racers]
        humans = [racer.name for racer in config.racers if racer.algorithm == "human"]
        self.focus = names.index(config.follow or (humans[0] if humans else names[0]))

    def __enter__(self) -> Self:
        try:
            self._launch()
        except BaseException:
            self.close()
            raise
        return self

    def _launch(self) -> None:
        if os.environ.get("FF_RACE_GUARDED") != "1":
            raise RuntimeError("Use make race-live so Python and Unreal share one memory guard")
        if struct.pack("=I", 1) != struct.pack("<I", 1):
            raise RuntimeError("Live protocol requires a little-endian host")
        game = ROOT / "Binaries/Package/Linux/FormulaForge/Binaries/Linux/FormulaForge"
        if not game.is_file():
            raise RuntimeError("Run make package first to build Unreal with the Python bridge")
        manifest = ROOT / "Binaries/Package/python-bridge.sha256"
        expected = "".join(f"{hashlib.sha256((ROOT / name).read_bytes()).hexdigest()}  {name}\n"
                           for name in LIVE_SOURCES)
        if not manifest.is_file() or manifest.read_text() != expected:
            raise RuntimeError("The packaged Python bridge differs from src; run make package to rebuild it")
        address = f"ffrace-{os.getpid()}-{secrets.token_hex(8)}"
        self.listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.listener.bind("\0" + address)
        self.listener.listen(1)
        self.listener.settimeout(0.5)
        local = ROOT / "Build/unreal"
        command = [str(game), f"-FFPythonSocket={address}", "-windowed", "-ResX=1600", "-ResY=900",
                   "-SaveToUserDir", f"-UserDir={ROOT / 'Build'}/", f"-ShaderWorkingDir={local / 'shaders'}/",
                   "-DDC=InstalledNoZenLocalFallback", "-NoSharedDDC", f"-LocalDataCachePath={ROOT / 'Build/DerivedDataCache'}",
                   "-SCCProvider=None", "-NoSplash", "-NoSound", "-NoCrashDialog", "-NoAnalytics",
                   "-notraceserver", "-unattended", f"-abslog={self.config.output.resolve() / 'unreal.log'}",
                   f"-ExecCmds=t.MaxFPS {self.config.render_fps}"]
        if self.config.unreal_csv_frames:
            command.extend([f"-csvCaptureFrames={self.config.unreal_csv_frames}", "-csvGpuStats"])
        self.process = subprocess.Popen(command, cwd=ROOT, stdout=self._log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"Unreal exited before connecting. See {self.config.output / 'unreal.log'}")
            try:
                self.connection, _ = self.listener.accept()
                self.connection.settimeout(120)
                self._started = time.monotonic()
                return
            except TimeoutError:
                continue
        raise TimeoutError("Unreal did not connect within 180 seconds")

    def exchange(self, environment: RaceEnvironment) -> HumanInput:
        if self.connection is None:
            raise RuntimeError("Live session is not connected")
        timing = ExchangeTimings()
        began = time.perf_counter()
        packet = encode_frame(environment, self.focus)
        timing.packet_ms = (time.perf_counter() - began) * 1000
        if self.config.live_pacing == "send":
            timing.pace_ms, timing.lateness_ms = self._pacer.wait()
        sent_at = time.monotonic()
        if self._last_send is not None:
            timing.send_interval_ms = (sent_at - self._last_send) * 1000
        self._last_send = sent_at
        began = time.perf_counter()
        self.connection.sendall(packet)
        timing.send_ms = (time.perf_counter() - began) * 1000
        began = time.perf_counter()
        reply = receive_exact(self.connection, INPUT.size)
        timing.receive_ms = (time.perf_counter() - began) * 1000
        replied_at = time.monotonic()
        if self._last_reply is not None:
            timing.reply_interval_ms = (replied_at - self._last_reply) * 1000
        self._last_reply = replied_at
        began = time.perf_counter()
        controls = decode_input(reply)
        timing.decode_ms = (time.perf_counter() - began) * 1000
        if self.config.live_pacing == "reply":
            if self._frames == 0:
                self._started = time.monotonic()
            self._frames += 1
            delay = self._started + self._frames / 30 - time.monotonic()
            began = time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            timing.pace_ms = (time.perf_counter() - began) * 1000
            timing.lateness_ms = max(0.0, -delay * 1000)
            if delay < -1 / 30:
                self._started = time.monotonic() - self._frames / 30
        self.last_timing = timing
        return controls

    def close(self) -> None:
        if self.connection:
            self.connection.close()
        if self.listener:
            self.listener.close()
        if self.process and self.process.poll() is None:
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=5)
        self._log.close()

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None,
                 traceback: TracebackType | None) -> None:
        self.close()
