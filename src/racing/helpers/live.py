import hashlib
import os
import secrets
import socket
import struct
import subprocess
import sys
import time
from contextlib import AbstractContextManager
from types import TracebackType
from typing import Self

from racing.helpers.config import ROOT, HumanInput, RaceConfig
from racing.helpers.environment import RaceEnvironment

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


class LiveSession(AbstractContextManager["LiveSession"]):
    def __init__(self, config: RaceConfig) -> None:
        self.config = config
        self.listener: socket.socket | None = None
        self.connection: socket.socket | None = None
        self.process: subprocess.Popen[bytes] | None = None
        self._log = (config.output / "unreal-launch.log").open("wb")
        self._started = time.monotonic()
        self._frames = 0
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
            raise RuntimeError("Launch the live session through tools/unreal.sh race")
        if struct.pack("=I", 1) != struct.pack("<I", 1):
            raise RuntimeError("Live protocol requires a little-endian host")
        game = ROOT / "Binaries/Package/Linux/FormulaForge/Binaries/Linux/FormulaForge"
        if sys.platform == "darwin":
            game = ROOT / "Binaries/Package/Mac/FormulaForge.app/Contents/MacOS/FormulaForge"
        if not game.is_file():
            raise RuntimeError("Run make package first to build Unreal with the Python bridge")
        manifest = ROOT / "Binaries/Package/python-bridge.sha256"
        expected = "".join(f"{hashlib.sha256((ROOT / name).read_bytes()).hexdigest()}  {name}\n"
                           for name in LIVE_SOURCES)
        if not manifest.is_file() or manifest.read_text() != expected:
            raise RuntimeError("The packaged Python bridge differs from src; run make package to rebuild it")
        game_socket = None
        if sys.platform == "darwin":
            # Pass a private connection into the sandboxed app, avoiding pathname access.
            self.connection, game_socket = socket.socketpair()
            self.connection.settimeout(0.5)
            address = str(game_socket.fileno())
        else:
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
                   "-ExecCmds=t.MaxFPS 60"]
        if self.config.start_paused:
            command.append("-FFStartPaused")
        if self.config.automatic_gears:
            command.append("-FFAutomaticGears")
        launch_log = self.config.output / "unreal-launch.log"
        try:
            self.process = subprocess.Popen(command, cwd=ROOT, stdout=self._log, stderr=subprocess.STDOUT,
                                            pass_fds=(game_socket.fileno(),) if game_socket else ())
        finally:
            if game_socket:
                game_socket.close()
        deadline = time.monotonic() + 180
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError(f"Unreal exited before connecting. See {launch_log}")
            try:
                if self.listener:
                    self.connection, _ = self.listener.accept()
                elif self.connection is None or self.connection.recv(1) != b"R":
                    raise RuntimeError(f"Unreal did not acknowledge the Mac bridge. See {launch_log}")
                self.connection.settimeout(120)
                self._started = time.monotonic()
                return
            except TimeoutError:
                continue
        raise TimeoutError(f"Unreal did not connect within 180 seconds. See {launch_log}")

    def exchange(self, environment: RaceEnvironment) -> HumanInput:
        if self.connection is None:
            raise RuntimeError("Live session is not connected")
        self.connection.sendall(encode_frame(environment, self.focus))
        controls = decode_input(receive_exact(self.connection, INPUT.size))
        if self._frames == 0:
            self._started = time.monotonic()
        self._frames += 1
        delay = self._started + self._frames / 30 - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        # Rebase after a slow frame instead of accelerating to catch up.
        if delay < -1 / 30:
            self._started = time.monotonic() - self._frames / 30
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
