#include "bridge.hpp"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <sstream>
#include <stdexcept>

#ifndef FF_UNREAL_BRIDGE
namespace {
thread_local std::string error;
thread_local std::string response;

std::vector<std::uint8_t> Read(const std::filesystem::path& path, std::streamoff maximum) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    const auto size = input.tellg();
    if (!input || size <= 0 || size > maximum) throw std::runtime_error("Missing or oversized data: " + path.string());
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(size));
    input.seekg(0);
    if (!input.read(reinterpret_cast<char*>(bytes.data()), size)) throw std::runtime_error("Could not read " + path.string());
    return bytes;
}

void LoadLine(FFPhysics& physics, const char* text) {
    std::istringstream input(text);
    if (!physics.line.Load(input) || !FFRacingLineMatchesTrack(physics.line, physics.simulation)) {
        throw std::runtime_error("Invalid racing line or different track geometry");
    }
}
}

FFPhysics* ff_open(const char* directory) {
    try {
        auto physics = std::make_unique<FFPhysics>();
        auto& simulation = physics->simulation;
        const std::filesystem::path root(directory);
        if (!simulation.trackLimits.Load(Read(root / "track_limits.bin", 3000000)) ||
            !simulation.LoadPitLane(Read(root / "pit_lane.bin", 400000)) ||
            !simulation.LoadPitBarriers(Read(root / "pit_barriers.bin", 300000)) ||
            !simulation.LoadNationalSurface(Read(root / "national_surface.bin", 20000000))) {
            throw std::runtime_error("Invalid simulation data");
        }
        return physics.release();
    } catch (const std::exception& failure) {
        error = failure.what();
        return nullptr;
    }
}

void ff_close(FFPhysics* physics) { delete physics; }
const char* ff_error() { return error.c_str(); }

const char* ff_samples(FFPhysics* physics, int count) {
    try {
        if (count < 64 || count > 4096) throw std::runtime_error("Invalid track sample count");
        std::ostringstream output;
        output << std::setprecision(9) << '[';
        for (int index = 0; index < count; ++index) {
            const auto sample = physics->simulation.Sample(index * physics->simulation.lapLength / count);
            if (index) output << ',';
            output << '[' << sample.position.x / 17.0f << ',' << sample.position.y / 17.0f
                << ',' << sample.tangent.x << ',' << sample.tangent.y << ']';
        }
        output << ']';
        response = output.str();
        return response.c_str();
    } catch (const std::exception& failure) {
        error = failure.what();
        return nullptr;
    }
}

int ff_touches(FFPhysics* physics, float x, float y, float acrossX, float acrossY) {
    return physics->simulation.trackLimits.Touches({x, y}, {acrossX, acrossY}, 0.001f);
}

const char* ff_line(FFPhysics* physics, const char* text, int sweeps, float distanceWeight) {
    try {
        if (sweeps < 0 || sweeps > 20000) throw std::runtime_error("Invalid curvature sweep count");
        LoadLine(*physics, text);
        if (sweeps) physics->line.MinimizeCurvature(sweeps, distanceWeight);
        physics->line.Rebuild(physics->simulation.tuning, 17.0f);
        std::ostringstream output;
        if (!physics->line.Save(output)) throw std::runtime_error("Could not serialize policy");
        response = output.str();
        return response.c_str();
    } catch (const std::exception& failure) {
        error = failure.what();
        return nullptr;
    }
}

const char* ff_positions(FFPhysics* physics) {
    try {
        std::ostringstream output;
        output << std::setprecision(9) << '[';
        bool first = true;
        for (const auto& node : physics->line.Nodes()) {
            if (!first) output << ',';
            first = false;
            output << '[' << node.positionMetres.x << ',' << node.positionMetres.y
                << ',' << node.track.tangent.x << ',' << node.track.tangent.y << ']';
        }
        output << ']';
        response = output.str();
        return response.c_str();
    } catch (const std::exception& failure) {
        error = failure.what();
        return nullptr;
    }
}

float ff_surface(FFPhysics* physics, float x, float y, float tangentX, float tangentY) {
    auto& simulation = physics->simulation;
    const auto original = simulation.vehicle;
    simulation.vehicle.pos = Vec2{x, y} * 17.0f;
    simulation.vehicle.vel = Vec2{tangentX, tangentY} * (simulation.tuning.maxForwardSpeed + 30.0f * 17.0f / 3.6f);
    const float grip = simulation.CurrentSurface().grip;
    simulation.vehicle = original;
    return grip;
}

const char* ff_evaluate(FFPhysics* physics, const char* text, const char* telemetryPath) {
    try {
        LoadLine(*physics, text);
        physics->line.Rebuild(physics->simulation.tuning, 17.0f);
        std::ofstream telemetry;
        if (*telemetryPath) {
            telemetry.open(telemetryPath);
            if (!telemetry) throw std::runtime_error("Could not open telemetry output");
            FFRacingStint::WriteTelemetryHeader(telemetry);
        }
        FFRacingStint stint;
        stint.Reset(physics->simulation);
        while (stint.Step(physics->simulation, physics->line, 1.0f, telemetry.is_open() ? &telemetry : nullptr)) {}
        if (telemetry.is_open()) {
            telemetry.flush();
            if (!telemetry) throw std::runtime_error("Could not write telemetry");
        }
        const auto& result = stint.Result();
        std::ostringstream output;
        output << std::setprecision(17) << std::boolalpha
            << "{\"valid\":" << result.valid
            << ",\"outlap_seconds\":" << result.lapSeconds[0]
            << ",\"pushlap_seconds\":" << result.lapSeconds[1]
            << ",\"inlap_seconds\":" << result.lapSeconds[2]
            << ",\"simulated_seconds\":" << result.simulatedSeconds
            << ",\"distance_metres\":" << result.distanceMetres
            << ",\"completed_laps\":" << result.completedLaps
            << ",\"maximum_tracking_error_metres\":" << result.maximumTrackingError
            << ",\"failure_station_metres\":" << result.failureStation
            << ",\"failure\":\"" << result.failure << "\",\"score\":" << result.Score() << '}';
        response = output.str();
        return response.c_str();
    } catch (const std::exception& failure) {
        error = failure.what();
        return nullptr;
    }
}

int ff_reset(FFPhysics* physics, float station, float lane) {
    try {
        if (!std::isfinite(station) || !std::isfinite(lane) || std::abs(lane) > 20.0f)
            throw std::runtime_error("Invalid start position");
        auto& simulation = physics->simulation;
        simulation.trial = {};
        simulation.Reset(wrapDistance(station, simulation.lapLength));
        const auto sample = simulation.Sample(station);
        simulation.vehicle.pos += Vec2{-sample.tangent.y, sample.tangent.x} * (lane * 17.0f);
        simulation.vehicle.elevation = simulation.Ground(simulation.vehicle.pos);
        simulation.trial.Reset(simulation.ProgressStation());
        simulation.trial.running = station >= 0.0f;
        return 1;
    } catch (const std::exception& failure) {
        error = failure.what();
        return 0;
    }
}

int ff_step(FFPhysics* physics, const double* values) {
    for (int index = 0; index < 6; ++index) {
        if (!std::isfinite(values[index])) { error = "Nonfinite action"; return 0; }
    }
    if (std::abs(values[0]) > 1.0 || values[1] < 0.0 || values[1] > 1.0 || values[2] < 0.0 || values[2] > 1.0) {
        error = "Action out of bounds";
        return 0;
    }
    ArcadeVehicleControl control;
    control.steer = values[0];
    control.throttle = values[1];
    control.brake = values[2];
    control.automaticShift = values[3] != 0.0;
    control.shiftUpPressed = values[4] != 0.0;
    control.shiftDownPressed = values[5] != 0.0;
    physics->simulation.Step(control, 1.0f / 120.0f);
    return 1;
}

void ff_state(FFPhysics* physics, double* output) { FFWriteState(physics->simulation, output); }

const char* ff_plan(FFPhysics* physics) {
    std::ostringstream output;
    output << std::setprecision(9) << '[';
    bool first = true;
    for (const auto& node : physics->line.Nodes()) {
        if (!first) output << ',';
        first = false;
        output << '[' << node.positionMetres.x << ',' << node.positionMetres.y << ',' << node.speedMetresPerSecond << ']';
    }
    output << ']';
    response = output.str();
    return response.c_str();
}

const char* ff_tuning(FFPhysics* physics) {
    const auto& tuning = physics->simulation.tuning;
    std::ostringstream output;
    output << std::setprecision(9) << '{';
#define FF_VALUE(field) output << "\"" #field "\":" << tuning.field << ','
    FF_VALUE(maxForwardSpeed); FF_VALUE(wheelbase); FF_VALUE(steerFadeStart);
    FF_VALUE(maxSteerLowSpeed); FF_VALUE(maxSteerHighSpeed); FF_VALUE(rollingResistance);
    FF_VALUE(aerodynamicDrag); FF_VALUE(idleRpmNormalized); FF_VALUE(engineAcceleration);
    FF_VALUE(brakeDeceleration); FF_VALUE(brakeFullEffectSpeed); FF_VALUE(brakeLowSpeedScale);
    FF_VALUE(brakeSpeedCurveExponent);
#undef FF_VALUE
    output << "\"gearDriveScales\":[";
    for (std::size_t index = 0; index < tuning.gearDriveScales.size(); ++index) {
        if (index) output << ',';
        output << tuning.gearDriveScales[index];
    }
    output << "]}";
    response = output.str();
    return response.c_str();
}
#endif

void FFWriteState(FFSimulation& simulation, double* output) {
    const auto& v = simulation.vehicle;
    const auto& t = simulation.trial;
    const auto& c = simulation.appliedControl;
    const auto projection = simulation.Project(v.pos);
    const FFBridgeState values{v.pos.x / 17.0, v.pos.y / 17.0, v.vel.x / 17.0, v.vel.y / 17.0,
        v.heading, v.forwardSpeed / 17.0, v.lateralSpeed / 17.0, v.yawRate, v.engineRpmNormalized,
        double(v.gear), v.steerAngle, v.wheelSpin, v.elevation / 17.0, double(v.grounded),
        v.bodyPitch, v.bodyRoll, v.shiftTimer, v.shiftRejectTimer,
        t.seconds, t.lastSeconds, t.bestSeconds, double(t.running), double(t.invalid), double(t.lastValid),
        double(t.nextGate), double(t.completedLaps), t.previousStation,
        c.steer, c.throttle, c.brake, double(c.automaticShift), double(simulation.barrierContact),
        double(simulation.OnTrack()), double(simulation.PitOverspeed()), projection.station,
        projection.lane / 17.0, simulation.CurrentSurface().grip, simulation.ProgressStation(),
        simulation.lapLength, simulation.PitSpeedLimitKph()};
    std::copy(values.begin(), values.end(), output);
}

void FFReadState(FFSimulation& simulation, const double* s) {
    auto& v = simulation.vehicle;
    auto& t = simulation.trial;
    v.pos = Vec2{static_cast<float>(s[0]), static_cast<float>(s[1])} * 17.0f;
    v.vel = Vec2{static_cast<float>(s[2]), static_cast<float>(s[3])} * 17.0f;
    v.heading = s[4]; v.forwardSpeed = s[5] * 17.0; v.lateralSpeed = s[6] * 17.0;
    v.yawRate = s[7]; v.engineRpmNormalized = s[8]; v.gear = s[9]; v.steerAngle = s[10];
    v.wheelSpin = s[11]; v.elevation = s[12] * 17.0; v.grounded = s[13] != 0.0;
    v.bodyPitch = s[14]; v.bodyRoll = s[15]; v.shiftTimer = s[16]; v.shiftRejectTimer = s[17];
    t.seconds = s[18]; t.lastSeconds = s[19]; t.bestSeconds = s[20]; t.running = s[21] != 0.0;
    t.invalid = s[22] != 0.0; t.lastValid = s[23] != 0.0; t.nextGate = s[24];
    t.completedLaps = s[25]; t.previousStation = s[26];
    auto& c = simulation.appliedControl;
    c.steer = s[27]; c.throttle = s[28]; c.brake = s[29]; c.automaticShift = s[30] != 0.0;
    simulation.barrierContact = s[31] != 0.0;
}

#ifdef FF_UNREAL_BRIDGE
#if PLATFORM_LINUX || PLATFORM_MAC
#include <cerrno>
#include <cstring>
#include <cstdlib>
#include <climits>
#include <fcntl.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

FFPythonBridge::FFPythonBridge(const char* address) {
#if PLATFORM_MAC
    // The signed app receives an already-open private socket from Python.
    char* end = nullptr;
    const long descriptor = std::strtol(address, &end, 10);
    if (end == address || *end || descriptor < 3 || descriptor > INT_MAX) return;
    socket = static_cast<int>(descriptor);
    int noSigPipe = 1;
    if (::fcntl(socket, F_SETFD, FD_CLOEXEC) < 0 ||
        ::setsockopt(socket, SOL_SOCKET, SO_NOSIGPIPE, &noSigPipe, sizeof(noSigPipe)) < 0 ||
        ::send(socket, "R", 1, 0) != 1) {
        ::close(socket);
        socket = -1;
        return;
    }
#else
    sockaddr_un endpoint{};
    endpoint.sun_family = AF_UNIX;
    const auto length = std::strlen(address);
    if (length + 1 >= sizeof(endpoint.sun_path)) return;
    std::memcpy(endpoint.sun_path + 1, address, length);
    socket = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (socket < 0) return;
    if (::connect(socket, reinterpret_cast<const sockaddr*>(&endpoint),
            offsetof(sockaddr_un, sun_path) + 1 + length) < 0) {
        ::close(socket);
        socket = -1;
        return;
    }
#endif
    ::fcntl(socket, F_SETFL, O_NONBLOCK);
}

FFPythonBridge::~FFPythonBridge() { if (socket >= 0) ::close(socket); }

bool FFPythonBridge::Tick(AFormulaTrialPawn& pawn, const ArcadeVehicleControl& human, float deltaSeconds) {
    if (socket < 0) return false;
    unsigned char chunk[8192];
    for (;;) {
        const auto count = ::recv(socket, chunk, sizeof(chunk), 0);
        if (count == 0) return false;
        if (count < 0) {
            if (errno == EAGAIN || errno == EWOULDBLOCK) break;
            if (errno == EINTR) continue;
            return false;
        }
        pending.insert(pending.end(), chunk, chunk + count);
        if (pending.size() > 32768) return false;
    }
    constexpr std::size_t headerBytes = sizeof(std::uint32_t) * 8;
    if (pending.size() < headerBytes) return true;
    std::array<std::uint32_t, 8> header{};
    std::memcpy(header.data(), pending.data(), headerBytes);
    if (header[0] != FFBridgeMagic || header[1] != FFBridgeVersion || header[2] < 1 || header[2] > 16 ||
        header[3] >= header[2]) return false;
    constexpr std::size_t carBytes = 32 + sizeof(FFBridgeState);
    const auto frameBytes = headerBytes + carBytes * header[2];
    if (pending.size() < frameBytes) return true;
    if (pending.size() != frameBytes) return false;
    while (pawn.PythonCars.Num() < static_cast<int>(header[2]) - 1) {
        auto* replica = pawn.GetWorld()->SpawnActorDeferred<AFormulaTrialPawn>(
            AFormulaTrialPawn::StaticClass(), FTransform::Identity, nullptr, nullptr,
            ESpawnActorCollisionHandlingMethod::AlwaysSpawn);
        if (!replica) return false;
        replica->PythonReplica = true;
        replica->PythonSurfaceOwner = &pawn;
        replica->AutoPossessPlayer = EAutoReceiveInput::Disabled;
        replica->ChaseCamera = true;
        replica->FinishSpawning(FTransform::Identity);
        pawn.PythonCars.Add(replica);
    }
    pawn.PythonRacePositions.Reset();
    int otherIndex = 0;
    for (unsigned index = 0; index < header[2]; ++index) {
        const auto* bytes = pending.data() + headerBytes + carBytes * index;
        char name[33]{};
        std::memcpy(name, bytes, 32);
        FFBridgeState state{};
        std::memcpy(state.data(), bytes + 32, sizeof(state));
        for (double value : state) if (!std::isfinite(value)) return false;
        auto* car = index == header[3] ? &pawn : pawn.PythonCars[otherIndex++].Get();
        FFReadState(car->Simulation, state.data());
        // Human gearbox selection belongs to the input device, including while paused.
        if (car != &pawn || header[7] == 0) car->Automatic = car->Simulation.appliedControl.automaticShift;
        pawn.PythonRacePositions.Add(FVector2D(state[0] * 17.0, -state[1] * 17.0));
        if (car != &pawn) car->UpdateVisual(deltaSeconds);
        else pawn.PythonRaceLabel = FString::Printf(TEXT("%s  |  %u RACERS  |  LAP %d/%u%s"),
            UTF8_TO_TCHAR(name), header[2], FMath::Min(car->Simulation.trial.completedLaps + 1,
                static_cast<int>(header[4])), header[4], header[5] ? TEXT("  FINISHED") : TEXT(""));
    }
    pending.clear();
    const std::array<double, 7> reply{human.steer, human.throttle, human.brake,
        double(human.automaticShift), double(human.shiftUpPressed), double(human.shiftDownPressed), double(pawn.Paused)};
    pawn.PendingShifts = 0;
#if PLATFORM_MAC
    const auto sent = ::send(socket, reply.data(), sizeof(reply), 0);
#else
    const auto sent = ::send(socket, reply.data(), sizeof(reply), MSG_NOSIGNAL);
#endif
    return sent == sizeof(reply);
}
#else
FFPythonBridge::FFPythonBridge(const char*) {}
FFPythonBridge::~FFPythonBridge() = default;
bool FFPythonBridge::Tick(AFormulaTrialPawn&, const ArcadeVehicleControl&, float) { return false; }
#endif
#endif
