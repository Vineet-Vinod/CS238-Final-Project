#include "physics.hpp"
#include "FFRacingStint.hpp"

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <sstream>
#include <stdexcept>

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
