#include "FFRacingLine.hpp"

#include <cmath>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {
bool Check(bool condition, const char* description) {
    if (!condition) std::cerr << "FAIL: " << description << '\n';
    return condition;
}
}

int main() {
    bool passed = true;
    std::vector<FFRacingTrackSample> samples;
    constexpr int Count = 128;
    constexpr float Radius = 100.0f;
    for (int index = 0; index < Count; ++index) {
        const float angle = kTwoPi * index / Count;
        samples.push_back({fromAngle(angle) * Radius, {-std::sin(angle), std::cos(angle)}, 4.0f, 4.0f});
    }
    FFRacingLine line;
    passed &= Check(line.Initialize(samples, kTwoPi * Radius), "accept a closed circular track");
    ArcadeVehicleConfig tuning;
    line.Rebuild(tuning, 1.0f);
    float before = 0.0f;
    for (const auto& node : line.Nodes()) before += node.curvature * node.curvature;
    line.MinimizeCurvature(1600);
    line.Rebuild(tuning, 1.0f);
    float after = 0.0f;
    for (const auto& node : line.Nodes()) {
        after += node.curvature * node.curvature;
        passed &= Check(node.offsetMetres >= -4.0f && node.offsetMetres <= 4.0f, "optimizer stays within track boundaries");
        passed &= Check(std::isfinite(node.speedMetresPerSecond) && node.speedMetresPerSecond > 0.0f, "finite positive speed profile");
    }
    passed &= Check(after < before * 0.99f, "minimum-curvature search improves a known geometric objective");
    passed &= Check(length(line.Position(-1.0f) - line.Position(line.LapLength() - 1.0f)) < 0.001f, "closed path wraps across start");
    std::ostringstream saved;
    passed &= Check(line.Save(saved), "save a line");
    FFRacingLine loaded;
    std::istringstream input(saved.str());
    passed &= Check(loaded.Load(input), "load a saved line");
    loaded.Rebuild(tuning, 1.0f);
    std::ostringstream roundTrip;
    loaded.Save(roundTrip);
    passed &= Check(saved.str() == roundTrip.str(), "model round trip preserves all float parameters");
    for (const auto& bad : {std::string("FFRACING 1 999999999 100\n"), saved.str() + "trailing garbage",
             saved.str().substr(0, saved.str().size() / 2), std::string("FFRACING 4 128 100\n")}) {
        std::istringstream invalid(bad);
        passed &= Check(!loaded.Load(invalid), "reject malformed and incompatible model files");
        std::ostringstream unchanged;
        loaded.Save(unchanged);
        passed &= Check(unchanged.str() == saved.str(), "failed loads preserve the previous model");
    }
    ArcadeVehicleState vehicle;
    vehicle.pos = line.Position(0.0f);
    vehicle.heading = kPi * 0.5f;
    vehicle.forwardSpeed = 50.0f;
    vehicle.vel = {0.0f, 50.0f};
    const auto control = line.Control(vehicle, tuning, 0.0f, 1.0f);
    passed &= Check(std::isfinite(control.steer) && std::abs(control.steer) <= 1.0f &&
        control.throttle >= 0.0f && control.throttle <= 1.0f && control.brake >= 0.0f && control.brake <= 1.0f,
        "driver emits bounded ordinary controls");
    passed &= Check(control.forwardSpeedLimitExtra == 0.0f && !control.drift && !control.shiftUpPressed && !control.shiftDownPressed,
        "driver cannot add speed, drift boost or mutate transmission state");
    passed &= Check(vehicle.forwardSpeed == 50.0f && vehicle.vel.y == 50.0f && vehicle.heading == kPi * 0.5f,
        "requesting controls does not alter vehicle state");
    std::cout << "Racing line geometry, closed loop, model validation, bounded controls: " << (passed ? "PASS" : "FAIL") << '\n';
    return passed ? 0 : 1;
}
