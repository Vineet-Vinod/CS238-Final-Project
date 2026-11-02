#include "FFRacingStint.hpp"

#include <cmath>
#include <iostream>
#include <vector>

int main() {
    FFRacingEvaluation first;
    first.valid = true;
    first.lapSeconds = {100.0, 84.8, 120.0};
    FFRacingEvaluation second = first;
    second.lapSeconds = {80.0, 84.8, 90.0};
    bool passed = first.Score() == second.Score() && std::abs(first.Score() - 84.8) < 0.00001;
    second.valid = false;
    second.lapSeconds[1] = 1.0;
    second.distanceMetres = 17000.0f;
    passed &= second.Score() > first.Score();
    FFSimulation simulation;
    std::vector<FFRacingTrackSample> samples;
    for (int index = 0; index < 768; ++index) {
        const auto sample = simulation.Sample(index * 5891.0f / 768);
        samples.push_back({sample.position / 17.0f, sample.tangent, 4.0f, 4.0f});
    }
    FFRacingLine line;
    passed &= line.Initialize(samples, 5891.0f);
    passed &= FFRacingLineMatchesTrack(line, simulation);
    line.Nodes()[0].track.centreMetres.x += 1.0f;
    passed &= !FFRacingLineMatchesTrack(line, simulation);
    line.Nodes()[0].track.centreMetres.x -= 1.0f;
    line.Rebuild(simulation.tuning, 17.0f);
    FFRacingStint stint;
    stint.Reset(simulation);
    const auto projection = simulation.Sample(0.01f);
    simulation.vehicle.pos += Vec2{-projection.tangent.y, projection.tangent.x} * 50.0f * 17.0f;
    passed &= !stint.Step(simulation, line, 1.0f);
    passed &= !stint.Result().valid && stint.Result().failure == "track_limits" && stint.Result().completedLaps == 0;
    const auto stoppedTime = stint.Result().simulatedSeconds;
    passed &= !stint.Step(simulation, line, 1.0f) && stint.Result().simulatedSeconds == stoppedTime;
    stint.Reset(simulation);
    passed &= stint.Result().failure.empty() && !stint.Result().valid && simulation.vehicle.forwardSpeed == 0.0f;
    std::cout << "Pushlap-only fitness, invalid stint rejection, frozen failures, deterministic reset: " << (passed ? "PASS" : "FAIL") << '\n';
    return passed ? 0 : 1;
}
