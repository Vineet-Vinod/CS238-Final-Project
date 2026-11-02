#include "FFOfflineTrainer.hpp"
#include <cmath>
#include <fstream>
#include <iostream>

int main() {
    FFSimulation simulation;
    FFRacingLine line;
    std::ifstream policy("Content/AI/silverstone.ffline");
    if (!FFLoadRacingData(simulation, "Content/Generated/Data") ||
        !line.Load(policy) || !FFRacingLineMatchesTrack(line, simulation)) return 1;
    line.Rebuild(simulation.tuning, 17.0f);
    const auto result = FFEvaluateRacingLine(simulation, line, 1.0f);
    const bool passed = result.valid && result.completedLaps == 3 &&
        std::abs(result.lapSeconds[1] - 81.503254252) < 0.000001;
    std::cout << "Saved qualifying policy, three clean laps, original pushlap: "
        << (passed ? "PASS" : "FAIL") << " pushlap_s=" << result.lapSeconds[1]
        << " failure=" << result.failure << '\n';
    return passed ? 0 : 1;
}
