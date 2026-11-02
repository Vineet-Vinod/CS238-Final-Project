#pragma once

#include "FFRacingLine.hpp"
#include "FFSimulation.hpp"
#include "FFRacingStint.hpp"

#include <array>
#include <filesystem>
#include <iosfwd>
#include <optional>
#include <random>
#include <string>

struct FFOfflineOptions {
    std::string command = "evaluate";
    std::filesystem::path data;
    std::filesystem::path output = "build/racing/baseline";
    std::filesystem::path line;
    int evaluations = 1000000;
    int curvatureSweeps = 600;
    int nodes = 768;
    unsigned int seed = 42;
    double durationSeconds = 60.0;
    float lateralSafety = 0.82f;
    float brakingSafety = 0.65f;
    float distanceWeight = 0.0f;
    float mutationScale = 1.0f;
    std::optional<float> feedforwardOverride;
    bool centreline = false;
    bool telemetry = false;
    bool report = false;
    bool uniformGrip = false;
};

bool FFLoadRacingData(FFSimulation& simulation, const std::filesystem::path& directory);
FFRacingLine FFInitializeRacingLine(const FFSimulation& simulation, const FFOfflineOptions& options);
FFRacingEvaluation FFEvaluateRacingLine(FFSimulation& simulation, const FFRacingLine& line,
    float pace, std::ostream* telemetry = nullptr);
void FFMutateRacingLine(FFRacingLine& line, std::mt19937& random, int iteration, float scale = 1.0f);
bool FFParseOfflineOptions(int argc, char** argv, FFOfflineOptions& options);
int FFRunOfflineTrainer(const FFOfflineOptions& options);
