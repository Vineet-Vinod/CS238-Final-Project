#include "FFOfflineTrainer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <span>
#include <stdexcept>
#include <string_view>
#include <sys/resource.h>
#include <vector>

namespace {
constexpr float Units = 17.0f;
constexpr float LapLength = 5891.0f;
volatile std::sig_atomic_t StopRequested = 0;

void RequestStop(int) {
    StopRequested = 1;
}

std::vector<std::uint8_t> ReadBytes(const std::filesystem::path& path, std::size_t maximumBytes) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    const auto count = input.tellg();
    if (!input || count <= 0 || count > static_cast<std::streamoff>(maximumBytes)) {
        throw std::runtime_error("Missing or oversized simulation data: " + path.string());
    }
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(count));
    input.seekg(0);
    if (!input.read(reinterpret_cast<char*>(bytes.data()), count)) {
        throw std::runtime_error("Could not read simulation data: " + path.string());
    }
    return bytes;
}

void SaveLine(const FFRacingLine& line, const std::filesystem::path& path) {
    const auto temporary = std::filesystem::path(path.string() + ".tmp");
    {
        std::ofstream output(temporary);
        if (!line.Save(output) || !output.flush()) throw std::runtime_error("Could not save racing line");
    }
    std::filesystem::rename(temporary, path);
}

void SaveResult(const FFRacingEvaluation& result, const std::filesystem::path& path) {
    const auto temporary = std::filesystem::path(path.string() + ".tmp");
    {
        std::ofstream output(temporary);
        output << std::setprecision(12)
            << "{\n  \"valid\": " << (result.valid ? "true" : "false")
            << ",\n  \"outlap_seconds\": " << result.lapSeconds[0]
            << ",\n  \"pushlap_seconds\": " << result.lapSeconds[1]
            << ",\n  \"inlap_seconds\": " << result.lapSeconds[2]
            << ",\n  \"reference_seconds\": 84.8"
            << ",\n  \"pushlap_delta_seconds\": " << (result.valid ? result.lapSeconds[1] - 84.8 : 0.0)
            << ",\n  \"simulated_seconds\": " << result.simulatedSeconds
            << ",\n  \"distance_metres\": " << result.distanceMetres
            << ",\n  \"completed_laps\": " << result.completedLaps
            << ",\n  \"maximum_tracking_error_metres\": " << result.maximumTrackingError
            << ",\n  \"failure_station_metres\": " << result.failureStation
            << ",\n  \"failure\": \"" << result.failure << "\"\n}\n";
        if (!output.flush()) throw std::runtime_error("Could not save evaluation result");
    }
    std::filesystem::rename(temporary, path);
}

void SaveRun(const FFOfflineOptions& options, const std::filesystem::path& path,
    int completedEvaluations, double elapsedSeconds) {
    struct rusage usage {};
    getrusage(RUSAGE_SELF, &usage);
    const auto temporary = std::filesystem::path(path.string() + ".tmp");
    std::ofstream output(temporary);
    output << std::setprecision(12)
        << "{\n  \"track\": \"silverstone\",\n  \"method\": " << std::quoted("hillclimb")
        << ",\n  \"seed\": " << options.seed
        << ",\n  \"mutation_scale\": " << options.mutationScale
        << ",\n  \"evaluations\": " << completedEvaluations
        << ",\n  \"wall_seconds\": " << elapsedSeconds
        << ",\n  \"peak_resident_kib\": " << usage.ru_maxrss
        << ",\n  \"physics_hz\": 120,\n  \"fitness_lap\": \"pushlap\",\n  \"required_clean_laps\": 3"
        << ",\n  \"data_directory\": " << std::quoted(options.data.string())
        << ",\n  \"initial_line\": " << std::quoted(options.line.string()) << "\n}\n";
    if (!output.flush()) throw std::runtime_error("Could not save run metadata");
    output.close();
    std::filesystem::rename(temporary, path);
}

void SaveReport(const FFOfflineOptions& options, const FFRacingEvaluation& result) {
    const auto readText = [](const std::filesystem::path& path, std::streamoff maximumBytes) {
        std::ifstream input(path, std::ios::binary | std::ios::ate);
        if (!input || input.tellg() > maximumBytes) throw std::runtime_error("Missing or oversized report input: " + path.string());
        input.seekg(0);
        return std::string(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
    };
    std::string document = readText("tools/racing/report.html", 1000000);
    const auto replace = [&document](const std::string& marker, const std::string& value) {
        const auto position = document.find(marker);
        if (position == std::string::npos) throw std::runtime_error("Missing report template marker: " + marker);
        document.replace(position, marker.size(), value);
    };
    const auto lapTime = [](double seconds) {
        const auto milliseconds = static_cast<long long>(std::llround(seconds * 1000.0));
        std::ostringstream output;
        output << milliseconds / 60000 << ':' << std::setfill('0') << std::setw(2) << milliseconds / 1000 % 60
            << '.' << std::setw(3) << milliseconds % 1000;
        return output.str();
    };
    replace("{{STATUS}}", result.valid ? "Three clean laps" : "Rejected stint");
    replace("{{PUSHLAP}}", result.valid ? lapTime(result.lapSeconds[1]) : "Invalid");
    replace("{{OUTLAP}}", result.completedLaps >= 1 ? lapTime(result.lapSeconds[0]) : "Not completed");
    replace("{{INLAP}}", result.completedLaps >= 3 ? lapTime(result.lapSeconds[2]) : "Not completed");
    std::ostringstream delta;
    delta << std::showpos << std::fixed << std::setprecision(3) << result.lapSeconds[1] - 84.8 << " s";
    replace("{{DELTA}}", result.valid ? delta.str() : "Unavailable");
    replace("{{RESULT}}", readText(options.output / "best.json", 20000));
    replace("{{MODEL}}", readText(options.output / "best.ffline", 2000000));
    replace("{{TELEMETRY}}", readText(options.output / "telemetry.csv", 10000000));
    std::ofstream output(options.output / "report.html");
    output << document;
    if (!output.flush()) throw std::runtime_error("Could not write telemetry report");
}

float TrackEdge(const FFSimulation& simulation, const FFTrackProjection& sample, float side) {
    const Vec2 across{-sample.tangent.y, sample.tangent.x};
    float inside = 0.0f;
    float outside = 0.0f;
    for (float lane = 0.25f; lane <= 25.0f; lane += 0.25f) {
        if (!simulation.trackLimits.Touches(sample.position / Units + across * (lane * side), across, 0.001f)) {
            outside = lane;
            break;
        }
        inside = lane;
    }
    if (outside <= 0.0f) outside = inside;
    for (int iteration = 0; iteration < 10; ++iteration) {
        const float middle = (inside + outside) * 0.5f;
        if (simulation.trackLimits.Touches(sample.position / Units + across * (middle * side), across, 0.001f)) inside = middle;
        else outside = middle;
    }
    return std::max(0.0f, inside - 1.3f);
}
}

bool FFLoadRacingData(FFSimulation& simulation, const std::filesystem::path& directory) {
    return simulation.trackLimits.Load(ReadBytes(directory / "track_limits.bin", 3000000)) &&
        simulation.LoadPitLane(ReadBytes(directory / "pit_lane.bin", 400000)) &&
        simulation.LoadPitBarriers(ReadBytes(directory / "pit_barriers.bin", 300000)) &&
        simulation.LoadNationalSurface(ReadBytes(directory / "national_surface.bin", 20000000));
}

FFRacingLine FFInitializeRacingLine(const FFSimulation& simulation, const FFOfflineOptions& options) {
    std::vector<FFRacingTrackSample> samples;
    samples.reserve(options.nodes);
    for (int index = 0; index < options.nodes; ++index) {
        const auto sample = simulation.Sample(index * LapLength / options.nodes);
        samples.push_back({sample.position / Units, sample.tangent,
            TrackEdge(simulation, sample, 1.0f), TrackEdge(simulation, sample, -1.0f)});
    }
    FFRacingLine line;
    if (!line.Initialize(samples, LapLength)) throw std::runtime_error("Could not initialize track geometry");
    line.controller.lateralSafety = options.lateralSafety;
    line.controller.brakingSafety = options.brakingSafety;
    if (!options.centreline) line.MinimizeCurvature(options.curvatureSweeps, options.distanceWeight);
    line.Rebuild(simulation.tuning, Units);
    if (!options.uniformGrip) {
        FFSimulation probe = simulation;
        for (auto& node : line.Nodes()) {
            probe.vehicle.pos = node.positionMetres * Units;
            probe.vehicle.vel = node.track.tangent * (simulation.tuning.maxForwardSpeed + 30.0f * Units / 3.6f);
            node.surfaceGrip = probe.CurrentSurface().grip;
        }
    }
    line.Rebuild(simulation.tuning, Units);
    return line;
}

FFRacingEvaluation FFEvaluateRacingLine(FFSimulation& simulation, const FFRacingLine& line,
    float pace, std::ostream* telemetry) {
    FFRacingStint stint;
    stint.Reset(simulation);
    if (telemetry) FFRacingStint::WriteTelemetryHeader(*telemetry);
    while (!StopRequested && stint.Step(simulation, line, pace, telemetry)) {
    }
    FFRacingEvaluation result = stint.Result();
    if (StopRequested && !result.valid && result.failure.empty()) result.failure = "interrupted";
    return result;
}

void FFMutateRacingLine(FFRacingLine& line, std::mt19937& random, int iteration, float scale) {
    std::normal_distribution<float> normal(0.0f, scale);
    std::uniform_int_distribution<int> kind(0, 9);
    std::uniform_int_distribution<std::size_t> pick(0, line.Nodes().size() - 1);
    const int mutation = kind(random);
    if (mutation == 0) {
        line.controller.lookaheadSeconds = std::clamp(line.controller.lookaheadSeconds + normal(random) * 0.025f, 0.08f, 0.7f);
        line.controller.lookaheadMetres = std::clamp(line.controller.lookaheadMetres + normal(random) * 0.5f, 2.0f, 18.0f);
    } else if (mutation == 1) {
        line.controller.predictionSeconds = std::clamp(line.controller.predictionSeconds + normal(random) * 0.01f, 0.0f, 0.2f);
        line.controller.brakingSafety = std::clamp(line.controller.brakingSafety + normal(random) * 0.025f, 0.3f, 1.0f);
        line.controller.accelerationFeedforward = std::clamp(line.controller.accelerationFeedforward + normal(random) * 0.1f, 0.0f, 1.0f);
    } else if (mutation == 2) {
        line.controller.lateralSafety = std::clamp(line.controller.lateralSafety + normal(random) * 0.025f, 0.45f, 1.6f);
        line.controller.speedGain = std::clamp(line.controller.speedGain + normal(random) * 0.2f, 0.5f, 6.0f);
    } else {
        const auto centre = pick(random);
        const int radius = (iteration % 3 == 0 ? 64 : iteration % 3 == 1 ? 24 : 8);
        const float delta = normal(random) * (mutation < 7 ? 0.055f : 0.4f);
        for (int offset = -radius; offset <= radius; ++offset) {
            const auto index = (centre + line.Nodes().size() + offset) % line.Nodes().size();
            auto& node = line.Nodes()[index];
            const float weight = 0.5f + 0.5f * std::cos(kPi * offset / radius);
            if (mutation < 7) node.speedScale = std::clamp(node.speedScale + delta * weight, 0.35f, 2.0f);
            else node.offsetMetres = std::clamp(node.offsetMetres + delta * weight, -node.track.rightMetres, node.track.leftMetres);
        }
    }
}

bool FFParseOfflineOptions(int argc, char** argv, FFOfflineOptions& options) {
    if (argc < 2) return false;
    options.command = argv[1];
    if (options.command != "initialize" && options.command != "evaluate" && options.command != "train") return false;
    for (int index = 2; index < argc; ++index) {
        const std::string_view argument = argv[index];
        if (argument == "--centreline") options.centreline = true;
        else if (argument == "--telemetry") options.telemetry = true;
        else if (argument == "--report") {
            options.report = true;
            options.telemetry = true;
        }
        else if (argument == "--uniform-grip") options.uniformGrip = true;
        else {
            if (++index >= argc) return false;
            const std::string value = argv[index];
            std::size_t consumed = 0;
            if (argument == "--data") options.data = value;
            else if (argument == "--output") options.output = value;
            else if (argument == "--line") options.line = value;
            else if (argument == "--evaluations") options.evaluations = std::stoi(value, &consumed);
            else if (argument == "--sweeps") options.curvatureSweeps = std::stoi(value, &consumed);
            else if (argument == "--nodes") options.nodes = std::stoi(value, &consumed);
            else if (argument == "--seed") options.seed = static_cast<unsigned int>(std::stoul(value, &consumed));
            else if (argument == "--seconds") options.durationSeconds = std::stod(value, &consumed);
            else if (argument == "--lateral-safety") options.lateralSafety = std::stof(value, &consumed);
            else if (argument == "--braking-safety") options.brakingSafety = std::stof(value, &consumed);
            else if (argument == "--distance-weight") options.distanceWeight = std::stof(value, &consumed);
            else if (argument == "--mutation-scale") options.mutationScale = std::stof(value, &consumed);
            else if (argument == "--feedforward") options.feedforwardOverride = std::stof(value, &consumed);
            else return false;
            if (consumed != 0 && consumed != value.size()) return false;
        }
    }
    if (options.data.empty()) {
        options.data = "Content/Generated/Data";
    }
    return !options.data.empty() && (!options.report || options.command == "evaluate") &&
        options.evaluations > 0 && options.evaluations <= 1000000 &&
        options.nodes >= 64 && options.nodes <= 4096 && options.curvatureSweeps >= 0 && options.curvatureSweeps <= 20000 &&
        std::isfinite(options.durationSeconds) && options.durationSeconds > 0.0 && options.durationSeconds <= 43200.0 &&
        std::isfinite(options.lateralSafety) && options.lateralSafety >= 0.2f && options.lateralSafety <= 2.0f &&
        std::isfinite(options.brakingSafety) && options.brakingSafety >= 0.1f && options.brakingSafety <= 1.0f &&
        std::isfinite(options.distanceWeight) && options.distanceWeight >= 0.0f && options.distanceWeight <= 0.01f &&
        std::isfinite(options.mutationScale) && options.mutationScale >= 0.05f && options.mutationScale <= 2.0f &&
        (!options.feedforwardOverride || (std::isfinite(*options.feedforwardOverride) &&
            *options.feedforwardOverride >= 0.0f && *options.feedforwardOverride <= 1.0f));
}

int FFRunOfflineTrainer(const FFOfflineOptions& options) {
    std::signal(SIGINT, RequestStop);
    std::signal(SIGTERM, RequestStop);
    const auto started = std::chrono::steady_clock::now();
    if (std::filesystem::exists(options.output / "initial.ffline")) {
        throw std::runtime_error("Output already contains a run; choose a new --output directory to preserve its checkpoints");
    }
    std::filesystem::create_directories(options.output);
    std::cout << "data=" << options.data.string() << " method=" << "hillclimb" << " seed=" << options.seed
        << " evaluations=" << options.evaluations << " seconds=" << options.durationSeconds << std::endl;
    FFSimulation simulation;
    if (!FFLoadRacingData(simulation, options.data)) throw std::runtime_error("Invalid simulation data");
    FFRacingLine best;
    if (options.line.empty()) best = FFInitializeRacingLine(simulation, options);
    else {
        std::ifstream input(options.line);
        if (!best.Load(input) || !FFRacingLineMatchesTrack(best, simulation)) {
            throw std::runtime_error("Invalid racing line or different track geometry");
        }
        best.Rebuild(simulation.tuning, Units);
    }
    if (options.feedforwardOverride) best.controller.accelerationFeedforward = *options.feedforwardOverride;
    best.Rebuild(simulation.tuning, Units);
    SaveLine(best, options.output / "initial.ffline");
    if (options.command == "initialize") return 0;
    std::ofstream history(options.output / "history.csv");
    history << "evaluation,wall_seconds,valid,pushlap_seconds,distance_metres,failure_station,failure,score,best_score\n";
    FFRacingEvaluation bestResult;
    double bestScore = std::numeric_limits<double>::infinity();
    std::mt19937 random(options.seed);
    const int maximum = options.command == "train" ? options.evaluations : 1;
    int completedEvaluations = 0;
    for (int iteration = 0; iteration < maximum && !StopRequested; ++iteration) {
        FFRacingLine candidate = best;
        if (iteration > 0) FFMutateRacingLine(candidate, random, iteration, options.mutationScale);
        candidate.Rebuild(simulation.tuning, Units);
        std::ofstream telemetry;
        if (options.telemetry && options.command == "evaluate") telemetry.open(options.output / "telemetry.csv");
        const auto result = FFEvaluateRacingLine(simulation, candidate, 1.0f, telemetry.is_open() ? &telemetry : nullptr);
        if (telemetry.is_open()) telemetry.close();
        const double score = result.Score();
        if (score < bestScore && result.failure != "interrupted") {
            best = candidate;
            bestResult = result;
            bestScore = score;
            SaveLine(best, options.output / "best.ffline");
            SaveResult(bestResult, options.output / "best.json");
        }
        if (options.report && result.failure != "interrupted") SaveReport(options, result);
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        completedEvaluations = iteration + 1;
        SaveRun(options, options.output / "run.json", completedEvaluations, elapsed);
        history << std::setprecision(12) << iteration << ',' << elapsed << ',' << result.valid << ',' << result.lapSeconds[1] << ','
            << result.distanceMetres << ',' << result.failureStation << ',' << result.failure << ',' << score << ',' << bestScore << '\n';
        history.flush();
        std::cout << std::fixed << std::setprecision(3) << "evaluation=" << iteration << " wall_s=" << elapsed
            << " valid=" << result.valid << " push_s=" << result.lapSeconds[1] << " distance_m=" << result.distanceMetres
            << " failure=" << result.failure << " best=" << bestScore << std::endl;
        if (elapsed >= options.durationSeconds) break;
    }
    SaveRun(options, options.output / "run.json", completedEvaluations,
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
    return bestResult.valid ? 0 : StopRequested ? 130 : 2;
}
