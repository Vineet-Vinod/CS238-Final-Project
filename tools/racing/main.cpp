#include "FFOfflineTrainer.hpp"

#include <exception>
#include <iostream>

int main(int argc, char** argv) {
    try {
        FFOfflineOptions options;
        if (!FFParseOfflineOptions(argc, argv, options)) {
            std::cerr << "Usage: offline-trainer initialize|evaluate|train [--data DIR] [--output DIR] [--line FILE]\n"
                << "  [--evaluations N] [--seconds N] [--seed N] [--nodes N] [--sweeps N]\n"
                << "  [--mutation-scale FACTOR]\n"
                << "  [--lateral-safety FACTOR] [--braking-safety FACTOR] [--feedforward FACTOR]\n"
                << "  [--distance-weight FACTOR] [--centreline] [--uniform-grip] [--telemetry] [--report]\n";
            return 1;
        }
        return FFRunOfflineTrainer(options);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
