#include "FFSimulation.hpp"
#include <iostream>

int main() {
    const bool passed = FFSimulation::Audit();
    std::cout << "Silverstone physics, timing, barriers and handling: " << (passed ? "PASS" : "FAIL") << '\n';
    return passed ? 0 : 1;
}
