#pragma once

#include "../../../Source/FormulaForge/FFRacingStint.hpp"

struct FFPhysics {
    FFSimulation simulation;
    FFRacingLine line;
};

constexpr int FFStateFields = 40;
constexpr unsigned FFBridgeMagic = 0x46465243;
constexpr unsigned FFBridgeVersion = 1;
using FFBridgeState = std::array<double, FFStateFields>;

void FFWriteState(FFSimulation& simulation, double* output);
void FFReadState(FFSimulation& simulation, const double* input);

extern "C" {
FFPhysics* ff_open(const char* directory);
void ff_close(FFPhysics* physics);
const char* ff_error();
const char* ff_samples(FFPhysics* physics, int count);
int ff_touches(FFPhysics* physics, float x, float y, float acrossX, float acrossY);
const char* ff_line(FFPhysics* physics, const char* text, int sweeps, float distanceWeight);
const char* ff_positions(FFPhysics* physics);
float ff_surface(FFPhysics* physics, float x, float y, float tangentX, float tangentY);
const char* ff_evaluate(FFPhysics* physics, const char* text, const char* telemetry);
int ff_reset(FFPhysics* physics, float station, float lane);
int ff_step(FFPhysics* physics, const double* control);
void ff_state(FFPhysics* physics, double* output);
const char* ff_plan(FFPhysics* physics);
const char* ff_tuning(FFPhysics* physics);
}

class AFormulaTrialPawn;
class FFPythonBridge {
public:
    explicit FFPythonBridge(const char* address);
    ~FFPythonBridge();
    bool Tick(AFormulaTrialPawn& pawn, const ArcadeVehicleControl& human, float deltaSeconds);
private:
    int socket = -1;
    std::vector<unsigned char> pending;
};
