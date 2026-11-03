#pragma once

#include "FFRacingStint.hpp"

struct FFPhysics {
    FFSimulation simulation;
    FFRacingLine line;
};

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
}
