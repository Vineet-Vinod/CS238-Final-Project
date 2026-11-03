#pragma once



struct TrackControlPoint {
    float x = 0.0f;
    float y = 0.0f;
};

enum class TrackLayoutId { Silverstone = 2 };

struct TrackElevationPoint {
    float distanceMeters = 0.0f;
    float elevationMeters = 0.0f;
};

// Signed road crossfall. Positive angles raise the driver's left edge and
// therefore provide positive camber through a right-hand corner.
struct TrackBankPoint {
    float distanceMeters = 0.0f;
    float angleDegrees = 0.0f;
};
