#pragma once

#include <array>

#include "core_math.hpp"

struct ArcadeVehicleState {
    Vec2 pos{};
    Vec2 vel{};
    float heading = 0.0f;

    float steerSmoothed = 0.0f;
    float brakeHold = 0.0f;

    float steerAngle = 0.0f;
    float yawRate = 0.0f;

    float forwardSpeed = 0.0f;
    float lateralSpeed = 0.0f;
    float slipAngle = 0.0f;
    float engineLoad = 0.0f;
    int gear = 1;
    float engineRpmNormalized = 0.333f;
    float shiftTimer = 0.0f;
    float shiftRejectTimer = 0.0f;
    int queuedManualShifts = 0;
    float manualShiftBufferTimer = 0.0f;
    float engineBrakingApplied = 0.0f;
    float aerodynamicDragApplied = 0.0f;
    float rollingResistanceApplied = 0.0f;
    float tireLongitudinalUsage = 0.0f;
    float tractionUtilization = 0.0f;
    float distanceTravelled = 0.0f;
    float wheelSpin = 0.0f;

    float suspensionCompression = 0.0f;
    float suspensionVelocity = 0.0f;
    float elevation = 0.0f;
    float verticalSpeed = 0.0f;
    float airborneTime = 0.0f;
    float landingImpulse = 0.0f;
    float launchCooldown = 0.0f;
    bool grounded = true;

    float brakeLoad = 0.0f;
    float brakeSlip = 0.0f;
    float bodyPitch = 0.0f;
    float bodyPitchVelocity = 0.0f;
    float bodyRoll = 0.0f;
    float bodyRollVelocity = 0.0f;
};

struct ArcadeVehicleConfig {
    float maxForwardSpeed = 200.0f;
    float maxReverseSpeed = 42.0f;
    float engineAcceleration = 96.0f;
    float launchAccelerationBonus = 34.0f;
    float brakeDeceleration = 190.0f;
    float brakeLowSpeedScale = 1.0f;
    float brakeFullEffectSpeed = 1.0f;
    float brakeSpeedCurveExponent = 1.0f;
    float reverseAcceleration = 58.0f;
    float reverseDelay = 0.22f;
    float rollingResistance = 3.8f;
    float aerodynamicDrag = 0.00038f;
    float overspeedResponse = 4.5f;
    std::array<float, 8> gearRedlineSpeedRatios = {0.352f, 0.456f, 0.560f, 0.663f, 0.767f, 0.862f, 0.953f, 1.038f};
    std::array<float, 8> gearDriveScales = {1.08f, 1.05f, 1.03f, 1.01f, 1.00f, 0.99f, 0.98f, 0.97f};
    float idleRpmNormalized = 0.333f;
    float redlineRpm = 12000.0f;
    float automaticUpshiftRpm = 0.96f;
    float automaticDownshiftRpm = 0.50f;
    float automaticBrakingDownshiftRpm = 0.50f;
    float downshiftOverrevRpm = 1.08f;
    float manualDownshiftOverrevRpm = 1.08f;
    float shiftDuration = 0.075f;
    float shiftRejectDuration = 0.28f;
    float manualShiftBufferDuration = 0.60f;
    float engineBrakingAcceleration = 18.0f;
    float engineBrakingLowGearScale = 1.20f;
    float engineBrakingHighGearScale = 0.52f;

    float wheelbase = 38.0f;
    float wheelRadius = 8.0f;
    float maxSteerLowSpeed = 0.58f;
    float maxSteerHighSpeed = 0.25f;
    float steerFadeStart = 0.18f;
    float steerResponse = 9.5f;
    float steerReturnResponse = 13.0f;
    float yawResponseGrip = 8.5f;
    float maxYawRateLowSpeed = 2.8f;
    float maxYawRateHighSpeed = 1.50f;

    float brakeLoadResponse = 16.0f;
    float brakeReleaseResponse = 8.0f;
    float brakeOversteerMinSpeed = 32.0f;
    float brakeOversteerFullSpeed = 0.0f;
    float brakeOversteerSteerThreshold = 0.18f;
    float brakeOversteerYawGain = 1.35f;
    float brakeYawLimitScale = 1.08f;
    float brakeOversteerSlip = 0.22f;
    float brakeSlipResponse = 10.0f;
    float brakeSlipRecovery = 12.0f;
    float accelerationGripUsageScale = 1.0f;

    float lateralGripAcceleration = 310.0f;
    float lateralGripResponse = 14.0f;
    float downforceGripGain = 0.48f;
    float tireLimitedYawScale = 0.92f;
    float combinedGripExponent = 2.20f;
    float combinedGripFloor = 0.30f;
    float trailBrakeTurnInGain = 0.13f;
    float brakeSlideLateralResponse = 3.8f;

    float suspensionFrequency = 5.0f;
    float suspensionDamping = 0.90f;
    float bodyFrequency = 4.5f;
    float bodyDamping = 0.88f;
    float maxBodyPitch = 0.085f;
    float maxBrakePitch = 0.16f;
    float maxBodyRoll = 0.12f;
    float maxAirPitchUp = 0.34f;
    float maxAirPitchDown = 0.42f;
    float airPitchFrequency = 3.8f;
    float landingPitchScale = 0.0032f;
    float maxLandingPitch = 0.14f;

    float gravity = 94.0f;
    float airControlScale = 0.26f;
    float airDriveScale = 0.12f;
    float landingImpulseDecay = 32.0f;
    float landingCompressionScale = 0.032f;
    float launchCooldown = 0.55f;
};

struct ArcadeVehicleControl {
    float steer = 0.0f;
    float throttle = 0.0f;
    float brake = 0.0f;
    // Extends the forward transmission/speed ceiling without changing the
    // chassis' normalized handling, tire, or aero calculations.
    float forwardSpeedLimitExtra = 0.0f;
    bool shiftUpPressed = false;
    bool shiftDownPressed = false;
    bool automaticShift = true;
};

struct ArcadeSurface {
    float grip = 1.0f;
    float acceleration = 1.0f;
    float rollingResistance = 1.0f;
    float steering = 1.0f;
    float maxSpeed = 1.0f;
    float bumpiness = 0.0f;
    float groundElevation = 0.0f;
    float groundGrade = 0.0f;
    float launchVelocity = 0.0f;
};

void stepArcadeVehicle(ArcadeVehicleState& state,
                       const ArcadeVehicleConfig& config,
                       const ArcadeVehicleControl& control,
                       const ArcadeSurface& surface,
                       float dt);
