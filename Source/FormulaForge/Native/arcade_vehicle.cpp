#include "arcade_vehicle.hpp"

#include <array>
#include <algorithm>
#include <cmath>

namespace {

constexpr float kInternalStep = 1.0f / 120.0f;

float expApproach(float current, float target, float response, float dt) {
    if (response <= 0.0f) {
        return current;
    }
    return target + (current - target) * std::exp(-response * dt);
}

float signedUnit(float value) {
    return value < 0.0f ? -1.0f : 1.0f;
}

float safeRatio(float numerator, float denominator) {
    return denominator > 0.0001f ? numerator / denominator : 0.0f;
}

float speedSteerFactor(float normalizedSpeed, float fadeStart) {
    const float span = std::max(0.001f, 1.0f - fadeStart);
    return smoothstep((normalizedSpeed - fadeStart) / span);
}

float serviceBrakeScale(const ArcadeVehicleConfig& config, float absForwardSpeed) {
    const float normalizedBrakeSpeed = safeRatio(absForwardSpeed, config.maxForwardSpeed);
    const float fullEffectSpeed = std::max(0.01f, config.brakeFullEffectSpeed);
    const float brakeSpeedRatio = std::clamp(normalizedBrakeSpeed / fullEffectSpeed, 0.0f, 1.0f);
    const float aeroBrakeBlend = std::pow(smoothstep(brakeSpeedRatio),
                                          std::max(0.01f, config.brakeSpeedCurveExponent));
    return lerp(std::clamp(config.brakeLowSpeedScale, 0.0f, 1.0f), 1.0f, aeroBrakeBlend);
}

float combinedGripScale(const ArcadeVehicleConfig& config, float longitudinalUsage) {
    const float gripPower = std::max(1.1f, config.combinedGripExponent);
    const float gripRemaining = std::max(0.0f, 1.0f - std::pow(std::clamp(longitudinalUsage, 0.0f, 1.0f), gripPower));
    return std::max(config.combinedGripFloor, std::pow(gripRemaining, 1.0f / gripPower));
}

void springStep(float& value, float& velocity, float target, float frequency, float damping, float dt) {
    if (frequency <= 0.0f) {
        value = target;
        velocity = 0.0f;
        return;
    }
    const float omega = kTwoPi * frequency;
    const float acceleration = (target - value) * omega * omega - 2.0f * damping * omega * velocity;
    velocity += acceleration * dt;
    value += velocity * dt;
}

void stepSingle(ArcadeVehicleState& state,
                                  const ArcadeVehicleConfig& config,
                                  const ArcadeVehicleControl& rawControl,
                                  const ArcadeSurface& rawSurface,
                                  float dt) {
    ArcadeVehicleControl control = rawControl;
    control.steer = std::clamp(control.steer, -1.0f, 1.0f);
    control.throttle = std::clamp(control.throttle, 0.0f, 1.0f);
    control.brake = std::clamp(control.brake, 0.0f, 1.0f);
    control.forwardSpeedLimitExtra =
        std::max(0.0f, control.forwardSpeedLimitExtra);

    ArcadeSurface surface = rawSurface;
    surface.grip = std::max(0.0f, surface.grip);
    surface.acceleration = std::max(0.0f, surface.acceleration);
    surface.rollingResistance = std::max(0.0f, surface.rollingResistance);
    surface.steering = std::max(0.0f, surface.steering);
    surface.maxSpeed = std::max(0.1f, surface.maxSpeed);
    surface.bumpiness = std::max(0.0f, surface.bumpiness);
    if (!std::isfinite(surface.groundElevation)) {
        surface.groundElevation = state.elevation;
    }
    if (!std::isfinite(surface.groundGrade)) {
        surface.groundGrade = 0.0f;
    }
    surface.launchVelocity = std::max(0.0f, surface.launchVelocity);

    state.launchCooldown = std::max(0.0f, state.launchCooldown - dt);
    state.shiftTimer = std::max(0.0f, state.shiftTimer - dt);
    state.shiftRejectTimer = std::max(0.0f, state.shiftRejectTimer - dt);
    state.manualShiftBufferTimer = std::max(0.0f, state.manualShiftBufferTimer - dt);
    if (state.manualShiftBufferTimer <= 0.0f) {
        state.queuedManualShifts = 0;
    }
    state.landingImpulse = std::max(0.0f, state.landingImpulse - config.landingImpulseDecay * dt);

    Vec2 forward = fromAngle(state.heading);
    Vec2 left{-forward.y, forward.x};
    float forwardSpeed = dot(state.vel, forward);
    float lateralSpeed = dot(state.vel, left);
    const float absForwardSpeed = std::abs(forwardSpeed);
    const float normalizedSpeed = std::clamp(safeRatio(absForwardSpeed, config.maxForwardSpeed), 0.0f, 1.5f);
    const float effectiveForwardSpeedLimit =
        config.maxForwardSpeed +
        control.forwardSpeedLimitExtra;
    state.gear = std::clamp(state.gear, 1, static_cast<int>(config.gearRedlineSpeedRatios.size()));
    const auto rpmForGear = [&](int gear) {
        const float redlineSpeed = effectiveForwardSpeedLimit *
                                   config.gearRedlineSpeedRatios[static_cast<size_t>(gear - 1)];
        return std::max(config.idleRpmNormalized, safeRatio(absForwardSpeed, redlineSpeed));
    };
    float gearboxRpm = rpmForGear(state.gear);
    int requestedGear = state.gear;
    if (!control.automaticShift && control.shiftUpPressed != control.shiftDownPressed) {
        const int shiftRequest = control.shiftUpPressed ? 1 : -1;
        state.queuedManualShifts = state.queuedManualShifts * shiftRequest < 0
                                       ? shiftRequest
                                       : std::clamp(state.queuedManualShifts + shiftRequest, -7, 7);
        state.manualShiftBufferTimer = config.manualShiftBufferDuration;
    }
    if (control.automaticShift) {
        state.queuedManualShifts = 0;
        state.manualShiftBufferTimer = 0.0f;
    }
    if (state.gear <= 1 && state.queuedManualShifts < 0) {
        state.queuedManualShifts = 0;
        state.manualShiftBufferTimer = 0.0f;
    } else if (state.gear >= static_cast<int>(config.gearRedlineSpeedRatios.size()) &&
               state.queuedManualShifts > 0) {
        state.queuedManualShifts = 0;
        state.manualShiftBufferTimer = 0.0f;
    }
    if (state.shiftTimer <= 0.0f && !control.automaticShift && state.queuedManualShifts != 0) {
        requestedGear += state.queuedManualShifts > 0 ? 1 : -1;
    } else if (state.shiftTimer <= 0.0f && control.automaticShift) {
        const float automaticDownshiftRpm = lerp(config.automaticDownshiftRpm,
                                                 config.automaticBrakingDownshiftRpm,
                                                 smoothstep(control.brake));
        if (gearboxRpm >= config.automaticUpshiftRpm) {
            ++requestedGear;
        } else if (gearboxRpm <= automaticDownshiftRpm) {
            --requestedGear;
        }
    }
    requestedGear = std::clamp(requestedGear, 1, static_cast<int>(config.gearRedlineSpeedRatios.size()));
    if (requestedGear != state.gear) {
        const float requestedRpm = rpmForGear(requestedGear);
        const float downshiftLimit = control.automaticShift
                                         ? config.downshiftOverrevRpm
                                         : config.manualDownshiftOverrevRpm;
        if (requestedGear < state.gear && requestedRpm > downshiftLimit) {
            state.shiftRejectTimer = config.shiftRejectDuration;
        } else {
            state.gear = requestedGear;
            state.shiftTimer = config.shiftDuration;
            gearboxRpm = requestedRpm;
            if (!control.automaticShift && state.queuedManualShifts != 0) {
                state.queuedManualShifts += state.queuedManualShifts > 0 ? -1 : 1;
                if (state.queuedManualShifts == 0) {
                    state.manualShiftBufferTimer = 0.0f;
                }
            }
        }
    }
    state.engineRpmNormalized = std::clamp(gearboxRpm, config.idleRpmNormalized, 1.25f);
    const float previousBrakeLoad = state.brakeLoad;
    const float brakeResponse = control.brake > state.brakeLoad ? config.brakeLoadResponse : config.brakeReleaseResponse;
    state.brakeLoad = expApproach(state.brakeLoad, control.brake, brakeResponse, dt);
    const float brakeReleaseRate = std::max(0.0f, previousBrakeLoad - state.brakeLoad) / std::max(dt, 0.0001f);

    const float steerResponse = std::abs(control.steer) > std::abs(state.steerSmoothed) ? config.steerResponse : config.steerReturnResponse;
    state.steerSmoothed = expApproach(state.steerSmoothed, control.steer, steerResponse, dt);
    const float steerFade = speedSteerFactor(normalizedSpeed, config.steerFadeStart);
    const float maxSteer = lerp(config.maxSteerLowSpeed, config.maxSteerHighSpeed, steerFade) * surface.steering;
    state.steerAngle = state.steerSmoothed * maxSteer;

    const float yawLimit = lerp(config.maxYawRateLowSpeed, config.maxYawRateHighSpeed, std::clamp(normalizedSpeed, 0.0f, 1.0f));
    const float kinematicYaw = config.wheelbase > 0.001f ? forwardSpeed / config.wheelbase * std::tan(state.steerAngle) : 0.0f;
    float targetYawRate = std::clamp(kinematicYaw, -yawLimit, yawLimit);
    float yawResponse = config.yawResponseGrip;
    float targetSlip = 0.0f;
    float lateralResponse = config.lateralGripResponse;
    const float downforceSpeed = std::clamp(normalizedSpeed, 0.0f, 1.25f);
    const float downforceGrip = 1.0f + config.downforceGripGain * downforceSpeed * downforceSpeed;
    float lateralAccelerationLimit = config.lateralGripAcceleration * surface.grip * downforceGrip;
    const float estimatedBrakeUsage = control.brake * serviceBrakeScale(config, absForwardSpeed);
    const float estimatedDriveUsage = control.throttle * config.engineAcceleration * config.accelerationGripUsageScale /
                                      std::max(1.0f, config.brakeDeceleration);
    const float estimatedEngineBrakeUsage = control.throttle < 0.08f
                                                ? config.engineBrakingAcceleration /
                                                      std::max(1.0f, config.brakeDeceleration)
                                                : 0.0f;
    const float estimatedLongitudinalUsage = std::clamp(
        std::abs(estimatedDriveUsage - estimatedBrakeUsage - estimatedEngineBrakeUsage), 0.0f, 1.0f);
    const float availableGripScale = combinedGripScale(config, estimatedLongitudinalUsage);
    lateralAccelerationLimit *= availableGripScale;

    const float brakeFullSpeed = config.brakeOversteerFullSpeed > config.brakeOversteerMinSpeed
                                     ? config.brakeOversteerFullSpeed
                                     : config.maxForwardSpeed;
    const float brakeSpeed = smoothstep((absForwardSpeed - config.brakeOversteerMinSpeed) /
                                        std::max(1.0f, brakeFullSpeed - config.brakeOversteerMinSpeed));
    const float brakeSteer = smoothstep((std::abs(state.steerSmoothed) - config.brakeOversteerSteerThreshold) /
                                        std::max(0.01f, 1.0f - config.brakeOversteerSteerThreshold));
    const float liveBrakeLoad = state.brakeLoad;
    const float brakeOversteer = state.grounded ? liveBrakeLoad * brakeSpeed * brakeSteer : 0.0f;
    const float signedBrakeSlip = -state.steerSmoothed * config.brakeOversteerSlip * brakeOversteer;
    const float brakeSlipResponse = std::abs(signedBrakeSlip) > std::abs(state.brakeSlip)
                                        ? config.brakeSlipResponse
                                        : config.brakeSlipRecovery;
    state.brakeSlip = expApproach(state.brakeSlip, signedBrakeSlip, brakeSlipResponse, dt);

    const float brakeSlide = std::clamp(std::abs(state.brakeSlip) / std::max(0.01f, config.brakeOversteerSlip), 0.0f, 1.0f);
    const float brakeSlideDirection = state.brakeSlip < 0.0f ? 1.0f : -1.0f;
    targetSlip = state.brakeSlip;
    if (liveBrakeLoad > 0.0f) {
        targetYawRate += brakeSlideDirection * config.brakeOversteerYawGain * brakeSlide * brakeSpeed;
    }
    targetYawRate = std::clamp(targetYawRate, -yawLimit * config.brakeYawLimitScale,
                               yawLimit * config.brakeYawLimitScale);
    lateralResponse = lerp(config.lateralGripResponse, config.brakeSlideLateralResponse, brakeSlide * 0.86f);

    if (state.grounded) {
        const float partialBrakeWindow = 4.0f * state.brakeLoad * (1.0f - state.brakeLoad);
        const float releaseSupport = smoothstep(brakeReleaseRate / 3.0f);
        const float trailBrakeSupport = std::max(partialBrakeWindow * 0.65f, releaseSupport);
        targetYawRate *= 1.0f + config.trailBrakeTurnInGain * trailBrakeSupport * brakeSteer;
        const float tireYawLimit = lateralAccelerationLimit * config.tireLimitedYawScale /
                                   std::max(12.0f, absForwardSpeed) *
                                   (1.0f + config.trailBrakeTurnInGain * trailBrakeSupport);
        targetYawRate = std::clamp(targetYawRate, -tireYawLimit, tireYawLimit);
    }

    if (!state.grounded) {
        targetYawRate *= config.airControlScale;
        yawResponse = std::min(yawResponse, 4.0f);
        targetSlip = state.slipAngle;
        lateralResponse = 0.0f;
        lateralAccelerationLimit = 0.0f;
    }

    state.yawRate = expApproach(state.yawRate, targetYawRate, yawResponse, dt);
    state.heading = wrapAngle(state.heading + state.yawRate * dt);

    float longitudinalAcceleration = 0.0f;
    float driveAcceleration = 0.0f;
    state.engineBrakingApplied = 0.0f;
    if (control.brake > 0.5f && std::abs(forwardSpeed) <= 3.0f) {
        state.brakeHold = std::min(state.brakeHold + dt, 1.0f);
    } else if (control.brake <= 0.5f || std::abs(forwardSpeed) >= 6.0f) {
        state.brakeHold = 0.0f;
    }

    const float rpmRise = smoothstep((state.engineRpmNormalized - config.idleRpmNormalized) /
                                     std::max(0.01f, 0.72f - config.idleRpmNormalized));
    const float rpmFall = smoothstep((state.engineRpmNormalized - 0.84f) / 0.22f);
    const float torqueCurve = lerp(0.72f, 0.98f, rpmRise) * lerp(1.0f, 0.78f, rpmFall);
    const float launchCurve = 1.0f - smoothstep(normalizedSpeed / 0.34f);
    const float gearDriveScale = config.gearDriveScales[static_cast<size_t>(state.gear - 1)];
    const bool shiftCut = state.shiftTimer > 0.0f;
    if (control.throttle > 0.0f) {
        if (forwardSpeed < -2.0f) {
            driveAcceleration += control.throttle * config.brakeDeceleration;
        } else if (!shiftCut && state.engineRpmNormalized < 1.025f) {
            driveAcceleration += control.throttle *
                                 (config.engineAcceleration * torqueCurve * gearDriveScale +
                                  config.launchAccelerationBonus * launchCurve) * surface.acceleration;
        }
    }

    if (control.brake > 0.0f) {
        if (forwardSpeed > 2.0f) {
            const float brakingScale = serviceBrakeScale(config, absForwardSpeed);
            driveAcceleration -= control.brake * config.brakeDeceleration * brakingScale;
        } else if (forwardSpeed < -2.0f || state.brakeHold >= config.reverseDelay) {
            driveAcceleration -= control.brake * config.reverseAcceleration * surface.acceleration;
        }
    }

    if (state.grounded && forwardSpeed > 2.0f && control.throttle < 0.08f && !shiftCut) {
        const float liftAmount = 1.0f - control.throttle / 0.08f;
        const float rpmBrake = lerp(0.34f, 1.0f, std::pow(std::clamp(state.engineRpmNormalized, 0.0f, 1.0f), 1.5f));
        const float gearT = static_cast<float>(state.gear - 1) /
                            static_cast<float>(config.gearRedlineSpeedRatios.size() - 1);
        const float gearBrake = lerp(config.engineBrakingLowGearScale,
                                     config.engineBrakingHighGearScale, gearT);
        state.engineBrakingApplied = config.engineBrakingAcceleration * rpmBrake * gearBrake * liftAmount;
        driveAcceleration -= state.engineBrakingApplied;
    }

    if (!state.grounded) {
        driveAcceleration *= config.airDriveScale;
    }

    longitudinalAcceleration += driveAcceleration;
    const float resistance = config.rollingResistance * surface.rollingResistance;
    state.rollingResistanceApplied = std::abs(forwardSpeed) > 0.001f ? resistance : 0.0f;
    if (std::abs(forwardSpeed) > 0.001f) {
        longitudinalAcceleration -= signedUnit(forwardSpeed) * std::min(resistance, std::abs(forwardSpeed) / dt);
    }
    const float aerodynamicDrag = std::abs(forwardSpeed) * std::abs(forwardSpeed) * config.aerodynamicDrag;
    state.aerodynamicDragApplied = aerodynamicDrag;
    longitudinalAcceleration -= signedUnit(forwardSpeed) * aerodynamicDrag;

    const float forwardLimit = effectiveForwardSpeedLimit * surface.maxSpeed;
    if (forwardSpeed > forwardLimit) {
        longitudinalAcceleration -= (forwardSpeed - forwardLimit) * config.overspeedResponse;
    }
    const float reverseLimit = config.maxReverseSpeed * surface.maxSpeed;
    if (forwardSpeed < -reverseLimit) {
        longitudinalAcceleration += (-reverseLimit - forwardSpeed) * config.overspeedResponse;
    }

    const float desiredLateralSpeed = std::tan(targetSlip) * std::max(0.0f, forwardSpeed);
    // yawRate * speed is the centripetal acceleration needed to carry the
    // existing velocity around the turn. The correction term then controls
    // sideslip without ever rotating velocity as a shortcut.
    float lateralAcceleration = state.yawRate * forwardSpeed + (desiredLateralSpeed - lateralSpeed) * lateralResponse;
    const float gripDriveAcceleration = driveAcceleration > 0.0f
                                            ? driveAcceleration * config.accelerationGripUsageScale
                                            : driveAcceleration;
    const float longitudinalUsage = std::clamp(std::abs(gripDriveAcceleration) /
                                                   std::max(1.0f, config.brakeDeceleration),
                                               0.0f, 1.0f);
    state.tireLongitudinalUsage = longitudinalUsage;
    lateralAcceleration = std::clamp(lateralAcceleration, -lateralAccelerationLimit, lateralAccelerationLimit);

    // Forces are applied in world space. Changing heading never rotates the
    // existing velocity, so slides and impacts retain their momentum.
    state.vel += forward * (longitudinalAcceleration * dt);
    state.vel += left * (lateralAcceleration * dt);
    const Vec2 stepDelta = state.vel * dt;
    state.pos += stepDelta;
    state.distanceTravelled += length(stepDelta);
    state.wheelSpin = wrapAngle(state.wheelSpin + safeRatio(forwardSpeed * dt, std::max(0.1f, config.wheelRadius)));

    forward = fromAngle(state.heading);
    left = {-forward.y, forward.x};
    state.forwardSpeed = dot(state.vel, forward);
    state.lateralSpeed = dot(state.vel, left);
    state.slipAngle = std::atan2(state.lateralSpeed, std::max(1.0f, std::abs(state.forwardSpeed)));
    const float engineBrakeLoad = safeRatio(state.engineBrakingApplied,
                                            std::max(1.0f, config.engineBrakingAcceleration));
    state.engineLoad = std::clamp(control.throttle * (shiftCut ? 0.08f : 0.92f) + engineBrakeLoad * 0.34f,
                                  0.0f, 1.0f);
    state.tractionUtilization = lateralAccelerationLimit > 0.001f ? std::clamp(std::abs(lateralAcceleration) / lateralAccelerationLimit, 0.0f, 1.0f) : 0.0f;

    if (state.grounded && surface.launchVelocity > 0.0f && state.launchCooldown <= 0.0f && state.forwardSpeed > 24.0f) {
        state.grounded = false;
        state.airborneTime = 0.0f;
        state.elevation = surface.groundElevation + 0.01f;
        state.verticalSpeed = std::max(surface.launchVelocity, state.forwardSpeed * std::max(0.0f, surface.groundGrade));
        state.launchCooldown = config.launchCooldown;
    } else if (!state.grounded) {
        state.airborneTime += dt;
        state.verticalSpeed -= config.gravity * dt;
        state.elevation += state.verticalSpeed * dt;
        if (state.elevation <= surface.groundElevation && state.verticalSpeed <= 0.0f) {
            state.landingImpulse = std::max(state.landingImpulse, -state.verticalSpeed);
            state.elevation = surface.groundElevation;
            state.verticalSpeed = state.forwardSpeed * surface.groundGrade;
            state.grounded = true;
        }
    } else {
        state.elevation = surface.groundElevation;
        state.verticalSpeed = state.forwardSpeed * surface.groundGrade;
        state.airborneTime = 0.0f;
    }

    const float bumpPhase = state.distanceTravelled * 0.075f;
    const float landingCompression = std::clamp(state.landingImpulse * config.landingCompressionScale, 0.0f, 1.0f);
    const float suspensionTarget = (state.grounded ? surface.bumpiness * (0.5f + 0.5f * std::sin(bumpPhase)) : -0.14f) +
                                   landingCompression;
    const float accelerationPitch = std::clamp(-longitudinalAcceleration / std::max(1.0f, config.brakeDeceleration), -1.0f, 1.0f) *
                                    config.maxBodyPitch;
    const float landingPitch = std::min(config.maxLandingPitch, state.landingImpulse * config.landingPitchScale);
    const float flightPitch = std::clamp(-std::atan2(state.verticalSpeed, std::max(1.0f, std::abs(state.forwardSpeed))),
                                         -config.maxAirPitchUp, config.maxAirPitchDown);
    const float pitchTarget = state.grounded ? accelerationPitch + state.brakeLoad * config.maxBrakePitch + landingPitch : flightPitch;
    const float rollTarget = std::clamp(-lateralAcceleration / std::max(1.0f, config.lateralGripAcceleration), -1.0f, 1.0f) *
                             config.maxBodyRoll;
    springStep(state.suspensionCompression, state.suspensionVelocity, suspensionTarget, config.suspensionFrequency,
               config.suspensionDamping, dt);
    springStep(state.bodyPitch, state.bodyPitchVelocity, pitchTarget,
               state.grounded ? config.bodyFrequency : config.airPitchFrequency, config.bodyDamping, dt);
    springStep(state.bodyRoll, state.bodyRollVelocity, rollTarget, config.bodyFrequency, config.bodyDamping, dt);

}

}  // namespace

void stepArcadeVehicle(ArcadeVehicleState& state,
                       const ArcadeVehicleConfig& config,
                       const ArcadeVehicleControl& control,
                       const ArcadeSurface& surface,
                       float dt) {
    if (!(dt > 0.0f) || !std::isfinite(dt)) return;
    const float boundedDt = std::min(dt, 0.25f);
    const int steps = std::max(1, static_cast<int>(std::ceil(boundedDt / kInternalStep)));
    const float stepDt = boundedDt / static_cast<float>(steps);
    ArcadeVehicleControl substepControl = control;
    for (int step = 0; step < steps; ++step) {
        stepSingle(state, config, substepControl, surface, stepDt);
        substepControl.shiftUpPressed = false;
        substepControl.shiftDownPressed = false;
    }
}
