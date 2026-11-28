#include "FFGame.h"
#include "FFPresentation.h"
#include "FFBodySupport.hpp"
#include <sstream>


#include "Camera/CameraComponent.h"
#include "Components/InputComponent.h"
#include "Components/StaticMeshComponent.h"
#include "Engine/Canvas.h"
#include "Engine/Engine.h"
#include "Engine/GameViewportClient.h"
#include "Engine/StaticMesh.h"
#include "Engine/World.h"
#include "GameFramework/PlayerController.h"
#include "HAL/FileManager.h"
#include "HAL/PlatformMisc.h"
#include "HighResScreenshot.h"
#include "ImageUtils.h"
#include "Misc/CommandLine.h"
#include "Misc/CoreDelegates.h"
#include "Misc/FileHelper.h"
#include "Misc/Parse.h"
#include "Misc/Paths.h"
#include "ProfilingDebugging/CsvProfiler.h"
#include "RenderingThread.h"
#include "RHICommandList.h"
#include "String/LexFromString.h"

CSV_DEFINE_CATEGORY(FormulaForge, true);

namespace {
FVector WorldPosition(Vec2 position, float elevation) {
    return FVector(position.y, -position.x, elevation) * (100.0 / 17.0);
}

float ControllerSteer(float value) {
    const float absolute = FMath::Abs(value);
    if (absolute < 0.14f) return 0.0f;
    const float normalized = (absolute - 0.14f) / 0.86f;
    return FMath::Sign(value) * (0.25f * normalized + 0.75f * normalized * normalized * normalized);
}

}

AFormulaTrialPawn::AFormulaTrialPawn() {
    PrimaryActorTick.bCanEverTick = true;
    AutoPossessPlayer = EAutoReceiveInput::Player0;
    SceneRoot = CreateDefaultSubobject<USceneComponent>(TEXT("Root"));
    SetRootComponent(SceneRoot);
    Body = CreateDefaultSubobject<UStaticMeshComponent>(TEXT("Body"));
    Body->SetupAttachment(SceneRoot);
    Body->SetCollisionEnabled(ECollisionEnabled::NoCollision);
    Driver = CreateDefaultSubobject<UStaticMeshComponent>(TEXT("Driver"));
    Driver->SetupAttachment(Body);
    Driver->SetCollisionEnabled(ECollisionEnabled::NoCollision);
    Driver->SetRelativeLocation(FVector(-12.0, 0.0, 54.0));
    for (const TCHAR* name : {TEXT("WheelFL"), TEXT("WheelFR"), TEXT("WheelRL"), TEXT("WheelRR")}) {
        UStaticMeshComponent* wheel = CreateDefaultSubobject<UStaticMeshComponent>(name);
        wheel->SetupAttachment(SceneRoot);
        wheel->SetCollisionEnabled(ECollisionEnabled::NoCollision);
        Wheels.Add(wheel);
    }
    Camera = CreateDefaultSubobject<UCameraComponent>(TEXT("Camera"));
    Camera->SetupAttachment(SceneRoot);
    Camera->SetFieldOfView(90.0f);
}

void AFormulaTrialPawn::BeginPlay() {
    Super::BeginPlay();
    if (PythonReplica) {
        LoadCarVisuals();
        SetActorTickEnabled(false);
        Camera->SetActive(false);
        return;
    }
    FCoreDelegates::OnEnginePreExit.AddUObject(this, &AFormulaTrialPawn::DrainRenderingForExit);
    if (FParse::Param(FCommandLine::Get(), TEXT("FFInputAudit"))) InputAudit = MakeUnique<FFDrivingAudit>();
    const FString dataRoot = TEXT("Data");
    TArray<uint8> surfaceData;
    bool surfaceLoaded = true;
    for (int part = 0; part < 3; ++part) {
        const FString filename = FString::Printf(TEXT("drive_surface.bin.%d"), part);
        TArray<uint8> bytes;
        if (!FFileHelper::LoadFileToArray(bytes, *(FPaths::ProjectContentDir() / dataRoot / filename))) {
            surfaceLoaded = false;
            break;
        }
        surfaceData.Append(bytes);
    }
    if (!surfaceLoaded ||
        !Simulation.driveSurface.Load(std::span<const uint8>(surfaceData.GetData(), surfaceData.Num()))) {
        UE_LOG(LogTemp, Error, TEXT("Missing or invalid rendered drive surface. Restore the packaged circuit content."));
        FPlatformMisc::RequestExitWithStatus(false, 1);
        return;
    }
    {
        TArray<uint8> nationalSurfaceData;
        if (!FFileHelper::LoadFileToArray(nationalSurfaceData, *(FPaths::ProjectContentDir() / TEXT("Data/national_surface.bin"))) ||
            !Simulation.LoadNationalSurface(std::span<const uint8>(nationalSurfaceData.GetData(), nationalSurfaceData.Num()))) {
            UE_LOG(LogTemp, Error, TEXT("Missing or invalid National pit surface. Restore the packaged circuit data."));
            FPlatformMisc::RequestExitWithStatus(false, 1);
            return;
        }
        UE_LOG(LogTemp, Display, TEXT("Loaded %llu National pit surface triangles."),
            static_cast<unsigned long long>(Simulation.nationalSurface.Triangles().size()));
    }
    TArray<uint8> limitsData;
    if (!FFileHelper::LoadFileToArray(limitsData, *(FPaths::ProjectContentDir() / dataRoot / TEXT("track_limits.bin"))) ||
        !Simulation.trackLimits.Load(std::span<const uint8>(limitsData.GetData(), limitsData.Num()))) {
        UE_LOG(LogTemp, Error, TEXT("Missing or invalid white-line boundaries. Restore the packaged circuit content."));
        FPlatformMisc::RequestExitWithStatus(false, 1);
        return;
    }
    UE_LOG(LogTemp, Display, TEXT("Loaded %llu white-line boundary triangles."), static_cast<unsigned long long>(Simulation.trackLimits.Triangles().size()));
    {
        TArray<uint8> pitData;
        TArray<uint8> pitBarriers;
        if (!FFileHelper::LoadFileToArray(pitData, *(FPaths::ProjectContentDir() / TEXT("Data/pit_lane.bin"))) ||
            !Simulation.LoadPitLane(std::span<const uint8>(pitData.GetData(), pitData.Num())) ||
            !FFileHelper::LoadFileToArray(pitBarriers, *(FPaths::ProjectContentDir() / TEXT("Data/pit_barriers.bin"))) ||
            !Simulation.LoadPitBarriers(std::span<const uint8>(pitBarriers.GetData(), pitBarriers.Num()))) {
            UE_LOG(LogTemp, Error, TEXT("Missing or invalid pit-lane data. Restore the packaged circuit data."));
            FPlatformMisc::RequestExitWithStatus(false, 1);
            return;
        }
        UE_LOG(LogTemp, Display, TEXT("Loaded %llu pit-lane sections and %llu continuous barriers."),
            static_cast<unsigned long long>(Simulation.pitLane.Sections().size()), static_cast<unsigned long long>(Simulation.Barriers().size()));
    }
    FString racingPath;
    const bool customLine = FParse::Value(FCommandLine::Get(), TEXT("FFRacingLine="), racingPath);
    RacingDrive = customLine || FParse::Param(FCommandLine::Get(), TEXT("FFAI"));
    RacingLiveAudit = FParse::Param(FCommandLine::Get(), TEXT("FFRacingLiveAudit"));
    const bool racingAudit = FParse::Param(FCommandLine::Get(), TEXT("FFRacingAudit"));
    if ((RacingLiveAudit || racingAudit) && !RacingDrive) {
        UE_LOG(LogTemp, Error, TEXT("Racing audits require FFAI or FFRacingLine."));
        FPlatformMisc::RequestExitWithStatus(false, 1);
        return;
    }
    if (RacingDrive) {
        if (!customLine) racingPath = FPaths::ProjectContentDir() / TEXT("Data/silverstone.ffline");
        else if (FPaths::IsRelative(racingPath)) racingPath =
            FPlatformMisc::GetEnvironmentVariable(TEXT("FF_REPO_ROOT")) / racingPath;
        FString contents;
        FFileHelper::LoadFileToString(contents, *racingPath);
        std::istringstream input(TCHAR_TO_UTF8(*contents));
        if (!RacingLine.Load(input) || !FFRacingLineMatchesTrack(RacingLine, Simulation)) {
            UE_LOG(LogTemp, Error, TEXT("Missing or incompatible racing line: %s"), *racingPath);
            FPlatformMisc::RequestExitWithStatus(false, 1);
            return;
        }
        RacingLine.Rebuild(Simulation.tuning, 17.0f);
        Automatic = true;
        if (racingAudit) {
            RacingStint.Reset(Simulation);
            while (RacingStint.Step(Simulation, RacingLine, 1.0f)) {}
            FinishRacingStint();
            return;
        }
    }
    LoadCarVisuals();
    FString pythonAddress;
    if (FParse::Value(FCommandLine::Get(), TEXT("FFPythonSocket="), pythonAddress)) {
        PythonBridge = MakeUnique<FFPythonBridge>(TCHAR_TO_UTF8(*pythonAddress));
        Paused = FParse::Param(FCommandLine::Get(), TEXT("FFStartPaused"));
        if (FParse::Param(FCommandLine::Get(), TEXT("FFAutomaticGears"))) Automatic = true;
    }
    float station = RacingDrive ? 0.01f : Simulation.trial.startStation + Simulation.lapLength - 20.0f;
    FParse::Value(FCommandLine::Get(), TEXT("FFStation="), station);
    Simulation.Reset(station);
    if (RacingLiveAudit) RacingStint.Reset(Simulation);
    FParse::Value(FCommandLine::Get(), TEXT("FFCapture="), CapturePath);
    FParse::Value(FCommandLine::Get(), TEXT("FFCaptureDelay="), CaptureDelay);
    QuitAfterCapture = FParse::Param(FCommandLine::Get(), TEXT("FFQuitAfterCapture"));
    ChaseCamera = FParse::Param(FCommandLine::Get(), TEXT("FFChase"));
    UpdateVisual();
    if (!CapturePath.IsEmpty()) {
        GEngine->GameViewport->OnScreenshotCaptured().AddUObject(this, &AFormulaTrialPawn::CaptureFinished);
    }
    Presentation = GetWorld()->SpawnActor<AFFPresentation>(GetActorLocation(), FRotator::ZeroRotator);
    if (FParse::Param(FCommandLine::Get(), TEXT("FFAudit"))) {
        const int32 surfacePoses = AuditVisualSupport();
        bool streaming = true;
        for (float position : {1400.0f, 2600.0f, 4500.0f}) {
            const auto sample = Simulation.Sample(position);
            streaming &= Presentation->UpdateTiles(WorldPosition(sample.position, Simulation.VisualGround(sample.position)), true);
        }
        streaming &= Presentation->UpdateTiles(GetActorLocation(), true);
        const bool passed = FFSimulation::Audit() && surfacePoses > 0 && streaming;
        const FString report = FString::Printf(TEXT("{\"passed\":%s,\"road_poses\":4419,\"rendered_surface_poses\":%d,\"visual_streaming\":%s,\"native_vehicle_core\":true}\n"), passed ? TEXT("true") : TEXT("false"), surfacePoses, streaming ? TEXT("true") : TEXT("false"));
        FFileHelper::SaveStringToFile(report, *(FPaths::ProjectSavedDir() / TEXT("simulation-audit.json")));
        FPlatformMisc::RequestExitWithStatus(false, passed ? 0 : 1);
    }
    UpdateVisual(0.0f);
}

void AFormulaTrialPawn::LoadCarVisuals() {
    Body->SetStaticMesh(LoadObject<UStaticMesh>(nullptr, TEXT("/Game/Car/Body.Body")));
    FullDriver = LoadObject<UStaticMesh>(nullptr, TEXT("/Game/Driver/Driver.Driver"));
    CockpitDriver = LoadObject<UStaticMesh>(nullptr, TEXT("/Game/Driver/DriverCockpit.DriverCockpit"));
    Driver->SetStaticMesh(FullDriver);
    const TCHAR* names[] = {TEXT("WheelFL"), TEXT("WheelFR"), TEXT("WheelRL"), TEXT("WheelRR")};
    FString mounts;
    FFileHelper::LoadFileToString(mounts, *(FPaths::ProjectContentDir() / TEXT("Data/wheel_mounts.csv")));
    TArray<FString> lines;
    mounts.ParseIntoArrayLines(lines);
    for (int32 index = 0; index < Wheels.Num(); ++index) {
        const FString path = FString::Printf(TEXT("/Game/Car/%s.%s"), names[index], names[index]);
        Wheels[index]->SetStaticMesh(LoadObject<UStaticMesh>(nullptr, *path));
        if (lines.IsValidIndex(index)) {
            TArray<FString> values;
            lines[index].ParseIntoArray(values, TEXT(","));
            if (values.Num() == 3) Wheels[index]->SetRelativeLocation(FVector(FCString::Atof(*values[0]), FCString::Atof(*values[1]), FCString::Atof(*values[2])));
        }
        WheelRestMounts.Add(Wheels[index]->GetRelativeLocation());
    }
    FString supportText;
    if (FFileHelper::LoadFileToString(supportText, *(FPaths::ProjectContentDir() / TEXT("Data/body_support.csv")))) {
        TArray<FString> supports;
        supportText.ParseIntoArrayLines(supports);
        for (const FString& line : supports) {
            TArray<FString> values;
            line.ParseIntoArray(values, TEXT(","));
            if (values.Num() != 6) continue;
            BodySupports.Add(FBox(FVector(FCString::Atod(*values[0]), FCString::Atod(*values[1]), FCString::Atod(*values[2])),
                FVector(FCString::Atod(*values[3]), FCString::Atod(*values[4]), FCString::Atod(*values[5]))));
            BodySupportEnvelope += BodySupports.Last();
        }
    }
}

const FFSimulation& AFormulaTrialPawn::VisualSurface() const {
    return PythonSurfaceOwner ? PythonSurfaceOwner->Simulation : Simulation;
}

void AFormulaTrialPawn::FinishRacingStint() {
    const auto& result = RacingStint.Result();
    UE_LOG(LogTemp, Display, TEXT("RACING_STINT valid=%d outlap_s=%.9f pushlap_s=%.9f inlap_s=%.9f completed_laps=%d failure=%s"),
        result.valid, result.lapSeconds[0], result.lapSeconds[1], result.lapSeconds[2],
        result.completedLaps, UTF8_TO_TCHAR(result.failure.c_str()));
    FPlatformMisc::RequestExitWithStatus(false, result.valid ? 0 : 1);
}

void AFormulaTrialPawn::SetupPlayerInputComponent(UInputComponent* input) {
    Super::SetupPlayerInputComponent(input);
    input->BindKey(EKeys::Escape, IE_Pressed, this, &AFormulaTrialPawn::Quit);
    input->BindKey(EKeys::P, IE_Pressed, this, &AFormulaTrialPawn::TogglePause);
    input->BindKey(EKeys::Gamepad_Special_Right, IE_Pressed, this, &AFormulaTrialPawn::TogglePause);
    input->BindKey(EKeys::R, IE_Pressed, this, &AFormulaTrialPawn::ResetTrial);
    input->BindKey(EKeys::Gamepad_FaceButton_Top, IE_Pressed, this, &AFormulaTrialPawn::ResetTrial);
    input->BindKey(EKeys::C, IE_Pressed, this, &AFormulaTrialPawn::ToggleCamera);
    input->BindKey(EKeys::Gamepad_Special_Left, IE_Pressed, this, &AFormulaTrialPawn::ToggleCamera);
    input->BindKey(EKeys::M, IE_Pressed, this, &AFormulaTrialPawn::ToggleAutomatic);
    input->BindKey(EKeys::Gamepad_FaceButton_Left, IE_Pressed, this, &AFormulaTrialPawn::ToggleAutomatic);
    input->BindKey(EKeys::E, IE_Pressed, this, &AFormulaTrialPawn::ShiftUp);
    input->BindKey(EKeys::Q, IE_Pressed, this, &AFormulaTrialPawn::ShiftDown);
    input->BindKey(EKeys::Gamepad_RightShoulder, IE_Pressed, this, &AFormulaTrialPawn::ShiftUp);
    input->BindKey(EKeys::Gamepad_LeftShoulder, IE_Pressed, this, &AFormulaTrialPawn::ShiftDown);
}

void AFormulaTrialPawn::EndPlay(const EEndPlayReason::Type reason) {
    FCoreDelegates::OnEnginePreExit.RemoveAll(this);
    if (GEngine && GEngine->GameViewport) GEngine->GameViewport->OnScreenshotCaptured().RemoveAll(this);
    PythonBridge.Reset();
    for (auto& car : PythonCars) if (car) car->Destroy();
    Super::EndPlay(reason);
}

void AFormulaTrialPawn::ResetTrial() {
    if (PythonBridge) return;
    Simulation.trial = FFTrialState{};
    if (RacingLiveAudit) RacingStint.Reset(Simulation);
    else Simulation.Reset(RacingDrive ? 0.01f : -1.0f);
    Accumulator = 0.0;
    PendingShifts = 0;
    CameraMotion.initialized = false;
    UpdateVisual();
    if (Presentation) Presentation->UpdateTiles(GetActorLocation(), true);
}

void AFormulaTrialPawn::ToggleCamera() {
    ChaseCamera = !ChaseCamera;
    CameraMotion.initialized = false;
}

void AFormulaTrialPawn::ToggleAutomatic() { if (!RacingDrive) Automatic = !Automatic; }

void AFormulaTrialPawn::TogglePause() {
    Paused = !Paused;
    PendingShifts = 0;
    Accumulator = 0.0;
}

void AFormulaTrialPawn::Quit() { FPlatformMisc::RequestExit(false); }

void AFormulaTrialPawn::DrainRenderingForExit() {
    ENQUEUE_RENDER_COMMAND(FormulaTrialDrainBeforeExit)([](FRHICommandListImmediate& commandList) {
        commandList.SubmitAndBlockUntilGPUIdle();
    });
    FlushRenderingCommands();
}

void AFormulaTrialPawn::ShiftUp() {
    if (!Paused) PendingShifts = FMath::Clamp(PendingShifts + 1, -8, 8);
}

void AFormulaTrialPawn::ShiftDown() {
    if (!Paused) PendingShifts = FMath::Clamp(PendingShifts - 1, -8, 8);
}

void AFormulaTrialPawn::Tick(float deltaSeconds) {
    CSV_SCOPED_TIMING_STAT(FormulaForge, GameTick);
    Super::Tick(deltaSeconds);
    Elapsed += deltaSeconds;
    if (Elapsed > 5.0) { FrameSeconds += deltaSeconds; ++FrameCount; }
    if (!SceneReady) {
        const bool nearby = Presentation && Presentation->UpdateTiles(GetActorLocation(), false);
        if (!nearby || Presentation->IsStreaming() || Elapsed < 1.0) return;
        SceneReady = true;
        Accumulator = 0.0;
        UE_LOG(LogTemp, Display, TEXT("SILVERSTONE_READY unlimited_laps=true"));
    }
    APlayerController* player = Cast<APlayerController>(GetController());
    if (player && (!Paused || PythonBridge)) {
        ArcadeVehicleControl control;
        control.steer = FMath::Clamp(ControllerSteer(player->GetInputAnalogKeyState(EKeys::Gamepad_LeftX)) +
            (player->IsInputKeyDown(EKeys::D) ? 1.0f : 0.0f) - (player->IsInputKeyDown(EKeys::A) ? 1.0f : 0.0f), -1.0f, 1.0f);
        control.throttle = FMath::Max(player->GetInputAnalogKeyState(EKeys::Gamepad_RightTriggerAxis), player->IsInputKeyDown(EKeys::W) ? 1.0f : 0.0f);
        control.brake = FMath::Max(player->GetInputAnalogKeyState(EKeys::Gamepad_LeftTriggerAxis),
            player->IsInputKeyDown(EKeys::S) || player->IsInputKeyDown(EKeys::SpaceBar) || player->IsInputKeyDown(EKeys::Gamepad_FaceButton_Right) ? 1.0f : 0.0f);
        control.automaticShift = Automatic;
        if (PythonBridge) {
            control.shiftUpPressed = PendingShifts > 0;
            control.shiftDownPressed = PendingShifts < 0;
            if (!PythonBridge->Tick(*this, control, deltaSeconds)) {
                FPlatformMisc::RequestExit(false);
                return;
            }
        } else {
            Accumulator += deltaSeconds;
            constexpr double fixedStep = 1.0 / 120.0;
            int32 steps = 0;
            while (Accumulator >= fixedStep && steps < 120) {
                if (RacingDrive) control = RacingLine.Control(Simulation.vehicle, Simulation.tuning,
                    Simulation.Project(Simulation.vehicle.pos).station, 17.0f);
                control.shiftUpPressed = !RacingDrive && PendingShifts > 0;
                control.shiftDownPressed = !RacingDrive && PendingShifts < 0;
                if (PendingShifts != 0) PendingShifts += PendingShifts > 0 ? -1 : 1;
                Simulation.Step(control, fixedStep);
                Accumulator -= fixedStep;
                ++steps;
                if (RacingLiveAudit && !RacingStint.Observe(Simulation, RacingLine, control, 1.0f)) {
                    Accumulator = 0.0;
                    FinishRacingStint();
                    break;
                }
            }
            if (Accumulator >= fixedStep) {
                Accumulator = 0.0;
                if (Simulation.trial.running) Simulation.trial.invalid = true;
            }
        }
    }
    UpdateVisual(deltaSeconds);
    if (!CapturePath.IsEmpty() && !Capturing && Elapsed >= CaptureDelay) {
        Capturing = true;
        FScreenshotRequest::RequestScreenshot(CapturePath, false, false);
    }
    if (Captured && QuitAfterCapture) Quit();
    if (InputAudit) InputAudit->Tick(*this, deltaSeconds);
}

void AFormulaTrialPawn::UpdateVisual(float deltaSeconds) {
    CSV_SCOPED_TIMING_STAT(FormulaForge, VisualSupport);
    const auto& vehicle = Simulation.vehicle;
    const Vec2 forward = fromAngle(vehicle.heading);
    const Vec2 right{-forward.y, forward.x};
    TArray<float> contacts;
    for (const auto& mount : WheelRestMounts) {
        contacts.Add(VisualSurface().VisualGround(vehicle.pos +
            (forward * static_cast<float>(mount.X / 100.0) + right * static_cast<float>(mount.Y / 100.0)) * 17.0f));
    }
    const float front = (contacts[0] + contacts[1]) * 0.5f;
    const float rear = (contacts[2] + contacts[3]) * 0.5f;
    const float left = (contacts[0] + contacts[2]) * 0.5f;
    const float rightHeight = (contacts[1] + contacts[3]) * 0.5f;
    const float forwardSlope = (front - rear) / (3.17f * 17.0f);
    const float rightSlope = (left - rightHeight) / (1.59f * 17.0f);
    const float pitch = FMath::RadiansToDegrees(FMath::Atan(forwardSlope));
    const float roll = -FMath::RadiansToDegrees(FMath::Atan(rightSlope));
    float elevation = (front + rear) * 0.5f - forwardSlope * 0.015f * 17.0f;
    if (!vehicle.grounded) elevation += vehicle.elevation - VisualSurface().Ground(vehicle.pos);
    SetActorLocationAndRotation(WorldPosition(vehicle.pos, elevation + 0.002f * 17.0f),
        FRotator(pitch, FMath::RadiansToDegrees(vehicle.heading) - 90.0f, roll));
    const float bodyPitch = FMath::Clamp(FMath::RadiansToDegrees(vehicle.bodyPitch) * 0.10f, -1.0f, 1.0f);
    const float bodyRoll = FMath::Clamp(FMath::RadiansToDegrees(vehicle.bodyRoll) * 0.20f, -1.0f, 1.0f);
    Body->SetRelativeRotation(FRotator(bodyPitch, 0.0, bodyRoll));
    Driver->SetStaticMesh(ChaseCamera || CockpitDriver == nullptr ? FullDriver : CockpitDriver);
    for (int32 index = 0; index < Wheels.Num(); ++index) {
        const FVector rest = WheelRestMounts[index];
        const float plane = elevation + (forwardSlope * rest.X + rightSlope * rest.Y) * 17.0f / 100.0f;
        const double travel = vehicle.grounded ? (contacts[index] - plane) * 100.0 / 17.0 : 0.0;
        Wheels[index]->SetRelativeLocation(rest + FVector(0.0, 0.0, travel));
        Wheels[index]->SetRelativeRotation(FRotator(-FMath::RadiansToDegrees(vehicle.wheelSpin),
            index < 2 ? FMath::RadiansToDegrees(vehicle.steerAngle) : 0.0f, 0.0));
    }
    const float penetration = VisualPenetration(false);
    if (penetration > 0.0f) {
        const double lift = (penetration + 0.002f) * 100.0;
        AddActorWorldOffset(FVector(0.0, 0.0, lift));
        if (vehicle.grounded) {
            for (auto& wheel : Wheels) wheel->AddWorldOffset(FVector(0.0, 0.0, -lift));
        }
    }
    for (int32 index = 0; index < Wheels.Num(); ++index) {
        const float wheelPenetration = WheelPenetration(index);
        if (wheelPenetration > 0.0f) Wheels[index]->AddWorldOffset(FVector(0.0, 0.0, (wheelPenetration + 0.002f) * 100.0));
    }
    RenderedPenetration = VisualPenetration();
    const auto projection = Simulation.Project(vehicle.pos);
    const float roadPitch = FMath::RadiansToDegrees(FMath::Atan(projection.grade));
    const float roadRoll = -FMath::RadiansToDegrees(FMath::Atan(projection.bankSlope));
    CameraMotion.Update(GetActorLocation().Z,
        roadPitch + (pitch - roadPitch) * 0.15f,
        roadRoll + (roll - roadRoll) * 0.08f, deltaSeconds);
    const double yaw = FMath::RadiansToDegrees(vehicle.heading) - 90.0;
    // Keep the eye inside the cockpit on grades; world-height lag sinks it into the body.
    FVector cameraPosition = GetActorTransform().TransformPosition(FVector(-52.0, 0.0, 126.0));
    if (ChaseCamera) {
        cameraPosition = GetActorLocation() + FRotator(0.0, yaw, 0.0).RotateVector(FVector(-750.0, 0.0, 280.0));
        cameraPosition.Z = CameraMotion.elevation.position + 280.0;
    }
    Camera->SetWorldLocationAndRotation(cameraPosition,
        FRotator(CameraMotion.pitch.position + (ChaseCamera ? -10.0 : -3.5), yaw, CameraMotion.roll.position));
    Camera->SetFieldOfView(ChaseCamera ? 80.0f : 90.0f);
}

float AFormulaTrialPawn::ComponentPenetration(const FTransform& transform, const FVector& minimum, const FVector& maximum) const {
    std::array<FFSurfacePoint, 4> footprint{};
    const std::array<FVector, 4> corners{FVector(minimum.X, minimum.Y, minimum.Z), FVector(maximum.X, minimum.Y, minimum.Z),
        FVector(maximum.X, maximum.Y, minimum.Z), FVector(minimum.X, maximum.Y, minimum.Z)};
    for (int32 index = 0; index < 4; ++index) {
        const FVector point = transform.TransformPosition(corners[index]);
        footprint[index] = {static_cast<float>(-point.Y / 100.0), static_cast<float>(-point.X / 100.0), static_cast<float>(point.Z / 100.0)};
    }
    return VisualSurface().driveSurface.Penetration(footprint);
}

float AFormulaTrialPawn::WheelPenetration(int32 index) const {
    if (Wheels[index]->GetStaticMesh() == nullptr) return 0.0f;
    const FBox bounds = Wheels[index]->GetStaticMesh()->GetBoundingBox();
    const FTransform mount(FRotator(0.0, index < 2 ? FMath::RadiansToDegrees(Simulation.vehicle.steerAngle) : 0.0f, 0.0), Wheels[index]->GetRelativeLocation());
    return ComponentPenetration(mount * SceneRoot->GetComponentTransform(),
        FVector(-10.0, bounds.Min.Y, bounds.Min.Z), FVector(10.0, bounds.Max.Y, bounds.Min.Z));
}

float AFormulaTrialPawn::VisualPenetration(bool includeWheels, bool forceDetailedBody) const {
    float penetration = 0.0f;
    if (Body->GetStaticMesh() != nullptr) {
        if (BodySupports.IsEmpty()) {
            const FBox bounds = Body->GetStaticMesh()->GetBoundingBox();
            penetration = ComponentPenetration(Body->GetComponentTransform(), bounds.Min, bounds.Max);
        } else {
            const auto transform = Body->GetComponentTransform();
            const FVector scale = transform.GetScale3D();
            const auto margins = FFBodyFloorExpansion(BodySupportEnvelope.Max.Z - BodySupportEnvelope.Min.Z,
                {transform.GetUnitAxis(EAxis::X).Z, transform.GetUnitAxis(EAxis::Y).Z, transform.GetUnitAxis(EAxis::Z).Z},
                {scale.X, scale.Y, scale.Z});
            const bool needsDetailedCheck = forceDetailedBody || !margins.valid || ComponentPenetration(transform,
                BodySupportEnvelope.Min - FVector(margins.longitudinal, margins.lateral, 0.0),
                BodySupportEnvelope.Max + FVector(margins.longitudinal, margins.lateral, 0.0)) > 0.0f;
            if (needsDetailedCheck) {
                for (const auto& bounds : BodySupports) penetration = FMath::Max(penetration,
                    ComponentPenetration(transform, bounds.Min, bounds.Max));
            }
        }
    }
    if (!includeWheels) return penetration;
    for (int32 index = 0; index < Wheels.Num(); ++index) {
        penetration = FMath::Max(penetration, WheelPenetration(index));
    }
    return penetration;
}

int32 AFormulaTrialPawn::AuditVisualSupport() {
    if (Body->GetStaticMesh() == nullptr) return -1;
    for (const auto& wheel : Wheels) if (wheel->GetStaticMesh() == nullptr) return -1;
    int32 poses = 0;
    int32 candidates = 0;
    for (const auto& triangle : Simulation.driveSurface.Triangles()) {
        const auto& points = triangle.points;
        const float centreX = (points[0].positionX + points[1].positionX + points[2].positionX) / 3.0f;
        const float centreY = (points[0].positionY + points[1].positionY + points[2].positionY) / 3.0f;
        const float centreZ = (points[0].positionZ + points[1].positionZ + points[2].positionZ) / 3.0f;
        const Vec2 centre{centreX * 17.0f, -centreY * 17.0f};
        if (centreZ - Simulation.Ground(centre) / 17.0f < 0.03f || ++candidates % 8 != 0) continue;
        const float heading = angleOf(Simulation.Project(centre).tangent);
        for (float angle : {0.0f, 0.4f, -0.4f}) {
            for (const Vec2 offset : {Vec2{0.0f, 0.0f}, Vec2{1.60f, -0.815f}, Vec2{-1.57f, 0.775f}}) {
                Simulation.vehicle.heading = heading + angle;
                const Vec2 forward = fromAngle(Simulation.vehicle.heading);
                const Vec2 right{-forward.y, forward.x};
                Simulation.vehicle.pos = centre - (forward * offset.x + right * offset.y) * 17.0f;
                Simulation.vehicle.elevation = Simulation.Ground(Simulation.vehicle.pos);
                Simulation.vehicle.grounded = true;
                Simulation.vehicle.bodyPitch = angle * 0.1f;
                Simulation.vehicle.bodyRoll = angle * 0.1f;
                Simulation.vehicle.steerAngle = angle;
                Simulation.vehicle.wheelSpin = angle * 17.0f;
                UpdateVisual();
                if (VisualPenetration() > 0.001f) {
                    UE_LOG(LogTemp, Error, TEXT("Rendered surface penetration at %.3f, %.3f, heading %.4f, body %.6f, wheels %.6f %.6f %.6f %.6f"),
                        centreX, centreY, Simulation.vehicle.heading, VisualPenetration(false),
                        WheelPenetration(0), WheelPenetration(1), WheelPenetration(2), WheelPenetration(3));
                    return -1;
                }
                ++poses;
                const double supportedHeight = GetActorLocation().Z;
                Simulation.vehicle.elevation += 2.0f * 17.0f;
                UpdateVisual();
                if (FMath::Abs(GetActorLocation().Z - supportedHeight) > 0.1) return -1;
                Simulation.vehicle.elevation -= 2.0f * 17.0f;
                Simulation.vehicle.grounded = false;
                Simulation.vehicle.elevation += 0.04f * 17.0f;
                UpdateVisual();
                if (VisualPenetration() > 0.001f) return -1;
                ++poses;
            }
        }
    }
    Simulation.Reset();
    UpdateVisual();
    return poses;
}

void AFormulaTrialPawn::CaptureFinished(int32 width, int32 height, const TArray<FColor>& pixels) {
    TArray64<uint8> png;
    FImageUtils::PNGCompressImageArray(width, height, pixels, png);
    FFileHelper::SaveArrayToFile(png, *CapturePath);
    const double fps = FrameSeconds > 0.0 ? FrameCount / FrameSeconds : 0.0;
    const FString report = FString::Printf(TEXT("{\"width\":%d,\"height\":%d,\"average_fps\":%.3f,\"station_m\":%.3f,\"lane_m\":%.3f,\"visual_penetration_m\":%.6f,\"speed_kph\":%.3f,\"loaded_visual_tiles\":%d,\"barrier_contact\":%s}\n"),
        width, height, fps, Simulation.Project(Simulation.vehicle.pos).station,
        Simulation.Project(Simulation.vehicle.pos).lane / 17.0f, VisualPenetration(),
        Simulation.vehicle.forwardSpeed / 17.0f * 3.6f, Presentation != nullptr ? Presentation->LoadedTiles() : 0, Simulation.barrierContact ? TEXT("true") : TEXT("false"));
    FFileHelper::SaveStringToFile(report, *(CapturePath + TEXT(".json")));
    Captured = true;
}

AFormulaTrialGameMode::AFormulaTrialGameMode() {
    DefaultPawnClass = AFormulaTrialPawn::StaticClass();
    HUDClass = AFormulaTrialHUD::StaticClass();
}

// Compile the live transport from the same source as the Python physics binding.
#define FF_UNREAL_BRIDGE
#include "../../src/racing/helpers/bridge.cpp"
