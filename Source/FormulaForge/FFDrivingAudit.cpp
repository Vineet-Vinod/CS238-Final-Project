#include "FFDrivingAudit.h"
#include "FFGame.h"
#include "Framework/Application/SlateApplication.h"
#include "Input/Events.h"
#include "HighResScreenshot.h"
#include "HAL/FileManager.h"
#include "Misc/FileHelper.h"
#include "Misc/Paths.h"

void FFDrivingAudit::Key(FKey key, EInputEvent event) {
    auto& slate = FSlateApplication::Get();
    if (key.IsGamepadKey()) {
        const auto user = FPlatformUserId::CreateFromInternalId(0);
        const auto device = FInputDeviceId::CreateFromInternalId(0);
        if (event == IE_Pressed) slate.OnControllerButtonPressed(key.GetFName(), user, device, false);
        else slate.OnControllerButtonReleased(key.GetFName(), user, device, false);
    } else {
        const FKeyEvent input(key, FModifierKeysState(), 0, false, 0, 0);
        if (event == IE_Pressed) slate.ProcessKeyDownEvent(input);
        else slate.ProcessKeyUpEvent(input);
    }
}

void FFDrivingAudit::Tap(FKey key) { Key(key, IE_Pressed); Key(key, IE_Released); }
void FFDrivingAudit::Advance() { ++Stage; Age = 0.0; }

void FFDrivingAudit::Finish(bool passed, const TCHAR* reason) {
    const FString report = FString::Printf(TEXT("{\"passed\":%s,\"stage\":%d,\"reason\":\"%s\"}\n"),
        passed ? TEXT("true") : TEXT("false"), Stage, reason);
    IFileManager::Get().MakeDirectory(*FPaths::ProjectSavedDir(), true);
    FFileHelper::SaveStringToFile(report, *(FPaths::ProjectSavedDir() / TEXT("input-audit.json")));
    UE_LOG(LogTemp, Display, TEXT("SILVERSTONE_INPUT_AUDIT %s"), *report);
    FPlatformMisc::RequestExitWithStatus(false, passed ? 0 : 1);
}

void FFDrivingAudit::Tick(AFormulaTrialPawn& pawn, float deltaSeconds) {
    Total += deltaSeconds;
    Age += deltaSeconds;
    if (Total > 90) { Finish(false, TEXT("timeout")); return; }
    if (!pawn.SceneReady || Age < 1.0) return;
    switch (Stage) {
    case 0: Key(EKeys::W, IE_Pressed); Advance(); break;
    case 1:
        if (Age < 3) break;
        if (pawn.Simulation.vehicle.forwardSpeed < 17) { Finish(false, TEXT("W throttle")); return; }
        Key(EKeys::W, IE_Released); Key(EKeys::A, IE_Pressed); Advance(); break;
    case 2:
        if (pawn.Simulation.vehicle.steerAngle >= -.01f) { Finish(false, TEXT("A left")); return; }
        Key(EKeys::A, IE_Released); Key(EKeys::D, IE_Pressed); Advance(); break;
    case 3:
        if (pawn.Simulation.vehicle.steerAngle <= .01f) { Finish(false, TEXT("D right")); return; }
        Key(EKeys::D, IE_Released); BrakeStartSpeed = pawn.Simulation.vehicle.forwardSpeed;
        Key(EKeys::S, IE_Pressed); Advance(); break;
    case 4:
        if (pawn.Simulation.vehicle.forwardSpeed >= BrakeStartSpeed) { Finish(false, TEXT("S brake")); return; }
        Key(EKeys::S, IE_Released); Tap(EKeys::R); Advance(); break;
    case 5:
        if (pawn.Simulation.vehicle.forwardSpeed != 0 || pawn.Simulation.trial.completedLaps != 0) {
            Finish(false, TEXT("reset")); return;
        }
        Tap(EKeys::M); Tap(EKeys::C); Advance(); break;
    case 6:
        if (!pawn.Automatic || !pawn.ChaseCamera) { Finish(false, TEXT("keyboard camera and gearbox")); return; }
        Tap(EKeys::Gamepad_FaceButton_Left); Tap(EKeys::Gamepad_Special_Left);
        Tap(EKeys::Gamepad_Special_Right); Advance(); break;
    case 7:
        if (pawn.Automatic || pawn.ChaseCamera || !pawn.Paused) { Finish(false, TEXT("controller buttons")); return; }
        PausedPosition = pawn.GetActorLocation(); Key(EKeys::W, IE_Pressed); Advance(); break;
    case 8:
        if (!pawn.GetActorLocation().Equals(PausedPosition, .01)) { Finish(false, TEXT("pause drift")); return; }
        Key(EKeys::W, IE_Released); Tap(EKeys::P); Advance(); break;
    case 9:
        if (pawn.Paused) { Finish(false, TEXT("resume")); return; }
        Key(EKeys::W, IE_Pressed); Advance(); break;
    case 10:
        Key(EKeys::W, IE_Released); Tap(EKeys::Gamepad_FaceButton_Top); Advance(); break;
    case 11:
        if (pawn.Simulation.vehicle.forwardSpeed != 0) { Finish(false, TEXT("controller reset")); return; }
        FScreenshotRequest::RequestScreenshot(FPaths::ProjectSavedDir() / TEXT("silverstone.png"), true, false);
        Advance(); break;
    case 12: Finish(true, TEXT("keyboard and controller driving controls")); break;
    }
}
