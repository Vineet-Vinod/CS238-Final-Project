#pragma once

#include "CoreMinimal.h"
#include "InputCoreTypes.h"

class AFormulaTrialPawn;

class FFDrivingAudit {
public:
    void Tick(AFormulaTrialPawn& Pawn, float DeltaSeconds);
private:
    void Key(FKey Key, EInputEvent Event);
    void Tap(FKey Key);
    void Advance();
    void Finish(bool Passed, const TCHAR* Reason);
    int32 Stage = 0;
    double Age = 0.0;
    double Total = 0.0;
    float BrakeStartSpeed = 0.0f;
    FVector PausedPosition = FVector::ZeroVector;
};
