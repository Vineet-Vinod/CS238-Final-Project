#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
action="${1:-help}"
case "$action" in
    help|-h|--help) echo 'Usage: tools/unreal.sh build|package|run [GAME_ARGS]|native COMMAND [ARGS]|python-env UV_ARGS'; exit 0 ;;
    build|package|run|native|python-env|race) ;;
    *) echo "Operation $action is only available in the Linux developer tools." >&2; exit 2 ;;
esac
if [[ "$(uname -s)" != Darwin ]]; then
    echo 'This script requires macOS. Use tools/unreal.sh for Linux.' >&2
    exit 1
fi

engine_root="${UE_ROOT:-/Users/Shared/Epic Games/UE_5.8}"
project="$repo_root/FormulaForge.uproject"
local_root="$repo_root/Build/unreal"
if [[ "$action" == build || "$action" == package ]]; then
    source "$repo_root/tools/engine-version.sh"
    check_engine_version "$engine_root"
    if ! command -v xcodebuild >/dev/null; then
        echo 'Install full Xcode and select it with xcode-select. See README.md.' >&2
        exit 1
    fi
fi
mkdir -p "$local_root"/{home,logs,tmp,shaders,dotnet,nuget} "$repo_root/Build/DerivedDataCache" "$repo_root/Binaries"
if ! mkdir "$local_root/operation.lockdir" 2>/dev/null; then
    echo "Another operation is active. If a previous run was killed, remove $local_root/operation.lockdir after confirming it has stopped." >&2
    exit 1
fi
trap 'rmdir "$local_root/operation.lockdir"' EXIT
export TMPDIR="$local_root/tmp/"
export DOTNET_CLI_HOME="$local_root/dotnet"
export NUGET_PACKAGES="$local_root/nuget"
export DOTNET_CLI_TELEMETRY_OPTOUT=1
export DOTNET_SKIP_FIRST_TIME_EXPERIENCE=1
export DOTNET_PROCESSOR_COUNT=2
export UE_ENGINE_ROOT="$engine_root"
export FF_REPO_ROOT="$repo_root"
export UV_CACHE_DIR="$repo_root/Build/python/cache"
export UV_PYTHON_INSTALL_DIR="$repo_root/Build/python/python"
export UV_PROJECT_ENVIRONMENT="$repo_root/.venv"
export UV_PYTHON=3.12
export UV_PYTHON_DOWNLOADS=never
export UV_LINK_MODE=copy
export PYTHONDONTWRITEBYTECODE=1
export HYPOTHESIS_STORAGE_DIRECTORY="$repo_root/Build/python/hypothesis"
export uebp_LogFolder="$local_root/logs/uat"
export uebp_FinalLogFolder="$local_root/logs/uat"
common_args=("-UserDir=$repo_root/Build/" -SaveToUserDir -NoSplash -NoSound -NoAnalytics -notraceserver)

case "$action" in
    python-env)
        cd "$repo_root"
        UV_PYTHON_DOWNLOADS=automatic uv python install 3.12 --no-bin
        uv "${@:2}"
        ;;
    race)
        cd "$repo_root"
        export FF_RACE_GUARDED=1
        "${@:2}"
        ;;
    native)
        cd "$repo_root"
        "${@:2}"
        ;;
    build)
        bash "$engine_root/Engine/Build/BatchFiles/Mac/Build.sh" FormulaForgeEditor Mac Development "$project" -MaxParallelActions=1 -NoUBA "-Log=$local_root/logs/build.log"
        ;;
    package)
        bash "$engine_root/Engine/Build/BatchFiles/RunUAT.sh" BuildCookRun "-project=$project" \
            -noP4 -platform=Mac -clientconfig=Development -build -cook -stage -pak -iostore \
            -compressed -unattended -utf8output -nocompileuat -nodebuginfo \
            "-stagingdirectory=$repo_root/Binaries/Package" '-ubtargs=-MaxParallelActions=1 -NoUBA' \
            "-AdditionalCookerOptions=-partialgc -notraceserver -NoCrashDialog -NoAnalytics -DDC=InstalledNoZenLocalFallback -NoSharedDDC -LocalDataCachePath=\"$repo_root/Build/DerivedDataCache\" -ShaderWorkingDir=\"$local_root/shaders\" -abslog=\"$local_root/logs/cook.log\""
        if grep -Eq 'Failed to compile Material|ShaderCompileWorker.*crash|Fatal error:' "$local_root/logs/cook.log"; then
            echo 'Cook has shader errors.' >&2
            exit 1
        fi
        (cd "$repo_root" && shasum -a 256 src/racing/helpers/bridge.cpp src/racing/helpers/bridge.hpp Source/FormulaForge/FFGame.cpp Source/FormulaForge/FFGame.h Source/FormulaForge/FFTrialHUD.cpp) > "$repo_root/Binaries/Package/python-bridge.sha256"
        ;;
    run)
        game="$repo_root/Binaries/Package/Mac/FormulaForge.app/Contents/MacOS/FormulaForge"
        if [[ ! -x "$game" ]]; then
            echo 'Run make package first.' >&2
            exit 1
        fi
        cd "$(dirname "$game")"
        "$game" "${common_args[@]}" "-abslog=$local_root/logs/game.log" "${@:2}"
        ;;
esac
