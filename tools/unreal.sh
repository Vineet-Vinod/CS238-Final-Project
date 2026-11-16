#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
case "$(uname -s)" in
    Darwin) exec bash "$repo_root/tools/unreal-macos.sh" "$@" ;;
    Linux) ;;
    *) echo 'On Windows, use tools/unreal.ps1. See README.md.' >&2; exit 1 ;;
esac
case "${1:-help}" in
    help|-h|--help)
        echo 'Usage: tools/unreal.sh build|game-build|python SCRIPT|package|run [ARGS]|race COMMAND [ARGS]|native COMMAND [ARGS]|python-env UV_ARGS'
        exit 0 ;;
    build|game-build|python|package|run|race|native|python-env) ;;
    *) echo "Unknown operation: $1" >&2; exit 2 ;;
esac
original_home="$HOME"
engine_root="${UE_ROOT:-$(dirname "$repo_root")/Unreal}"
project="$repo_root/FormulaForge.uproject"
local_root="$repo_root/Build/unreal"
minimum_free_bytes=$((10 * 1024 * 1024 * 1024))
minimum_job_bytes=1000000000
maximum_job_bytes=4000000000
network_args=()
if [[ "$1" == native || "$1" == python-env ]]; then
    minimum_job_bytes=256000000
    maximum_job_bytes=1500000000
    if [[ "$1" == native ]]; then network_args=(--unshare-net); fi
fi
available_bytes="$(df -B1 --output=avail "$repo_root" | tail -1 | tr -d ' ')"
if ((available_bytes < minimum_free_bytes)); then
    echo "Unreal operation refused: less than 10 GiB free." >&2
    exit 1
fi
if [[ "${1:-}" != run && "${1:-}" != race && "${1:-}" != native && "${1:-}" != python-env && ! -x "$engine_root/Engine/Binaries/Linux/UnrealEditor" ]]; then
    echo "Set UE_ROOT to an extracted Unreal Linux installed build." >&2
    exit 1
fi
if [[ "$1" == build || "$1" == game-build || "$1" == python || "$1" == package ]]; then
    source "$repo_root/tools/engine-version.sh"
    check_engine_version "$engine_root"
fi
if ! command -v bwrap >/dev/null; then
    echo "Bubblewrap is required to keep Unreal writes inside this project." >&2
    exit 1
fi
mkdir -p "$local_root"/{home,cache,config,data,state,tmp,logs,shaders,dotnet,nuget,engine-saved,engine-build/BuildCookRun} "$repo_root/Build"/{Intermediate,Saved,DerivedDataCache} "$repo_root/Binaries"
if [[ "$1" == python-env ]]; then mkdir -p "$repo_root/.venv"; fi
exec 9>"$local_root/operation.lock"
if ! flock -n 9; then
    echo "Another Unreal operation is using this project." >&2
    exit 1
fi
export XDG_CACHE_HOME="$local_root/cache"
export XDG_CONFIG_HOME="$local_root/config"
export XDG_DATA_HOME="$local_root/data"
export XDG_STATE_HOME="$local_root/state"
export TMPDIR="$local_root/tmp"
export DOTNET_CLI_HOME="$local_root/dotnet"
export NUGET_PACKAGES="$local_root/nuget"
export DOTNET_CLI_TELEMETRY_OPTOUT=1
export DOTNET_SKIP_FIRST_TIME_EXPERIENCE=1
export DOTNET_CLI_DO_NOT_USE_MSBUILD_SERVER=1
export DOTNET_PROCESSOR_COUNT=2
export DOTNET_GCHeapCount=1
export MSBUILDDISABLENODEREUSE=1
export UBA_ROOT="$local_root/uba"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"
export UE_USE_SYSTEM_DOTNET=0
export PYTHONDONTWRITEBYTECODE=1
export UV_CACHE_DIR="$repo_root/Build/python/cache"
export UV_PYTHON_INSTALL_DIR="$repo_root/Build/python/python"
export UV_PROJECT_ENVIRONMENT="$repo_root/.venv"
export UV_PYTHON_DOWNLOADS=never
export UV_LINK_MODE=copy
export HYPOTHESIS_STORAGE_DIRECTORY="$repo_root/Build/python/hypothesis"
export UE_PYTHONPATH="$repo_root/tools"
export SDL_GAMECONTROLLERCONFIG="${SDL_GAMECONTROLLERCONFIG:-}"
export XAUTHORITY="${XAUTHORITY:-$original_home/.Xauthority}"
common_args=("-UserDir=$repo_root/Build/" "-ShaderWorkingDir=$local_root/shaders/" -DDC=InstalledNoZenLocalFallback -NoSharedDDC "-LocalDataCachePath=$repo_root/Build/DerivedDataCache" -SCCProvider=None -NoSplash -NoSound -NoCrashDialog -NoAnalytics -notraceserver -unattended)
guard_cpu_properties=()
case "${1:-help}" in
    game-build|native|python-env) guard_cpu_properties=(-p CPUQuota=100%) ;;
esac
export UE_ENGINE_ROOT="$engine_root"
export FF_REPO_ROOT="$repo_root"

machine_used_bytes() {
    awk '/^MemTotal:/ {total = $2} /^MemAvailable:/ {available = $2} END {printf "%.0f", (total - available) * 1024}' /proc/meminfo
}

stop_job() {
    systemctl --user kill --kill-whom=all --signal=KILL "$1" 2>/dev/null || true
    kill -KILL -- -"$2" 2>/dev/null || true
}

run_guarded() {
    local baseline_bytes job_limit unit memory_log
    baseline_bytes="$(machine_used_bytes)"
    job_limit=$((10500000000 - baseline_bytes - 1000000000))
    if ((job_limit > maximum_job_bytes)); then
        job_limit=$maximum_job_bytes
    fi
    if ((job_limit < minimum_job_bytes)); then
        echo "Unreal operation refused: insufficient memory below the 10.5 GB laptop limit." >&2
        return 1
    fi
    if ! systemd-run --user --scope --quiet --collect -p MemoryMax=268435456 -p MemorySwapMax=0 /bin/true; then
        echo "Unreal operation refused: kernel memory limits are unavailable." >&2
        return 1
    fi
    unit="unrealff-$$-$RANDOM.scope"
    memory_log="$local_root/logs/$unit.memory.csv"
    printf 'elapsed_seconds,machine_used_bytes,job_limit_bytes\n' > "$memory_log"
    echo "Memory guard: job capped at $job_limit bytes, no swap; stop at 10.0 GB laptop usage." >&2
    local engine_mounts=()
    local entry
    if [[ -d "$engine_root/Engine/Intermediate/Build" ]]; then
        engine_mounts+=(--bind "$local_root/engine-build" "$engine_root/Engine/Intermediate/Build")
        for entry in "$engine_root/Engine/Intermediate/Build/"*; do
            engine_mounts+=(--ro-bind "$entry" "$entry")
        done
    fi
    if [[ -d "$engine_root/Engine/Saved" ]]; then
        engine_mounts+=(--bind "$local_root/engine-saved" "$engine_root/Engine/Saved")
    fi
    # Unreal's fixed project paths exist only inside this mount namespace.
    # Their backing directories are all under the single physical Build folder.
    local project_mounts=(--tmpfs "$repo_root")
    local project_fds=() entry_name mount_fd
    for entry in "$repo_root"/* "$repo_root"/.[!.]* "$repo_root"/..?*; do
        [[ -e "$entry" ]] || continue
        exec {mount_fd}<"$entry"
        project_fds+=("$mount_fd")
        project_mounts+=(--bind-fd "$mount_fd" "$entry")
    done
    for entry_name in Intermediate Saved DerivedDataCache; do
        exec {mount_fd}<"$repo_root/Build/$entry_name"
        project_fds+=("$mount_fd")
        project_mounts+=(--bind-fd "$mount_fd" "$repo_root/$entry_name")
    done
    setsid systemd-run --user --scope --quiet --collect --unit="$unit" \
        -p "MemoryMax=$job_limit" \
        -p MemorySwapMax=0 -p OOMPolicy=kill "${guard_cpu_properties[@]}" \
        bwrap --die-with-parent --unshare-pid "${network_args[@]}" --ro-bind / / --dev-bind /dev /dev --proc /proc \
        "${project_mounts[@]}" --setenv HOME "$local_root/home" \
        "${engine_mounts[@]}" \
        --bind "$local_root/tmp" /tmp --bind "$local_root/tmp" /var/tmp \
        --ro-bind-try /tmp/.X11-unix /tmp/.X11-unix \
        --chdir "$repo_root" -- "$@" &
    local child_pid=$!
    for mount_fd in "${project_fds[@]}"; do exec {mount_fd}<&-; done
    trap "stop_job '$unit' '$child_pid'" EXIT
    trap "stop_job '$unit' '$child_pid'; exit 130" INT TERM
    local started=$SECONDS next_disk_check=0 used_bytes machine_bytes
    while kill -0 "$child_pid" 2>/dev/null; do
        machine_bytes="$(machine_used_bytes)"
        printf '%s,%s,%s\n' "$((SECONDS - started))" "$machine_bytes" "$job_limit" >> "$memory_log"
        if ((machine_bytes >= 9800000000)); then
            echo "Unreal operation stopped before exceeding the 10.5 GB laptop memory limit." >&2
            stop_job "$unit" "$child_pid"
            wait "$child_pid" || true
            trap - INT TERM EXIT
            return 1
        fi
        if ((SECONDS >= next_disk_check)); then
            available_bytes="$(df -B1 --output=avail "$repo_root" | tail -1 | tr -d ' ')"
            used_bytes="$({ du -s -B1 "$repo_root/Build" "$repo_root/Binaries" "$repo_root/Content" || true; } | awk '{total += $1} END {printf "%.0f", total}')"
            next_disk_check=$((SECONDS + 5))
            local experiment_baseline="$repo_root/Build/discrete-racing/storage-baseline.txt"
            if [[ -f "$experiment_baseline" ]]; then
                local baseline_storage current_storage
                baseline_storage="$(awk '{print $1}' "$experiment_baseline")"
                current_storage="$(du -s -B1 "$repo_root" | awk '{print $1}')"
                if ((current_storage - baseline_storage >= 4000000000)); then
                    echo "Experiment stopped before 4 GB additional repository storage." >&2
                    stop_job "$unit" "$child_pid"
                    wait "$child_pid" || true
                    trap - INT TERM EXIT
                    return 1
                fi
            fi
            if ((available_bytes < minimum_free_bytes || used_bytes > 35 * 1024 * 1024 * 1024)); then
                echo "Unreal operation stopped by disk guard: preserve 10 GiB free; experiment budget 35 GiB." >&2
                stop_job "$unit" "$child_pid"
                wait "$child_pid" || true
                trap - INT TERM EXIT
                return 1
            fi
        fi
        sleep 0.5
    done
    local status=0
    wait "$child_pid" || status=$?
    trap - INT TERM EXIT
    find "$repo_root/Content/Collections" "$repo_root/Content/Developers" -depth -type d -empty -delete 2>/dev/null || true
    return "$status"
}

case "${1:-help}" in
 build|game-build)
  target=FormulaForgeEditor
  if [[ "$1" == game-build ]]; then target=FormulaForge; fi
  run_guarded bash "$engine_root/Engine/Build/BatchFiles/Linux/Build.sh" "$target" Linux Development "$project" -MaxParallelActions=1 -NoUBA -UBAStoreCapacityGb=2 -UBAMaxWorkers=1 -UBAHost=127.0.0.1 "-Log=$local_root/logs/build.log"
  ;;
 python)
  script="$(realpath "$2")"
  run_guarded env "UE-LocalDataCachePath=$repo_root/Build/DerivedDataCache" UE-SharedDataCachePath=None "$engine_root/Engine/Binaries/Linux/UnrealEditor-Cmd" "$project" "${common_args[@]}" -run=pythonscript "-script=$script" -NullRHI -nosplash "-abslog=$local_root/logs/python.log" "${@:3}"
  ;;
 package)
  export uebp_EngineSavedFolder="$local_root/engine-saved/AutomationTool"
  export uebp_LogFolder="$local_root/logs/uat"
  export uebp_FinalLogFolder="$local_root/logs/uat"
  minimum_job_bytes=2000000000
  run_guarded env "UE-LocalDataCachePath=$repo_root/Build/DerivedDataCache" UE-SharedDataCachePath=None bash "$engine_root/Engine/Build/BatchFiles/RunUAT.sh" BuildCookRun "-project=$project" -noP4 -platform=Linux -clientconfig=Development -build -cook -stage -pak -iostore -compressed -unattended -utf8output -nocompileuat -nodebuginfo "-stagingdirectory=$repo_root/Binaries/Package" "-ubtargs=-MaxParallelActions=1 -NoUBA -UBAStoreCapacityGb=2 -UBAMaxWorkers=1 -UBAHost=127.0.0.1" "-AdditionalCookerOptions=-partialgc -notraceserver -NoCrashDialog -NoAnalytics -DDC=InstalledNoZenLocalFallback -NoSharedDDC -LocalDataCachePath=\"$repo_root/Build/DerivedDataCache\" -ShaderWorkingDir=\"$local_root/shaders/\" -abslog=\"$local_root/logs/cook.log\" -NoLogTimes" "${@:2}"
  if grep -Eq 'Failed to compile Material|ShaderCompileWorker.*crash|Fatal error:' "$local_root/logs/cook.log"; then echo "Cook has shader errors" >&2; exit 1; fi
  (cd "$repo_root" && sha256sum src/racing/helpers/bridge.cpp src/racing/helpers/bridge.hpp Source/FormulaForge/FFGame.cpp Source/FormulaForge/FFGame.h Source/FormulaForge/FFTrialHUD.cpp) > "$repo_root/Binaries/Package/python-bridge.sha256"
  ;;
 run)
  game="$repo_root/Binaries/Package/Linux/FormulaForge/Binaries/Linux/FormulaForge"
  if [[ ! -x "$game" ]]; then echo "Run make package first." >&2; exit 1; fi
  run_guarded "$game" "${common_args[@]}" -SaveToUserDir -ResX=1600 -ResY=900 "-abslog=$local_root/logs/game.log" "${@:2}"

  ;;
 python-env)
  run_guarded uv "${@:2}"
  ;;
 race)
  export FF_RACE_GUARDED=1
  run_guarded "${@:2}"
  ;;
 native)
  run_guarded nice -n 10 "${@:2}"
  ;;
 *) echo 'Usage: tools/unreal.sh build|game-build|python SCRIPT|package|run [ARGS]|race COMMAND [ARGS]|native COMMAND [ARGS]|python-env UV_ARGS'; exit 2 ;;
esac
