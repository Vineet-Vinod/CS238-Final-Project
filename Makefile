.DEFAULT_GOAL := build
.PHONY: build package run input-check
build:
	bash tools/unreal.sh build
package:
	bash tools/unreal.sh package
run:
	bash tools/unreal.sh run $(ARGS)
input-check:
	bash tools/unreal.sh run -windowed -RenderOffscreen -ForceRes -ResX=1600 -ResY=900 -FFInputAudit '-ExecCmds=t.MaxFPS 30'

CPPFLAGS := -ISource/FormulaForge -ISource/FormulaForge/Native -Isrc/racing/helpers
CXXFLAGS := -std=c++20 -O2 -fPIC -Wall -Wextra -Wpedantic
SIMULATION := FFSimulation FFTrackLimits FFPitLane FFDriveSurface FFRacingLine FFRacingStint
NATIVE := arcade_vehicle track_catalog silverstone_chapel_barriers
OBJECTS := $(addprefix Build/racing/physics/,$(addsuffix .o,$(SIMULATION) $(NATIVE)))
-include $(OBJECTS:.o=.d) Build/racing/physics/python_bridge.d
Build/racing/physics/%.o: Source/FormulaForge/%.cpp
	mkdir -p Build/racing/physics Build/tmp
	TMPDIR="$(CURDIR)/Build/tmp" $(CXX) $(CPPFLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@
Build/racing/physics/%.o: Source/FormulaForge/Native/%.cpp
	mkdir -p Build/racing/physics Build/tmp
	TMPDIR="$(CURDIR)/Build/tmp" $(CXX) $(CPPFLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@
Build/racing/physics/python_bridge.o: src/racing/helpers/bridge.cpp src/racing/helpers/bridge.hpp
	mkdir -p Build/racing/physics Build/tmp
	TMPDIR="$(CURDIR)/Build/tmp" $(CXX) $(CPPFLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@
Binaries/libphysics.so: Build/racing/physics/python_bridge.o $(OBJECTS)
	mkdir -p Binaries
	$(CXX) -shared $^ -o $@

.PHONY: run-ai python-setup python-check ai-build train-ai evaluate-ai
run-ai: race-live
python-setup:
	bash tools/unreal.sh python-env sync --frozen
python-check: ai-build
	bash tools/unreal.sh native uv run --no-sync task check
ai-build: python-setup
	bash tools/unreal.sh native $(MAKE) -j1 Binaries/libphysics.so
train-ai: ai-build
	bash tools/unreal.sh native uv run --no-sync task train $(ARGS)
evaluate-ai: ai-build
	bash tools/unreal.sh native uv run --no-sync task evaluate --line Content/Data/silverstone.ffline $(ARGS)

.PHONY: race race-live
race: ai-build
	bash tools/unreal.sh native uv run --no-sync task race $(ARGS)
race-live: ai-build
	bash tools/unreal.sh race uv run --no-sync task race --mode live $(ARGS)

.PHONY: mcts-build mcts-race
mcts-build: Binaries/libmcts.so
Binaries/libmcts.so: src/racing/algorithms/online_mcts/planner.cpp src/racing/algorithms/online_mcts/planner.hpp
	mkdir -p Binaries
	$(CXX) $(CXXFLAGS) -O3 -Werror -shared $< -o $@
POS ?= 1
mcts-race: ai-build mcts-build
	OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 bash tools/unreal.sh race uv run --no-sync python -m racing.algorithms.online_mcts.human --position "$(POS)" $(ARGS)
