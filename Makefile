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
OBJECTS := $(addprefix build/racing/physics/,$(addsuffix .o,$(SIMULATION) $(NATIVE)))
-include $(OBJECTS:.o=.d) build/racing/physics/python_bridge.d
build/racing/physics/%.o: Source/FormulaForge/%.cpp
	mkdir -p build/racing/physics build/tmp
	TMPDIR="$(CURDIR)/build/tmp" $(CXX) $(CPPFLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@
build/racing/physics/%.o: Source/FormulaForge/Native/%.cpp
	mkdir -p build/racing/physics build/tmp
	TMPDIR="$(CURDIR)/build/tmp" $(CXX) $(CPPFLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@
build/racing/physics/python_bridge.o: src/racing/helpers/bridge.cpp src/racing/helpers/bridge.hpp
	mkdir -p build/racing/physics build/tmp
	TMPDIR="$(CURDIR)/build/tmp" $(CXX) $(CPPFLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@
build/racing/libphysics.so: build/racing/physics/python_bridge.o $(OBJECTS)
	$(CXX) -shared $^ -o $@

.PHONY: run-ai python-setup python-check ai-build train-ai evaluate-ai
run-ai: race-live
python-setup:
	bash tools/unreal.sh python-env sync --frozen
python-check: ai-build
	bash tools/unreal.sh native uv run --no-sync task check
ai-build: python-setup
	bash tools/unreal.sh native $(MAKE) -j1 build/racing/libphysics.so
train-ai: ai-build
	bash tools/unreal.sh native uv run --no-sync task train $(ARGS)
evaluate-ai: ai-build
	bash tools/unreal.sh native uv run --no-sync task evaluate --line Content/AI/silverstone.ffline $(ARGS)

.PHONY: race race-live
race: ai-build
	bash tools/unreal.sh native uv run --no-sync task race $(ARGS)
race-live: ai-build
	bash tools/unreal.sh race uv run --no-sync task race --mode live $(ARGS)
