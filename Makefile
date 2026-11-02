.DEFAULT_GOAL := build
.PHONY: build package run check native-check input-check
build:
	bash tools/unreal.sh build
package:
	bash tools/unreal.sh package
run:
	bash tools/unreal.sh run $(ARGS)
check:
	bash tools/unreal.sh check
input-check:
	bash tools/unreal.sh run -windowed -RenderOffscreen -ForceRes -ResX=1600 -ResY=900 -FFInputAudit '-ExecCmds=t.MaxFPS 30'

CPPFLAGS := -ISource/FormulaForge -ISource/FormulaForge/Native
CXXFLAGS := -std=c++20 -O2 -Wall -Wextra -Wpedantic
SIMULATION := FFSimulation FFTrackLimits FFPitLane FFDriveSurface
NATIVE := arcade_vehicle track_catalog silverstone_chapel_barriers
OBJECTS := $(addprefix build/tests/,$(addsuffix .o,$(SIMULATION) $(NATIVE)))
-include $(OBJECTS:.o=.d)
build/tests/%.o: Source/FormulaForge/%.cpp
	mkdir -p build/tests build/tmp
	TMPDIR="$(CURDIR)/build/tmp" $(CXX) $(CPPFLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@
build/tests/%.o: Source/FormulaForge/Native/%.cpp
	mkdir -p build/tests build/tmp
	TMPDIR="$(CURDIR)/build/tmp" $(CXX) $(CPPFLAGS) $(CXXFLAGS) -MMD -MP -c $< -o $@
build/tests/driving-audit: Tests/driving_audit.cpp $(OBJECTS)
	TMPDIR="$(CURDIR)/build/tmp" $(CXX) $(CPPFLAGS) $(CXXFLAGS) $^ -o $@
build/tests/camera-audit: Tests/camera_audit.cpp Source/FormulaForge/FFCameraMotion.cpp
	mkdir -p build/tests build/tmp
	TMPDIR="$(CURDIR)/build/tmp" $(CXX) $(CPPFLAGS) $(CXXFLAGS) $^ -o $@
native-check: build/tests/driving-audit build/tests/camera-audit
	build/tests/driving-audit
	build/tests/camera-audit

.PHONY: run-ai ai-build train-ai evaluate-ai ai-check
run-ai:
	bash tools/unreal.sh run -FFAI $(ARGS)
ai-build:
	bash tools/unreal.sh native $(MAKE) -j1 build/racing/offline-trainer
train-ai: ai-build
	bash tools/unreal.sh native build/racing/offline-trainer train $(ARGS)
evaluate-ai: ai-build
	bash tools/unreal.sh native build/racing/offline-trainer evaluate --line Content/AI/silverstone.ffline $(ARGS)

AI_SOURCES := FFRacingLine FFRacingStint
AI_OBJECTS := $(addprefix build/tests/,$(addsuffix .o,$(AI_SOURCES)))
TRAINER_OBJECTS := build/racing/FFOfflineTrainer.o build/racing/main.o
-include $(AI_OBJECTS:.o=.d) $(TRAINER_OBJECTS:.o=.d)
build/racing/%.o: tools/racing/%.cpp
	mkdir -p build/racing build/tmp
	TMPDIR="$(CURDIR)/build/tmp" $(CXX) $(CPPFLAGS) -Itools/racing $(CXXFLAGS) -MMD -MP -c $< -o $@
build/racing/offline-trainer: $(TRAINER_OBJECTS) $(AI_OBJECTS) $(OBJECTS)
	$(CXX) $^ -o $@
build/tests/racing-line-audit: Tests/racing_line_test.cpp build/tests/FFRacingLine.o
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $^ -o $@
build/tests/racing-stint-audit: Tests/racing_stint_test.cpp $(AI_OBJECTS) $(OBJECTS)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $^ -o $@
build/tests/qualifying-audit: Tests/qualifying_audit.cpp build/racing/FFOfflineTrainer.o $(AI_OBJECTS) $(OBJECTS)
	$(CXX) $(CPPFLAGS) -Itools/racing $(CXXFLAGS) $^ -o $@
ai-check: build/tests/racing-line-audit build/tests/racing-stint-audit build/tests/qualifying-audit
	build/tests/racing-line-audit
	build/tests/racing-stint-audit
	build/tests/qualifying-audit
native-check: ai-check
