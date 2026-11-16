# Local macOS demos

This branch merges e689f04 and 9edd0a1 and adds a macOS live bridge.
Physics and trained policies are unchanged. Unreal is not installed here;
the Unreal-specific bridge and 3D launch remain unverified.

Install full Xcode, select its developer directory, install uv and the engine
required by tools/engine-version.sh (5.8.3 or newer 5.8 patch). Then:

```sh
export UE_ROOT="/absolute/path/to/UnrealEngine"
make ai-build
make package
bash tools/unreal.sh race .venv/bin/python -m racing.algorithms.rl_overtake.demo catch-up --mode live
bash tools/unreal.sh race .venv/bin/python -m racing.algorithms.rl_overtake.demo overtake --mode live
bash tools/unreal.sh race .venv/bin/python -m racing.algorithms.rl_overtake.demo attacker-follow --mode live
bash tools/unreal.sh race .venv/bin/python -m racing.algorithms.rl_overtake.demo attacker-defender --mode live
```

Run these one at a time. For headless runs replace race with native and live
with headless. The existing virtual environment and physics library work now.
Each run writes a fresh directory under Build/racing/sessions.

All four use seed 42, three laps, the existing 7 m grid spacing and native reset
speed. Keep the first-lap warmup; do not shorten to one lap. Camera follows the
rear car. C changes camera, P pauses, Escape quits.

- Catch-up uses test_catch_up.py: leader pace 0.95, catch-up on straights;
  closes the gap without passing.
- Overtake uses test_overtake.py: leader 0.88, attacker up to 0.98,
  2.5 m pass offset and 100 m transition. Expected clean pass.
- Attacker-follow uses the passive-defender regression in test_rl_overtake.py:
  hold strategy at 0.89 (passive line following, not the hill_climb factory).
  Attacker uses 0.95 warmup, 1.0 attack, 0.975 passing pace, 2.65 m clearance
  and 85 m transitions. Expected clean pass.
- Attacker-defender uses the learned-defense regression in the same file:
  same attacker against rl defense at 0.89 with 2.6 m defensive target.
  Expected successful defense, not an overtake.

These configurations pass the existing clean three-lap regression tests;
this is not a general collision guarantee. No custom risky starts are used.

On this machine the default macOS 27 SDK fails to link with the installed
linker. The native library was successfully rebuilt with:

```sh
make -j1 Binaries/libphysics.so 'CXX=/usr/bin/clang++ -isysroot /Library/Developer/CommandLineTools/SDKs/MacOSX26.5.sdk'
```

The current shell also lacks uv; direct .venv commands avoid environment setup.
