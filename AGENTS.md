# CS238 Final Project

This project evaluates different algorithms to train AI to race in a human + multi-agent environment around Silverstone. There is a 3D simulator of Silverstone here which should not be modified. The focus is training and evaluating AI algorithms, not modifying the simulator.

## Repo Breakdown

.venv (gitignored): contains uv managed Python virtual environment
Binaries (gitignored): contains compiled outputs
Build (gitignored): contains generated results
Config: contains Unreal Engine configurations for the sim
Content: contains Unreal Engine game assets
Source: contains the Unreal Engine simulator GUI, the headless simulator implementation and the silverstone track layout
src: contains Python helper functions to implement and evaluate AI algorithms and C++ bridge code to abstract communication with the simulator; test/validation scripts are here too
tools: Unreal Engine setup scripts

## How To Contribute

The project is focused **ONLY** on implementing and evaluating AI algorithms for multi-agent and human racing. The goal is to develop adaptive algorithms that promote competitive and close racing without accidents. These algorithms will be implemented in Python in the `src/racing/algorithms/<algorithm>` directory. The hill-climb directory there demonstrates how to do this by integrating helper code to control the car and interact with the simulator.

- Create a new branch for developing and experimenting with an algorithm. No changes may be made on main.
- Fully implement the algorithm in its own directory and test it as applicable. Keep implementation as minimal as possible, adding files and abstractions only as needed.
- Pull the latest main, rebase onto it and verify everything works as expected.
- Push changes to a new remote branch and open a PR on GitHub. Changes will only be merged as PRs.
- Use the following commit message style: `change type: short, simple, easy to understand description`; Examples:
  - feat: implement optimized kernels for GQA
  - fix: lock acquisition order caused deadlock in pub/sub implementation
  - perf: reorder matrix layout for cache friendly multiplication
- Write the PR title as the commit message if all changes were squash merged.
- Write the description in simple sentences, explaining the algorithm and relevant evaluation metrics (raceability, competitiveness etc).
