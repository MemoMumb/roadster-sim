# Setup commands

In the chosen folder,

Windows:
```
git clone https://github.com/MemoMumb/roadster-sim.git
cd roadster-sim

py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -c "import roadster; print(roadster.__file__)"
```

MacOS:

```
git clone https://github.com/MemoMumb/roadster-sim.git
cd roadster-sim

python3 -m venv .venv
./.venv/bin/python -m pip install -e .
./.venv/bin/python -c "import roadster; print(roadster.__file__)"
```

# How to run

Run each stage from the repo root with the venv's Python (or open the script in VS Code and press ▷).
Mac: `./.venv/bin/python scripts/stageN.py`  Windows: `.\.venv\Scripts\python.exe scripts\stageN.py`

| Stage | Script | Thrust input | Output |
|---|---|---|---|
| 1. Drop, drive, brake | `scripts/stage1.py` | none | `stage1_drop.png`, `stage1_drive_brake.png` + 2D animation |
| 2. Jump over obstacle | `scripts/stage2.py` | `cases/stage2_jump.csv` | `stage2_jump.png` + 2D animation |
| 3. Frontflip (failed vs improved) | `scripts/stage3.py` | `cases/stage3_flip_fail.csv`, `cases/stage3_flip.csv` | `stage3_flip.png` + 2D animation |
| 4. 3D roll (kickflip) | `scripts/stage4.py` | `cases/stage4_roll.csv` | `stage4_roll.png` + 3D animation |

Each script opens its plots and an animation in the course viewer (`visualizer/`). All outputs are
saved in `scripts/`. Stages 1-3 also write `scripts/output.csv` (the last one run), which
`scripts/view_2d.py` replays without rerunning the simulation.

## Case files

Each row of a case CSV is one thruster pulse: `controlpoint, start_time, end_time, fx, fy, fz`.
Forces are in newtons in the car's body frame (z = car's up axis); pulses ramp on/off over 0.05 s
and overlapping rows add. Edit a case file and rerun the script to try a new schedule.
