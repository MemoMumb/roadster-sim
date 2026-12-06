import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from visualizer.roadster_2d import animate2D
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

state = np.genfromtxt(
    ROOT / "scripts" / "output.csv",
    delimiter=","
)

# obstacle box, if the last stage run had one (Stage 2)
obs_file = ROOT / "scripts" / "obstacles.csv"
obstacles = np.loadtxt(obs_file, delimiter=",", ndmin=2) if obs_file.exists() else None

out = animate2D(
    state[0:-1, 0],
    state[0:-1, 1],
    state[0:-1, 2],
    state[0:-1, 3],
    obstacles=obstacles
)