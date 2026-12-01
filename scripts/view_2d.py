from visualizer.roadster_2d import animate2D
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

state = np.genfromtxt(
    ROOT / "scripts" / "output.csv",
    delimiter=","
)

out = animate2D(
    state[0:-1, 0],
    state[0:-1, 1],
    state[0:-1, 2],
    state[0:-1, 3]
)