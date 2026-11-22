import numpy as np
from dataclasses import dataclass

@dataclass
class Vehicle:
    mass: int
    inertia: np.ndarray
    control_points: dict

@dataclass
class ControlPoint:
    name: str
    pos: np.ndarray