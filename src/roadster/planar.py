from roadster.dynamics_solver import DynamicsSolver
from dataclasses import  dataclass
import numpy as np

class Solver2D(DynamicsSolver):
    def derivative():
        pass

@dataclass
class State2D:
    position: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray

    rotation: float
