import numpy as np
from dataclasses import dataclass

@dataclass
class Vehicle:
    mass: int
    inertia: np.ndarray
    control_points: dict
    k: float = 400e3      # suspension stiffness per wheel [N/m]
    c: float = 25e3       # suspension damping per wheel [N s/m]
    mu: float = 0.9       # tire-road friction coefficient

    @property
    def wheels(self):
        return [i for i in list(self.control_points.values()) if i.is_wheel]

@dataclass
class ControlPoint:
    name: str

    #position: for 2d, [x, 0, z]. for 3d, [x, y, z] with respect to center of mass.
    pos: np.ndarray 

    is_wheel: bool = False