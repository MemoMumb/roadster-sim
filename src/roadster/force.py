from dataclasses import dataclass
from roadster.vehicle import ControlPoint

import numpy as np

@dataclass
class Force:
    magnitudes: np.ndarray #magnitudes
    location: ControlPoint #point of application, on the car body.
    in_world: bool = True # whether or not the force is in the world reference frame (otherwise it is in the in-body reference frame)

    def __post_init__(self):
        self.magnitudes = np.array(self.magnitudes, dtype=float)