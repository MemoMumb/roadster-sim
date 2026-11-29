from dataclasses import dataclass
from roadster.vehicle import ControlPoint

import numpy as np

@dataclass
class Force:
    magnitudes: np.ndarray #magnitudes, relative to the world frame
    location: ControlPoint #point of application, on the car body.