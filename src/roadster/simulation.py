import numpy as np
from dataclasses import dataclass
from roadster.vehicle import Vehicle, ControlPoint
from roadster.dynamics_solver import DynamicsSolver
from roadster.planar import Solver2D, State2D

@dataclass
class Simulation:
    state: np.ndarray 
    vehicle: Vehicle
    solver: DynamicsSolver
        
    def run(self):
        pass

@dataclass
class Force:
    magnitudes: np.ndarray #magnitudes, relative to the world frame
    location: ControlPoint #point of application, on the car body.
    
if __name__ == "__main__":
    r2d_points = {
        "front": ControlPoint(
            name = "front",
            pos = np.array([1, 0, -0.2])
        ),

        "rear": ControlPoint(
            name = "rear",
            pos = np.array(-1, 0, -0.2)
        )
    }

    roadster_2d = Vehicle(
        mass = 100,
        inertia = np.array([100]),
        control_points= r2d_points
    )

