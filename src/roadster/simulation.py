import numpy as np
from roadster.vehicle import Vehicle, ControlPoint
from roadster.dynamics_solver import DynamicsSolver
from roadster.planar import Solver2D, State2D

class Simulation:
    def __init__(self, state: np.ndarray, vehicle: Vehicle, solver: DynamicsSolver):
        self.state = state
        self.vehicle = vehicle
        self.solver = solver

    def run(self):
          
        pass

    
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

