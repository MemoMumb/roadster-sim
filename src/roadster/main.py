import numpy as np
from roadster.vehicle import Vehicle, ControlPoint
from roadster.planar import Solver2D, State2D
from roadster.simulation import Simulation



r2d_points = {
    "front": ControlPoint(
        name = "front",
        pos = np.array([1.71, 0, -0.6])
    ),

    "rear": ControlPoint(
        name = "rear",
        pos = np.array([-1.71, 0, -0.6])
    ),

    "CG": ControlPoint(
        name = "center of mass",
        pos = np.array([0, 0, 0])
    )
}

roadster_2d = Vehicle(
    mass = 100,
    inertia = np.array([100]),
    control_points= r2d_points
)

start_state = State2D(
    position=np.array([0, 1]),
    velocity=np.array([5, 0]),
    acceleration=np.array([0, 0]),
        
    rotation=0,
    angular_velocity=0,
    angular_acceleration= 0
)

solver_2d = Solver2D()
sim = Simulation(
    state=start_state.vectorize(),
    vehicle=roadster_2d,
    solver=solver_2d
)

times, states = sim.run_2d_euler(2.0, 0.001)
end_state = State2D.devectorize(states[-1])

time_state = np.column_stack((times, states))
np.savetxt("output.csv", time_state, delimiter=",")