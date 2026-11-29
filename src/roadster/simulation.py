import numpy as np
from dataclasses import dataclass
from roadster.vehicle import Vehicle, ControlPoint
from roadster.dynamics_solver import DynamicsSolver
from roadster.planar import Solver2D, State2D
from roadster.force import Force

@dataclass
class Simulation:
    def __init__(self, state: np.ndarray, vehicle: Vehicle, solver: DynamicsSolver):
        self.state = state
        self.vehicle = vehicle
        self.solver = solver

    #TODO implement contact forces, read input thruster file.
    def net_forces(self, current_time,
                   state: State2D):
        init_x = 0
        init_y = 0
        init_z = -self.vehicle.mass * 9.81
        net_force = np.array([init_x, init_y, init_z])
        net_moment = 0
        return net_force, net_moment
    
    
    def run_euler(self, sim_time, dt):
        steps = sim_time / dt
        times = np.zeros((int(steps + 1), 9))
        states = np.zeros_like(times)
        states[0] = self.state.copy()

        for i in range(int(steps)):
            current_time = i * dt
            current_state = State2D.devectorize(self.state)
            init_force, init_moment = self.net_forces(current_time, current_state)
            init_force = Force(init_force, self.vehicle.control_points["CG"])

            com_accel, alpha = self.solver.derivative(State2D.devectorize(self.state), self.vehicle,
                                                      init_force)

            current_state.acceleration = com_accel
            current_state.angular_acceleration = alpha

            current_state.velocity += com_accel * dt
            current_state.angular_velocity += alpha * dt

            current_state.position += current_state.velocity * dt
            current_state.rotation += current_state.angular_velocity * dt

            self.state = current_state.vectorize()
            times[i + 1] = (i + 1) * dt
            states[i + 1] = self.state.copy()

        return times, states
    
if __name__ == "__main__":
    r2d_points = {
        "front": ControlPoint(
            name = "front",
            pos = np.array([1, 0, -0.2])
        ),

        "rear": ControlPoint(
            name = "rear",
            pos = np.array([-1, 0, -0.2])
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

    times, states = sim.run_euler(0.4, 0.01)
    end_state = State2D.devectorize(states[-1])
    np.savetxt("output.csv", states, delimiter=",")

