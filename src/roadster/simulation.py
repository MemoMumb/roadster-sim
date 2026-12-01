import numpy as np
from dataclasses import dataclass
from roadster.vehicle import Vehicle
from roadster.dynamics_solver import DynamicsSolver
from roadster.planar import State2D
from roadster.force import Force
from roadster.contact import wheel_force
import roadster.quaternion as qt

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
    
    
    def run_2d_euler(self, sim_time, dt):
        steps = sim_time / dt
        times = np.zeros(int(steps + 1))
        states = np.zeros((int(steps + 1), 9))
        states[0] = self.state.copy()

        for i in range(int(steps)):
            current_time = i * dt
            current_state = State2D.devectorize(self.state)
            init_force, init_moment = self.net_forces(current_time, current_state)
            init_force = Force(init_force, self.vehicle.control_points["CG"])

            forces = [init_force]
            for name in ["front", "rear"]:
                wheel = self.vehicle.control_points[name]
                pos, velo = self.solver.controlpoint_kinematics(current_state, wheel.pos)
                forces.append(wheel_force(self.vehicle, wheel, pos, velo))

            com_accel, alpha = self.solver.derivative(current_state, self.vehicle, *forces)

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
    

