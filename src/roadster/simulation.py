import pandas as pd
import numpy as np
from dataclasses import dataclass
from roadster.vehicle import Vehicle
from roadster.dynamics_solver import DynamicsSolver
from roadster.planar import State2D
from roadster.force import Force
from roadster.contact import wheel_force
import roadster.quaternion as qt
from roadster.thrusters import get_active_thruster_forces, stage2_thruster_forces

@dataclass
class Simulation:
    def __init__(self, state: np.ndarray, vehicle: Vehicle, solver: DynamicsSolver,
                 wheel_command=None, thrust_command=None, stage2_params=None,
                 mappings=None):
        self.state = state
        self.vehicle = vehicle
        self.solver = solver
        self.wheel_command = wheel_command   
        self.log = []
        self.thrust_command = thrust_command
        self.stage2_params = stage2_params
        self.mappings = mappings

    #read in a thruster command csv file and convert to numpy array
    #also encodes each thruster with an integer id
    #returns the numpy array and a dict of the thruster names and associated id number
    @staticmethod
    def read_thruster_input(thruster_commands_path: str) -> tuple[np.ndarray, dict]:                        
        file = pd.read_csv(thruster_commands_path)
        file["controlpoint"], labels = pd.factorize(file["controlpoint"]) #assign each controlpoint thruster an id

        id_map = {label: i for i, label in enumerate(labels)}
        
        return file.to_numpy(), id_map

    def net_forces(self, current_time, state: State2D):
        gravity = Force(
            np.array([0, 0, -self.vehicle.mass * 9.81]),
            self.vehicle.control_points["CG"],
        )
        cmd = 0.0
        if self.wheel_command is not None:
            cmd = self.wheel_command(current_time, state)

        forces = [gravity]
        row = [current_time]
        for wheel in self.vehicle.wheels:
            pos, velo = self.solver.controlpoint_kinematics(state, wheel.pos)
            force = wheel_force(self.vehicle, wheel, pos, velo, cmd)
            forces.append(force)
            row.extend([force.magnitudes[0], force.magnitudes[2], pos[-1]])
        thruster_forces = get_active_thruster_forces(self.thrust_command, self.mapping,
                                                     self.vehicle_control_points, current_time)
        forces.extend(thruster_forces)
        if self.stage2_params is not None:
            thruster_forces = self.stage2_params(current_time=current_time,
                                                 front_point=self.vehicle_control_points['front'],
                                                 rear_point=self.vheicle_control_points['rear'],
                                                 **self.stage2_params)
            forces.extend(thruster_forces)
            
        return forces, row
    
    
    def run_2d_euler(self, sim_time, dt):
        steps = sim_time / dt
        times = np.zeros(int(steps + 1))
        states = np.zeros((int(steps + 1), 9))
        states[0] = self.state.copy()

        for i in range(int(steps)):
            current_time = i * dt
            current_state = State2D.devectorize(self.state)
            forces, row = self.net_forces(current_time, current_state)
            self.log.append(row)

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
    

