import pandas as pd
import numpy as np
import math

from dataclasses import dataclass
from roadster.vehicle import Vehicle
from roadster.dynamics_solver import DynamicsSolver
from roadster.planar import Solver2D
from roadster.state import State, State2D, State3D
from roadster.force import Force
import roadster.quaternion as qt
from roadster.contact import wheel_force
from roadster.thrusters import get_active_thruster_forces, stage2_thruster_forces

@dataclass
class Simulation:
    def __init__(self, state: np.ndarray, vehicle: Vehicle, solver: DynamicsSolver,
                 thruster_path: str = None, wheel_command=None, thrust_command=None, stage2_params=None,
                 mappings=None):
        self.state = state
        self.vehicle = vehicle
        self.solver = solver
        self.wheel_command = wheel_command
        self.thruster_path = thruster_path   
        self.log = []

        
        #unused?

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


    #get the thruster forces that are currently acting on the vehicle.
    def get_active_thruster_forces(self, current_time) -> list:
        forces = []
        thruster_commands, id_map = Simulation.read_thruster_input(self.thruster_path)
        reverse_id_map = {v: k for k, v in id_map.items()}
    
        for command in thruster_commands:
            controlpoint_id = command[0]
            start_time = command[1]
            end_time = command[2]
    
            if start_time <= current_time < end_time:
                controlpoint_name = reverse_id_map[controlpoint_id]
                control_point = self.vehicle.control_points[controlpoint_name]
    
                force_vector = command[3:6]
                forces.append(Force(force_vector, control_point, in_world=False)) #thruster forces are defined as in-body!
    
        return forces

    #get all forces acting on body
    def net_forces(self, current_time, state: State):
        gravity = Force(
            np.array([0, 0, -self.vehicle.mass * 9.81]),
            self.vehicle.control_points["CG"],
            in_world = True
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

        #read thruster forces only if a thruster input file path is supplied
        if self.thruster_path is not None:
            thruster_forces = self.get_active_thruster_forces(current_time)
            forces.extend(thruster_forces)
        
        
        if self.stage2_params is not None:
            thruster_forces = self.stage2_params(current_time=current_time,
                                                 front_point=self.vehicle_control_points['front'],
                                                 rear_point=self.vheicle_control_points['rear'],
                                                 **self.stage2_params)
            forces.extend(thruster_forces)
            
        return forces, row
    

    #position, velocity, acceleration variables could be either 2 or 3 element ndarrays 
    #rotation, angular velocity, angular acceleration variables could be either a float or 3 element ndarray
    #might cause some issues
    def run_2d_euler(self, sim_time, dt):
        ratio = sim_time / dt
        nearest = round(ratio)
        steps = (
            nearest
            if math.isclose(ratio, nearest, rel_tol=0.0, abs_tol=1e-9)
            else math.floor(ratio)
        )

        times = np.zeros(steps+1)

        state_init = self.state.copy() #get initial state
        states = np.zeros((steps+1, len(state_init))) #initial state could either be 2d (9 element array) or 3d (19 element array)
        states[0] = state_init

        for i in range(steps):
            current_time = i * dt
            current_state = State2D.devectorize(self.state) if isinstance(self.solver, Solver2D) else State3D.devectorize(self.state) #determine which state is used based on solver used
            forces, row = self.net_forces(current_time, current_state)
            self.log.append(row)

            com_accel, alpha = self.solver.derivative(current_state, self.vehicle, *forces)

            current_state.acceleration = com_accel
            current_state.angular_acceleration = alpha

            current_state.velocity += com_accel * dt
            current_state.angular_velocity += alpha * dt

            current_state.position += current_state.velocity * dt

            #determine if we are using a 2d or 3d solver, then find orientation
            if isinstance(self.solver, Solver2D): 
                current_state.rotation += current_state.angular_velocity * dt #solve for 2d rotation
            else:
                delta_q = qt.quaternion_from_rotation_vector(current_state.angular_velocity * dt)
                current_state.rotation = qt.normalized(qt.multiply(delta_q, current_state.rotation)) # solve for 3d rotation/orientation

            self.state = current_state.vectorize()
            times[i + 1] = (i + 1) * dt
            states[i + 1] = self.state.copy()

        return times, states
    

