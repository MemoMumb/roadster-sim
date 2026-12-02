from roadster.dynamics_solver import DynamicsSolver
from roadster.vehicle import Vehicle
from roadster.vehicle import ControlPoint
from roadster.force import Force
from dataclasses import dataclass
import numpy as np

@dataclass
class State2D:
    position: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray

    rotation: float
    angular_velocity: float
    angular_acceleration: float

    def __post_init__(self):
        self.position = np.array(self.position, dtype= float)
        self.velocity = np.array(self.velocity, dtype= float)
        self.acceleration = np.array(self.acceleration, dtype= float)

    def vectorize(self):
        com_vec = np.array([self.position[0], self.position[1], self.rotation,
                        self.velocity[0], self.velocity[1], self.angular_velocity, 
                        self.acceleration[0], self.acceleration[1], self.angular_acceleration])
        return com_vec

    @classmethod
    def devectorize(cls, com_vec):
        return cls(
            position= com_vec[0:2].copy(),
            rotation= com_vec[2],
            
            velocity= com_vec[3:5].copy(),
            angular_velocity= com_vec[5],

            acceleration= com_vec[6:8].copy(),
            angular_acceleration= com_vec[8]
            )

#perhaps this does not need to be a class?
class Solver2D(DynamicsSolver):
    def __init__(self):
        pass

    #find acceleration and angular acceleration
    def derivative(self,
                   state: State2D,
                   vehicle: Vehicle, 
                   *forces: Force):

        net_force = np.zeros(3)
        moments = self.moment(state.rotation, *forces)

        for force in forces:
            net_force += force.magnitudes

        acceleration = net_force / vehicle.mass
        I_zz = np.asarray(vehicle.inertia).flat[0]
        
        alpha = moments / I_zz
        
        return np.array([acceleration[0], acceleration[2]]), alpha

    @staticmethod
    def rotation_matrix(theta):
        cos = np.cos(theta)
        sin = np.sin(theta)
        r = np.array([[cos, sin],
                     [-sin, cos]])
        return r

    def controlpoint_kinematics(self,
                                state: State2D,
                                position: np.ndarray):
        r_rel_body = np.array([position[0], position[2]])
        r_rel_world = self.rotation_matrix(state.rotation) @ r_rel_body

        pos_world = state.position + r_rel_world
        velo_term = state.velocity + state.angular_velocity  \
            * np.array([r_rel_world[1] , -r_rel_world[0]])
        return pos_world, velo_term


    #find moment as a result of an applied force (force in world frame)
    #a force is applied on a ControlPoint object (location in in-body frame)
    #convert the location to world frame for the moment (M = r x F)
    def moment(self, theta, *forces):
        moment = 0
        for force in forces:
            if force.in_world:
                r = self.rotation_matrix(theta) @ np.array([force.location.pos[0], force.location.pos[2]])
                r = np.array([r[0], 0, r[1]])
                F = force.magnitudes
            else:
                r = np.array([force.location.pos[0], 0, force.location.pos[2]])
                F = force.magnitudes
            moment += np.cross(r, F)[1]
        return moment
