from roadster.dynamics_solver import DynamicsSolver
from roadster.vehicle import Vehicle
from roadster.vehicle import ControlPoint
from roadster.force import Force
import roadster.quaternion as qt
from dataclasses import dataclass
import numpy as np

@dataclass
class State3D:
    position: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray

    rotation: qt.Quaternion
    angular_velocity: np.ndarray
    angular_acceleration: np.ndarray

    def __post_init__(self):
        self.position = np.array(self.position, dtype= float)
        self.velocity = np.array(self.velocity, dtype= float)
        self.acceleration = np.array(self.acceleration, dtype= float)

        self.angular_velocity = np.array(self.angular_velocity, dtype= float)
        self.angular_acceleration = np.array(self.angular_acceleration, dtype= float)

    def vectorize(self):
        com_vec = np.array([self.position[0], self.position[1], self.position[2], 
                        self.velocity[0], self.velocity[1], self.velocity[2],
                        self.acceleration[0], self.acceleration[1], self.acceleration[2],])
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
class Solver3D(DynamicsSolver):
    def __init__(self):
        pass

    #find acceleration and angular acceleration
    def derivative(self,
                   state: State3D,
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

    #def controlpoint_kinematics(self,
    #                            state: State2D,
    #                            position: np.ndarray):
    #    r_rel_body = np.array([position[0], position[2]])
    #    r_rel_world = self.rotation_matrix(state.rotation) @ r_rel_body
    #
    #    pos_world = state.position + r_rel_world
    #    velo_term = state.velocity + state.angular_velocity  \
    #        * np.array([r_rel_world[1] , -r_rel_world[0]])
    #    return pos_world, velo_term


    #find moment as a result of an applied force (force in world frame)
    #a force is applied on a ControlPoint object (location in in-body frame)
    #convert the location to world frame for the moment (M = r x F)
    def moment(self, theta, *forces):
        moment = 0
        for force in forces:
            r = self.rotation_matrix(theta) @ np.array([force.location.pos[0], force.location.pos[2]])
            r = np.array([r[0], 0, r[1]])
            F = force.magnitudes
            moment += np.cross(r, F)[1]
        return moment
