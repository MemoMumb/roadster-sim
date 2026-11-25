from roadster.dynamics_solver import DynamicsSolver
from dataclasses import  dataclass
from vehicle import Vehicle
import numpy as np

class Solver2D(DynamicsSolver):
    def __init__(self):
        pass
    def derivative(self,
                   state: np.ndarray,
                   vehicle: Vehicle,
                   forces: np.ndarray,
                   moments: float):
        acceleration = np.asarray(forces) / vehicle.mass
        I_zz = np.asarray(vehicle.inertia).flat[0]
        alpha = moments / I_zz
        return acceleration, alpha

    @staticmethod
    def rotation_matrix(theta):
        cos = np.cos(theta)
        sin = np.sin(theta)
        r = np.array([cos, -sin],
                     [sin, cos])
        return r

    def controlpoint_kinematics(self,
                                state: State2D,
                                position: np.ndarray):
        r_body = np.array([position[0], position[2]])
        r_world = self.rotation_matrix(state.rotation) @ r_body

        pos = state.position + r_world
        velo = state.velocity + state.angular_velocity  \
            * np.array([-r_world[1] , r_world[0]])
        return pos, velo

    def moment(self, tehta, position, forces):
        r_body = np.array([position[0], position[2]])
        r_world = self.rotation_matrix(theta) # r_body
        moment = r_world[0] * forces[1] - r_world[1] * forces[0]
        return moment

@dataclass
class State2D:
    position: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray

    rotation: float
    angular_velocity: float
    angular_acceleration: float

    def vectorize(self):
        vec = np.array([self.position[0], self.position[1], self.rotation,
                        self.velocity[0], self.velocity[1], self.angular_velocity])
        return vec
    def devectorize(cls, vec):
        return cls(
            position= vec[0:2].copy(),
            rotation= vec[2],
            velocity= vec[3:5].copy(),
            angular_velocity= vec[5]])

