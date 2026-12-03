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


    @staticmethod
    def quaternion_rotation_matrix(rotation: qt.Quaternion):
        w = rotation.w
        x = rotation.x
        y = rotation.y
        z = rotation.z

        rotation_matrix = np.array([
            [1 - 2*(y**2+z**2), 2*(x*y-w*z), 2*(x*z+w*y)],
            [2*(x*y+w*z), 1-2*(x**2+z**2), 2*(y*z-w*x)],
            [2*(x*z -w*y), 2*(y*z+w*x), 1-2*(x**2+y**2)]])

        return rotation_matrix
    #find acceleration and angular acceleration
    def derivative(self,
                   state: State3D,
                   vehicle: Vehicle, 
                   *forces: Force):

        net_force = np.zeros(3)
        moments = self.moment(state.rotation, *forces)

        for force in forces:
            net_force += np.asarray(force.magnitudes)

        com_acceleration = net_force / vehicle.mass
        moI = np.asarray(vehicle.inertia)
        moI = np.diag(moI)
        moI_world = rotation_matrix @ moI @ rotation_matrix.T
        rotation_matrix = self.quaternion_rotation_matrix(state.rotation)

        angular_velocity = state.angular_velocity
        alpha = np.linalg.solve(moI_world, moments - np.cross(angular_velocity, moI_world @ angular_velocity))
        
        return np.asarray(com_acceleration), np.asarray(alpha)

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
    def moment(self,
               rotation: qt.Quaternion, 
               *forces):
        rotation_matrix= self.quaternion_rotation_matrix(rotation)
        net_moment_arr = np.zeros(3)
        for force in forces:
            point_rel2com = np.asarray(force.location.pos)
            point_rel2com = rotation_matrix @ point_rel2com

            force_world_frame = np.asanyarray(force.magnitudes)
            net_moment_arr += np.cross(point_rel2com, force_world_frame)
        return net_moment_arr
