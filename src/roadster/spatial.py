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
        com_vec = np.array([
                        self.position[0], self.position[1], self.position[2], 
                        self.velocity[0], self.velocity[1], self.velocity[2],
                        self.acceleration[0], self.acceleration[1], self.acceleration[2],
                        
                        self.angular_acceleration[0], self.angular_acceleration[1], self.angular_acceleration[2],
                        self.angular_velocity[0], self.angular_velocity[1], self.angular_velocity[2],
                        self.rotation.scalar, self.rotation.vector[0], self.rotation.vector[1], self.rotation.vector[2]])
        return com_vec

    @classmethod
    def devectorize(cls, com_vec):
        return cls(
            position= com_vec[0:3].copy(),          
            velocity= com_vec[3:6].copy(),
            acceleration= com_vec[6:9].copy(),

            angular_acceleration= com_vec[9:12].copy(),
            angular_velocity= com_vec[12:15].copy(),
            rotation= qt.Quaternion(com_vec[15], com_vec[16:19])
            )

#perhaps this does not need to be a class?
class Solver3D(DynamicsSolver):
    def __init__(self):
        pass

    #find acceleration and angular acceleration. acceleration will be in world frame, angular acceleration will be in in-body frame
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
        rotation_matrix = qt.quaternion_rotation_matrix(state.rotation)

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
        rotation_matrix= qt.quaternion_rotation_matrix(rotation)
        net_moment_arr = np.zeros(3)
        for force in forces:

            point_rel2com = np.asarray(force.location.pos) #get r vector as position relative to center of mass (in-body frame)
            point_world = rotation_matrix @ point_rel2com #rotate the r vector using the vehicle quaternion to make it in the world frame

            #convert the force to world frame, if it is not.
            if not force.in_world:
                force_world = rotation_matrix @ np.asanyarray(force.magnitudes)
            else:
                force_world = np.asanyarray(force.magnitudes)
            
            net_moment_arr += np.cross(point_world, force_world) #find the resulting moment
        return net_moment_arr
