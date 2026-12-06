from roadster.dynamics_solver import DynamicsSolver
from roadster.vehicle import Vehicle
from roadster.vehicle import ControlPoint
from roadster.force import Force
import roadster.quaternion as qt
from roadster.state import State3D
from dataclasses import dataclass
import numpy as np

class Solver3D(DynamicsSolver):
    def __init__(self):
        pass

    #find acceleration and angular acceleration. acceleration and angular acceleration are both in world frame
    def derivative(self,
                   state: State3D,
                   vehicle: Vehicle, 
                   *forces: Force):

        net_force = np.zeros(3)
        moments = self.moment(state.rotation, *forces)

        for force in forces:

            #convert force to world if not already in world
            if force.in_world:
                net_force += np.asarray(force.magnitudes)
            else:
                net_force += qt.quaternion_rotation_matrix(state.rotation) @ np.asarray(force.magnitudes)

        com_acceleration = net_force / vehicle.mass
        moI = np.asarray(vehicle.inertia)
        moI = np.diag(moI)
        rotation_matrix = qt.quaternion_rotation_matrix(state.rotation) 
        moI_world = rotation_matrix @ moI @ rotation_matrix.T

        angular_velocity = state.angular_velocity
        alpha = np.linalg.solve(moI_world, moments - np.cross(angular_velocity, moI_world @ angular_velocity))
        
        return np.asarray(com_acceleration), np.asarray(alpha)

    #given the vehicle state as state, find the position and velocity of another point on the car (say a controlpoint with position "position" relative to COM) given in the world frame
    def controlpoint_kinematics(self,
                                state: State3D,
                                position: np.ndarray):

        rotation_matrix = qt.quaternion_rotation_matrix(state.rotation)

        r_pq = rotation_matrix @ position #since position is given relative to COM in in-body coordinates, need to find position relative to COM in world coordinates
        pos_world = state.position + r_pq #position relative to world origin
        velo_term = state.velocity + np.cross(state.angular_velocity, r_pq) #velocity relative to world coordinates
        
        return pos_world, velo_term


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
