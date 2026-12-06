from abc import ABC, abstractmethod
from dataclasses import dataclass
import roadster.quaternion as qt
import numpy as np

class State(ABC):
    @abstractmethod
    def vectorize(self):
        pass

    @classmethod 
    def devectorize(self):
        pass

@dataclass
class State2D(State):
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

@dataclass
class State3D(State):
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