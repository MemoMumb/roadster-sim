from dataclasses import dataclass
import numpy as np

@dataclass
class Quaternion:
    scalar: float
    vector: np.ndarray

    def __post_init__(self):
        self.vector = np.array(self.vector, dtype= float)

#hamiltonian product for quaternions q1 and q2
@staticmethod
def multiply(q1: "Quaternion", q2: "Quaternion") -> "Quaternion":
    scalar = q1.scalar * q2.scalar - np.dot(q1.vector, q2.vector)

    vector = (
            q1.scalar * q2.vector
            + q2.scalar * q1.vector
            + np.cross(q1.vector, q2.vector)
    )

    return Quaternion(scalar= float(scalar), vector=vector)

#conjugate of a quaternion
@staticmethod
def conjugate(q1: "Quaternion") -> "Quaternion":
    return Quaternion(scalar = q1.scalar, vector = -q1.vector)

#if the vehicle's orientation is already given by a quaternion q1, and v1 describes a vector in the in-body frame, this converts the vector in the in-body frame to the world frame.
@staticmethod
def rotate_by_quaternion(v1: np.ndarray, q1: "Quaternion") -> np.ndarray:
    return (Quaternion.multiply(Quaternion.multiply(q1, Quaternion(0, v1)), Quaternion.conjugate(q1))).vector

#rotate a vector v1 around an axis by an angle. output the rotated vector
@staticmethod
def quaternion_from_axisangle(axis: np.ndarray, angle: float) -> "Quaternion":
    axis_normalized = axis/np.linalg.norm(axis)
    rotation_q = Quaternion(np.cos(angle/2), axis_normalized * np.sin(angle/2))
    return rotation_q

#output a quaternion from a rotation vector, direction is rotation axis and length is angle in radians.
#pass in omega_body * dt, multiply by orientation
@staticmethod
def quaternion_from_rotation_vector(vec: np.ndarray) -> "Quaternion":
    if np.linalg.norm(vec) == 0:
        return Quaternion(1.0, np.zeros(3))
    return Quaternion.quaternion_from_axisangle(vec, np.linalg.norm(vec))

#find norm of a quaternion
@staticmethod
def norm(q1: "Quaternion") -> float:
    return np.sqrt(q1.scalar**2 + np.dot(q1.vector, q1.vector))

#normalize a quaternion
@staticmethod
def normalized(q1: "Quaternion") -> "Quaternion":
    norm = Quaternion.norm(q1)
    return Quaternion(q1.scalar/norm, q1.vector/norm)

@staticmethod
def quaternion_rotation_matrix(rotation: "Quaternion"):
    w = rotation.w
    x = rotation.x
    y = rotation.y
    z = rotation.z

    rotation_matrix = np.array([
        [1 - 2*(y**2+z**2), 2*(x*y-w*z), 2*(x*z+w*y)],
        [2*(x*y+w*z), 1-2*(x**2+z**2), 2*(y*z-w*x)],
        [2*(x*z -w*y), 2*(y*z+w*x), 1-2*(x**2+y**2)]])

    return rotation_matrix
