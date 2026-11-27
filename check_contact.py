import numpy as np
from roadster.vehicle import Vehicle, ControlPoint
from roadster.contact import support_force, get_contact_forces

v = Vehicle(mass=1500, inertia=np.array([2000]), control_points={
    "front": ControlPoint("front", np.array([1.4, 0, -0.4])),
    "rear":  ControlPoint("rear",  np.array([-1.4, 0, -0.4]))})

print("in air:      ", support_force(0.05, -1.0, 400e3, 25e3, 0.9, 0))
print("compressed:  ", support_force(-0.01, 0.0, 400e3, 25e3, 0.9, 0))
print("rebounding:  ", support_force(-0.001, 2.0, 400e3, 25e3, 0.9, 0))
print("wheel capped:", support_force(-0.01, 0.0, 400e3, 25e3, 0.9, 99999))
print("2D forces:   ", get_contact_forces(v, [np.array([1, -0.01]), np.array([-1, 0.1])],
                                          [np.zeros(2), np.zeros(2)], [0, 0]))
