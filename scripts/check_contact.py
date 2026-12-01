import numpy as np
from roadster.vehicle import Vehicle, ControlPoint
from roadster.contact import support_force, wheel_force

wheel = ControlPoint("front", np.array([1.71, 0, -0.6]))
v = Vehicle(mass=100, inertia=np.array([100]), control_points={"front": wheel})

print("in air:      ", support_force(0.05, -1.0, 400e3, 25e3, 0.9, 0))
print("compressed:  ", support_force(-0.01, 0.0, 400e3, 25e3, 0.9, 0))
print("rebounding:  ", support_force(-0.001, 2.0, 400e3, 25e3, 0.9, 0))
print("wheel capped:", support_force(-0.01, 0.0, 400e3, 25e3, 0.9, 99999))
print("wheel force: ", wheel_force(v, wheel, np.array([1.71, -0.01]), np.zeros(2)).magnitudes)