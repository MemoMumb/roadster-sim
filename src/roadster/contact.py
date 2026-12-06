import numpy as np
from roadster.force import Force

# x forward, z up, floor at z = 0


def floor_gap(pos, velo):
    """Wheel height and velocity relative to the floor."""
    gap = pos[-1]           # height (negative = pressed into floor)
    v_normal = velo[-1]     # up/down speed
    v_tangent = velo[0]     # forward speed
    return gap, v_normal, v_tangent


def support_force(gap, v_normal, k, c, mu, wheel_cmd):
    """Forward force and up force on one wheel."""
    if gap >= 0.0:                                   # in the air
        return 0.0, 0.0
    N = max(0.0, k * (-gap) - c * v_normal)          # spring + damper, never pulls
    F_t = float(np.clip(wheel_cmd, -mu * N, mu * N)) # limited by friction
    return F_t, N


def brake_command(F_brake, v_tangent, v_eps=0.05):
    """Brake force that goes to zero when the car stops."""
    return -F_brake * np.tanh(v_tangent / v_eps)

#wheel forces are defined in_world
def wheel_force(vehicle, wheel, pos, velo, wheel_cmd=0.0):
    """Ground force on one wheel."""
    gap, v_normal, _ = floor_gap(pos, velo)
    F_t, N = support_force(gap, v_normal, vehicle.k, vehicle.c, vehicle.mu, wheel_cmd)
    return Force(np.array([F_t, 0.0, N]), wheel, in_world = True)