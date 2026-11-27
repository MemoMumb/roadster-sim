import numpy as np

# World frame: x forward, z up, floor at z = 0.
# Works for 2D [x, z] and 3D [x, y, z] vectors.


def floor_gap(pos, velo):
    """Height and velocity of a wheel point relative to the floor (world frame)."""
    gap = pos[-1]           # height above floor (negative = compressed)
    v_normal = velo[-1]     # vertical velocity (+ up)
    v_tangent = velo[0]     # forward velocity
    return gap, v_normal, v_tangent


def support_force(gap, v_normal, k, c, mu, wheel_cmd):
    """Wheel force (F_t) and normal force (N) on one wheel."""
    if gap >= 0.0:                                   # in the air
        return 0.0, 0.0
    delta = -gap                                     # compression
    N = max(0.0, k * delta - c * v_normal)           # spring + damper, never pulls
    F_max = mu * N
    F_t = float(np.clip(wheel_cmd, -F_max, F_max))   # limited by friction
    return F_t, N


def brake_command(F_brake, v_tangent, v_eps=0.05):
    """Braking force that fades to zero as the car stops."""
    return -F_brake * np.tanh(v_tangent / v_eps)


def get_contact_forces(vehicle, positions, velocities, wheel_cmds):
    """Ground force on each wheel (world frame), same order as the inputs."""
    forces = []
    for pos, velo, cmd in zip(positions, velocities, wheel_cmds):
        gap, v_normal, _ = floor_gap(pos, velo)
        F_t, N = support_force(gap, v_normal, vehicle.k, vehicle.c, vehicle.mu, cmd)
        F = np.zeros(len(pos))
        F[0] = F_t       # forward
        F[-1] = N        # up
        forces.append(F)
    return forces