import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import roadster.quaternion as qt
from roadster.vehicle import Vehicle, ControlPoint
from roadster.spatial import Solver3D
from roadster.state import State3D
from roadster.simulation import Simulation
from roadster.force import Force
from roadster.thrusters import load_case, case_thrust

HERE = Path(__file__).resolve().parent

# Car: 1800 kg, 4.5 m x 2.0 m x 1.2 m box, COM at center.
# Body axes: x forward, y left, z up (world axes are the same when upright).
m, g = 1800, 9.81
L, W, H = 4.5, 2.0, 1.2
inertia = np.array([m * (W**2 + H**2) / 12,     # roll  (about x)
                    m * (L**2 + H**2) / 12,     # pitch (about y)
                    m * (L**2 + W**2) / 12])    # yaw   (about z)

points = {"CG": ControlPoint("CG", np.zeros(3))}
for name, x, y in [("FL", 1.71, 0.8), ("FR", 1.71, -0.8), ("RL", -1.71, 0.8), ("RR", -1.71, -0.8)]:
    points[name] = ControlPoint(name, np.array([x, y, -0.6]), True)          # wheels
    points["T" + name] = ControlPoint("T" + name, np.array([1.5 * np.sign(x), y, 0.0]))  # thrusters
thrusters = ["TFL", "TFR", "TRL", "TRR"]
car = Vehicle(mass=m, inertia=inertia, control_points=points)
# Thrust schedule, read from the case file (see cases/stage4_roll.csv)
case = load_case(HERE.parent / "cases" / "stage4_roll.csv")


class RollSim(Simulation):
    """Simulation plus body-fixed thrusters (Solver3D rotates them to world)."""
    def net_forces(self, current_time, state):
        forces, row = super().net_forces(current_time, state)
        T = [case_thrust(current_time, case[name])[2] for name in thrusters]   # along car's up axis
        for name, Ti in zip(thrusters, T):
            forces.append(Force(np.array([0.0, 0.0, Ti]), points[name], in_world=False))
        row += T
        return forces, row


def run(dt=0.001):
    z0 = 0.6 - m * g / (4 * car.k)               # resting ride height
    start = State3D(position=[0, 0, z0], velocity=[10, 0, 0], acceleration=[0, 0, 0],
                    rotation=qt.Quaternion(1.0, [0, 0, 0]),
                    angular_velocity=[0, 0, 0], angular_acceleration=[0, 0, 0])
    sim = RollSim(start.vectorize(), car, Solver3D())
    t, s = sim.run_2d_euler(5, dt)
    return t, s, np.array(sim.log)


def rotation_matrices(s):
    return np.array([qt.quaternion_rotation_matrix(qt.Quaternion(q[0], q[1:])) for q in s[:, 15:19]])


def roll_pitch_yaw(R):
    """Body 3-2-1 angles in the viewer's convention:
    +roll lowers the right side, +pitch lifts the nose, +yaw turns right."""
    roll = np.unwrap(np.arctan2(R[:, 2, 1], R[:, 2, 2]))
    pitch = np.arcsin(np.clip(R[:, 2, 0], -1, 1))
    yaw = np.arctan2(-R[:, 1, 0], R[:, 0, 0])
    return roll, pitch, yaw


t, s, log = run()
R = rotation_matrices(s)
roll, pitch, yaw = roll_pitch_yaw(R)
w_world = s[:, 12:15]
w_body = np.einsum("nji,nj->ni", R, w_world)                 # R^T w
I_world = R @ np.diag(inertia) @ R.transpose(0, 2, 1)
H_world = np.einsum("nij,nj->ni", I_world, w_world)           # angular momentum
loads = log[:, [2, 5, 8, 11]]
airborne = loads.sum(axis=1) == 0
land = np.argmax(~airborne[1:] & airborne[:-1]) + 1
spin_down = case["TFL"][case["TFL"][:, 4] < 0]                  # spin-down row (left side pushes down)
end_spin = int(spin_down[0, 1] / (t[1] - t[0]))

# Obstacle: a parked car across the path [xmin, ymin, zmin, length, width, height]
obstacle = [17.0, -1.0, 0.0, 2.0, 2.0, 1.2]
corners = np.array([[sx * L / 2, sy * W / 2, sz * H / 2] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
world_corners = s[:, None, 0:3] + np.einsum("nij,kj->nki", R, corners)
over = (world_corners[:, :, 0].max(1) > obstacle[0]) & (world_corners[:, :, 0].min(1) < obstacle[0] + obstacle[3])
clearance = world_corners[over, :, 2].min() - obstacle[5]

print(f"Roll at end of spin-down: {roll[end_spin] / (2 * np.pi):.3f} turns")
print(f"Roll error at landing: {np.degrees(roll[land] - 2 * np.pi):+.1f} deg")
print(f"Max |pitch|: {np.degrees(np.abs(pitch).max()):.2f} deg, max |yaw|: {np.degrees(np.abs(yaw).max()):.2f} deg")
print(f"Residual roll rate: {w_body[end_spin, 0]:+.3f} rad/s")
print(f"Obstacle clearance: {clearance:.2f} m")
print(f"Touchdown: t = {t[land]:.2f} s, vz = {s[land, 5]:.2f} m/s")

# Plots
fig, ax = plt.subplots(6, 1, figsize=(8, 13), sharex=True)
for i, n in enumerate(thrusters):
    ax[0].plot(log[:, 0], log[:, 13 + i] / 1000, label=n)
ax[0].set_ylabel("Thrust [kN]"); ax[0].legend(ncol=4, fontsize=7)
ax[1].plot(t, np.degrees(roll), label="roll"); ax[1].plot(t, np.degrees(pitch), label="pitch")
ax[1].plot(t, np.degrees(yaw), label="yaw"); ax[1].set_ylabel("Angle [deg]"); ax[1].legend()
ax[2].plot(t, w_body); ax[2].set_ylabel("Body rate [rad/s]"); ax[2].legend(["p (roll)", "q", "r"])
ax[3].plot(t, H_world / 1000); ax[3].set_ylabel("Ang. momentum [kN m s]"); ax[3].legend(["Hx", "Hy", "Hz"])
ax[4].plot(t, s[:, 2], label="z"); ax[4].plot(t, s[:, 1], label="y"); ax[4].set_ylabel("COM [m]"); ax[4].legend()
ax[5].plot(log[:, 0], loads / 1000); ax[5].set_ylabel("Wheel load [kN]"); ax[5].legend(["FL", "FR", "RL", "RR"], ncol=4, fontsize=7)
ax[5].set_xlabel("Time [s]")
fig.suptitle("Stage 4: 3D roll (kickflip)")
fig.tight_layout()
fig.savefig(HERE / "stage4_roll.png")

# 3D animation with the course viewer (every 10th sample is plenty for playback)
sys.path.insert(0, str(HERE.parent))
from visualizer.roadster_3d import animate3D
attitude = np.column_stack((roll, pitch, yaw))
out = animate3D(t[::10], s[::10, 0:3], attitude[::10], obstacles=[obstacle],
                title="Stage 4: 3D roll (kickflip)")