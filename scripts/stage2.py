import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from roadster.vehicle import Vehicle, ControlPoint
from roadster.planar import Solver2D, State2D
from roadster.simulation import Simulation
from roadster.force import Force
from roadster.thrusters import calculate_balanced_thrust, load_case, case_thrust

HERE = Path(__file__).resolve().parent

# Same car as Stage 1, plus two lift thrusters level with the COM
m = 1800
g = 9.81
points = {
    "front": ControlPoint("front", np.array([1.71, 0, -0.6]), True),
    "rear":  ControlPoint("rear",  np.array([-1.71, 0, -0.6]), True),
    "CG":    ControlPoint("CG",    np.array([0, 0, 0])),
    "front_thruster": ControlPoint("front_thruster", np.array([1.5, 0, 0])),
    "rear_thruster":  ControlPoint("rear_thruster",  np.array([-1.5, 0, 0])),
}
car = Vehicle(mass=m, inertia=np.array([m * (4.5**2 + 1.2**2) / 12]), control_points=points)

# Thrust schedule, read from the case file (see cases/stage2_jump.csv)
case = load_case(HERE.parent / "cases" / "stage2_jump.csv")

# Obstacle [x_left, width, height] and pass/fail limits
obstacle = [17.0, 2.0, 1.2]
min_clearance = 0.3     # m
max_touchdown = 2.0     # m/s


def thrust(t):
    """Thruster forces at time t (car stays level, so body up = world up)."""
    return [Force(case_thrust(t, case[name]), points[name], in_world=True)
            for name in ["front_thruster", "rear_thruster"]]


class JumpSim(Simulation):
    """Stage 1 simulation plus the Stage 2 thrusters."""
    def net_forces(self, current_time, state):
        forces, row = super().net_forces(current_time, state)
        thrusters = thrust(current_time)
        row += [thrusters[0].magnitudes[2], thrusters[1].magnitudes[2]]
        return forces + thrusters, row


start = State2D(position=[0, 0.5779], velocity=[10, 0], acceleration=[0, 0],
                rotation=0, angular_velocity=0, angular_acceleration=0)
sim = JumpSim(start.vectorize(), car, Solver2D())
t, s = sim.run_2d_euler(5, 0.001)
log = np.array(sim.log)
x, z, theta, vz = s[:, 0], s[:, 1], s[:, 2], s[:, 4]

# Results
front_T, rear_T = calculate_balanced_thrust(1.0, points["front_thruster"], points["rear_thruster"])
over = (x + 2.25 > obstacle[0]) & (x - 2.25 < obstacle[0] + obstacle[1])
clearance = (z[over] - 0.6).min() - obstacle[2]
airborne = (log[:, 2] == 0) & (log[:, 5] == 0)
landing = np.argmax(~airborne[1:] & airborne[:-1]) + 1
print(f"Thrust split front/rear: {front_T:.2f} / {rear_T:.2f}")
print(f"Peak COM height: {z.max():.2f} m")
print(f"Obstacle clearance: {clearance:.2f} m (need > {min_clearance} m)")
print(f"Touchdown: t = {t[landing]:.2f} s, vz = {vz[landing]:.2f} m/s (need < {max_touchdown} m/s)")
print(f"Max |pitch|: {np.degrees(np.abs(theta).max()):.3f} deg")

# Plots
plt.figure(figsize=(8, 10))
plt.subplot(5, 1, 1); plt.plot(log[:, 0], log[:, 7] / 1000, label="front")
plt.plot(log[:, 0], log[:, 8] / 1000, "--", label="rear"); plt.ylabel("Thrust [kN]"); plt.legend()
plt.subplot(5, 1, 2); plt.plot(x, z); plt.ylabel("COM height [m]"); plt.xlabel("x [m]")
plt.gca().add_patch(plt.Rectangle((obstacle[0], 0), obstacle[1], obstacle[2], alpha=0.3))
plt.subplot(5, 1, 3); plt.plot(t, vz); plt.ylabel("Vertical speed [m/s]")
plt.subplot(5, 1, 4); plt.plot(t, np.degrees(theta)); plt.ylabel("Pitch [deg]")
plt.subplot(5, 1, 5); plt.plot(log[:, 0], log[:, 2] / 1000, label="front")
plt.plot(log[:, 0], log[:, 5] / 1000, "--", label="rear"); plt.ylabel("Normal load [kN]")
plt.xlabel("Time [s]"); plt.legend()
plt.suptitle("Stage 2: thruster jump")
plt.tight_layout()
plt.savefig(HERE / "stage2_jump.png")

anim = s.copy()
anim[:, 2] = -anim[:, 2]      # viewer wants nose-up pitch
np.savetxt(HERE / "output.csv", np.column_stack((t, anim)), delimiter=",")
np.savetxt(HERE / "obstacles.csv", [obstacle], delimiter=",")   # box for view_2d

# 2D animation with the obstacle (course viewer); also shows the plots above
sys.path.insert(0, str(HERE.parent))
from visualizer.roadster_2d import animate2D
out = animate2D(t, x, z, -theta, obstacles=[obstacle], title="Stage 2: thruster jump")