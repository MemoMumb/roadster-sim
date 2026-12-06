import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from roadster.vehicle import Vehicle, ControlPoint
from roadster.planar import Solver2D, State2D
from roadster.simulation import Simulation
from roadster.contact import brake_command

HERE = Path(__file__).resolve().parent

# Car: 1800 kg, 4.5 m x 1.2 m box, wheels 1.71 m ahead/behind and 0.6 m below the COM
m = 1800
points = {
    "front": ControlPoint("front", np.array([1.71, 0, -0.6]), True),
    "rear":  ControlPoint("rear",  np.array([-1.71, 0, -0.6]), True),
    "CG":    ControlPoint("CG",    np.array([0, 0, 0])),
}
car = Vehicle(mass=m, inertia=np.array([m * (4.5**2 + 1.2**2) / 12]), control_points=points)


def run(height, time, dt, wheel_command=None):
    start = State2D(position=[0, height], velocity=[0, 0], acceleration=[0, 0],
                    rotation=0, angular_velocity=0, angular_acceleration=0)
    sim = Simulation(start.vectorize(), car, Solver2D(), wheel_command=wheel_command)
    times, states = sim.run_2d_euler(time, dt)
    return times, states, np.array(sim.log)


def drive_coast_brake(t, state):
    if t < 3:
        return 3000                                  # drive
    if t < 5:
        return 0                                     # coast
    return brake_command(4000, state.velocity[0])    # brake


# Free drop from 0.9 m, at two time steps
print("Static height (hand calc):", round(0.6 - m * 9.81 / (2 * car.k), 4), "m")
for dt in [0.001, 0.0005]:
    t, s, log = run(1.5, 3, dt)
    print(f"dt = {dt}: settled height = {s[-1, 1]:.4f} m, "
          f"max compression = {-log[:, 3].min() * 1000:.1f} mm, "
          f"peak load = {log[:, 2].max() / 1000:.1f} kN")

plt.figure(figsize=(8, 9))
plt.subplot(3, 1, 1); plt.plot(t, s[:, 1]); plt.ylabel("COM height [m]")
plt.subplot(3, 1, 2); plt.plot(log[:, 0], log[:, 2] / 1000); plt.ylabel("Normal load [kN]")
plt.subplot(3, 1, 3); plt.plot(log[:, 0], np.maximum(-log[:, 3], 0) * 1000); plt.ylabel("Compression [mm]")
plt.xlabel("Time [s]"); plt.suptitle("Free drop")
plt.tight_layout()
plt.savefig(HERE / "stage1_drop.png")

# Drive, coast, brake
t, s, log = run(0.58, 8, 0.001, wheel_command=drive_coast_brake)
print(f"Drive/brake: top speed = {s[:, 3].max():.2f} m/s, final speed = {s[-1, 3]:.3f} m/s")

plt.figure(figsize=(8, 9))
plt.subplot(4, 1, 1); plt.plot(log[:, 0], log[:, 1] / 1000); plt.ylabel("Wheel force [kN]")
plt.subplot(4, 1, 2); plt.plot(t, s[:, 3]); plt.ylabel("Speed [m/s]")
plt.subplot(4, 1, 3); plt.plot(t, np.degrees(s[:, 2])); plt.ylabel("Pitch [deg] (+ nose down)")
plt.subplot(4, 1, 4); plt.plot(log[:, 0], log[:, 2] / 1000, label="front")
plt.plot(log[:, 0], log[:, 5] / 1000, label="rear"); plt.ylabel("Normal load [kN]"); plt.legend()
plt.xlabel("Time [s]"); plt.suptitle("Drive (0-3 s), coast (3-5 s), brake (5 s+)")
plt.tight_layout()
plt.savefig(HERE / "stage1_drive_brake.png")

anim = s.copy()
anim[:, 2] = -anim[:, 2]      # viewer wants nose-up pitch
np.savetxt(HERE / "output.csv", np.column_stack((t, anim)), delimiter=",")
(HERE / "obstacles.csv").unlink(missing_ok=True)   # no obstacle in this stage

# 2D animation of drive/coast/brake (course viewer); also shows the plots above
sys.path.insert(0, str(HERE.parent))
from visualizer.roadster_2d import animate2D
out = animate2D(t, s[:, 0], s[:, 1], -s[:, 2], title="Stage 1: drive, coast, brake")