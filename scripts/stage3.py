import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from roadster.vehicle import Vehicle, ControlPoint
from roadster.planar import Solver2D, State2D
from roadster.simulation import Simulation
from roadster.force import Force
from roadster.thrusters import load_case, case_thrust

HERE = Path(__file__).resolve().parent

# Same car as Stages 1-2
m = 1800
g = 9.81
I = m * (4.5**2 + 1.2**2) / 12
points = {
    "front": ControlPoint("front", np.array([1.71, 0, -0.6]), True),
    "rear":  ControlPoint("rear",  np.array([-1.71, 0, -0.6]), True),
    "CG":    ControlPoint("CG",    np.array([0, 0, 0])),
    "front_thruster": ControlPoint("front_thruster", np.array([1.5, 0, 0])),
    "rear_thruster":  ControlPoint("rear_thruster",  np.array([-1.5, 0, 0])),
}
car = Vehicle(mass=m, inertia=np.array([I]), control_points=points)
arm = 1.5          # thruster distance from COM [m]
CASES = HERE.parent / "cases"


class FlipSim(Simulation):
    """Stage 1 simulation plus body-fixed thrusters (rotated into world axes)."""
    def __init__(self, *args, case=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.case = case

    def net_forces(self, current_time, state):
        forces, row = super().net_forces(current_time, state)
        front = case_thrust(current_time, self.case["front_thruster"])[2]   # along car's up axis
        rear = case_thrust(current_time, self.case["rear_thruster"])[2]
        R = Solver2D.rotation_matrix(state.rotation)       # body -> world
        for name, T in [("front_thruster", front), ("rear_thruster", rear)]:
            fx, fz = R @ np.array([0.0, T])
            forces.append(Force(np.array([fx, 0.0, fz]), points[name], in_world=True))
        row += [front, rear]
        return forces, row


def run(case, dt=0.001):
    start = State2D(position=[0, 0.5779], velocity=[10, 0], acceleration=[0, 0],
                    rotation=0, angular_velocity=0, angular_acceleration=0)
    sim = FlipSim(start.vectorize(), car, Solver2D(), case=case)
    t, s = sim.run_2d_euler(5, dt)
    return t, s, np.array(sim.log)


def report(name, case_file):
    case = load_case(CASES / case_file)
    t, s, log = run(case)
    theta, omega, vz = s[:, 2], s[:, 5], s[:, 4]
    airborne = (log[:, 2] == 0) & (log[:, 5] == 0)
    land = np.argmax(~airborne[1:] & airborne[:-1]) + 1
    spin = case["front_thruster"][case["front_thruster"][:, 4] < 0]   # spin-up row (front pushes down)
    couple_time = spin[0, 1] - spin[0, 0]
    end_spin = int((spin[0, 1] + couple_time) / (t[1] - t[0]))
    accel = np.hypot(s[:, 6], s[:, 7] + g) / g
    impulse = np.trapezoid(np.abs(log[:, 7]) + np.abs(log[:, 8]), log[:, 0])
    M = 2 * arm * abs(spin[0, 4])
    print(f"--- {name} (couple pulse {couple_time:.3f} s) ---")
    print(f"Rotation at end of spin-down: {theta[end_spin] / (2 * np.pi):.3f} turns")
    print(f"Orientation error at landing: {np.degrees(theta[land] - 2 * np.pi):+.1f} deg")
    print(f"Residual angular velocity: {omega[end_spin]:+.3f} rad/s")
    print(f"Touchdown: t = {t[land]:.2f} s, vz = {vz[land]:.2f} m/s")
    print(f"Peak acceleration: {accel.max():.1f} g")
    print(f"Thrust impulse: {impulse / 1000:.1f} kN*s")
    print(f"Angular impulse: spin-up {M * couple_time / 1000:.1f} kN*m*s, spin-down {M * couple_time / 1000:.1f} kN*m*s")
    return t, s, log, land


failed = report("Failed schedule", "stage3_flip_fail.csv")
good = report("Improved schedule", "stage3_flip.csv")

# Plots: failed (dashed) vs improved
plt.figure(figsize=(8, 10))
for (t, s, log, land), style, label in [(failed, "--", "failed"), (good, "-", "improved")]:
    if label == "failed":
        n = land + 300          # stop 0.3 s after the crash (model has no roof contact)
        t, s, log = t[:n], s[:n], log[:n]
    plt.subplot(5, 1, 1); plt.plot(log[:, 0], log[:, 7] / 1000, style, label=f"front ({label})")
    plt.subplot(5, 1, 2); plt.plot(t, s[:, 2] / (2 * np.pi), style, label=label)
    plt.subplot(5, 1, 3); plt.plot(t, s[:, 5], style, label=label)
    plt.subplot(5, 1, 4); plt.plot(t, s[:, 1], style, label=label)
    plt.subplot(5, 1, 5); plt.plot(log[:, 0], (log[:, 2] + log[:, 5]) / 1000, style, label=label)
plt.subplot(5, 1, 1); plt.plot(good[2][:, 0], good[2][:, 8] / 1000, ":", label="rear (improved)")
plt.ylabel("Thrust [kN]"); plt.legend(fontsize=7)
plt.subplot(5, 1, 2); plt.axhline(1, color="gray", lw=0.6); plt.ylabel("Rotation [turns]"); plt.legend()
plt.subplot(5, 1, 3); plt.ylabel("Pitch rate [rad/s]")
plt.subplot(5, 1, 4); plt.ylabel("COM height [m]")
plt.subplot(5, 1, 5); plt.ylabel("Normal load [kN]"); plt.xlabel("Time [s]")
plt.suptitle("Stage 3: frontflip, failed vs improved (+ = nose down)")
plt.tight_layout()
plt.savefig(HERE / "stage3_flip.png")

# Animation data for view_2d (viewer expects nose-up pitch, so flip the sign)
t, s, log, _ = good
anim = s.copy()
anim[:, 2] = -anim[:, 2]
np.savetxt(HERE / "output.csv", np.column_stack((t, anim)), delimiter=",")
(HERE / "obstacles.csv").unlink(missing_ok=True)   # no obstacle in this stage

# 2D animation of the improved flip (course viewer); also shows the plots above
sys.path.insert(0, str(HERE.parent))
from visualizer.roadster_2d import animate2D
out = animate2D(t, s[:, 0], s[:, 1], -s[:, 2], title="Stage 3: frontflip")