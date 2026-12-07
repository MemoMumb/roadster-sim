"""Demonstrate the Dzhanibekov effect with Stage 4's roadster box."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import roadster.quaternion as qt
from roadster.simulation import Simulation
from roadster.spatial import Solver3D
from roadster.state import State3D
from roadster.vehicle import ControlPoint, Vehicle


def main():
    mass = 1800
    dims = (4.5, 2.0, 1.2)
    length, width, height = dims
    inertia = mass / 12 * np.array([
        width**2 + height**2,
        length**2 + height**2,
        length**2 + width**2,
    ])

    # Gravity acts through the center of mass, producing zero torque.
    zero = np.zeros(3)
    car = Vehicle(mass, inertia, {"CG": ControlPoint("CG", zero)})
    start = State3D(
        position=zero,
        velocity=zero,
        acceleration=zero,
        rotation=qt.Quaternion(1.0, zero),
        angular_velocity=[0.06, 6.0, 0.0],  # Pitch spin with a small roll perturbation.
        angular_acceleration=zero,
    )
    sim = Simulation(start.vectorize(), car, Solver3D())
    t, states = sim.run_2d_euler(10.0, 0.00025)

    rotations = np.array([
        qt.quaternion_rotation_matrix(qt.Quaternion(q[0], q[1:]))
        for q in states[:, 15:19]
    ])
    body_rates = np.einsum("nji,nj->ni", rotations, states[:, 12:15])
    initial_momentum = rotations[0] @ (inertia * body_rates[0])
    momentum_direction = initial_momentum / np.linalg.norm(initial_momentum)
    pitch_alignment = rotations[:, :, 1] @ momentum_direction

    fig, (rates, alignment) = plt.subplots(
        2, 1, figsize=(8, 6), sharex=True, layout="constrained"
    )
    rates.plot(t, body_rates)
    rates.set_ylabel("Body angular rate [rad/s]")
    rates.legend(["Roll", "Pitch", "Yaw"])
    alignment.plot(t, pitch_alignment, color="C1")
    alignment.axhline(0, color="0.5", linestyle="--")
    alignment.set(xlabel="Time [s]", ylabel="Pitch axis alignment\nwith angular momentum")
    fig.suptitle("Dzhanibekov effect")

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from visualizer.roadster_3d import animate3D

    # Show the car in its falling COM frame using the viewer's body-axis convention.
    position = np.tile([0.0, 0.0, 3.0], (len(t), 1))
    viewer_rotations = rotations @ np.diag([1, -1, -1])
    animate3D(t, position, viewer_rotations, attitude_type="matrix", dims=dims,
              title="Dzhanibekov effect")


if __name__ == "__main__":
    main()
