import numpy as np
import pandas as pd

from roadster.force import Force



def create_thruster_force(force_vector, control_point):

  force_vector = np.array(force_vector, dtype=float)
  return Force(force_vector, control_point)


def get_active_thruster_forces(commands, id_map, control_points, current_time):

  forces = []

  reverse_id_map = {v: k for k, v in id_map.items()}

  for command in commands:
    controlpoint_id = command[0]
    start_time = command[1]
    end_time = command[2]

    if start_time <= current_time < end_time:
      controlpoint_name = reverse_id_map[controlpoint_id]
      control_point = control_points[controlpoint_name]

      force_vector = command[3:6]

      force = create_thruster_force(force_vector, control_point)
      forces.append(force)

  return forces


def calculate_balanced_thrust(total_thrust, front_point, rear_point):

  front_x = front_point.pos[0]
  rear_x = rear_point.pos[0]

  denominator = front_x - rear_x

  front_thrust = -rear_x / denominator * total_thrust
  rear_thrust = front_x / denominator * total_thrust

  return front_thrust, rear_thrust


def create_balanced_thruster_forces(total_thrust, front_point, rear_point, theta=0.0):


  front_thrust, rear_thrust = calculate_balanced_thrust(total_thrust, front_point, rear_point)

  direction = np.array([np.sin(theta), 0.0, np.cos(theta)])

  front_force = create_thruster_force(front_thrust * direction, front_point)
  rear_force = create_thruster_force(rear_thrust * direction, rear_point)

  return [front_force, rear_force]


def thrust_pulse(current_time, start_time, end_time, ramp_time, max_thrust):

  if current_time < start_time or current_time > end_time:
    return 0.0

  if current_time < start_time + ramp_time:
    progress = (current_time - start_time) / ramp_time
    return max_thrust * 0.5 * (1 - np.cos(np.pi * progress))

  if current_time > end_time - ramp_time:
    progress = (end_time - current_time) / ramp_time
    return max_thrust * 0.5 * (1-np.cos(np.pi * progress))

  return max_thrust


def stage2_thruster_forces(current_time, front_point, rear_point, launch_start, launch_end, landing_start, landing_end, launch_thrust, landing_thrust, ramp_time, theta=0.0):


  lift = thrust_pulse(current_time, launch_start, launch_end, ramp_time, launch_thrust)

  landing = thrust_pulse(current_time, landing_start, landing_end, ramp_time, landing_thrust)

  total_thrust = lift + landing

  return create_balanced_thruster_forces(total_thrust, front_point, rear_point, theta)



def load_case(path):
  """Read a thrust case CSV -> {thruster name: rows of [start, end, fx, fy, fz]}."""
  table = pd.read_csv(path, skipinitialspace=True)
  return {name: rows.iloc[:, 1:].to_numpy(float) for name, rows in table.groupby("controlpoint")}


def case_thrust(current_time, rows, ramp_time=0.05):
  """Body-frame thrust [fx, fy, fz] of one thruster at this time, from its case rows [N]."""
  total = np.zeros(3)
  for start, end, fx, fy, fz in rows:
    total += thrust_pulse(current_time, start, end, ramp_time, 1.0) * np.array([fx, fy, fz])
  return total