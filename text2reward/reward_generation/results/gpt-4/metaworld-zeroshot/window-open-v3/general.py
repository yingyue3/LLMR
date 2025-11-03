def compute_dense_reward(self, action, obs) -> float:
    """Compute reward for a given action and observation."""
    reward = 0.0

    # Distance between robot's gripper and the handle.
    gripper_handle_distance = np.linalg.norm(self.obj1.position - self.robot.ee_position)
    reward -= gripper_handle_distance

    # Prioritize more for achieving the goal state.
    # The goal state is when the handle's position equals the goal_position (window is fully open).
    handle_goal_distance = np.linalg.norm(self.obj1.position - self.goal_position)
    reward -= 10.0 * handle_goal_distance

    # penalizes the gripper being open, this entices the robot to close its grip
    # we want the gripper to be closed before it reaches to the handle, to grip the object as it arrives.
    reward -= 5.0 * (1.0 - self.robot.gripper_openness)

    # Regularization on action, to prevent too large actions.
    # Actions are 4-dimensions in this case thus we can directly take l2-norm to compute the magnitude.
    action_magnitude = np.linalg.norm(action)
    reward -= 0.1 * action_magnitude 

    return reward