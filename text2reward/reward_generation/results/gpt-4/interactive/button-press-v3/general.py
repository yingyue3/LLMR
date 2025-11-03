def compute_dense_reward(self, action, obs) -> float:
    # PART 1: Distance in y-coordinate between the end of the robot arm (gripper) and the button (goal_position)
    gripper_to_goal = np.abs(self.robot.ee_position[1] - self.goal_position[1])  # only considering y-coordinate

    # Decreasing reward as distance from goal increases
    reward_dist = -gripper_to_goal

    # PART 2: Regularization of the robot's action
    # Penalizing excessive use of action adjustments
    reward_reg = -np.linalg.norm(action)

    # PART 3: Reward or penalty for condition of gripper
    # We want the gripper to close while pressing the button, but we don't want it to close prematurely
    # We give the robot a reward for having the gripper more closed as it gets closer to the goal_position.
    if self.robot.ee_position[1] < self.goal_position[1]:  # If the gripper hasn't reached the goal_position yet
        reward_grip = 2 * (self.robot.gripper_openness - 1)  # Encourage keeping the gripper open, max reward when completely open (gripper_openness=1)
    else:
        reward_grip = 2 * (-self.robot.gripper_openness - 1)  # Encourage closing the gripper, max reward when completely closed (gripper_openness=-1)

    # Reward Calculation
    # Coefficients for these rewards can be modified. The current weighting gives equal importance to minimizing distance and having the gripper in the right state.
    reward = reward_dist + reward_reg + reward_grip

    return reward