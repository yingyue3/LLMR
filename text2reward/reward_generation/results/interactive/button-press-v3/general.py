def compute_dense_reward(self, action: np.ndarray, obs) -> float:
    # Threshold for a successful button press
    button_press_threshold = 0.05  # this can be adjusted

    # PART 1: Distance between the end of the robot arm (gripper) and the button (goal) in y direction
    distance_gripper_to_goal_y = abs(self.robot.ee_position[1] - self.goal_position[1])

    # Lower the distance, higher should be the reward
    reward_dist = -distance_gripper_to_goal_y

    # PART 2: Regularization of the robot's action
    # We penalize high action values to encourage smaller, smoother movements
    action_cost = -np.sum(np.square(action))

    # PART 3: Check if the robot's gripper is in a position to press the button
    # If the gripper is in a closed state and in close proximity to button (less than the threshold), it can press the button
    if distance_gripper_to_goal_y < button_press_threshold and self.robot.gripper_openness <= 0:
        button_press_reward = 1.0  # reward for successful button press
    else:
        button_press_reward = 0.0  # no reward if button press conditions are not met
        
    # Total Reward Calculation
    # Coefficients for these rewards can be tuned as per the importance of the each reward part.
    reward = reward_dist + action_cost + button_press_reward

    return reward