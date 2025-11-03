import numpy as np
# Assuming gym is imported as part of the environment setup, though not directly used in this snippet.

def compute_dense_reward(self, action: np.ndarray, obs: dict) -> float:
    """
    Computes a dense reward for pushing and opening a sliding window by its handle.

    Args:
        self: The environment instance (e.g., an instance of BaseEnv).
        action: The action taken by the robot in the current step (Box(-1, 1, (4,)).
        obs: The observation dictionary/array for the current state.
             (Not explicitly used in this reward, as all necessary info is in `self`).

    Returns:
        The computed dense reward as a float.
    """

    # --- 1. Define Reward Weights ---
    # These weights can be tuned to balance the importance of different reward components.
    W_EE_TO_HANDLE = 10.0      # Weight for end-effector proximity to the handle
    W_HANDLE_TO_GOAL = 20.0    # Weight for handle proximity to the goal position (primary objective)
    W_GRIPPER_OPENNESS = 1.0   # Weight for gripper state (penalize overly open gripper)
    W_ACTION_REG = 0.01        # Weight for action regularization (penalize large actions)

    # --- 2. Retrieve Necessary State Information ---
    # Access robot and object states from the environment instance.
    ee_position = self.robot.ee_position
    handle_position = self.obj1.position  # Assuming obj1 is the handle of the window
    goal_position = self.goal_position
    gripper_openness = self.robot.gripper_openness # Normalized, e.g., -1 for closed, 1 for open

    # --- 3. Calculate Individual Reward Components ---

    # 3.1. Reward for end-effector proximity to the handle
    # We want the end-effector to get close to the handle.
    # A negative Euclidean distance works as a dense reward signal.
    dist_ee_to_handle = np.linalg.norm(ee_position - handle_position)
    rew_ee_to_handle = -W_EE_TO_HANDLE * dist_ee_to_handle

    # 3.2. Reward for handle proximity to the goal position
    # This is the main objective: move the handle to the desired open position.
    dist_handle_to_goal = np.linalg.norm(handle_position - goal_position)
    rew_handle_to_goal = -W_HANDLE_TO_GOAL * dist_handle_to_goal

    # 3.3. Reward/Penalty for gripper openness
    # For pushing, the gripper should not be fully open.
    # We penalize `gripper_openness` values greater than 0 (which would be open).
    # If gripper_openness is <= 0 (closed or neutral), this term will be 0.
    # If it's > 0 (open), it will be a negative reward proportional to its openness.
    rew_gripper_openness = -W_GRIPPER_OPENNESS * max(0, gripper_openness)

    # 3.4. Action Regularization
    # Penalize large actions to encourage smoother movements and prevent instability.
    # np.sum(action**2) computes the squared L2 norm of the action vector.
    rew_action_reg = -W_ACTION_REG * np.sum(action**2)

    # --- 4. Sum All Components for Total Reward ---
    total_reward = (
        rew_ee_to_handle +
        rew_handle_to_goal +
        rew_gripper_openness +
        rew_action_reg
    )

    return total_reward
