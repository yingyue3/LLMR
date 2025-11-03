import numpy as np

class BaseEnv: # Placeholder for type hinting, as per the user's provided structure
    robot: 'Robot'
    obj1: 'RigidObject'
    obj2: 'RigidObject'
    goal_position: np.ndarray

class Robot: # Placeholder for type hinting
    ee_position: np.ndarray
    gripper_openness: float

class RigidObject: # Placeholder for type hinting
    position: np.ndarray
    quaternion: np.ndarray

def compute_dense_reward(self: BaseEnv, action: np.ndarray, obs: np.ndarray) -> float:
    # Initialize total reward
    reward = 0.0

    # Define constants for reward scaling. These would typically be tuned.
    # K_REACH_BUTTON_DIST: Controls how fast the reward for reaching the button decays with distance.
    # REACH_BUTTON_REWARD_SCALE: The maximum reward for being perfectly on the button.
    K_REACH_BUTTON_DIST = 10.0
    REACH_BUTTON_REWARD_SCALE = 5.0

    # K_BUTTON_Y_ERROR: Controls how fast the reward for button Y-progress decays with error.
    # BUTTON_Y_PROGRESS_REWARD_SCALE: The maximum reward for button Y-progress before it's fully pressed.
    # BUTTON_PRESSED_BONUS: A significant bonus for successfully pressing the button.
    K_BUTTON_Y_ERROR = 5.0
    BUTTON_Y_PROGRESS_REWARD_SCALE = 20.0
    BUTTON_PRESSED_BONUS = 100.0

    # ACTION_REG_WEIGHT: Penalizes large actions to encourage smoother robot movements.
    ACTION_REG_WEIGHT = 0.01

    # --- Extract relevant positions from the environment state ---
    ee_pos = self.robot.ee_position  # 3D position of the robot's end-effector
    button_pos = self.obj1.position  # 3D position of the button (obj1)
    # The target y-coordinate for the button to be considered 'pressed'
    goal_y_pos = self.goal_position[1] 

    # --- Reward Component 1: End-effector reaching and staying close to the button ---
    # Calculate the Euclidean distance between the end-effector and the button's center.
    dist_ee_to_button = np.linalg.norm(ee_pos - button_pos)
    
    # Use an exponential decay reward: higher reward for smaller distances.
    # np.exp(-K * dist) provides a smooth, non-linear reward that incentivizes
    # getting very close and gradually reduces the incentive as the distance increases.
    reward_reach = REACH_BUTTON_REWARD_SCALE * np.exp(-K_REACH_BUTTON_DIST * dist_ee_to_button)
    reward += reward_reach

    # --- Reward Component 2: Button's y-position moving towards/past the goal ---
    # Calculate the error: positive if the button is above the goal y-coordinate,
    # negative if it's at or below the goal y-coordinate.
    button_y_error = button_pos[1] - goal_y_pos

    if button_y_error <= 0:
        # The button has been successfully pressed to or beyond the target y-coordinate.
        # Provide a significant bonus for achieving the primary goal.
        reward += BUTTON_PRESSED_BONUS
    else:
        # The button still needs to be pressed further (its y-position is above goal_y_pos).
        # Reward based on how much it still needs to be pressed, using exponential decay.
        # As button_y_error approaches 0, this reward component increases,
        # encouraging the robot to close the gap.
        reward_button_y_progress = BUTTON_Y_PROGRESS_REWARD_SCALE * np.exp(-K_BUTTON_Y_ERROR * button_y_error)
        reward += reward_button_y_progress

    # --- Reward Component 3: Action regularization ---
    # Penalize large actions to encourage smoother, more efficient movements and
    # prevent jerky or unstable behavior. The L2 norm (sum of squares) is commonly used.
    reward -= ACTION_REG_WEIGHT * np.sum(np.square(action))

    return reward
