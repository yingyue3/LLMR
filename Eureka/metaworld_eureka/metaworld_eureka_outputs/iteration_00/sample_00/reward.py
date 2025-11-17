def compute_dense_reward(self, action, obs) -> float:
    # We will use Euclidean distance for distance calculations
    def dist(x, y):
        return np.linalg.norm(np.array(x) - np.array(y))

    # How far is the end effector from the object handle
    distance_to_obj_handle = dist(self.robot.ee_position, self.obj1.position)
    
    # How the window state is different from the goal state
    window_state_difference = dist(self.obj2.quaternion, self.goal_position)

    # Regularization parameter to avoid unsmooth movements or extreme actions. 
    # When the gripper openness value changes drastically from one step to another, or if an action value is at its extreme end.
    action_reg = np.square(action).sum()

    # We multiply by a negative sign since distance_to_obj_handle and window_state_difference need to be minimized, while action_reg needs to be kept tamed.
    reward = -distance_to_obj_handle - window_state_difference - 0.001 * action_reg

    # The reward is a combination of all the factors.
    return reward
