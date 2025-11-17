def compute_dense_reward(self, action, obs) -> float:
    import numpy as np

    # Calculate the distance between the robot gripper and the handle (obj1)
    grip_obj1_dist = np.linalg.norm(self.robot.ee_position - self.obj1.position)
    
    # Calculate the difference between the current handle (obj1) position and target (obj2) position.
    obj1_obj2_dist = np.linalg.norm(self.obj1.position - self.obj2.position)
    
    # Computing the regularization part for the action.
    # This regularization encourages the RL-agent to accomplish tasks with minimal movement.
    # We assume action_rescale is a vector that scales action to its original domain.
    action_reg = np.linalg.norm(action / self.action_rescale) ** 2 
    
    # Combine different parts to form the total reward.
    # Here we assume that there are predefined weights w1, w2 and w3 to balance the three parts.
    reward = -1.0 * (self.w1 * grip_obj1_dist + self.w2 * obj1_obj2_dist + self.w3 * action_reg)
    
    # Since the reward is usually a scalar and we're using RL, we may want to maximize the reward; 
    # therefore, the reward is the negative sum of distances and action regularization: 
    # the smaller the distances and action cost, the larger the negative reward, meaning a higher "reward" for the RL agent.
    
    
    # Note that this function will give a dense reward signal, meaning it gives meaningful feedback at each timestep. 
    # In other cases, a sparse reward (e.g., 0/1 indicating failure/success) might be used, 
    # but dense rewards often make training easier.
    
    return reward
