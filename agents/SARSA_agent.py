class SARSAAgent:
    def __init__(self, alpha, gamma):
        self.Q = {}
        self.alpha = alpha
        self.gamma = gamma

    def update_q_table(self, state, action, reward, next_state, next_action):
        old_value = self.Q.get((state, action), 0)
        next_value = self.Q.get((next_state, next_action), 0)
        self.Q[(state, action)] = (1 - self.alpha) * old_value + self.alpha * (reward + self.gamma * next_value)
