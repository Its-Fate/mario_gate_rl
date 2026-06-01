class QLearningAgent:
    def __init__(self, alpha, gamma):
        self.Q = {}
        self.alpha = alpha
        self.gamma = gamma

    def update_q_table(self, state, action, reward, next_state, epsilon):
        old_value = self.Q.get((state, action), 0)

        next_q_vals = [self.Q.get((next_state, a), 0) for a in range(4)]
        next_max = max(next_q_vals)

        self.Q[(state, action)] = (1 - self.alpha) * old_value + self.alpha * (reward + self.gamma * next_max)