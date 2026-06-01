class ExpectedSARSAAgent:
    def __init__(self, alpha, gamma):
        self.Q = {}
        self.alpha = alpha
        self.gamma = gamma

    def update_q_table(self, state, action, reward, next_state, epsilon):
        old_value = self.Q.get((state, action), 0)

        # Get all Q-values for next_state
        next_q_vals = [self.Q.get((next_state, a), 0) for a in range(4)]
        next_max = max(next_q_vals)   # If 1 - epsilon (Exploit)
        next_mean = sum(next_q_vals) / 4   # If epsilon (Epxplore)
        # Expected value under epsilon-greedy
        expected_next = epsilon * next_mean + (1 - epsilon) * next_max

        self.Q[(state, action)] = (1 - self.alpha) * old_value + self.alpha * (reward + self.gamma * expected_next)