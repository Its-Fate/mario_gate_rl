# Imports
import gymnasium as gym
import random


# Define a class for the environment
class MarioGateEnv(gym.Env):
    def __init__(self, N=3, M=5, fixed_layout=True):

        # Call the __init__ method parent class (gym.Env)
        super().__init__()

        # Define the grid dimensions
        self.N = N
        self.M = M

        # Define variables to track the performance
        self.goal_reached = False
        self.coins_found = 0

        # Define layout generation settings
        self.fixed_layout = fixed_layout
        self.layout_generated = False

        # Define the positions
        self.mario_pos = None
        self.gate_pos = None
        self.coins_pos = []
        self.coins_pos_stored = []
        self.obstacle_pos = []

        # Define the state space
        self.observation_space = gym.spaces.MultiDiscrete([self.N, self.M])

        # Define the action space
        # We will assume 0 = Up, 1 = Down, 2 = Left, 3 = Right
        self.action_space = gym.spaces.Discrete(4)

        # Track the number of states in each episode
        self.step_num = 0
        self.max_step = self.N * self.M * 3

        # Call reset to finish initialazion
        self.reset()

    # Generate a new layout
    def _generate_layout(self):
        # Check for collusion when assigning each attribute

        # Gate
        self.gate_pos = (self.N - 1, self.M - 1)
        '''pos = (random.randint(0, self.N - 1), random.randint(0, self.M - 1))
        while pos == (0, 0):
            pos = (random.randint(0, self.N - 1), random.randint(0, self.M - 1))
        self.gate_pos = pos'''

        # Obstacle
        '''self.obstacle_pos = [(1,1), (1,4), (3,1), (3,2), (3,4)]'''
        self.obstacle_pos = []
        obstacle_num = random.randint(1, (self.N * self.M) // 4)
        for _ in range(obstacle_num):
            pos = (random.randint(1, self.N - 1), random.randint(1, self.M - 1))
            if pos != self.mario_pos and pos != self.gate_pos and pos not in self.obstacle_pos:
                self.obstacle_pos.append(pos)

        # Coin
        '''self.coins_pos = [(2,1), (2,3), (3,3), (4,2)]'''
        self.coins_pos = []
        coins_num = random.randint(1, (self.N * self.M) // 4)
        for _ in range(coins_num):
            pos = (random.randint(1, self.N - 1), random.randint(1, self.M - 1))
            if pos != self.mario_pos and pos != self.gate_pos and pos not in self.obstacle_pos and pos not in self.coins_pos:
                self.coins_pos.append(pos)
        self.coins_pos_stored = self.coins_pos.copy()

    # Reset all the positions
    def reset(self, seed=None):
        self.mario_pos = (0, 0)
        self.step_num = 0
        self.coins_found = 0
        self.goal_reached = False
        self.coins_pos = self.coins_pos_stored.copy()

        # Check to see if the layout is already generated and the layout is fixed; if not generate layout
        if not self.fixed_layout or not self.layout_generated:
            self._generate_layout()
            self.layout_generated = True
          
        observation = self.mario_pos
        info = {}

        return observation, info
    
    def step(self, action):
        self.step_num += 1

        # Unpack current state
        row, col = self.mario_pos

        # Calculate the new state
        if action == 0:
            new_row, new_col = (row - 1, col)  # Up
        elif action == 1:
            new_row, new_col = (row + 1, col)  # Down
        elif action == 2:
            new_row, new_col = (row, col - 1)  # Left
        elif action == 3:
            new_row, new_col = (row, col + 1)  # Right

        # Apply the action if in range
        if 0 <= new_row < self.N and 0 <= new_col < self.M:
            self.mario_pos = (new_row, new_col)

            # Calculate reward
            if self.mario_pos == self.gate_pos:
                reward = 100
                self.goal_reached = True
            elif self.mario_pos in self.coins_pos:
                reward = 10
                self.coins_found += 1
                self.coins_pos.remove(self.mario_pos)
            elif self.mario_pos in self.obstacle_pos:
                reward = -50
            else:
                reward = -1
        
        else:
            reward = -50

        # Determine "done"; whether the episode has ended
        if (self.mario_pos == self.gate_pos or 
            self.mario_pos in self.obstacle_pos or
            self.step_num > self.max_step):
            done = True
        else:
            done = False

        return self.mario_pos, reward, done
    
    # Show the layout using charcters
    def render(self):
        for i in range(self.N):
            for j in range(self.M):
                if (i, j) == self.mario_pos:       # Mario = M
                    print('M', end=' ')
                elif (i, j) in self.obstacle_pos:  # Obsticale = O
                    print('O', end=' ')
                elif (i, j) in self.coins_pos:     # Coin = C
                    print('C', end=' ')
                elif (i, j) == self.gate_pos:      # Goal = G
                    print('G', end=' ')
                else:                              # Empty = #
                    print('#', end=' ')  
            print()