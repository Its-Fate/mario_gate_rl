from envs.mario_gate_env import MarioGateEnv
from agents.SARSA_agent import SARSAAgent
from agents.q_learning_agent import QLearningAgent
from agents.expected_SARSA_agent import ExpectedSARSAAgent
from train import train_agent
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
import random
import time
import json

# Initilize variables
my_env = MarioGateEnv(5, 5)
num_episode = 3000
test_num_episode = 20
alpha = 0.1
gamma = 0.99
epsilon = 0.9
epsilon_decay = 0.999
min_epsilon = 0.01
reward_per_episode = {'SARSA': [], 'QLearning': [], 'ExpectedSARSA': []}
step_per_episode = {'SARSA': [], 'QLearning': [], 'ExpectedSARSA': []}
policies = {}
pol_eval_reward = {}
pol_eval_step = {}

sarsa = SARSAAgent(alpha, gamma)
q_learning = QLearningAgent(alpha, gamma)
e_sarsa = ExpectedSARSAAgent(alpha, gamma)
agents = {'SARSA': sarsa, 
          'QLearning': q_learning, 
          'ExpectedSARSA': e_sarsa}


# Calculate a policy based on saved Q-tables
def get_policy(name):
    policy = {}

    # Load the file into a Pyhton dictionary
    filename = f"q_tables/q_table_{name}.json"
    with open(filename, 'r') as f:
        loaded = json.load(f)
        q_table = {eval(k): v for k, v in loaded.items()}

    # For all states and actions, find the best pairs
    for i in range(my_env.N):
        for j in range(my_env.M):
            best_value = float('-inf')
            best_actions = []  # Default action (Down)
            state = (i, j)

            for a in range(4):
                q_val = q_table.get((state, a), 0)   # Default 0
                if q_val > best_value:
                    best_value = q_val
                    best_actions = [a]
                elif q_val == best_value:
                    best_actions.append(a)

            action = random.choice(best_actions)

            policy[state] = action

    return policy

# Evaluate the policy
def policy_evaluation(name):
    state, _ = my_env.reset()
    done = False
    episode_reward = 0

    while not done:
        # Choose action based on policy
        action = policies[name][state]
        next_state, reward, done = my_env.step(action)
        episode_reward += reward

        state = next_state

    pol_eval_reward[name] = episode_reward
    pol_eval_step[name] = my_env.step_num

# Evaluate the agent
def agent_evaluation(name):
    test_rewards = []
    test_is_goal = 0
    test_paths = []
    test_time = []
    test_steps = []

    for _ in range(test_num_episode):
        test_env = MarioGateEnv(5, 5)
        state, _ = test_env.reset()
        test_env.render()

        done = False
        total_reward = 0
        path = []

        start = time.time()
        while not done:
            path.append(state)

            # Choose action based on policy (greedy action)
            action = policies[name][state]
            next_state, reward, done = test_env.step(action)
            total_reward += reward
            

            state = next_state
        end = time.time()

        test_rewards.append(total_reward)
        if test_env.goal_reached:
            test_is_goal += 1
        test_paths.append(path)
        test_time.append(f"{(end - start):.2e}")
        test_steps.append(test_env.step_num)

    return test_rewards, test_is_goal, test_paths, test_time, test_steps
            

        

if __name__ == "__main__":
    for name, agent in agents.items():
        
        # Train
        reward_per_episode[name], step_per_episode[name] = train_agent(agent, name, num_episode, epsilon, epsilon_decay, min_epsilon, my_env)

        # Get Policy
        policies[name] = get_policy(name)

        # Evaluate each
        policy_evaluation(name)
    _, _ = my_env.reset()
    my_env.render()
    print(f"Policy Reward: {pol_eval_reward} and Policy Step Count: {pol_eval_step}")

    # Compare the average reward for each agent
    avg_SARSA_reward = sum(reward_per_episode['SARSA']) / num_episode
    avg_q_learning_reward = sum(reward_per_episode['QLearning']) / num_episode
    avg_e_SARSA_reward = sum(reward_per_episode['ExpectedSARSA']) / num_episode

    plt.bar(['SARSA', 'Q-Learning', 'Expected SARSA'],
            [avg_SARSA_reward, avg_q_learning_reward, avg_e_SARSA_reward],
            color=['blue', 'orange', 'green'])
    plt.title('Average Reward per Episode')
    plt.ylabel('Average Reward')
    plt.show()

    #Compare the average step count for each agent
    avg_SARSA_step = sum(step_per_episode['SARSA']) / num_episode
    avg_q_learning_step = sum(step_per_episode['QLearning']) / num_episode
    avg_e_SARSA_step = sum(step_per_episode['ExpectedSARSA']) / num_episode

    plt.bar(['SARSA', 'Q-Learning', 'Expected SARSA'],
            [avg_SARSA_step, avg_q_learning_step, avg_e_SARSA_step],
            color=['blue', 'orange', 'green'])
    plt.title('Average Step Count per Episode')
    plt.ylabel('Average Step Count')
    plt.show()

    # Plot reward per episode for each agent
    plt.figure()
    for name in reward_per_episode:
        plt.plot(reward_per_episode[name], label=name)
    plt.legend()
    plt.xlabel('Episode')
    plt.ylabel('Reward')
    plt.title('Reward per Episode')
    plt.show()

    # Smoothed plot for reward
    plt.figure()
    for name, rewards in reward_per_episode.items():
        # Window must be odd and <= len(rewards)
        window = min(51, len(rewards) if len(rewards)%2==1 else len(rewards)-1)
        smoothed = savgol_filter(rewards, window_length=window, polyorder=3)
        plt.plot(smoothed, label=name)

    plt.legend()
    plt.xlabel('Episode')
    plt.ylabel('Smoothed Reward')
    plt.title('Reward per Episode (Smoothed)')
    plt.show()

    # Plot step count per episode for each agent
    plt.figure()
    for name in step_per_episode:
        plt.plot(step_per_episode[name], label=name)
    plt.legend()
    plt.xlabel('Episode')
    plt.ylabel('Step Count')
    plt.title('Step Count per Episode')
    plt.show()

    # Smoothed plot for step
    plt.figure()
    for name, step in step_per_episode.items():
        # Window must be odd and <= len(step)
        window = min(51, len(step) if len(step)%2==1 else len(step)-1)
        smoothed = savgol_filter(step, window_length=window, polyorder=3)
        plt.plot(smoothed, label=name)

    plt.legend()
    plt.xlabel('Episode')
    plt.ylabel('Smoothed Step Count')
    plt.title('Step Count per Episode (Smoothed)')
    plt.show()

# Testing Expected SARSA as the agent with the best performance
test_rewards, test_is_goal, test_path, test_time, test_steps = agent_evaluation('ExpectedSARSA')
print("---Testing Expected SARSA On Un-trained Environments---")
print(f"Total Rewards: {test_rewards}")
print(f"Average Percentage of Reaching Goal: {test_is_goal / test_num_episode * 100}%")
print("Paths Taken: ", *(test_path[i] for i in range(test_num_episode)), sep='\n')
print(f"Time Taken: {test_time}")
print(f"Number of Steps Taken: {test_steps}")