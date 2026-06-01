from pathlib import Path
import json
import random


# Explore -> epsilon and Exploit -> 1 - epsilon
def epsilon_greedy(Q, state, epsilon):

    # Explore
    if random.random() < epsilon:
        action = random.choice([0, 1, 2, 3])

    # Exploit
    else:
        best_actions = []
        best_value = float('-inf')
        
        for a in range(4):
            q_val = Q.get((state, a), 0)   # default 0

            # If the value is better than the maximum so far
            if q_val > best_value:
                best_value = q_val
                best_actions = [a]

            # If the value is equal to maximum
            elif q_val == best_value:
                best_actions.append(a)
    
        # Randomly choose between best actions
        return random.choice(best_actions)

    return action

# Save the Q-tables to json files to be used later
def save_q_table(agent, name):

    # Create a directory to save the Q-table
    Path("q_tables").mkdir(exist_ok=True)

    # Convert keys to string to use JSON
    q_table_str_keys = {str(k): v for k, v in agent.Q.items()}

    # Create filename
    filename = f"q_tables/q_table_{name}.json"

    # Open the file and save results
    with open(filename, 'w') as f:
        json.dump(q_table_str_keys, f, indent=2)


# Training proccess; it includes "Reward per Episode" and "Step Count per Episode"
def train_agent(agent, name, num_episode, epsilon, epsilon_decay, min_epsilon, my_env):
    reward_per_episode = []
    step_per_episode = []

    for _ in range(num_episode):
        state, _ = my_env.reset()
        done = False
        episode_reward = 0

        if name == 'SARSA':
            action = epsilon_greedy(agent.Q, state, epsilon)

            while not done:
                next_state, reward, done = my_env.step(action)
                next_action = epsilon_greedy(agent.Q, next_state, epsilon)
                agent.update_q_table(state, action, reward, next_state, next_action)
                state, action = next_state, next_action
                episode_reward += reward

        if name in ['QLearning', 'ExpectedSARSA']:
            
            while not done:
                action = epsilon_greedy(agent.Q, state, epsilon)
                next_state, reward, done = my_env.step(action)
                agent.update_q_table(state, action, reward, next_state, epsilon)
                state = next_state
                episode_reward += reward

        # Decay the epsilon
        epsilon = max(min_epsilon, epsilon * epsilon_decay)
        
        reward_per_episode.append(episode_reward)
        step_per_episode.append(my_env.step_num)
           
    save_q_table(agent, name)

    return reward_per_episode, step_per_episode