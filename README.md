# Mario Gate RL – Comparison of SARSA, Q‑learning, and Expected SARSA

This project implements a custom grid‑world environment **MarioGateEnv** (N×M, default 5×5) where Mario must reach the gate, collect coins, and avoid obstacles. Three Temporal Difference (TD) algorithms are implemented, trained, and compared:

- SARSA (on‑policy)
- Q‑learning (off‑policy)
- Expected SARSA (low‑variance, can be on/off‑policy)

All agents use an epsilon‑greedy policy with decaying exploration, and Q‑tables are stored as dictionaries.

## Project Structure
```
mario_gate_rl/
├── envs/
│ └── mario_gate_env.py # MarioGateEnv (gymnasium.Env)
├── agents/
│ ├── SARSA_agent.py
│ ├── q_learning_agent.py
│ └── expected_SARSA_agent.py
├── train.py # Training loop & epsilon‑greedy helper
├── compare.py # Train all agents, plot curves, evaluate best agent
├── q_tables/ # Created automatically; stores trained Q‑tables (JSON)
├── README.md
└── requirements.txt
```

## Installation

1. Clone or download the project.
2. Install dependencies (preferably in a virtual environment):

```bash
pip install -r requirements.txt
```

## Usage
### Train and compare all agents
Run the main comparison script:

```bash
python compare.py
```

This will:

- Train each agent for 3000 episodes on a 5×5 grid.

- Save Q‑tables as JSON files in q_tables/.

-  Plot:

    - Average reward per episode (bar chart)

    - Average steps per episode (bar chart)

    - Reward per episode (raw and smoothed)

    - Steps per episode (raw and smoothed)

- **Evaluate the expected SARSA agent** (as the best performer) on 20 unseen random layouts and print statistics (success rate, paths, steps, time).

### Environment parameters
You can change grid size, fixed layout, etc. inside `compare.py` or directly in `mario_gate_env.py`. Default is `N=5`, `M=5` and `fixed_layout=False` (random obstacles/coins each reset).

### Run evaluation only
To reload a saved Q‑table and test on new layouts, you can use the `agent_evaluation()` function in `compare.py`. An example is already provided for Expected SARSA.

## Algorithms
All agents use a dictionary for the Q‑table (`{(state, action): value}`). State is encoded as a tuple `(row, col)`. Actions: 0=Up, 1=Down, 2=Left, 3=Right.

- **SARSA**: ```Q(s,a) ← Q(s,a) + α[r + γ·Q(s',a') - Q(s,a)]```

    Uses the actual next action a' chosen by the current policy.

- **Q‑learning**: ```Q(s,a) ← Q(s,a) + α[r + γ·maxₐ' Q(s',a') - Q(s,a)]```

    Uses the maximum Q‑value over all actions in the next state.

- **Expected SARSA**: ```Q(s,a) ← Q(s,a) + α[r + γ·(ε·meanₐ'Q(s',a') + (1-ε)·maxₐ'Q(s',a')) - Q(s,a)]```

    Takes expectation over the epsilon‑greedy policy in the next state.

## Reward Structure (MarioGateEnv)
Event | Reward
----- | ------
Reach gate | +100
Collect a coin | +10
Hit an obstacle | -50
Normal move | -1
Move out of bounds | -50

Episode ends when Mario reaches the gate, hits an obstacle, or exceeds ```max_steps = N*M*3```.

## Example Output (Evaluation of Expected SARSA)
```
---Testing Expected SARSA On Un-trained Environments---
Total Rewards: [104, -54, -52, 93, ...]
Average Percentage of Reaching Goal: 30.0%
Paths Taken: 
[(0,0), (1,0), (2,0), ...]
[(0, 0), (1, 0), (2, 0)]
...
Time Taken: ['1.96e-05', ...]
Number of Steps Taken: [8, 5, 3, ...]
```

## Customising Experiments
 - Change grid size: ```my_env = MarioGateEnv(N=6, M=6)```

- Modify hyperparameters in `compare.py` (α, γ, ε, ε_decay, episodes).

- To test a different agent after training, replace 'ExpectedSARSA' with 'SARSA' or 'QLearning' in the evaluation call.

## References
- **Fouad Trad's slides** - Reinforcement Learning With Gymnasium In Python

- **Gymnasium source code** –
Farama Foundation. (2023). Gymnasium Documentation and Source Code, retrieved from: https://github.com/Farama-Foundation/Gymnasium


## Author
Fatemeh Akbari – <akbari7fatemeh@gmail.com> – May 17, 2026