# Implementation-of-Q-Learning-Control-Algorithm-using-Gymnasium

## Aim

To implement the **Q-Learning control algorithm** using the Gymnasium `FrozenLake-v1` environment and learn an optimal action-value function that enables the agent to select suitable actions for reaching the goal state while avoiding holes.

---

## Problem Statement

The objective is to train an agent in the `FrozenLake-v1` environment using the Q-Learning control algorithm. The agent must learn an optimal policy by interacting with the environment, receiving rewards, and updating the Q-values for each state-action pair. The learned policy should guide the agent from the starting state to the goal state while avoiding holes and maximizing the total reward.



## Software Requirements

- Python 3.x
- Gymnasium
- NumPy
- Jupyter Notebook / Google Colab / VS Code
- Operating System: Windows / Linux / macOS


## Environment Description

The `FrozenLake-v1` environment is a grid-based reinforcement learning environment provided by Gymnasium.

The agent starts from the initial state and must reach the goal state without falling into any holes.

The grid contains the following types of states:

| Symbol | Description |
|--------|-------------|
| `S` | Starting state |
| `F` | Frozen surface that is safe |
| `H` | Hole that terminates the episode |
| `G` | Goal state |

The environment has four possible actions:

| Action Number | Action |
|---------------|--------|
| 0 | Move Left |
| 1 | Move Down |
| 2 | Move Right |
| 3 | Move Up |

The reward structure is generally:

- Reward = `1` when the agent reaches the goal.
- Reward = `0` for all other transitions.
- The episode terminates when the agent reaches the goal or falls into a hole.

Q-Learning allows the agent to learn the best action for each state through repeated interaction with this environment.



## Theory

Q-Learning estimates the optimal action-value function directly.

The action-value function $Q(s,a)$ represents the expected return obtained when the agent takes action $a$ in state $s$, and then follows the best possible policy afterward.

The Q-Learning update rule is:

$$
Q(S_t,A_t) \leftarrow Q(S_t,A_t) + \alpha
\left[
R_{t+1} + \gamma \max_{a} Q(S_{t+1},a) - Q(S_t,A_t)
\right]
$$

Where:

| Symbol | Meaning |
|---|---|
| $S_t$ | Current state |
| $A_t$ | Current action |
| $R_{t+1}$ | Reward received after taking action $A_t$ |
| $S_{t+1}$ | Next state |
| $\alpha$ | Learning rate |
| $\gamma$ | Discount factor |
| $Q(s,a)$ | Action-value function |
| $max_{a} Q(S_{t+1},a)$ | Maximum action value in the next state |

---

## Epsilon-Greedy Action Selection

During training, the agent uses epsilon-greedy action selection.

With probability $\epsilon$, the agent explores by selecting a random action.

With probability $1-\epsilon$, the agent exploits by selecting the action with the highest Q-value.

$$
a =
\begin{cases}
\text{random action}, & \text{with probability } \epsilon \\
\arg\max_{a} Q(s,a), & \text{with probability } 1-\epsilon
\end{cases}
$$

---

## Algorithm

1. Initialize the `FrozenLake-v1` environment.
2. Determine the number of states and actions in the environment.
3. Initialize the Q-table with zeros for all state-action pairs.
4. Set the learning parameters such as learning rate $\alpha$, discount factor $\gamma$, epsilon $\epsilon$, and number of training episodes.
5. For each episode, reset the environment and obtain the initial state.
6. Select an action using the epsilon-greedy strategy.
7. Perform the selected action in the environment and observe the next state, reward, and termination status.
8. Update the Q-value using the Q-Learning update equation.
9. Set the next state as the current state.
10. Continue the process until the episode terminates.
11. Gradually reduce epsilon so that the agent shifts from exploration to exploitation.
12. After training, compute the state-value function using the maximum Q-value of each state.
13. Derive the learned policy by selecting the action with the highest Q-value for every state.
14. Evaluate the performance of the learned policy using the average reward over the final episodes.
15. Repeat the training process for the specified number of episodes to improve the accuracy of the Q-table.
16. Display the final Q-table, estimated state-value function, learned policy, and average reward to analyze the performance of the trained agent.


## Python Program

```python
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt

# -------------------------------------------------
# 1. Environment Setup & Hyperparameters
# -------------------------------------------------
env = gym.make("FrozenLake-v1", map_name="4x4", is_slippery=True)
num_states = env.observation_space.n
num_actions = env.action_space.n

num_episodes = 10000
max_steps_per_episode = 100

learning_rate = 0.1       # Alpha
discount_factor = 0.99    # Gamma

epsilon = 1.0             # Initial exploration rate
max_epsilon = 1.0
min_epsilon = 0.01
decay_rate = 0.0005       # Exponential decay rate

# -------------------------------------------------
# 2. Initialize Q-Table & Action Selection Strategy
# -------------------------------------------------
Q = np.zeros((num_states, num_actions))

def choose_action(state, epsilon):
    if np.random.uniform(0, 1) < epsilon:
        return env.action_space.sample()  # Explore
    else:
        return np.argmax(Q[state, :])      # Exploit

# -------------------------------------------------
# 3. Q-Learning Training Loop
# -------------------------------------------------
episode_rewards = []

for episode in range(num_episodes):
    state, _ = env.reset()
    total_reward = 0
    
    for step in range(max_steps_per_episode):
        action = choose_action(state, epsilon)
        next_state, reward, terminated, truncated, _ = env.step(action)
        
        # Q-learning update formula
        best_next_action = np.argmax(Q[next_state, :])
        td_target = reward + discount_factor * Q[next_state, best_next_action]
        td_error = td_target - Q[state, action]
        Q[state, action] += learning_rate * td_error
        
        state = next_state
        total_reward += reward
        
        if terminated or truncated:
            break
            
    # Exponential decay of epsilon
    epsilon = min_epsilon + (max_epsilon - min_epsilon) * np.exp(-decay_rate * episode)
    episode_rewards.append(total_reward)

# Calculate state values and learned policy
state_values = np.max(Q, axis=1)
learned_policy = np.argmax(Q, axis=1)

# -------------------------------------------------
# 4. Display Functions & Evaluation Output
# -------------------------------------------------
def print_value_function(values):
    print("\nEstimated State-Value Function:")
    print(np.round(values.reshape(4, 4), 3))

def print_policy(policy):
    action_symbols = {0: "L", 1: "D", 2: "R", 3: "U"}
    policy_grid = np.array([action_symbols[action] for action in policy]).reshape(4, 4)
    print("\nLearned Policy:")
    print(policy_grid)
print("Name:Lathika K")
print("Reg No: 212224230140")
print("\nFinal Q-table:")
print(np.round(Q, 3))
print_value_function(state_values)
print_policy(learned_policy)

average_reward = np.mean(episode_rewards[-1000:])
print("\nAverage reward over last 1000 episodes:", average_reward)

# -------------------------------------------------
# 5. Plot Learning Curve
# -------------------------------------------------
window = 500
moving_average = np.convolve(
    episode_rewards,
    np.ones(window) / window,
    mode="valid"
)
print("Name:Lathika K")
print("Reg No: 212224230140")
plt.figure(figsize=(8, 5))
plt.plot(moving_average)
plt.xlabel("Episode")
plt.ylabel("Average Reward")
plt.title("Q-Learning Curve - FrozenLake")
plt.grid(True)
plt.show()


env.close()


```
---

## Output

<img width="702" height="616" alt="image" src="https://github.com/user-attachments/assets/91592ac4-df70-46d8-9aa2-f7458923a80c" />

<img width="811" height="537" alt="image" src="https://github.com/user-attachments/assets/c350ecc7-5b27-4c40-bf83-193eb7fee9e8" />

---

## Result
The Q-Learning control algorithm was implemented using the Gymnasium FrozenLake-v1 environment. The agent learned action values for different state-action pairs through repeated interaction with the environment. From the learned Q-table, an optimal policy and estimated state-value function can be obtained to guide the agent toward the goal state.

---

## Inference

Q-Learning is an effective model-free reinforcement learning algorithm for learning an optimal control policy without requiring prior knowledge of the environment's transition probabilities. By using epsilon-greedy exploration and continuously updating the Q-values, the agent gradually learns suitable actions for different states. The final Q-table represents the learned action-value function, and the policy derived from it helps the agent reach the goal while avoiding unsafe states such as holes.

---
