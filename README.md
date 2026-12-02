# Implementation-of-Value-Iteration-for-Optimal-Policy-Computation-using-Gymnasium

---
## Aim

To implement the **Value Iteration** algorithm for solving a finite Markov Decision Process using the Gymnasium `FrozenLake-v1` environment, and to compute the optimal state-value function and optimal policy using the Bellman optimality equation.

---

## Problem Statement






## Software Requirements

## Environment Description


## MDP Representation


## Theory




## Algorithm





## Python Program

```
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
# -------------------------------------------------
# Create FrozenLake Environment
# -------------------------------------------------
env_desc = [
    "FFHF",
    "HSHF",
    "HFFH",
    "HFGH"
]

env = gym.make("FrozenLake-v1", desc=env_desc, is_slippery=True)
# -------------------------------------------------
# Value Iteration Algorithm
# -------------------------------------------------


def value_iteration(env, gamma=0.99, theta=1e-8):
    n_states = env.observation_space.n
    n_actions = env.action_space.n
    P = env.unwrapped.P
    
    V = np.zeros(n_states)
    iteration = 0

    while True:

        delta = 0
        policy = np.zeros(n_states, dtype=int)
        for s in range(n_states):
            v = V[s]
            action_values = []

            for a in range(n_actions):
                value = 0

                for prob, next_state, reward, done in P[s][a]:
                    value += prob * (reward + gamma * V[next_state] * (not done))
                    
                action_values.append(value)
            policy[s] = np.argmax(action_values)
            
            V[s] = max(action_values)
            delta = max(delta, abs(v - V[s]))
            

        iteration += 1
        
        if delta < theta:
            break
    return V, policy, iteration
# -------------------------------------------------  
# Run Value Iteration
# -------------------------------------------------


V, policy, iterations = value_iteration(env)

# -------------------------------------------------
# Display Output
# -------------------------------------------------
print("Name:PREM KUMAR S")
print("Register Number: 212223240125")
print("Value Iteration Completed")
print("Number of Iterations:", iterations)

print("\nOptimal State-Value Function:")
print(np.round(V.reshape(4, 4), 4))


action_symbols = {
    0: "L",
    1: "D",
    2: "R",
    3: "U"
}

policy_grid = np.array(
    [action_symbols[action] for action in policy]
).reshape(4, 4)

print("\nOptimal Policy:")
print(policy_grid)

env.close()
```



## Output:
<img width="1025" height="386" alt="image" src="https://github.com/user-attachments/assets/80b72f6f-b0ca-43d9-9b42-dadfaa0113fd" />
## Result:
```
To implement the **Value Iteration** algorithm for solving a finite Markov Decision Process using the Gymnasium `FrozenLake-v1` environment, and to compute the optimal state-value function and optimal policy using the Bellman optimality equation.

```

## Inference:
```
The comparison between the original and modified FrozenLake environments shows that changing the map layout directly affects the Markov Decision Process. In the modified environment, the start state, goal state, and hole positions were rearranged, creating different state transitions and fewer safe paths. As a result, the optimal state-value function, policy, and convergence behavior differed from the original environment. The Value Iteration algorithm successfully adapted to these changes by recalculating the optimal values and selecting the best action for each state. This confirms that Value Iteration is robust and capable of finding the optimal policy for different MDP configurations.
```


