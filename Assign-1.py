"""
============================================================
 Reinforcement Learning Assignment 1
 Topic   : Automatic Door using Policy Iteration
 Subject : Reinforcement Learning
============================================================

PROBLEM STATEMENT
-----------------
Design an RL model for an automatic door that decides whether to:
  - OPEN     the door
  - CLOSE    the door
  - WAIT     (do nothing)

The agent (door controller) learns an optimal policy using
Policy Iteration over a finite MDP (Markov Decision Process).

MDP FORMULATION
---------------
States   : (person_detected, door_status)
            person_detected ∈ {0=No, 1=Yes}
            door_status     ∈ {0=Closed, 1=Open}
            → 4 states total

Actions  : 0=OPEN, 1=CLOSE, 2=WAIT

Transitions & Rewards are defined in the environment below.
"""

import numpy as np

# ──────────────────────────────────────────────
# 1. ENVIRONMENT DEFINITION
# ──────────────────────────────────────────────

# States  (encoded as integers for easy indexing)
# 0 : (person=No,  door=Closed)
# 1 : (person=No,  door=Open)
# 2 : (person=Yes, door=Closed)
# 3 : (person=Yes, door=Open)

STATE_NAMES = {
    0: "No Person | Door Closed",
    1: "No Person | Door Open  ",
    2: "Person    | Door Closed",
    3: "Person    | Door Open  ",
}

ACTION_NAMES = {0: "OPEN ", 1: "CLOSE", 2: "WAIT "}

NUM_STATES  = 4
NUM_ACTIONS = 3

# Transition probabilities: T[s][a] = list of (prob, next_state)
# We keep a slight stochasticity (sensor noise / mechanical delay)
TRANSITIONS = {
    # State 0: No Person, Door Closed
    0: {
        0: [(0.95, 1), (0.05, 0)],   # OPEN  → mostly goes to state 1
        1: [(1.00, 0)],              # CLOSE → stays closed
        2: [(0.90, 0), (0.10, 2)],   # WAIT  → mostly stays, small chance person arrives
    },
    # State 1: No Person, Door Open
    1: {
        0: [(1.00, 1)],              # OPEN  → stays open
        1: [(0.95, 0), (0.05, 1)],   # CLOSE → mostly goes to state 0
        2: [(0.80, 1), (0.20, 0)],   # WAIT  → door may slowly close on its own
    },
    # State 2: Person Present, Door Closed
    2: {
        0: [(0.95, 3), (0.05, 2)],   # OPEN  → mostly goes to state 3
        1: [(1.00, 2)],              # CLOSE → stays closed
        2: [(0.90, 2), (0.10, 0)],   # WAIT  → person might leave
    },
    # State 3: Person Present, Door Open
    3: {
        0: [(1.00, 3)],              # OPEN  → stays open
        1: [(0.95, 2), (0.05, 3)],   # CLOSE → mostly closes
        2: [(0.70, 3), (0.30, 1)],   # WAIT  → person may leave (door stays open)
    },
}

# Reward function: R[s][a]
# +10  : Door opens when person present (good service)
# -8   : Door closed when person present (bad experience)
# -5   : Door open when no person (energy waste)
# +3   : Door correctly closed when no person (energy saving)
# -2   : Unnecessary OPEN or CLOSE action (wear & tear)
REWARDS = {
    0: {0: -2,   1: +3,  2: +3 },   # No Person, Door Closed
    1: {0: -5,   1: -2,  2: -5 },   # No Person, Door Open
    2: {0: +10,  1: -2,  2: -8 },   # Person Present, Door Closed
    3: {0: -2,   1: -2,  2: +10},   # Person Present, Door Open
}


# ──────────────────────────────────────────────
# 2. POLICY EVALUATION
# ──────────────────────────────────────────────

def policy_evaluation(policy, gamma=0.9, theta=1e-6):
    """
    Evaluate a given policy by computing the state-value function V(s).

    Parameters
    ----------
    policy : dict  {state: action}
    gamma  : float discount factor
    theta  : float convergence threshold

    Returns
    -------
    V : dict {state: value}
    """
    V = {s: 0.0 for s in range(NUM_STATES)}

    iteration = 0
    while True:
        delta = 0
        for s in range(NUM_STATES):
            a = policy[s]
            # Bellman expectation
            v_new = 0.0
            for (prob, s_next) in TRANSITIONS[s][a]:
                v_new += prob * (REWARDS[s][a] + gamma * V[s_next])
            delta = max(delta, abs(v_new - V[s]))
            V[s] = v_new
        iteration += 1
        if delta < theta:
            break

    print(f"  [Policy Evaluation] Converged in {iteration} iterations (Δ < {theta})")
    return V


# ──────────────────────────────────────────────
# 3. POLICY IMPROVEMENT
# ──────────────────────────────────────────────

def policy_improvement(V, gamma=0.9):
    """
    Improve the policy greedily w.r.t. the current value function.

    Parameters
    ----------
    V     : dict {state: value}
    gamma : float discount factor

    Returns
    -------
    new_policy  : dict {state: best_action}
    stable      : bool  True if policy did not change
    """
    new_policy = {}
    for s in range(NUM_STATES):
        action_values = {}
        for a in range(NUM_ACTIONS):
            q = 0.0
            for (prob, s_next) in TRANSITIONS[s][a]:
                q += prob * (REWARDS[s][a] + gamma * V[s_next])
            action_values[a] = q
        new_policy[s] = max(action_values, key=action_values.get)

    return new_policy


# ──────────────────────────────────────────────
# 4. POLICY ITERATION (main algorithm)
# ──────────────────────────────────────────────

def policy_iteration(gamma=0.9, theta=1e-6):
    """
    Full Policy Iteration loop.

    Returns
    -------
    optimal_policy : dict {state: action}
    optimal_V      : dict {state: value}
    history        : list of policies per iteration
    """
    # Start with a random policy (always WAIT)
    policy = {s: 2 for s in range(NUM_STATES)}
    history = [dict(policy)]

    print("=" * 55)
    print("  POLICY ITERATION — Automatic Door Controller")
    print("=" * 55)

    pi_iter = 0
    while True:
        pi_iter += 1
        print(f"\n── Iteration {pi_iter} ──────────────────────────────")

        # Step A: Evaluate current policy
        V = policy_evaluation(policy, gamma, theta)

        # Step B: Improve policy
        new_policy = policy_improvement(V, gamma)

        # Check for stability
        if new_policy == policy:
            print(f"\n  ✔ Policy stable after {pi_iter} iterations!")
            break

        policy = new_policy
        history.append(dict(policy))

    return policy, V, history


# ──────────────────────────────────────────────
# 5. RESULTS & DISPLAY
# ──────────────────────────────────────────────

def print_results(policy, V, history):
    print("\n" + "=" * 55)
    print("  OPTIMAL POLICY")
    print("=" * 55)
    print(f"  {'State':<28}  {'Optimal Action'}")
    print("  " + "-" * 44)
    for s in range(NUM_STATES):
        print(f"  {STATE_NAMES[s]:<28}  → {ACTION_NAMES[policy[s]]}")

    print("\n" + "=" * 55)
    print("  STATE VALUE FUNCTION  V(s)")
    print("=" * 55)
    print(f"  {'State':<28}  {'V(s)':>8}")
    print("  " + "-" * 44)
    for s in range(NUM_STATES):
        print(f"  {STATE_NAMES[s]:<28}  {V[s]:>8.4f}")

    print("\n" + "=" * 55)
    print("  POLICY EVOLUTION ACROSS ITERATIONS")
    print("=" * 55)
    header = f"  {'State':<28}" + "".join(f"  Iter{i+1}" for i in range(len(history)))
    print(header)
    print("  " + "-" * (len(header) - 2))
    for s in range(NUM_STATES):
        row = f"  {STATE_NAMES[s]:<28}"
        for h in history:
            row += f"  {ACTION_NAMES[h[s]]}"
        print(row)


# ──────────────────────────────────────────────
# 6. SIMULATION — run the optimal policy
# ──────────────────────────────────────────────

def simulate(policy, steps=10, seed=42):
    """
    Simulate the door controller following the optimal policy.
    """
    np.random.seed(seed)
    print("\n" + "=" * 55)
    print("  SIMULATION (Optimal Policy)")
    print("=" * 55)
    print(f"  {'Step':<5} {'State':<28} {'Action':<7} {'Next State'}")
    print("  " + "-" * 52)

    state = 0   # start: no person, door closed
    total_reward = 0

    for step in range(1, steps + 1):
        action = policy[state]
        reward = REWARDS[state][action]
        total_reward += reward

        # Sample next state
        outcomes = TRANSITIONS[state][action]
        probs    = [o[0] for o in outcomes]
        nexts    = [o[1] for o in outcomes]
        next_state = np.random.choice(nexts, p=probs)

        print(f"  {step:<5} {STATE_NAMES[state]:<28} {ACTION_NAMES[action]:<7} "
              f"{STATE_NAMES[next_state]}  (r={reward:+d})")
        state = next_state

    print(f"\n  Total Reward over {steps} steps: {total_reward}")


# ──────────────────────────────────────────────
# 7. ENTRY POINT
# ──────────────────────────────────────────────

if __name__ == "__main__":
    GAMMA = 0.9   # discount factor
    THETA = 1e-6  # convergence threshold

    optimal_policy, optimal_V, history = policy_iteration(gamma=GAMMA, theta=THETA)
    print_results(optimal_policy, optimal_V, history)
    simulate(optimal_policy, steps=12)