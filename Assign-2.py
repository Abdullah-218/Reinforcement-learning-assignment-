"""
============================================================
 Reinforcement Learning Assignment 2
 Topic   : Grid World Game — Agent learns to reach Goal
           while avoiding Penalties (Traps)
 Method  : Q-Learning (Temporal Difference RL)
============================================================

PROBLEM STATEMENT
-----------------
A 5×5 grid world where an agent (robot) must navigate from
a START position to a GOAL while avoiding TRAP cells.
The agent learns purely from trial and error using Q-Learning.

GRID LAYOUT (5×5)
-----------------
  S  .  .  .  .
  .  T  .  T  .
  .  .  .  .  .
  .  T  .  T  .
  .  .  .  .  G

  S = Start (0,0)    G = Goal  (4,4)
  T = Trap cells     . = Free cells

MDP FORMULATION
---------------
  States   : (row, col)  → 25 states
  Actions  : UP, DOWN, LEFT, RIGHT
  Rewards  :
    +100  reaching the Goal
    -50   stepping on a Trap
    -1    every normal step (encourages shortest path)
  Episode ends on Goal or Trap.

ALGORITHM: Q-Learning
  Q(s,a) ← Q(s,a) + α [ r + γ·max Q(s',a') − Q(s,a) ]
"""

import numpy as np
import random
from collections import defaultdict

# ──────────────────────────────────────────────
# 1. GRID WORLD ENVIRONMENT
# ──────────────────────────────────────────────

GRID_SIZE = 5

START = (0, 0)
GOAL  = (4, 4)
TRAPS = {(1, 1), (1, 3), (3, 1), (3, 3)}

ACTIONS = {
    0: (-1,  0),   # UP
    1: ( 1,  0),   # DOWN
    2: ( 0, -1),   # LEFT
    3: ( 0,  1),   # RIGHT
}
ACTION_NAMES = {0: "UP   ", 1: "DOWN ", 2: "LEFT ", 3: "RIGHT"}

REWARD_GOAL  =  100
REWARD_TRAP  =  -50
REWARD_STEP  =   -1


class GridWorld:
    """5×5 Grid World environment."""

    def reset(self):
        self.agent = START
        return self.agent

    def step(self, action):
        dr, dc = ACTIONS[action]
        r, c   = self.agent
        nr, nc = r + dr, c + dc

        # Boundary check — stay in place if wall hit
        if 0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE:
            self.agent = (nr, nc)

        state = self.agent

        if state == GOAL:
            return state, REWARD_GOAL, True    # reached goal
        if state in TRAPS:
            return state, REWARD_TRAP, True    # fell in trap
        return state, REWARD_STEP, False       # normal step

    def render(self, path=None):
        """Print the grid with agent path."""
        symbols = {START: "S", GOAL: "G"}
        for t in TRAPS:
            symbols[t] = "T"
        if path:
            for cell in path[1:-1]:
                if cell not in symbols:
                    symbols[cell] = "·"

        print("  +" + "----+" * GRID_SIZE)
        for r in range(GRID_SIZE):
            row = "  |"
            for c in range(GRID_SIZE):
                cell = (r, c)
                sym  = symbols.get(cell, " ")
                row += f" {sym:1s}  |"
            print(row)
            print("  +" + "----+" * GRID_SIZE)


# ──────────────────────────────────────────────
# 2. Q-LEARNING AGENT
# ──────────────────────────────────────────────

class QLearningAgent:
    """
    Tabular Q-Learning agent with ε-greedy exploration.

    Parameters
    ----------
    alpha   : learning rate
    gamma   : discount factor
    epsilon : initial exploration rate
    eps_min : minimum exploration rate
    eps_decay: decay per episode
    """

    def __init__(self, alpha=0.1, gamma=0.95,
                 epsilon=1.0, eps_min=0.01, eps_decay=0.995):
        self.alpha     = alpha
        self.gamma     = gamma
        self.epsilon   = epsilon
        self.eps_min   = eps_min
        self.eps_decay = eps_decay
        # Q-table: defaultdict → all Q-values start at 0
        self.Q = defaultdict(lambda: np.zeros(len(ACTIONS)))

    def choose_action(self, state):
        """ε-greedy action selection."""
        if random.random() < self.epsilon:
            return random.randint(0, len(ACTIONS) - 1)   # explore
        return int(np.argmax(self.Q[state]))              # exploit

    def update(self, s, a, r, s_next, done):
        """Q-Learning update rule."""
        best_next = 0.0 if done else np.max(self.Q[s_next])
        td_target = r + self.gamma * best_next
        td_error  = td_target - self.Q[s][a]
        self.Q[s][a] += self.alpha * td_error

    def decay_epsilon(self):
        self.epsilon = max(self.eps_min, self.epsilon * self.eps_decay)

    def best_policy(self):
        """Extract greedy policy from Q-table."""
        policy = {}
        for state, q_vals in self.Q.items():
            policy[state] = int(np.argmax(q_vals))
        return policy


# ──────────────────────────────────────────────
# 3. TRAINING LOOP
# ──────────────────────────────────────────────

def train(episodes=1000, max_steps=100, seed=42):
    random.seed(seed)
    np.random.seed(seed)

    env   = GridWorld()
    agent = QLearningAgent(alpha=0.1, gamma=0.95,
                           epsilon=1.0, eps_min=0.01, eps_decay=0.995)

    rewards_log    = []
    success_log    = []
    epsilon_log    = []

    print("=" * 58)
    print("  Q-LEARNING TRAINING — Grid World Game")
    print("=" * 58)
    print(f"  Grid : {GRID_SIZE}×{GRID_SIZE}   Start: {START}   Goal: {GOAL}")
    print(f"  Traps: {sorted(TRAPS)}")
    print(f"  Episodes: {episodes}   Max steps/ep: {max_steps}")
    print("=" * 58)

    for ep in range(1, episodes + 1):
        state       = env.reset()
        total_reward = 0
        reached_goal = False

        for _ in range(max_steps):
            action              = agent.choose_action(state)
            next_state, reward, done = env.step(action)
            agent.update(state, action, reward, next_state, done)
            state        = next_state
            total_reward += reward
            if done:
                reached_goal = (state == GOAL)
                break

        agent.decay_epsilon()
        rewards_log.append(total_reward)
        success_log.append(1 if reached_goal else 0)
        epsilon_log.append(agent.epsilon)

        # Print progress every 100 episodes
        if ep % 100 == 0:
            avg_r    = np.mean(rewards_log[-100:])
            win_rate = np.mean(success_log[-100:]) * 100
            print(f"  Ep {ep:>5} | Avg Reward: {avg_r:>8.2f} | "
                  f"Win Rate: {win_rate:>5.1f}% | ε={agent.epsilon:.4f}")

    return agent, rewards_log, success_log


# ──────────────────────────────────────────────
# 4. EVALUATE OPTIMAL POLICY
# ──────────────────────────────────────────────

def run_optimal_episode(agent, max_steps=50):
    """Run one greedy episode (no exploration) and return the path."""
    env   = GridWorld()
    state = env.reset()
    path  = [state]
    total_reward = 0

    print("\n" + "=" * 58)
    print("  OPTIMAL POLICY — Greedy Episode")
    print("=" * 58)
    print(f"  {'Step':<5} {'State':<12} {'Action':<8} {'Reward':>7} {'Next State'}")
    print("  " + "-" * 50)

    for step in range(1, max_steps + 1):
        action               = int(np.argmax(agent.Q[state]))
        next_state, reward, done = GridWorld().step.__func__(
            type('E', (), {'agent': state})(), action)   # stateless call hack
        # Proper call:
        env.agent = state
        next_state, reward, done = env.step(action)

        print(f"  {step:<5} {str(state):<12} {ACTION_NAMES[action]:<8} "
              f"{reward:>7}   {next_state}")
        path.append(next_state)
        total_reward += reward
        state = next_state
        if done:
            outcome = "🎯 GOAL REACHED!" if state == GOAL else "💀 TRAP HIT!"
            print(f"\n  {outcome}  Total Reward: {total_reward}")
            break

    return path, total_reward


# ──────────────────────────────────────────────
# 5. PRINT Q-TABLE & POLICY
# ──────────────────────────────────────────────

def print_policy_grid(agent):
    arrows = {0: "↑", 1: "↓", 2: "←", 3: "→"}
    print("\n" + "=" * 58)
    print("  LEARNED POLICY (Best action per cell)")
    print("=" * 58)
    print("  " + "+-----" * GRID_SIZE + "+")
    for r in range(GRID_SIZE):
        row = "  |"
        for c in range(GRID_SIZE):
            cell = (r, c)
            if cell == GOAL:
                row += "  G  |"
            elif cell in TRAPS:
                row += "  T  |"
            elif cell == START:
                row += "  S  |"
            elif cell in agent.Q:
                a = int(np.argmax(agent.Q[cell]))
                row += f"  {arrows[a]}  |"
            else:
                row += "  ?  |"
        print(row)
        print("  " + "+-----" * GRID_SIZE + "+")


def print_q_table(agent):
    print("\n" + "=" * 58)
    print("  Q-TABLE  (UP / DOWN / LEFT / RIGHT)")
    print("=" * 58)
    print(f"  {'State':<12} {'UP':>7} {'DOWN':>7} {'LEFT':>7} {'RIGHT':>7}")
    print("  " + "-" * 48)
    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            s = (r, c)
            q = agent.Q[s]
            tag = ""
            if s == START: tag = " ← START"
            if s == GOAL:  tag = " ← GOAL"
            if s in TRAPS: tag = " ← TRAP"
            print(f"  {str(s):<12} {q[0]:>7.2f} {q[1]:>7.2f} "
                  f"{q[2]:>7.2f} {q[3]:>7.2f}{tag}")


# ──────────────────────────────────────────────
# 6. TRAINING SUMMARY
# ──────────────────────────────────────────────

def print_training_summary(rewards_log, success_log, episodes):
    print("\n" + "=" * 58)
    print("  TRAINING SUMMARY")
    print("=" * 58)
    buckets = 5
    bsize   = episodes // buckets
    print(f"  {'Episode Range':<20} {'Avg Reward':>12} {'Win Rate':>10}")
    print("  " + "-" * 46)
    for i in range(buckets):
        lo  = i * bsize
        hi  = lo + bsize
        avg = np.mean(rewards_log[lo:hi])
        wr  = np.mean(success_log[lo:hi]) * 100
        print(f"  Ep {lo+1:>4} – {hi:<6}       {avg:>10.2f}   {wr:>8.1f}%")

    print(f"\n  Overall Win Rate : {np.mean(success_log)*100:.1f}%")
    print(f"  Final 100-ep Win : {np.mean(success_log[-100:])*100:.1f}%")
    print(f"  Best Episode Rwd : {max(rewards_log):.1f}")


# ──────────────────────────────────────────────
# 7. ENTRY POINT
# ──────────────────────────────────────────────

if __name__ == "__main__":
    EPISODES  = 1000
    MAX_STEPS = 100

    # Train
    agent, rewards_log, success_log = train(
        episodes=EPISODES, max_steps=MAX_STEPS)

    # Print results
    print_training_summary(rewards_log, success_log, EPISODES)
    print_policy_grid(agent)
    print_q_table(agent)

    # Run best path
    env = GridWorld()
    print("\n  GRID LAYOUT:")
    env.render()

    path, _ = run_optimal_episode(agent)

    env2 = GridWorld()
    print("\n  PATH TAKEN BY AGENT:")
    env2.render(path=path)