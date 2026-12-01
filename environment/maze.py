"""Environment SmartMaze 5x5 untuk Tabular Q-Learning.

Logika di file ini identik dengan environment pada notebook training,
sehingga Q-Table hasil notebook dapat dipakai langsung oleh aplikasi Flask.
"""
from collections import deque


class SmartMaze:
    """Custom environment labirin 5x5."""

    LAYOUT = [
        "S.#..",
        "..#..",
        "..#..",
        ".#.#.",
        "....G",
    ]

    # Aksi -> (perubahan baris, perubahan kolom)
    ACTION_DELTAS = {
        0: (0, -1),   # Left
        1: (1, 0),    # Down
        2: (0, 1),    # Right
        3: (-1, 0),   # Up
    }
    ACTION_NAMES = {0: "Left", 1: "Down", 2: "Right", 3: "Up"}
    ACTION_ARROWS = {0: "←", 1: "↓", 2: "→", 3: "↑"}

    REWARD_GOAL = 100
    REWARD_STEP = -1
    REWARD_COLLISION = -10

    def __init__(self):
        self.n_rows = len(self.LAYOUT)
        self.n_cols = len(self.LAYOUT[0])
        self.n_states = self.n_rows * self.n_cols
        self.n_actions = len(self.ACTION_DELTAS)

        self.obstacles = set()
        self.start = None
        self.goal = None

        for r, row in enumerate(self.LAYOUT):
            for c, ch in enumerate(row):
                if ch == "#":
                    self.obstacles.add((r, c))
                elif ch == "S":
                    self.start = (r, c)
                elif ch == "G":
                    self.goal = (r, c)

        self.agent_pos = self.start

    # ----- konversi state <-> posisi -----
    def pos_to_state(self, pos):
        return pos[0] * self.n_cols + pos[1]

    def state_to_pos(self, state):
        return (state // self.n_cols, state % self.n_cols)

    def obstacle_states(self):
        return sorted(self.pos_to_state(p) for p in self.obstacles)

    def free_states(self):
        obs = set(self.obstacle_states())
        return [s for s in range(self.n_states) if s not in obs]

    # ----- API environment -----
    def reset(self):
        self.agent_pos = self.start
        return self.pos_to_state(self.agent_pos)

    def step(self, action):
        d_row, d_col = self.ACTION_DELTAS[int(action)]
        new_row = self.agent_pos[0] + d_row
        new_col = self.agent_pos[1] + d_col
        new_pos = (new_row, new_col)

        out_of_bounds = not (0 <= new_row < self.n_rows and 0 <= new_col < self.n_cols)
        hit_obstacle = (not out_of_bounds) and (new_pos in self.obstacles)

        if out_of_bounds or hit_obstacle:
            # Tabrakan: robot tetap di posisi semula + penalty
            reward = self.REWARD_COLLISION
            done = False
            info = {"collision": True, "reached_goal": False}
        else:
            self.agent_pos = new_pos
            if new_pos == self.goal:
                reward = self.REWARD_GOAL
                done = True
                info = {"collision": False, "reached_goal": True}
            else:
                reward = self.REWARD_STEP
                done = False
                info = {"collision": False, "reached_goal": False}

        return self.pos_to_state(self.agent_pos), reward, done, info


def shortest_path_length(env):
    """Panjang jalur terpendek Start -> Goal (BFS). None jika tidak ada jalur."""
    queue = deque([(env.start, 0)])
    visited = {env.start}
    while queue:
        pos, dist = queue.popleft()
        if pos == env.goal:
            return dist
        for d_row, d_col in env.ACTION_DELTAS.values():
            nxt = (pos[0] + d_row, pos[1] + d_col)
            if (0 <= nxt[0] < env.n_rows and 0 <= nxt[1] < env.n_cols
                    and nxt not in env.obstacles and nxt not in visited):
                visited.add(nxt)
                queue.append((nxt, dist + 1))
    return None


def simulate_policy(env, q_table, max_steps=100):
    """Menjalankan kebijakan greedy dari Start berdasarkan Q-Table."""
    import numpy as np

    state = env.reset()
    path = [env.state_to_pos(state)]
    visited = {state}
    total_reward = 0
    reached_goal = False
    looped = False

    for _ in range(max_steps):
        action = int(np.argmax(q_table[state, :]))
        new_state, reward, done, info = env.step(action)
        total_reward += reward
        path.append(env.state_to_pos(new_state))

        if done:
            reached_goal = info["reached_goal"]
            break

        if new_state in visited:
            looped = True
            break

        visited.add(new_state)
        state = new_state

    return {
        "path": path,
        "steps": len(path) - 1,
        "total_reward": total_reward,
        "reached_goal": reached_goal,
        "looped": looped,
    }