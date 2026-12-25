"""Tabular Q-learning navigation on a grid, compared against A*. For study only: real flights keep using A*.

State = grid cell, actions = 8 moves, reward = -distance per move, -10 for entering a hazard or leaving the grid,
+10 at the goal. Update: Q(s,a) += alpha * (r + gamma * max Q(s') - Q(s,a)).
"""
import math
import random

from ai import astar, planner

MOVES = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))


def train(start, goal, n=20, episodes=1500, alpha=0.7, gamma=0.99, eps=0.2, seed=5):
    """Returns {path, km, astar_km, reached, success_curve}."""
    rng = random.Random(seed)
    s, g = astar._xy(start), astar._xy(goal)
    side = max(abs(s[0] - g[0]), abs(s[1] - g[1])) + 4.0
    cell = side / (n - 1)
    x0, y0 = (s[0] + g[0] - side) / 2, (s[1] + g[1] - side) / 2
    at = lambda c: (x0 + c[0] * cell, y0 + c[1] * cell)
    node = lambda p: (round((p[0] - x0) / cell), round((p[1] - y0) / cell))
    sc, gc = node(s), node(g)
    circles = [(astar._xy((la, lo)), r) for _n, la, lo, r in astar.hazards()]
    circles = [(c, r) for c, r in circles if math.dist(c, s) >= r and math.dist(c, g) >= r]
    Q, curve, wins = {}, [], 0

    def step(c, a):
        nxt = (c[0] + MOVES[a][0], c[1] + MOVES[a][1])
        if not (0 <= nxt[0] < n and 0 <= nxt[1] < n) or \
                any(astar._seg_dist(at(c), at(nxt), z) < r for z, r in circles):
            return c, -10.0, False
        if nxt == gc:
            return nxt, 10.0, True
        return nxt, -math.hypot(*MOVES[a]) * 0.1, False

    def best(c):
        q = Q.setdefault(c, [0.0] * 8)
        return q.index(max(q))

    for ep in range(1, episodes + 1):
        c = sc
        for _ in range(n * 6):
            a = rng.randrange(8) if rng.random() < eps else best(c)
            nxt, r, done = step(c, a)
            future = 0.0 if done else max(Q.setdefault(nxt, [0.0] * 8))
            q = Q.setdefault(c, [0.0] * 8)
            q[a] += alpha * (r + gamma * future - q[a])
            c = nxt
            if done:
                wins += 1
                break
        if ep % 100 == 0:
            curve.append(wins)
            wins = 0
    c, cells, done = sc, [sc], sc == gc
    while not done and len(cells) <= n * n:
        c, _r, done = step(c, best(c))
        cells.append(c)
    path = [start] + [astar._ll(*at(c)) for c in cells[1:-1]] + [goal]
    return {"path": path if done else [], "reached": done, "km": planner.length(path) if done else None,
            "astar_km": planner.length(planner.plan([start, goal])), "success_curve": curve}
