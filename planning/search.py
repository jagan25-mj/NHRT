"""Classical search: A* with a Manhattan heuristic, and corridor search with an A* fallback."""
from __future__ import annotations

import heapq
from typing import Optional, Tuple

import numpy as np

from planning.maps import GOAL, NEIGHBOURS, PATH, SEQ_LEN, SIDE, START, WALL


def astar(free: np.ndarray, start: int, goal: int) -> Tuple[Optional[int], int]:
    """(path length or None, number of expanded cells). Ties on f prefer the larger g."""
    gr, gc = divmod(goal, SIDE)
    ok = free.tolist()
    g = [1 << 30] * SEQ_LEN
    closed = [False] * SEQ_LEN
    g[start] = 0
    heap = [(abs(start // SIDE - gr) + abs(start % SIDE - gc), 0, start)]
    expanded = 0
    while heap:
        _, neg_g, u = heapq.heappop(heap)
        if closed[u]:
            continue
        closed[u] = True
        expanded += 1
        if u == goal:
            return -neg_g, expanded
        d = g[u] + 1
        for v in NEIGHBOURS[u]:
            if ok[v] and d < g[v]:
                g[v] = d
                heapq.heappush(heap, (d + abs(v // SIDE - gr) + abs(v % SIDE - gc), -d, v))
    return None, expanded


def plan_with_corridor(inputs: np.ndarray, predicted: np.ndarray) -> dict:
    """Search only the predicted corridor; if it does not connect start and goal, run A* on the full map.

    The returned path is always collision free, because blocked input cells are removed from the corridor.
    """
    start, goal = int(np.flatnonzero(inputs == START)[0]), int(np.flatnonzero(inputs == GOAL)[0])
    free = inputs != WALL
    corridor = free & (predicted == PATH)
    corridor[[start, goal]] = True
    length, expanded = astar(corridor, start, goal)
    fallback = length is None
    if fallback:
        length, extra = astar(free, start, goal)
        expanded += extra
    return dict(length=length, expanded=expanded, fallback=fallback)
