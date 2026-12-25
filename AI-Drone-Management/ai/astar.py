"""A* route planning on a local km grid.

Hazards are circles (no-fly zones, building clusters, temporary blockages). A hazard that already contains the
start or the goal is tolerated for that flight (the drone may take off from / land inside it), every other hazard is
a blocked area inflated by a safety margin. The grid path is then shortened by line-of-sight smoothing so the
drone flies a few straight segments instead of a staircase.

How it works: g(n) = flown km, h(n) = octile distance to the goal (admissible), f = g + h; the open list is a heap.
"""
import heapq
import math
from functools import lru_cache

from database.db import NO_FLY, OBSTACLES

MARGIN_KM = 0.15
MAX_CELLS = 150


def _xy(p):
    return (p[1] * 111.32 * 0.9877, p[0] * 111.0)


def _ll(x, y):
    return (y / 111.0, x / (111.32 * 0.9877))


def hazards(extra=()):
    """All circular hazards as (name, lat, lon, radius_km)."""
    return tuple(NO_FLY) + tuple(OBSTACLES) + tuple(extra)


def signature(extra=()):
    return hash(hazards(extra))


def _seg_dist(a, b, c):
    abx, aby = b[0] - a[0], b[1] - a[1]
    l2 = abx * abx + aby * aby
    t = 0.0 if l2 == 0 else max(0.0, min(1.0, ((c[0] - a[0]) * abx + (c[1] - a[1]) * aby) / l2))
    return math.dist((a[0] + t * abx, a[1] + t * aby), c)


def first_hazard_on(path, extra=(), margin=0.0):
    """Name of the first hazard the polyline (lat/lon list) crosses, ignoring hazards it starts/ends inside."""
    pts = [_xy(p) for p in path]
    for n, la, lo, r in hazards(extra):
        c = _xy((la, lo))
        if math.dist(pts[0], c) < r or math.dist(pts[-1], c) < r:
            continue
        if any(_seg_dist(pts[i], pts[i + 1], c) < r + margin for i in range(len(pts) - 1)):
            return n
    return None


@lru_cache(maxsize=4096)
def _search(a, b, hz):
    s, g = _xy(a), _xy(b)
    circles = [(_xy((la, lo)), r + MARGIN_KM) for _n, la, lo, r in hz
               if math.dist(s, _xy((la, lo))) >= r and math.dist(g, _xy((la, lo))) >= r]
    if all(_seg_dist(s, g, c) >= r for c, r in circles):
        return (a, b)
    pad = max([r for _c, r in circles] + [1.0]) + 2.0
    x0, x1 = min(s[0], g[0]) - pad, max(s[0], g[0]) + pad
    y0, y1 = min(s[1], g[1]) - pad, max(s[1], g[1]) + pad
    cell = max(0.25, max(x1 - x0, y1 - y0) / MAX_CELLS)
    nx, ny = int((x1 - x0) / cell) + 1, int((y1 - y0) / cell) + 1

    def centre(ix, iy):
        return (x0 + ix * cell, y0 + iy * cell)

    def cell_of(p):
        return (min(nx - 1, max(0, round((p[0] - x0) / cell))), min(ny - 1, max(0, round((p[1] - y0) / cell))))

    blocked = {}

    def is_blocked(n):
        if n not in blocked:
            p = centre(*n)
            blocked[n] = any(math.dist(p, c) < r for c, r in circles)
        return blocked[n]

    sc, gc = cell_of(s), cell_of(g)
    blocked[sc] = blocked[gc] = False
    D = math.sqrt(2)

    def h(n):
        dx, dy = abs(n[0] - gc[0]), abs(n[1] - gc[1])
        return cell * (max(dx, dy) + (D - 1) * min(dx, dy))

    openq, best, came = [(h(sc), 0.0, sc)], {sc: 0.0}, {}
    while openq:
        _f, gcost, n = heapq.heappop(openq)
        if n == gc:
            break
        if gcost > best.get(n, 1e18):
            continue
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            m = (n[0] + dx, n[1] + dy)
            if not (0 <= m[0] < nx and 0 <= m[1] < ny) or is_blocked(m):
                continue
            if dx and dy and (is_blocked((n[0] + dx, n[1])) or is_blocked((n[0], n[1] + dy))):
                continue                                   # no cutting corners
            ng = gcost + cell * (D if dx and dy else 1)
            if ng < best.get(m, 1e18):
                best[m], came[m] = ng, n
                heapq.heappush(openq, (ng + h(m), ng, m))
    if gc not in came and gc != sc:
        return None
    nodes = [gc]
    while nodes[-1] != sc:
        nodes.append(came[nodes[-1]])
    pts = [s] + [centre(*n) for n in reversed(nodes)][1:-1] + [g]
    out, i = [pts[0]], 0                                   # line-of-sight smoothing
    while i < len(pts) - 1:
        j = len(pts) - 1
        while j > i + 1 and not all(_seg_dist(pts[i], pts[j], c) >= r for c, r in circles):
            j -= 1
        out.append(pts[j])
        i = j
    return tuple([a] + [_ll(*p) for p in out[1:-1]] + [b])


def route(a, b, extra=()):
    """Safe lat/lon waypoints from a to b (list), or None when no safe path exists."""
    r = _search((round(a[0], 6), round(a[1], 6)), (round(b[0], 6), round(b[1], 6)), hazards(extra))
    return list(r) if r else None
