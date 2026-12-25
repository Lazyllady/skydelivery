"""Route planner: straight-line paths that detour around circular no-fly zones."""
import math

from ai import astar
from database.db import NO_FLY


def haversine(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(a))


def _xy(p):  # lat/lon -> local km plane (accurate enough near 9 deg N)
    return (p[1] * 111.32 * 0.9877, p[0] * 111.0)


def _ll(x, y):
    return (y / 111.0, x / (111.32 * 0.9877))


def in_zone(lat, lon):
    for name, zl, zo, r in NO_FLY:
        if haversine(lat, lon, zl, zo) < r:
            return name
    return None


def _closest(a, b, c):
    abx, aby = b[0] - a[0], b[1] - a[1]
    l2 = abx * abx + aby * aby
    t = 0 if l2 == 0 else max(0, min(1, ((c[0] - a[0]) * abx + (c[1] - a[1]) * aby) / l2))
    return (a[0] + t * abx, a[1] + t * aby)


def _plan_detour(points):
    """Legacy planner: straight lines with detour points around circular no-fly zones (fallback for A*)."""
    pts = [_xy(p) for p in points]
    zones = [(n, _xy((la, lo)), r) for n, la, lo, r in NO_FLY]
    for _ in range(15):
        changed = False
        for i in range(len(pts) - 1):
            a, b = pts[i], pts[i + 1]
            for _n, c, r in zones:
                if math.dist(a, c) < r or math.dist(b, c) < r:
                    continue  # an endpoint is inside the zone: cannot detour
                q = _closest(a, b, c)
                if math.dist(q, c) < r * 1.02:
                    dx, dy = q[0] - c[0], q[1] - c[1]
                    if math.hypot(dx, dy) < 1e-6:
                        dx, dy = -(b[1] - a[1]), b[0] - a[0]
                    k = r * 1.4 / math.hypot(dx, dy)
                    pts.insert(i + 1, (c[0] + dx * k, c[1] + dy * k))
                    changed = True
                    break
            if changed:
                break
        if not changed:
            break
    return [_ll(*p) for p in pts]


def plan(points, extra=()):
    """points: [(lat, lon), ...] -> waypoints that avoid every no-fly zone, building cluster and `extra` hazard (A*)."""
    out = [tuple(points[0])]
    for a, b in zip(points, points[1:]):
        seg = astar.route(a, b, extra) or _plan_detour([a, b])
        out.extend(seg[1:])
    return out


def length(wps):
    return sum(haversine(*wps[i], *wps[i + 1]) for i in range(len(wps) - 1))


def zones_avoided(points, planned):
    """Names of zones the straight line would have crossed."""
    names = []
    if len(planned) > len(points):
        for n, la, lo, r in NO_FLY:
            a, b, c = _xy(points[0]), _xy(points[-1]), _xy((la, lo))
            if math.dist(_closest(a, b, c), c) < r:
                names.append(n)
    return names
