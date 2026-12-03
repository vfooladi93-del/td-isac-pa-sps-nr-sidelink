# Paper mapping: Multi-lane highway (Scenario B) and urban intersection (Scenarios A/C) mobility & geometry.
"""Road geometry, segmentation (Sec. III-B) and the discrete road-cell map Psi.

Globally unambiguous key of a vehicle reference cell (Eq. 9/10):
    (area a, section s, lane group b, lane l, segment m)
encoded as an integer by ``Road.cell_key``.  The reference cell is determined
by the vehicle geometric centre (Eq. 10); the footprint (set of cells covered
by the vehicle body, length L_v) is returned separately by ``footprint_cells``
so occupancy and reservation records can be kept distinct (reservations are
keyed by vehicle ID, never by cell).

Mobility: SUMO traces of the original study are not available (OQ-08).
Vehicles move at a constant per-vehicle speed drawn uniformly from the
scenario speed range, keep their lane, and wrap around the road ends so that
density stays constant over the 100 s run.  This is a documented substitute,
not the original IDM/SUMO model.
"""
from __future__ import annotations

import math

import numpy as np

from .common import stream


def segment_lengths(L_v: float, t_gap: float, v_mean_mps: float):
    L_g = L_v + t_gap * v_mean_mps          # Sec. III-B
    return L_g, 3.0 * L_g                   # L_s = 3 L_g


class Road:
    """Base class. Subclasses define the geometry of one scenario."""

    n_areas: int
    K: list            # sections per area
    lane_groups: int
    lanes_per_group: int

    def __init__(self, sc_cfg: dict, road_cfg: dict):
        self.cfg = sc_cfg
        vmin, vmax = sc_cfg["v_kmh"]
        self.v_mean = 0.5 * (vmin + vmax) / 3.6
        v_seg = float(sc_cfg.get("v_ref_seg_kmh", 0.5 * (vmin + vmax))) / 3.6
        self.L_v = road_cfg["L_v_m"]
        self.L_g, self.L_s = segment_lengths(road_cfg["L_v_m"], road_cfg["t_gap_s"], v_seg)

    # ---- vehicles -------------------------------------------------------
    def init_vehicles(self, seed: int, N: int) -> dict:
        raise NotImplementedError

    def state(self, veh: dict, t_s: float) -> dict:
        raise NotImplementedError

    def pairwise_distance(self, xy: np.ndarray) -> np.ndarray:
        d = xy[:, None, :] - xy[None, :, :]
        return np.sqrt((d ** 2).sum(-1))

    def cross_distance(self, xy1: np.ndarray, xy2: np.ndarray) -> np.ndarray:
        d = xy1[:, None, :] - xy2[None, :, :]
        return np.sqrt((d ** 2).sum(-1))

    # ---- keys -------------------------------------------------------------
    @property
    def section_offsets(self):
        return np.concatenate([[0], np.cumsum(self.K)])[:-1]

    @property
    def n_sections(self):
        return int(np.sum(self.K))

    def global_section(self, area, sec):
        return self.section_offsets[np.asarray(area)] + np.asarray(sec)

    def cell_key(self, area, sec, b, lane, m):
        """Globally unambiguous integer key of (a, s, b, l, m)."""
        g = self.global_section(area, sec)
        return (((g * self.lane_groups + b) * self.lanes_per_group + lane) * 3 + m)

    def dist_to(self, p, Q):
        """Distance from point p (2,) to points Q (n,2) in the road frame."""
        return np.sqrt(((np.asarray(Q) - np.asarray(p)) ** 2).sum(-1))

    def cell_centroid_of(self, xy):
        """Centroid of the reference cell containing each point (n,2) -> (n,2)."""
        raise NotImplementedError

    def segid(self, b, lane, m):
        """Eq. (17) tie-break ordering index (1-based as printed)."""
        return 100 * (np.asarray(b) + 1) + 10 * (np.asarray(lane) + 1) + (np.asarray(m) + 1)

    def psi(self, area, lon):
        """Longitudinal coordinate inside an area -> (section, segment)."""
        sec = np.minimum((lon // self.L_s).astype(int), np.asarray(self.K)[area] - 1)
        m = np.clip(((lon - sec * self.L_s) // self.L_g).astype(int), 0, 2)
        return sec, m


class RingHighway(Road):
    """Scenario B: 1.5 km highway, 3 lanes/direction, ring-wrapped (OQ-08)."""

    def __init__(self, sc_cfg, road_cfg):
        super().__init__(sc_cfg, road_cfg)
        self.L = sc_cfg["length_m"]
        self.n_areas = 1
        self.K = [int(math.ceil(self.L / self.L_s - 1e-9))]
        self.lane_groups = 2
        self.lanes_per_group = sc_cfg["lanes_per_direction"]
        self.w = sc_cfg["lane_width_m"]

    def init_vehicles(self, seed, N):
        r = stream(seed, "mobility_init")
        vmin, vmax = self.cfg["v_kmh"]
        if self.cfg.get("headway_mode", "clustered") == "exponential":
            # 3GPP TR 37.885 highway drop: per-lane exponential inter-vehicle distance max(2 m, Exp(v * 2 s))
            headway_s = float(self.cfg.get("headway_s", 2.0))
            v_mean_mps = 0.5 * (vmin + vmax) / 3.6
            mean_gap = max(2.0, v_mean_mps * headway_s)
            total_lanes = 2 * self.lanes_per_group
            x0 = np.zeros(N, dtype=float)
            direction = np.zeros(N, dtype=int)
            lane = np.zeros(N, dtype=int)
            speed = r.uniform(vmin, vmax, N) / 3.6
            # Assign vehicles round-robin across lanes, spacing with Exp(mean_gap) scaled to ring L
            for g in range(total_lanes):
                idx = np.arange(g, N, total_lanes)
                if idx.size == 0:
                    continue
                gaps = np.maximum(2.0, r.exponential(mean_gap, size=idx.size))
                pos = np.cumsum(gaps)
                # Wrap onto ring L while preserving local exponential clustering
                offset = r.uniform(0.0, self.L)
                x0[idx] = (offset + pos) % self.L
                direction[idx] = g // self.lanes_per_group
                lane[idx] = g % self.lanes_per_group
            return dict(x0=x0, dir=direction, lane=lane, speed=speed, N=N)
        nc = self.cfg["n_clusters"]
        centers = self.L * (np.arange(nc) + 0.5) / nc
        cl = np.arange(N) % nc
        x0 = (centers[cl] + r.normal(0.0, self.cfg["cluster_sigma_m"], N)) % self.L
        direction = r.integers(0, 2, N)
        lane = r.integers(0, self.lanes_per_group, N)
        speed = r.uniform(vmin, vmax, N) / 3.6
        return dict(x0=x0, dir=direction, lane=lane, speed=speed, N=N)

    def state(self, veh, t_s):
        sgn = np.where(veh["dir"] == 0, 1.0, -1.0)
        x = (veh["x0"] + sgn * veh["speed"] * t_s) % self.L
        y = (veh["dir"] * self.lanes_per_group + veh["lane"]) * self.w
        xy = np.stack([x, y], 1)
        vel = np.stack([sgn * veh["speed"], np.zeros_like(x)], 1)
        area = np.zeros(veh["N"], int)
        sec, m = self.psi(area, x)
        return dict(xy=xy, vel=vel, area=area, lon=x, sec=sec, b=veh["dir"].copy(), lane=veh["lane"].copy(), m=m)

    def pairwise_distance(self, xy):
        dx = np.abs(xy[:, None, 0] - xy[None, :, 0])
        dx = np.minimum(dx, self.L - dx)
        dy = xy[:, None, 1] - xy[None, :, 1]
        return np.sqrt(dx ** 2 + dy ** 2)

    def cross_distance(self, xy1: np.ndarray, xy2: np.ndarray) -> np.ndarray:
        dx = np.abs(xy1[:, None, 0] - xy2[None, :, 0])
        dx = np.minimum(dx, self.L - dx)
        dy = xy1[:, None, 1] - xy2[None, :, 1]
        return np.sqrt(dx ** 2 + dy ** 2)

    def centroid(self, area, sec, b, lane, m):
        x = sec * self.L_s + (np.asarray(m) + 0.5) * self.L_g
        y = (np.asarray(b) * self.lanes_per_group + np.asarray(lane)) * self.w
        return np.stack([np.asarray(x, float), np.asarray(y, float)], -1)

    def dist_to(self, p, Q):
        Q = np.asarray(Q)
        dx = np.abs(Q[..., 0] - p[0])
        dx = np.minimum(dx, self.L - dx)
        return np.sqrt(dx ** 2 + (Q[..., 1] - p[1]) ** 2)

    def cell_centroid_of(self, xy):
        xy = np.atleast_2d(xy)
        x = xy[:, 0] % self.L
        sec, m = self.psi(np.zeros(len(x), int), x)
        row = np.clip(np.round(xy[:, 1] / self.w).astype(int), 0, self.lane_groups * self.lanes_per_group - 1)
        return self.centroid(0, sec, row // self.lanes_per_group, row % self.lanes_per_group, m)

    def footprint_cells(self, st, i):
        """Cells covered by vehicle i's body (length L_v centred on its reference point)."""
        lo, hi = st["lon"][i] - self.L_v / 2, st["lon"][i] + self.L_v / 2
        cells = set()
        for xx in (lo, hi):
            xx = xx % self.L
            s, m = self.psi(np.array([0]), np.array([xx]))
            cells.add(int(self.cell_key(0, s[0], st["b"][i], st["lane"][i], m[0])))
        return sorted(cells)


class Intersection(Road):
    """Scenario A: four-arm intersection inside 400 m x 400 m (OQ-25).

    Two straight roads (E-W, N-S) cross at the origin; each has one lane per
    direction.  Each arm (E, N, W, S) is one inter-intersection area.
    """

    def __init__(self, sc_cfg, road_cfg):
        super().__init__(sc_cfg, road_cfg)
        self.half = sc_cfg["size_m"] / 2.0
        self.n_areas = 4
        k = int(math.ceil(self.half / self.L_s - 1e-9))
        self.K = [k] * 4
        self.lane_groups = 1
        self.lanes_per_group = 2
        self.w = 3.5

    def init_vehicles(self, seed, N):
        r = stream(seed, "mobility_init")
        road = r.integers(0, 2, N)                    # 0: E-W, 1: N-S
        direction = r.integers(0, 2, N)               # 0: +, 1: -
        s0 = r.uniform(-self.half, self.half, N)
        vmin, vmax = self.cfg["v_kmh"]
        speed = r.uniform(vmin, vmax, N) / 3.6
        return dict(road=road, dir=direction, s0=s0, speed=speed, N=N)

    def state(self, veh, t_s):
        sgn = np.where(veh["dir"] == 0, 1.0, -1.0)
        L = 2 * self.half
        s = (veh["s0"] + sgn * veh["speed"] * t_s + self.half) % L - self.half
        off = np.where(veh["dir"] == 0, -self.w / 2, self.w / 2)
        x = np.where(veh["road"] == 0, s, off)
        y = np.where(veh["road"] == 0, -off, s)
        xy = np.stack([x, y], 1)
        vel = np.stack([np.where(veh["road"] == 0, sgn * veh["speed"], 0.0),
                        np.where(veh["road"] == 1, sgn * veh["speed"], 0.0)], 1)
        # arms: 0=E (x>0), 1=N (y>0), 2=W, 3=S
        area = np.where(veh["road"] == 0, np.where(s >= 0, 0, 2), np.where(s >= 0, 1, 3))
        lon = np.minimum(np.abs(s), self.half - 1e-6)
        sec, m = self.psi(area, lon)
        inbound = (np.sign(s) * sgn) < 0
        lane = inbound.astype(int)
        return dict(xy=xy, vel=vel, area=area, lon=lon, sec=sec, b=np.zeros(veh["N"], int), lane=lane, m=m)

    def cell_centroid_of(self, xy):
        xy = np.atleast_2d(xy)
        on_ew = np.abs(xy[:, 1]) <= np.abs(xy[:, 0])
        s = np.where(on_ew, xy[:, 0], xy[:, 1])
        area = np.where(on_ew, np.where(s >= 0, 0, 2), np.where(s >= 0, 1, 3))
        lon = np.minimum(np.abs(s), self.half - 1e-6)
        sec, m = self.psi(area, lon)
        return self.centroid(area, sec, 0, 0, m)

    def centroid(self, area, sec, b, lane, m):
        area = np.asarray(area)
        r_ = np.asarray(sec) * self.L_s + (np.asarray(m) + 0.5) * self.L_g
        ux = np.select([area == 0, area == 2], [1.0, -1.0], 0.0)
        uy = np.select([area == 1, area == 3], [1.0, -1.0], 0.0)
        return np.stack([ux * r_, uy * r_], -1)


class Corridor(RingHighway):
    """Scenario C: 800 m corridor, 2 lanes (one per direction), ring-wrapped."""

    def __init__(self, sc_cfg, road_cfg):
        sc = dict(sc_cfg)
        sc.setdefault("lane_width_m", 3.5)
        sc["lanes_per_direction"] = 1
        sc.setdefault("n_clusters", 1)
        sc.setdefault("cluster_sigma_m", 1e9)
        Road.__init__(self, sc, road_cfg)
        self.L = sc["length_m"]
        self.n_areas = 1
        self.K = [int(math.ceil(self.L / self.L_s - 1e-9))]
        self.lane_groups = 2
        self.lanes_per_group = 1
        self.w = sc["lane_width_m"]

    def init_vehicles(self, seed, N):
        r = stream(seed, "mobility_init")
        x0 = r.uniform(0, self.L, N)
        direction = r.integers(0, 2, N)
        vmin, vmax = self.cfg["v_kmh"]
        return dict(x0=x0, dir=direction, lane=np.zeros(N, int), speed=r.uniform(vmin, vmax, N) / 3.6, N=N)


def make_road(cfg: dict, scenario: str) -> Road:
    sc = cfg["scenarios"][scenario]
    geom = sc["geometry"]
    if geom == "ring_highway":
        return RingHighway(sc, cfg["road"])
    if geom == "four_arm_intersection":
        return Intersection(sc, cfg["road"])
    if geom == "corridor":
        return Corridor(sc, cfg["road"])
    raise ValueError(geom)
