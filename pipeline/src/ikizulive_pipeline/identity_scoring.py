from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from .appearance import MemberPrototype, appearance_distance
from .gap_recovery import MAX_SPEED_MPS

INF = 1e9
APP_STRENGTH_FRAMES = 6.0
APP_COST_SCALE = 2.8
APP_ABS_GATE = 6.0
APP_REL_GATE = 3.5
SEAM_PENALTY = 6.0
COVERAGE_REWARD = 0.15
ABSENT_COST = 3.0
STAY_BONUS = 1.0
SPEED_COST = 0.5
PROJECTION_NOISE_M = 0.50
CONTINUITY_REACH_FRAMES = 30
MILP_TIME_LIMIT_S = 20.0
CONTINUITY_BONUS = 3.0
CONTINUITY_GAP_FRAMES = 6
CONTINUITY_DIST_M = 0.35
SOFT_ANCHOR_PENALTY = 8.0


@dataclass(frozen=True)
class Piece:
    seg: int
    pairs: tuple[tuple[int, int], ...]
    left_owner: int | None
    right_owner: int | None
    stay_owner: int | None = None

    @property
    def first(self) -> int:
        return self.pairs[0][0]

    @property
    def last(self) -> int:
        return self.pairs[-1][0]


@dataclass(frozen=True)
class Anchor:
    frame: int
    x: float
    y: float
    soft: bool = False


def clear_costs(cache: list[dict], pairs: tuple[tuple[int, int], ...], proto: MemberPrototype) -> list[float]:
    costs: list[float] = []
    for f, di in pairs:
        fdata = cache[f]
        if not bool(fdata["bib_valid"][di]) or fdata["overlaps"][di] >= 0.25:
            continue
        exp_h = float(fdata["guarded"][di].exp_h)
        tw = float(fdata["torso_width"][di])
        if tw < 0.09 * exp_h:
            continue
        db, dp, _ = appearance_distance(
            fdata["bib_lab"][di], True, fdata["pants_lab"][di], bool(fdata["pants_valid"][di]),
            proto, torso_width=tw, exp_h=exp_h,
        )
        costs.append(0.25 * db + 0.22 * dp)
    return costs


def run_appearance_cost(
    cache: list[dict], pairs: tuple[tuple[int, int], ...], proto: MemberPrototype
) -> tuple[float, int]:
    costs = clear_costs(cache, pairs, proto)
    if not costs:
        return 0.0, 0
    return float(np.median(costs)), len(costs)


class Scorer:
    def __init__(
        self,
        cache: list[dict],
        frame_times: list[float],
        protos: dict[int, MemberPrototype],
        left: dict[int, Anchor | None],
        right: dict[int, Anchor | None],
    ) -> None:
        self.cache = cache
        self.frame_times = frame_times
        self.protos = protos
        self.left = left
        self.right = right
        self._evidence: dict[Piece, tuple[dict[int, float], int]] = {}

    def xy(self, f: int, di: int) -> tuple[float, float]:
        xy = self.cache[f]["xy"]
        return float(xy[di, 0]), float(xy[di, 1])

    def step(self, fa: int, xa: float, ya: float, fb: int, xb: float, yb: float) -> float:
        dt = max(1e-4, abs(self.frame_times[fb] - self.frame_times[fa]))
        dist = math.hypot(xb - xa, yb - ya)
        if dist > MAX_SPEED_MPS * dt + PROJECTION_NOISE_M:
            return INF
        return SPEED_COST * min(dist / dt, MAX_SPEED_MPS)

    def link_cost(self, prev: Piece, nxt: Piece) -> float:
        if nxt.first <= prev.last:
            return INF
        xa, ya = self.xy(*prev.pairs[-1])
        xb, yb = self.xy(*nxt.pairs[0])
        return self.step(prev.last, xa, ya, nxt.first, xb, yb)

    def _evidence_for(self, piece: Piece) -> tuple[dict[int, float], int]:
        cached = self._evidence.get(piece)
        if cached is not None:
            return cached
        own: dict[int, float] = {}
        n_clear = 0
        for tid, proto in self.protos.items():
            costs = clear_costs(self.cache, piece.pairs, proto)
            n_clear = len(costs)
            own[tid] = float(np.median(costs)) if costs else 0.0
        self._evidence[piece] = (own, n_clear)
        return own, n_clear

    def evidence_strength(self, piece: Piece) -> float:
        return min(1.0, self._evidence_for(piece)[1] / APP_STRENGTH_FRAMES)

    def edge_cost(self, tid: int, piece: Piece) -> float:
        total = 0.0
        a = self.left.get(tid)
        if a is not None:
            xb, yb = self.xy(*piece.pairs[0])
            c = self.step(a.frame, a.x, a.y, piece.first, xb, yb)
            if c >= INF:
                if not a.soft:
                    return INF
                c = SOFT_ANCHOR_PENALTY
            if piece.first - a.frame <= CONTINUITY_REACH_FRAMES:
                total += c
        b = self.right.get(tid)
        if b is not None:
            xa, ya = self.xy(*piece.pairs[-1])
            c = self.step(piece.last, xa, ya, b.frame, b.x, b.y)
            if c >= INF:
                if not b.soft:
                    return INF
                c = SOFT_ANCHOR_PENALTY
            if b.frame - piece.last <= CONTINUITY_REACH_FRAMES:
                total += c
        return total

    def piece_cost(self, tid: int, piece: Piece) -> float:
        own, n_clear = self._evidence_for(piece)
        strength = min(1.0, n_clear / APP_STRENGTH_FRAMES)
        gap = own[tid] - min(own.values())
        if piece.stay_owner != tid and strength >= 0.5 and (own[tid] > APP_ABS_GATE or gap > APP_REL_GATE):
            return INF
        edge = self.edge_cost(tid, piece)
        if edge >= INF:
            return INF
        value = strength * APP_COST_SCALE * gap + edge - COVERAGE_REWARD * len(piece.pairs)
        for owner in (piece.left_owner, piece.right_owner):
            if owner is not None and owner != tid:
                value += SEAM_PENALTY
        if piece.stay_owner == tid:
            value -= STAY_BONUS
        return value

    def compatible(self, a: Piece, b: Piece) -> bool:
        first, second = (a, b) if a.first <= b.first else (b, a)
        return self.link_cost(first, second) < INF

    def continues(self, prev: Piece, nxt: Piece) -> bool:
        gap = nxt.first - prev.last
        if not 0 < gap <= CONTINUITY_GAP_FRAMES:
            return False
        xa, ya = self.xy(*prev.pairs[-1])
        xb, yb = self.xy(*nxt.pairs[0])
        return math.hypot(xb - xa, yb - ya) <= CONTINUITY_DIST_M

    def absent_cost(self, tid: int) -> float:
        return ABSENT_COST


def _trim(piece: Piece, occupied: set[int]) -> Piece | None:
    pairs = tuple(pair for pair in piece.pairs if pair[0] not in occupied)
    if not pairs:
        return None
    if len(pairs) == len(piece.pairs):
        return piece
    return Piece(piece.seg, pairs, piece.left_owner, piece.right_owner, piece.stay_owner)


def solve_assignment(
    scorer: Scorer,
    variable: list[Piece],
    fixed: dict[int, list[Piece]],
    members: list[int],
) -> dict[int, tuple[int, Piece]] | None:
    occupied = {tid: {f for q in fixed.get(tid, ()) for f, _ in q.pairs} for tid in members}
    options: list[list[tuple[int, Piece, float]]] = []
    for p in variable:
        opts = []
        for tid in members:
            trimmed = _trim(p, occupied[tid])
            if trimmed is None:
                continue
            cost = scorer.piece_cost(tid, trimmed)
            if cost >= INF:
                continue
            if any(not scorer.compatible(trimmed, q) for q in fixed.get(tid, ())):
                continue
            opts.append((tid, trimmed, cost))
        options.append(opts)

    index: dict[tuple[int, int], int] = {}
    option_piece: dict[tuple[int, int], Piece] = {}
    costs: list[float] = []
    for pi, opts in enumerate(options):
        for tid, trimmed, cost in opts:
            index[(pi, tid)] = len(costs)
            option_piece[(pi, tid)] = trimmed
            costs.append(cost)
    if not index:
        return {}
    free_members = [t for t in members if not fixed.get(t) and any((pi, t) in index for pi in range(len(variable)))]
    y_index = {t: len(costs) + k for k, t in enumerate(free_members)}
    chain_links = [
        (pi, pj, tid)
        for pi in range(len(variable))
        for pj in range(len(variable))
        if pi != pj and scorer.continues(variable[pi], variable[pj])
        for tid in members
        if (pi, tid) in index and (pj, tid) in index
    ]
    z_base = len(costs) + len(free_members)
    n_vars = z_base + len(chain_links)
    c = np.array(
        costs + [scorer.absent_cost(t) for t in free_members] + [-CONTINUITY_BONUS] * len(chain_links),
        dtype=np.float64,
    )

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    ubs: list[float] = []
    lbs: list[float] = []

    def add_row(entries: list[tuple[int, float]], lb: float, ub: float) -> None:
        r = len(ubs)
        for col, val in entries:
            rows.append(r)
            cols.append(col)
            vals.append(val)
        lbs.append(lb)
        ubs.append(ub)

    for pi, opts in enumerate(options):
        if len(opts) > 1:
            add_row([(index[(pi, tid)], 1.0) for tid, _, _ in opts], -np.inf, 1.0)
    for k, (pi, pj, tid) in enumerate(chain_links):
        add_row([(z_base + k, 1.0), (index[(pi, tid)], -1.0)], -np.inf, 0.0)
        add_row([(z_base + k, 1.0), (index[(pj, tid)], -1.0)], -np.inf, 0.0)
    for tid in members:
        mine = [pi for pi in range(len(variable)) if (pi, tid) in index]
        for a in range(len(mine)):
            for b in range(a + 1, len(mine)):
                if not scorer.compatible(option_piece[(mine[a], tid)], option_piece[(mine[b], tid)]):
                    add_row([(index[(mine[a], tid)], 1.0), (index[(mine[b], tid)], 1.0)], -np.inf, 1.0)
        if tid in y_index:
            add_row([(y_index[tid], 1.0)] + [(index[(pi, tid)], 1.0) for pi in mine], 1.0, np.inf)

    constraints = []
    if ubs:
        a_mat = coo_matrix((vals, (rows, cols)), shape=(len(ubs), n_vars)).tocsr()
        constraints.append(LinearConstraint(a_mat, np.array(lbs), np.array(ubs)))
    res = milp(
        c,
        constraints=constraints,
        integrality=np.ones(n_vars),
        bounds=Bounds(0, 1),
        options={"time_limit": MILP_TIME_LIMIT_S},
    )
    if res.x is None:
        return None
    return {pi: (tid, option_piece[(pi, tid)]) for (pi, tid), col in index.items() if res.x[col] > 0.5}
