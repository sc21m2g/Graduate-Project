"""Convert LTL formulas into simple subgoal plans with Spot when available."""

from __future__ import annotations

import heapq
import math
import re
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

from gcrl_ltl.atomic_props import DRIVING_AP_NAMES, normalize_ap

try:
    import spot

    _HAS_SPOT = True
except ImportError:
    spot = None
    _HAS_SPOT = False


@dataclass
class BuchiEdge:
    src: int
    dst: int
    guard_str: str
    acc_sets: Tuple[int, ...]


@dataclass
class BuchiData:
    num_states: int
    init_state: int
    accepting: Set[int]
    edges: List[BuchiEdge]
    aps: Tuple[str, ...]


def spot_available() -> bool:
    return _HAS_SPOT


def ltl_to_buchi(ltl: str) -> BuchiData:
    if not _HAS_SPOT:
        raise RuntimeError(
            "Python package 'spot' is not installed. "
            "On Linux: apt install python3-spot or conda install spot; "
            "see https://spot.lrde.epita.fr/install.html"
        )
    formula = spot.formula(ltl)
    aut = formula.translate("generic", "sbacc")
    try:
        aut.merge_edges()
    except Exception:
        pass
    bdict = aut.get_dict()
    accepting: Set[int] = set()
    for s in range(aut.num_states()):
        if aut.state_is_accepting(s):
            accepting.add(s)
    edges: List[BuchiEdge] = []
    for s in range(aut.num_states()):
        for t in aut.out(s):
            g = spot.bdd_format_formula(bdict, t.cond)
            edges.append(BuchiEdge(s, t.dst, g, t.acc))
    aps = tuple(sorted({str(a) for a in aut.ap()}, key=str))
    return BuchiData(
        num_states=aut.num_states(),
        init_state=aut.get_init_state_number(),
        accepting=accepting,
        edges=edges,
        aps=aps,
    )


def _positive_atoms_from_guard(guard: str) -> List[str]:
    s = guard.replace(" ", "")
    if s in ("1", "true", "(1)"):
        return []
    parts = re.split(r"&+", s.strip("()"))
    out: List[str] = []
    for p in parts:
        if not p or p == "1":
            continue
        if p.startswith("!"):
            continue
        m = re.match(r"^([a-zA-Z_][a-zA-Z0-9_]*)$", p)
        if m:
            out.append(normalize_ap(m.group(1)))
    return out


def _default_edge_cost(
    positive_atoms: Sequence[str],
    value_map: Optional[Dict[str, float]] = None,
    default_v: float = 0.75,
) -> float:
    if not positive_atoms:
        return 0.0
    vals = []
    for a in positive_atoms:
        v = (value_map or {}).get(a, default_v)
        v = float(min(max(v, 1e-6), 1.0 - 1e-6))
        vals.append(-math.log(v))
    return min(vals)


def plan_buchi_greedy(
    buchi: BuchiData,
    *,
    value_map: Optional[Dict[str, float]] = None,
    default_v: float = 0.75,
    edge_cost_fn: Optional[Callable[[int, int, List[str]], float]] = None,
) -> Optional[Tuple[List[int], List[Optional[str]]]]:
    adj: Dict[int, List[Tuple[int, str, List[str]]]] = {i: [] for i in range(buchi.num_states)}
    for e in buchi.edges:
        pos = _positive_atoms_from_guard(e.guard_str)
        adj[e.src].append((e.dst, e.guard_str, pos))

    def cost_for_edge(_s: int, _d: int, pos: List[str]) -> float:
        if edge_cost_fn is not None:
            return float(edge_cost_fn(_s, _d, pos))
        return _default_edge_cost(pos, value_map=value_map, default_v=default_v)

    start = buchi.init_state
    dist: Dict[int, float] = {start: 0.0}
    parent: Dict[int, Tuple[int, Optional[str]]] = {}
    pq: List[Tuple[float, int]] = [(0.0, start)]
    while pq:
        d, u = heapq.heappop(pq)
        if d > dist.get(u, math.inf):
            continue
        if u in buchi.accepting:
            path_states: List[int] = []
            ap_seq: List[Optional[str]] = []
            cur = u
            while cur != start:
                prev, ap = parent[cur]
                path_states.append(cur)
                ap_seq.append(ap)
                cur = prev
            path_states.append(start)
            path_states.reverse()
            ap_seq.reverse()
            return path_states, ap_seq
        for v, _g, pos in adj[u]:
            c = cost_for_edge(u, v, pos)
            nd = d + c
            if nd < dist.get(v, math.inf):
                dist[v] = nd
                ap_hint = pos[0] if pos else None
                parent[v] = (u, ap_hint)
                heapq.heappush(pq, (nd, v))
    return None


def plan_subgoals_from_ltl(
    ltl: str,
    *,
    value_map: Optional[Dict[str, float]] = None,
    repeat_omega: int = 5,
) -> List[str]:
    b = ltl_to_buchi(ltl)
    planned = plan_buchi_greedy(b, value_map=value_map)
    if planned is None:
        return []
    _states, ap_seq = planned
    seq = [a for a in ap_seq if a is not None]

    seq = [a for a in seq if a in DRIVING_AP_NAMES]
    if not seq:
        return []
    last = seq[-1]
    tail = [last] * max(0, int(repeat_omega) - 1)
    return seq + tail
