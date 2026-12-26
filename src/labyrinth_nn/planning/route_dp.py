"""Finite-horizon route planning on recorded map edges, with observable score and revive state."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import IntEnum
from functools import cache
from graphlib import CycleError, TopologicalSorter
import inspect
from math import fsum, gcd, isclose, isfinite
from typing import TYPE_CHECKING

from labyrinth_nn.catalog.schema import ScoreSettings
from .scoring import ScoreCounts, base_score, scale_pts, score_gcd

if TYPE_CHECKING:
    from .economy import MacroEconomyProfile


class BlockType(IntEnum):
    # Wire values checked against LabyrinthNodeTypes.kt and BilibiliLabyrinthApi.kt.
    UNKNOWN = 0
    START = 1
    NORMAL_BATTLE = 2
    EX_BATTLE = 3
    LINK = 4
    ROLE_REWARD = 4
    EVENT = 5
    RELIC = 6
    SHOP = 7
    BOSS = 8
    CLEAR = -1


@dataclass(frozen=True)
class MapNode:
    block_id: int
    area: int
    column: int
    row: int
    block_type: int
    quest_id: int | None = None
    next_block_ids: tuple[int, ...] = ()
    is_area_last_point: bool = False

    def __post_init__(self):
        object.__setattr__(self, "next_block_ids", tuple(self.next_block_ids))


@dataclass(frozen=True)
class NodeOutcomeSpec:
    """Reward on success, in final points (integer or point-to-probability PMF).

    Times are conditional on the result of one try. Gold is a replay resource,
    never automatically added as points. A supplied spec replaces the whole node.
    """
    win_prob: float = 1.0
    gold_delta: int = 0
    direct_pts_buckets: int | dict[int, float] = 0
    expected_time_sec: float = 0.0
    fail_time_sec: float | None = None
    is_boss: bool | None = None
    is_non_boss_battle: bool | None = None


@dataclass(frozen=True)
class _OfficialOutcome(NodeOutcomeSpec):
    # Keep the fractional part of default rewards until the one final settlement floor.
    remainder: int = 0


@dataclass
class RouteGraph:
    nodes: dict[int, MapNode]
    children: dict[int, tuple[int, ...]]
    starts: tuple[int, ...]
    order: tuple[int, ...]
    area_ends: set[int]
    clear_ends: set[int]


def build_route_graph(nodes: Iterable[MapNode]) -> RouteGraph:
    by_id = {}
    areas = defaultdict(list)
    for node in nodes:
        if node.block_id in by_id:
            raise ValueError(f"duplicate block_id {node.block_id}")
        by_id[node.block_id] = node
        areas[node.area].append(node)
    if not by_id:
        raise ValueError("empty map")
    floors = sorted(areas)
    starts, ends, children, clear_ends = {}, set(), {}, set()
    for area in floors:
        group = areas[area]
        first = min(n.column for n in group)
        last = max((n.column for n in group if n.block_type not in (BlockType.CLEAR, BlockType.UNKNOWN)), default=first)
        starts[area] = tuple(n.block_id for n in group if n.column == first)
        ends.update(n.block_id for n in group if n.block_type not in (BlockType.CLEAR, BlockType.UNKNOWN) and
                    (n.is_area_last_point or n.column == last))
    parents = {i: [] for i in by_id}
    for index, area in enumerate(floors):
        for n in areas[area]:
            edges = [i for i in n.next_block_ids if i != -1 or i in by_id]
            for child in edges:
                if child not in by_id:
                    raise ValueError(f"missing block {child} referenced by {n.block_id}")
            crosses_area = any(by_id[i].area != area for i in edges)
            if crosses_area:
                ends.add(n.block_id)
            if index + 1 < len(floors) and n.block_id in ends and not crosses_area:
                edges.extend(starts[floors[index + 1]])
            children[n.block_id] = tuple(dict.fromkeys(edges))
            for child in children[n.block_id]:
                parents[child].append(n.block_id)
            if not edges and area == floors[-1] and (
                n.block_id in ends or n.block_type == BlockType.CLEAR
            ):
                clear_ends.add(n.block_id)
    try:
        order = tuple(TopologicalSorter(parents).static_order())
    except CycleError as exc:
        raise ValueError("cyclic labyrinth map") from exc
    return RouteGraph(by_id, children, starts[floors[0]], order, ends, clear_ends)


def node_score_counts(node: MapNode, area_end: bool, *, include_start_block: bool = True) -> ScoreCounts:
    """Known default collections assume a new role on LINK and one relic on RELIC."""
    kind = node.block_type
    if kind in (BlockType.CLEAR, BlockType.UNKNOWN) or (not include_start_block and kind == BlockType.START):
        return ScoreCounts()
    return ScoreCounts((node.area,) if area_end else (), (node.area,),
                       int(kind == BlockType.LINK), int(kind == BlockType.RELIC),
                       int(kind == BlockType.NORMAL_BATTLE), int(kind == BlockType.EX_BATTLE),
                       int(kind == BlockType.BOSS))


def default_node_outcome_specs(nodes: Iterable[MapNode] | RouteGraph, settings: ScoreSettings,
                               difficulty: int, *, win_probs: Mapping[int, float] | None = None,
                               times_sec: Mapping[int, float] | None = None,
                               reward_units: Mapping[int, int] | None = None,
                               reward_relics: Mapping[int, int] | None = None,
                               only_ids: Iterable[int] | None = None,
                               economy_profile: MacroEconomyProfile | None = None) -> dict[int, NodeOutcomeSpec]:
    graph = nodes if isinstance(nodes, RouteGraph) else build_route_graph(nodes)
    if economy_profile is not None:
        from .economy import build_macro_outcome_specs

        return build_macro_outcome_specs(
            graph,
            settings,
            difficulty,
            economy_profile,
            win_probs=win_probs,
            elapsed_secs=times_sec,
            reward_units=reward_units,
            reward_relics=reward_relics,
            only_ids=only_ids,
        )
    specs = {}
    for i in graph.nodes if only_ids is None else only_ids:
        node = graph.nodes[i]
        counts = node_score_counts(node, i in graph.area_ends)
        counts = replace(counts, units=counts.units + (reward_units or {}).get(i, 0),
                         relics=counts.relics + (reward_relics or {}).get(i, 0))
        base = base_score(settings, counts)
        t = node.block_type
        battle = t in (BlockType.NORMAL_BATTLE, BlockType.EX_BATTLE, BlockType.BOSS)
        # Timing defaults are planning priors. Recorded conditional times can override them.
        seconds = 30.0 if battle else float(t != BlockType.CLEAR)
        specs[i] = _OfficialOutcome(
            win_prob=(win_probs or {}).get(i, 1.0), expected_time_sec=(times_sec or {}).get(i, seconds),
            direct_pts_buckets=scale_pts(settings, difficulty, base),
            remainder=base * settings.score_rates[difficulty] % 100)
    return specs


def battle_flags(node: MapNode, spec: NodeOutcomeSpec) -> tuple[bool, bool]:
    boss = node.block_type == BlockType.BOSS if spec.is_boss is None else spec.is_boss
    nonboss = node.block_type in (BlockType.NORMAL_BATTLE, BlockType.EX_BATTLE)
    if spec.is_non_boss_battle is not None:
        nonboss = spec.is_non_boss_battle
    return boss, nonboss and not boss


@dataclass
class RouteDPResult:
    best_route: list[MapNode]
    score_distribution: dict[int, float]
    expected_score: float
    clear_prob: float
    prob_reach_target: float
    expected_time_sec: float
    hard_upper_bound: int
    num_buckets: int
    bucket_size: float
    # Choice AFTER the node yields a reward, keyed by (block, score bucket, remaining charge).
    policy: dict[tuple, int]


@dataclass(frozen=True)
class WalletOutcome:
    """Joint incremental collection and wallet after a shop/event, conditional on node success.

    Optional ``inventory_key`` carries a hashable custom inventory summary (e.g. relevant named
    unit/relic IDs and discount-relic state) across transitions when ``solve_route_dp`` is run
    with ``initial_inventory_key`` or when any outcome sets a non-None ``inventory_key``.
    Leaving ``inventory_key=None`` preserves the incoming ``inventory_key`` unchanged.
    Setting ``revive_granted=True`` grants a non-boss revive charge on exit (e.g. when a node
    newly acquires relic 50002) if no revive charge was already spent on that node.
    """
    extra_base_pts: int
    gold_after: int
    probability: float
    elapsed_sec: float = 0.0
    inventory_key: object = None
    revive_granted: bool = False


# Node, score after its direct reward, carried hundredth, charge, post-node gold (and optional inventory_key).
WalletModel = Callable[..., Sequence[WalletOutcome]]


def _wallet_model_inventory_arity(fn: WalletModel) -> tuple[bool, bool]:
    """Return ``(accepts_6th_positional, requires_6th_positional)`` for a wallet callback."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False, False
    positional = 0
    required_positional = 0
    has_varargs = False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            has_varargs = True
        elif param.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
            positional += 1
            if param.default is inspect.Parameter.empty:
                required_positional += 1
    return (has_varargs or positional >= 6), (required_positional >= 6)


@dataclass(frozen=True)
class _Metrics:
    score: float = 0.0
    clear: float = 0.0
    hit: float = 0.0
    time: float = 0.0
    upper: int = -1  # highest terminal bucket on ANY feasible continuation; -1 means no clear


def solve_route_dp(nodes: Iterable[MapNode] | RouteGraph, settings: ScoreSettings, difficulty: int,
                   outcome_specs: Mapping[int, NodeOutcomeSpec] | None = None,
                   target_score: int = 0, lambda_rate: float = 0.0,
                   revive_available: bool = False, *, confirmed_pts: int = 0,
                   score_remainder: int = 0, start_node_ids: Iterable[int] | None = None,
                   wallet_model: WalletModel | None = None, initial_gold: int = 0,
                   gold_bucket_size: int = 1,
                   economy_profile: MacroEconomyProfile | None = None,
                   initial_inventory_key: object = None) -> RouteDPResult:
    """Reverse-topological Bellman DP on reachable buckets, then forward probability propagation.

    Wipes settle at zero. A prevented defeat spends the charge and retries the same battle
    once. best_route is one representative successful trajectory of the adaptive policy.
    score_remainder is the carried hundredth of a point from a partial official settlement.
    The optional replay wallet model carries a fourth key (coins) when shop/event rewards
    depend on the path's spending history. It is absent from ordinary three-key policies.
    When ``initial_inventory_key`` is not None or any ``WalletOutcome`` sets a non-None
    ``inventory_key``, a fifth key (inventory_key) is tracked through states and policy keys;
    leaving ``WalletOutcome.inventory_key=None`` preserves the incoming inventory key.
    When wallet_model is provided and gold_bucket_size > 1, initial gold and carried post-node
    wallets are conservatively floor-quantized to multiples of gold_bucket_size; callers must
    NOT rely on a floor-quantized hard_upper_bound alone to certify target impossibility.
    """
    if lambda_rate < 0 or not isfinite(lambda_rate) or not 0 <= score_remainder < 100:
        raise ValueError("invalid time price or partial score remainder")
    if isinstance(gold_bucket_size, bool) or not isinstance(gold_bucket_size, int) or gold_bucket_size < 1:
        raise ValueError("gold_bucket_size must be an integer >= 1")
    if wallet_model is not None and initial_gold < 0:
        raise ValueError("initial_gold must be nonnegative")
    if wallet_model is not None and initial_inventory_key is not None:
        hash(initial_inventory_key)
    graph = nodes if isinstance(nodes, RouteGraph) else build_route_graph(nodes)
    specs = dict(outcome_specs or {})
    if specs.keys() - graph.nodes.keys():
        raise ValueError("outcome spec references an unknown block")
    missing_ids = graph.nodes.keys() - specs.keys()
    if missing_ids:
        specs.update(default_node_outcome_specs(
            graph, settings, difficulty, only_ids=missing_ids, economy_profile=economy_profile,
        ))
    starts = graph.starts if start_node_ids is None else tuple(start_node_ids)
    if not starts or any(i not in graph.nodes for i in starts):
        raise ValueError("supply at least one valid entry block")

    ticks = max(1, score_gcd(settings, difficulty)) * 100
    rate = settings.score_rates[difficulty]
    if wallet_model is not None:
        ticks = gcd(ticks, settings.unit_pts * rate, settings.relic_pts * rate)
    rewards = {}
    for i, spec in specs.items():
        raw = spec.direct_pts_buckets
        pmf = {raw: 1.0} if isinstance(raw, int) else raw
        times = (spec.expected_time_sec, spec.fail_time_sec)
        if (not 0 <= spec.win_prob <= 1 or any(t is not None and (not isfinite(t) or t < 0) for t in times)
                or not isclose(fsum(pmf.values()), 1, abs_tol=1e-12)
                or any(not isinstance(s, int) or s < 0 or not 0 <= p <= 1 for s, p in pmf.items())):
            raise ValueError(f"invalid outcome distribution or time on block {i}")
        fraction = spec.remainder if isinstance(spec, _OfficialOutcome) else 0
        rewards[i] = [(s * 100 + fraction, p) for s, p in pmf.items() if p]
        for reward, _ in rewards[i]:
            ticks = gcd(ticks, reward)
    initial_bucket, offset = divmod(confirmed_pts * 100 + score_remainder, ticks)

    def points(bucket):
        return (bucket * ticks + offset) // 100

    def canonical_gold(wallet: int) -> int:
        if wallet_model is None:
            return 0
        if wallet < 0:
            raise ValueError("invalid conditional wallet reward")
        if gold_bucket_size == 1:
            return wallet
        return (wallet // gold_bucket_size) * gold_bucket_size

    @cache
    def battle_steps(i, charge):
        spec = specs[i]
        p = spec.win_prob
        retry = charge and battle_flags(graph.nodes[i], spec)[1]
        fail_sec = spec.expected_time_sec if spec.fail_time_sec is None else spec.fail_time_sec
        one_try_time = p * spec.expected_time_sec + (1 - p) * fail_sec
        time = one_try_time * (1 + (1 - p) * retry)
        passes = [(charge, p)]
        if retry:
            passes.append((False, (1 - p) * p))
        steps = [(reward // ticks, after, mass * prob) for after, mass in passes if mass
                 for reward, prob in rewards[i]]
        return steps, (1 - p) ** (2 if retry else 1), time

    has_wallet = wallet_model is not None
    quantize_wallet = has_wallet and gold_bucket_size > 1
    pass_inv, requires_inv = _wallet_model_inventory_arity(wallet_model) if has_wallet else (False, False)
    nodes_by_id = graph.nodes
    start_gold = canonical_gold(initial_gold)
    clear_ends = graph.clear_ends
    use_target = target_score > 0

    def _run_dp(track_inv: bool) -> RouteDPResult | None:
        policy = {}
        entries_at = defaultdict(set)
        initial = (
            (initial_bucket, revive_available, start_gold, initial_inventory_key)
            if track_inv
            else (initial_bucket, revive_available, start_gold)
        )
        for i in starts:
            entries_at[i].add(initial)
        trans_at = {}
        for i in graph.order:
            # A prefix is reachable under any choice here, before fixing the optimal policy.
            entry_set = entries_at.pop(i, None)
            if not entry_set:
                continue
            t_map = {}
            exits = set()
            exits_add = exits.add
            bs_false = battle_steps(i, False)
            bs_true = battle_steps(i, True) if revive_available else None
            if not has_wallet:
                for args in entry_set:
                    bucket, charge, _ = args
                    if charge:
                        if bs_true is None:
                            bs_true = battle_steps(i, True)
                        steps, wipe, time = bs_true
                    else:
                        steps, wipe, time = bs_false
                    if not steps:
                        t_map[args] = ([], wipe, time)
                        continue
                    if len(steps) == 1:
                        d, c, p = steps[0]
                        b2 = bucket + d
                        t_map[args] = ([(b2, c, 0, p)], wipe, time)
                        exits_add((b2, c, 0))
                    else:
                        out = [(bucket + d, c, 0, p) for d, c, p in steps]
                        t_map[args] = (out, wipe, time)
                        for step in out:
                            exits_add((step[0], step[1], step[2]))
            elif not track_inv:
                node_i = nodes_by_id[i]
                gold_delta_i = specs[i].gold_delta
                for args in entry_set:
                    bucket, charge, gold = args
                    if charge:
                        if bs_true is None:
                            bs_true = battle_steps(i, True)
                        steps, wipe, time = bs_true
                    else:
                        steps, wipe, time = bs_false
                    if not steps:
                        t_map[args] = ([], wipe, time)
                        continue
                    wallet = gold + gold_delta_i
                    if len(steps) == 1:
                        delta, remaining, prob = steps[0]
                        b = bucket + delta
                        pts, rem = divmod(b * ticks + offset, 100)
                        outcomes = wallet_model(node_i, pts, rem, remaining, wallet)
                        if len(outcomes) == 1:
                            o = outcomes[0]
                            if o.inventory_key is not None:
                                return None
                            op = o.probability
                            if op != 1.0 and not isclose(op, 1.0, abs_tol=1e-12):
                                raise ValueError("wallet rewards must have unit probability mass")
                            extra, residue = divmod(o.extra_base_pts * rate, ticks)
                            if residue or o.gold_after < 0 or o.elapsed_sec < 0 or not 0 <= op <= 1:
                                raise ValueError("invalid conditional wallet reward")
                            mass = prob * op
                            g_after = (o.gold_after // gold_bucket_size) * gold_bucket_size if quantize_wallet else o.gold_after
                            b2 = b + extra
                            after_charge = remaining or (o.revive_granted and not charge)
                            t_map[args] = ([(b2, after_charge, g_after, mass)], wipe, time + mass * o.elapsed_sec)
                            exits_add((b2, after_charge, g_after))
                            continue
                        if not isclose(fsum(o.probability for o in outcomes), 1.0, abs_tol=1e-12):
                            raise ValueError("wallet rewards must have unit probability mass")
                        if not quantize_wallet:
                            extended = []
                            for o in outcomes:
                                if o.inventory_key is not None:
                                    return None
                                extra, residue = divmod(o.extra_base_pts * rate, ticks)
                                if residue or o.gold_after < 0 or o.elapsed_sec < 0 or not 0 <= o.probability <= 1:
                                    raise ValueError("invalid conditional wallet reward")
                                if o.probability:
                                    mass = prob * o.probability
                                    b2 = b + extra
                                    after_charge = remaining or (o.revive_granted and not charge)
                                    extended.append((b2, after_charge, o.gold_after, mass))
                                    exits_add((b2, after_charge, o.gold_after))
                                    time += mass * o.elapsed_sec
                            t_map[args] = (extended, wipe, time)
                            continue
                        merged_single: dict[tuple[int, bool, int], list[float]] = defaultdict(list)
                        for o in outcomes:
                            if o.inventory_key is not None:
                                return None
                            extra, residue = divmod(o.extra_base_pts * rate, ticks)
                            if residue or o.gold_after < 0 or o.elapsed_sec < 0 or not 0 <= o.probability <= 1:
                                raise ValueError("invalid conditional wallet reward")
                            if o.probability:
                                mass = prob * o.probability
                                q_gold = (o.gold_after // gold_bucket_size) * gold_bucket_size
                                after_charge = remaining or (o.revive_granted and not charge)
                                merged_single[b + extra, after_charge, q_gold].append(mass)
                                time += mass * o.elapsed_sec
                        out = [(b2, rem2, g2, fsum(ps)) for (b2, rem2, g2), ps in merged_single.items()]
                        t_map[args] = (out, wipe, time)
                        exits.update(merged_single.keys())
                        continue

                    if not quantize_wallet:
                        extended = []
                        for delta, remaining, prob in steps:
                            b = bucket + delta
                            pts, rem = divmod(b * ticks + offset, 100)
                            outcomes = wallet_model(node_i, pts, rem, remaining, wallet)
                            if not isclose(fsum(o.probability for o in outcomes), 1.0, abs_tol=1e-12):
                                raise ValueError("wallet rewards must have unit probability mass")
                            for o in outcomes:
                                if o.inventory_key is not None:
                                    return None
                                extra, residue = divmod(o.extra_base_pts * rate, ticks)
                                if residue or o.gold_after < 0 or o.elapsed_sec < 0 or not 0 <= o.probability <= 1:
                                    raise ValueError("invalid conditional wallet reward")
                                if o.probability:
                                    mass = prob * o.probability
                                    b2 = b + extra
                                    after_charge = remaining or (o.revive_granted and not charge)
                                    extended.append((b2, after_charge, o.gold_after, mass))
                                    exits_add((b2, after_charge, o.gold_after))
                                    time += mass * o.elapsed_sec
                        t_map[args] = (extended, wipe, time)
                    else:
                        merged: dict[tuple[int, bool, int], list[float]] = defaultdict(list)
                        for delta, remaining, prob in steps:
                            b = bucket + delta
                            pts, rem = divmod(b * ticks + offset, 100)
                            outcomes = wallet_model(node_i, pts, rem, remaining, wallet)
                            if not isclose(fsum(o.probability for o in outcomes), 1.0, abs_tol=1e-12):
                                raise ValueError("wallet rewards must have unit probability mass")
                            for o in outcomes:
                                if o.inventory_key is not None:
                                    return None
                                extra, residue = divmod(o.extra_base_pts * rate, ticks)
                                if residue or o.gold_after < 0 or o.elapsed_sec < 0 or not 0 <= o.probability <= 1:
                                    raise ValueError("invalid conditional wallet reward")
                                if o.probability:
                                    mass = prob * o.probability
                                    q_gold = (o.gold_after // gold_bucket_size) * gold_bucket_size
                                    after_charge = remaining or (o.revive_granted and not charge)
                                    merged[b + extra, after_charge, q_gold].append(mass)
                                    time += mass * o.elapsed_sec
                        out = [(b2, rem2, g2, fsum(probs)) for (b2, rem2, g2), probs in merged.items()]
                        t_map[args] = (out, wipe, time)
                        exits.update(merged.keys())
            else:
                node_i = nodes_by_id[i]
                gold_delta_i = specs[i].gold_delta
                for args in entry_set:
                    bucket, charge, gold, inv_key = args
                    if charge:
                        if bs_true is None:
                            bs_true = battle_steps(i, True)
                        steps, wipe, time = bs_true
                    else:
                        steps, wipe, time = bs_false
                    if not steps:
                        t_map[args] = ([], wipe, time)
                        continue
                    wallet = gold + gold_delta_i
                    if not quantize_wallet:
                        extended = []
                        for delta, remaining, prob in steps:
                            b = bucket + delta
                            pts, rem = divmod(b * ticks + offset, 100)
                            outcomes = (
                                wallet_model(node_i, pts, rem, remaining, wallet, inv_key)
                                if pass_inv
                                else wallet_model(node_i, pts, rem, remaining, wallet)
                            )
                            if not isclose(fsum(o.probability for o in outcomes), 1.0, abs_tol=1e-12):
                                raise ValueError("wallet rewards must have unit probability mass")
                            for o in outcomes:
                                extra, residue = divmod(o.extra_base_pts * rate, ticks)
                                if residue or o.gold_after < 0 or o.elapsed_sec < 0 or not 0 <= o.probability <= 1:
                                    raise ValueError("invalid conditional wallet reward")
                                if o.probability:
                                    mass = prob * o.probability
                                    b2 = b + extra
                                    next_inv = inv_key if o.inventory_key is None else o.inventory_key
                                    after_charge = remaining or (o.revive_granted and not charge)
                                    extended.append((b2, after_charge, o.gold_after, next_inv, mass))
                                    exits_add((b2, after_charge, o.gold_after, next_inv))
                                    time += mass * o.elapsed_sec
                        t_map[args] = (extended, wipe, time)
                    else:
                        merged_inv: dict[tuple[int, bool, int, object], list[float]] = defaultdict(list)
                        for delta, remaining, prob in steps:
                            b = bucket + delta
                            pts, rem = divmod(b * ticks + offset, 100)
                            outcomes = (
                                wallet_model(node_i, pts, rem, remaining, wallet, inv_key)
                                if pass_inv
                                else wallet_model(node_i, pts, rem, remaining, wallet)
                            )
                            if not isclose(fsum(o.probability for o in outcomes), 1.0, abs_tol=1e-12):
                                raise ValueError("wallet rewards must have unit probability mass")
                            for o in outcomes:
                                extra, residue = divmod(o.extra_base_pts * rate, ticks)
                                if residue or o.gold_after < 0 or o.elapsed_sec < 0 or not 0 <= o.probability <= 1:
                                    raise ValueError("invalid conditional wallet reward")
                                if o.probability:
                                    mass = prob * o.probability
                                    q_gold = (o.gold_after // gold_bucket_size) * gold_bucket_size
                                    next_inv = inv_key if o.inventory_key is None else o.inventory_key
                                    after_charge = remaining or (o.revive_granted and not charge)
                                    merged_inv[b + extra, after_charge, q_gold, next_inv].append(mass)
                                    time += mass * o.elapsed_sec
                        out = [
                            (b2, rem2, g2, inv2, fsum(probs))
                            for (b2, rem2, g2, inv2), probs in merged_inv.items()
                        ]
                        t_map[args] = (out, wipe, time)
                        exits.update(merged_inv.keys())
            trans_at[i] = t_map
            for child in graph.children[i]:
                entries_at[child].update(exits)

        values_at = {i: {} for i in graph.nodes}
        for i in reversed(graph.order):
            t_map = trans_at.get(i)
            if not t_map:
                continue
            children = graph.children[i]
            n_children = len(children)
            is_clear_end = i in clear_ends
            child_vals = [values_at[c] for c in children] if n_children else ()
            after_i = {}
            val_i = {}
            for args, (steps, _, time) in t_map.items():
                score = clear = hit = 0.0
                upper = -1
                for step in steps:
                    if track_inv:
                        b, remaining, wallet, inv2, prob = step
                        exit_state = (b, remaining, wallet, inv2)
                    else:
                        b, remaining, wallet, prob = step
                        exit_state = (b, remaining, wallet)
                    cont = after_i.get(exit_state)
                    if cont is None:
                        if n_children == 1:
                            c0 = children[0]
                            cont = child_vals[0][exit_state]
                            pkey = (
                                (i, b, remaining, wallet, inv2)
                                if track_inv
                                else ((i, b, remaining, wallet) if has_wallet else (i, b, remaining))
                            )
                            policy[pkey] = c0
                        elif n_children > 1:
                            best_c = children[0]
                            best_m = child_vals[0][exit_state]
                            best_k = (
                                (best_m[2] - lambda_rate * best_m[3], best_m[0], best_m[1], -best_m[3])
                                if use_target
                                else (best_m[0], best_m[1], -best_m[3])
                            )
                            max_u = best_m[4]
                            for idx in range(1, n_children):
                                c = children[idx]
                                m = child_vals[idx][exit_state]
                                if m[4] > max_u:
                                    max_u = m[4]
                                k = (
                                    (m[2] - lambda_rate * m[3], m[0], m[1], -m[3])
                                    if use_target
                                    else (m[0], m[1], -m[3])
                                )
                                if k > best_k:
                                    best_c, best_m, best_k = c, m, k
                            pkey = (
                                (i, b, remaining, wallet, inv2)
                                if track_inv
                                else ((i, b, remaining, wallet) if has_wallet else (i, b, remaining))
                            )
                            policy[pkey] = best_c
                            cont = best_m if max_u == best_m[4] else (best_m[0], best_m[1], best_m[2], best_m[3], max_u)
                        elif is_clear_end:
                            sc = points(b)
                            cont = (float(sc), 1.0, float(sc >= target_score), 0.0, b)
                        else:
                            cont = (0.0, 0.0, 0.0, 0.0, -1)
                        after_i[exit_state] = cont
                    score += prob * cont[0]
                    clear += prob * cont[1]
                    hit += prob * cont[2]
                    time += prob * cont[3]
                    if cont[4] > upper:
                        upper = cont[4]
                val_i[args] = (score, clear, hit, time, upper)
            values_at[i] = val_i

        def entry_key(pair):
            m = pair[1]
            return (m[2] - lambda_rate * m[3], m[0], m[1], -m[3]) if use_target else (m[0], m[1], -m[3])

        entries = [(i, values_at[i][initial]) for i in starts]
        entry, metrics = max(entries, key=entry_key)
        bound = max(m[4] for _, m in entries)
        mass = defaultdict(lambda: defaultdict(float))
        mass[entry][initial] = 1.0
        distribution = defaultdict(float)
        for i in graph.order:
            incoming_map = mass.pop(i, None)
            if not incoming_map:
                continue
            t_map = trans_at[i]
            has_children = bool(graph.children[i])
            is_clear_end = i in clear_ends
            for state_args, incoming in incoming_map.items():
                steps, wipe, _ = t_map[state_args]
                if wipe:
                    distribution[0] += incoming * wipe
                for step in steps:
                    if track_inv:
                        b, remaining, wallet, inv2, prob = step
                        exit_state = (b, remaining, wallet, inv2)
                        key_state = (i, b, remaining, wallet, inv2)
                    else:
                        b, remaining, wallet, prob = step
                        exit_state = (b, remaining, wallet)
                        key_state = (i, b, remaining, wallet) if has_wallet else (i, b, remaining)
                    if has_children:
                        if key_state not in policy:
                            raise RuntimeError(f"missing policy entry for nonterminal state {key_state}")
                        child = policy[key_state]
                        mass[child][exit_state] += incoming * prob
                    else:
                        distribution[points(b) if is_clear_end else 0] += incoming * prob

        route = []
        i = entry
        cur_state = initial
        while i is not None:
            route.append(nodes_by_id[i])
            steps, _, _ = trans_at[i][cur_state]
            if not steps:
                break
            if graph.children[i]:
                def _rollout_weight(step):
                    if track_inv:
                        key_st = (i, step[0], step[1], step[2], step[3])
                        ex = (step[0], step[1], step[2], step[3])
                        p = step[4]
                    else:
                        key_st = (i, step[0], step[1], step[2]) if has_wallet else (i, step[0], step[1])
                        ex = (step[0], step[1], step[2])
                        p = step[3]
                    return p * values_at[policy[key_st]][ex][1]
                chosen_step = max(steps, key=_rollout_weight)
                if track_inv:
                    cur_state = (chosen_step[0], chosen_step[1], chosen_step[2], chosen_step[3])
                    key_state = (i, *cur_state)
                else:
                    cur_state = (chosen_step[0], chosen_step[1], chosen_step[2])
                    key_state = (i, *cur_state) if has_wallet else (i, cur_state[0], cur_state[1])
                if key_state not in policy:
                    raise RuntimeError(f"missing policy entry for nonterminal rollout state {key_state}")
                i = policy[key_state]
            else:
                clear_w = 1.0 if i in clear_ends else 0.0
                chosen_step = max(steps, key=lambda step: step[-1] * clear_w)
                cur_state = chosen_step[:-1]
                i = None
        top = 0 if bound < 0 else points(bound)
        return RouteDPResult(route, dict(sorted(distribution.items())), metrics[0], metrics[1],
                             metrics[2], metrics[3], top, max(300, bound),
                             ticks / 100, policy)

    if has_wallet and (initial_inventory_key is not None or requires_inv):
        result = _run_dp(True)
    else:
        result = _run_dp(False)
        if result is None:
            result = _run_dp(True)
    assert result is not None
    return result


@dataclass(frozen=True)
class EarlyStopDecision:
    decision: str
    reason: str

    @property
    def should_retire(self) -> bool:
        return self.decision == "RETIRE"


def evaluate_early_stop(confirmed_pts: int, max_achievable_remaining_pts: int, target_score: int,
                        prob_reach_target: float = 1.0, expected_time_sec: float = 0.0,
                        lambda_rate: float = 0.0) -> EarlyStopDecision:
    top = confirmed_pts + max_achievable_remaining_pts
    if target_score > 0 and top < target_score:
        return EarlyStopDecision("RETIRE", f"单条可达路径的分数上界 {top} 低于目标 {target_score}")
    if target_score > 0 and lambda_rate > 0 and prob_reach_target < lambda_rate * expected_time_sec:
        return EarlyStopDecision("RETIRE", f"剩余命中率 {prob_reach_target:.4g} 低于时间成本 "
                                 f"{lambda_rate:.4g} × {expected_time_sec:.4g} 秒")
    return EarlyStopDecision("ACCEPT", "当前后缀通过分数上界与时间收益门禁")


@dataclass
class OpeningMapEvaluation(RouteDPResult):
    should_reroll: bool
    decision: str
    reason: str
    attempt_time_sec: float


def score_opening_map(nodes, settings, difficulty, outcome_specs=None, target_score=0,
                      lambda_rate=0.0, restart_time_sec=1.0, revive_available=False,
                      *, confirmed_pts=0, score_remainder=0,
                      wallet_model: WalletModel | None = None, initial_gold: int = 0,
                      gold_bucket_size: int = 1,
                      economy_profile: MacroEconomyProfile | None = None,
                      initial_inventory_key: object = None) -> OpeningMapEvaluation:
    if restart_time_sec < 0 or not isfinite(restart_time_sec):
        raise ValueError("invalid restart duration")
    graph = nodes if isinstance(nodes, RouteGraph) else build_route_graph(nodes)
    result = solve_route_dp(graph, settings, difficulty, outcome_specs, target_score, lambda_rate,
                            revive_available, confirmed_pts=confirmed_pts, score_remainder=score_remainder,
                            wallet_model=wallet_model, initial_gold=initial_gold,
                            gold_bucket_size=gold_bucket_size, economy_profile=economy_profile,
                            initial_inventory_key=initial_inventory_key)
    upper_bound = result.hard_upper_bound
    if wallet_model is not None and gold_bucket_size > 1 and target_score > 0:
        from .marginal_eval import PlanningState, estimate_score_ceiling

        ceiling_state = PlanningState(
            difficulty=difficulty,
            gold=initial_gold,
            confirmed_pts=confirmed_pts,
            score_remainder=score_remainder,
            has_enhance_node_21=economy_profile.has_enhance_node_21 if economy_profile is not None else True,
            has_enhance_node_41=economy_profile.has_enhance_node_41 if economy_profile is not None else True,
            extra_discount_pct=economy_profile.guild.extra_shop_discount_pct if economy_profile is not None else 0,
            gold_income_multiplier=economy_profile.guild.gold_income_multiplier if economy_profile is not None else 1.0,
        )
        ceiling = estimate_score_ceiling(
            ceiling_state,
            tuple(graph.nodes.values()),
            settings,
            economy_profile=economy_profile,
            outcome_specs=outcome_specs,
        )
        upper_bound = max(upper_bound, ceiling.optimistic_upper_bound)
    gate = evaluate_early_stop(confirmed_pts, upper_bound - confirmed_pts, target_score,
                               result.prob_reach_target, result.expected_time_sec, lambda_rate)
    if (
        gate.should_retire
        and wallet_model is not None
        and gold_bucket_size > 1
        and target_score > 0
    ):
        exact = solve_route_dp(
            graph, settings, difficulty, outcome_specs, target_score, lambda_rate,
            revive_available, confirmed_pts=confirmed_pts, score_remainder=score_remainder,
            wallet_model=wallet_model, initial_gold=initial_gold, gold_bucket_size=1,
            economy_profile=economy_profile, initial_inventory_key=initial_inventory_key,
        )
        exact_gate = evaluate_early_stop(confirmed_pts, exact.hard_upper_bound - confirmed_pts, target_score,
                                         exact.prob_reach_target, exact.expected_time_sec, lambda_rate)
        result = exact
        gate = exact_gate
    return OpeningMapEvaluation(**vars(result), should_reroll=gate.should_retire,
                                decision=gate.decision, reason=gate.reason,
                                attempt_time_sec=restart_time_sec if gate.should_retire else result.expected_time_sec)
