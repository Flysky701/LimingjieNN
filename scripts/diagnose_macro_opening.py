"""Replay the six fixed macro openings and trace the actual policy gates, CPU only."""
import json
import math
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.benchmark_macro_dp import MacroSimConfig, _build_policy, generate_macro_episode
from labyrinth_nn.env import run_env as env
from labyrinth_nn.planning.marginal_eval import _enumerate_event_leaves, _prune_pareto_ticks_gold as frontier


def shop_frontier(incoming, shelves, fees, discount, unit, relic):
    """Relax duplicate ownership and fixed slots, but charge each refresh and purchase."""
    leave = []
    current = incoming
    for index, shelf in enumerate(shelves):
        if index:
            fee = fees[index - 1]
            current = [(s, g - fee) for s, g in current if g >= fee]
        for item in shelf:
            price = discount.price(item.base_price)
            gain = item.collection_count * (relic if item.is_relic else unit)
            current = frontier(current + [(s + gain, g - price) for s, g in current if g >= price])
        leave.extend(current)
    return frontier(leave)


def fixed_map_upper(episode, *, event_trees_by_node=None):
    """Hindsight only, for the default generated Saren maps. Never feed this into planning."""
    profile = episode.economy_profile
    settings = env.DEFAULT_SETTINGS
    graph = env.build_route_graph(episode.nodes)
    if profile.guild.key != "saren" or episode.outcome_specs or episode.event_tree:
        raise ValueError("expected default Saren generator inputs")
    state, _ = env._initial_ledger(episode, settings, profile)
    defaults = env._build_episode_defaults(graph, episode, settings, profile)
    tree = env.macro_event_tree(profile, normal_win_prob=0.5, ex_win_prob=0.5)
    discount = profile.shop_discount_model(has_relic_40003=True)
    rate = settings.score_rates[episode.difficulty]
    unit, relic = settings.unit_pts * rate, settings.relic_pts * rate
    incoming = defaultdict(list)
    for start in graph.starts:
        incoming[start].append((state.confirmed_pts * 100 + state.score_remainder, state.gold))
    best = 0
    for i in graph.order:
        n = graph.nodes[i]
        data = episode.node_data.get(i, env.NodeReplayData())
        counts = env.node_score_counts(n, i in graph.area_ends, include_start_block=profile.count_start_block)
        u, r = env._node_collection_totals(n, data, profile)
        gain = env.base_score(settings, replace(counts, units=u, relics=r)) * rate
        if n.block_type in (env.BlockType.NORMAL_BATTLE, env.BlockType.EX_BATTLE, env.BlockType.BOSS):
            if data.gold_delta is None:
                raise ValueError("missing fixed battle payout")
        payout = defaults[i].gold_delta if data.gold_delta is None else data.gold_delta
        states = [(s + gain, g + payout) for s, g in frontier(incoming[i])]
        if n.block_type == env.BlockType.EVENT:
            rules = (event_trees_by_node or {}).get(i, tree)
            leaves = _enumerate_event_leaves(data.event_id, rules, unit, relic, True)
            states = frontier(states + [(s + ds, g + dg) for s, g in states
                                        for ds, dg, required in leaves if g >= required])
        if n.block_type == env.BlockType.SHOP:
            spec = profile.shop_spec_for_area(n.area)
            cap = min(episode.max_refreshes, spec.max_refreshes, len(settings.shop_refresh_costs))
            if not (spec.refresh_available and data.refresh_available):
                cap = 0
            if len(data.shop_shelves) < cap + 1:
                raise ValueError("unobserved shelf would require a stochastic bound")
            states = shop_frontier(states, data.shop_shelves[:cap + 1], settings.shop_refresh_costs,
                                   discount, unit, relic)
        if i in graph.clear_ends:
            best = max(best, max(s for s, _ in states))
        for child in graph.children[i]:
            incoming[child].extend(states)
    return best // 100


def route_count(graph, starts):
    """Count structural suffixes to clear exits, ignoring battle and wallet outcomes."""
    counts = {}
    for i in reversed(graph.order):
        counts[i] = 1 if i in graph.clear_ends else sum(counts[j] for j in graph.children[i])
    return sum(counts[i] for i in starts)


def trace_opening(seed, kind, *, episode=None):
    cfg = MacroSimConfig(guild="saren", difficulty=5, target_score=53000)
    if episode is None:
        episode = generate_macro_episode(seed, profile=cfg.build_economy_profile(), config=cfg)
    policy = _build_policy(kind, cfg.guild, difficulty=5, target_score=53000,
                           lambda_rate=0.0005, gold_bucket_size=500, shop_gold_step=50)
    row = dict(seed=seed, policy=kind, target=policy.target_score, rate=policy.lambda_rate, solves=[])
    ceiling_fn = env.PathBReplayPolicy._sound_ceiling
    solver = env.solve_route_dp
    stop = env.evaluate_early_stop

    def ceiling(self, ctx, state, nodes, starts):
        value, safe = ceiling_fn(self, ctx, state, nodes, starts)
        if "ceiling" not in row:
            row.update(ceiling=asdict(value), can_prune=safe and self.use_score_ceiling_gate,
                       routes=route_count(ctx.graph, starts), nodes=len(nodes),
                       confirmed=state.confirmed_pts, gold=state.gold)
        return value, safe

    def solve(*args, **kwargs):
        result = solver(*args, **kwargs)
        if "opening" not in row:
            hit = math.fsum(p for s, p in result.score_distribution.items() if s >= policy.target_score)
            if not math.isclose(hit, result.prob_reach_target, abs_tol=1e-12):
                raise ValueError("hit mass disagrees with DP")
            row["solves"].append(dict(
                bucket=kwargs["gold_bucket_size"], gold=kwargs["initial_gold"],
                upper=result.hard_upper_bound, selected_max=max(s for s, p in result.score_distribution.items() if p > 0),
                clear=result.clear_prob, hit=hit, seconds=result.expected_time_sec,
                cost=policy.lambda_rate * result.expected_time_sec, steps=len(result.best_route)))
        return result

    def gate(confirmed, remaining, target, hit, seconds, rate):
        decision = stop(confirmed, remaining, target, hit, seconds, rate)
        if "opening" not in row:
            row["solves"][-1].update(gate_upper=confirmed + remaining, decision=decision.decision)
        return decision

    choose = env.PathBReplayPolicy.choose_route

    def route(self, ctx, state, starts):
        decision = choose(self, ctx, state, starts)
        row.setdefault("opening", decision.reason)
        return decision

    # Each worker owns its module bindings. The wrappers observe the unmodified return values.
    with patch.object(env.PathBReplayPolicy, "_sound_ceiling", ceiling), patch.object(
        env.PathBReplayPolicy, "choose_route", route
    ), patch.object(env, "solve_route_dp", solve), patch.object(env, "evaluate_early_stop", gate):
        outcome = env.run_episode(episode, policy, seed=seed)
    row.update(status=outcome.status, elapsed=outcome.elapsed_sec, score=outcome.final_score)
    row["hindsight_upper"] = fixed_map_upper(episode)
    return row


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows = [pool.submit(trace_opening, seed, kind) for seed in range(20261226, 20261232)
                for kind in ("path_b_legacy", "path_b_macro_v2")]
        for future in rows:
            print(json.dumps(future.result(), ensure_ascii=False, allow_nan=False), flush=True)
