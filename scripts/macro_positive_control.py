"""Synthetic feasibility witnesses for T=53000. Never use these fixtures as acceptance data."""
import json
import sys
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.diagnose_macro_opening import env, fixed_map_upper, generate_macro_episode, trace_opening

SEED = 2046
ROUTE = (
    1010, 1022, 1032, 1041, 1051, 1060,
    2010, 2022, 2031, 2040, 2051, 2060, 2070,
    3010, 3020, 3030, 3040, 3050, 3060, 3070,
    4010, 4020, 4030, 4041, 4050, 4060, 4070, 4080,
    5010, 5021, 5032, 5041, 5051, 5061, 5070, 5080,
)
# Visible zero-based shelf indices, in order of visits and refreshes.
PURCHASES = {
    3060: ((0, 2, 3, 4, 5), (0, 2, 3, 4, 5)),
    4080: ((0, 1, 2), (1, 2), (1, 2)),
    5070: ((0, 1, 2, 3, 4),) * 3,
}
EVENTS = {1103: 11031, 1316: 13161, 1112: 11122, 1314: 13141}


def control(roll):
    """Keep map, battles, prices, shelves and rewards fixed. Select legal random branches."""
    episode = generate_macro_episode(SEED)
    data = dict(episode.node_data)
    for i in (4041, 5032, 5051):
        data[i] = replace(data[i], event_rolls=(0.05,) * 3)
    data[4070] = replace(data[4070], event_rolls=(roll, *data[4070].event_rolls[1:]))
    return replace(episode, node_data=data)


def event_requirements():
    """Relax everything except one required event outcome at a time, including alternate routes."""
    episode = generate_macro_episode(SEED)
    probability = Fraction(1)
    bounds = {}
    for node_id in (4041, 4070, 5032, 5051):
        tree = env.macro_event_tree(episode.economy_profile, normal_win_prob=0.5, ex_win_prob=0.5)
        event = episode.node_data[node_id].event_id
        # A missing success anywhere in a three-stage chain excludes its last win.
        # For 11122, exclude both branches yielding at least three anonymous units.
        if event == 1112:
            stage, choice, miss = event, 11122, 0
        else:
            stage = event + 2000
            choice, miss = stage * 10 + 1, 1
            for key in (event, event + 1000):
                probability *= Fraction(tree[key][0].branches[0].probability).limit_denominator()
        options = tree[stage]
        action = next(o for o in options if o.choice_id == choice)
        failure = action.branches[miss]
        probability *= 1 - Fraction(failure.probability).limit_denominator()
        tree[stage] = tuple(replace(o, branches=(replace(failure, probability=1.0),))
                            if o.choice_id == choice else o for o in options)
        bounds[node_id] = fixed_map_upper(episode, event_trees_by_node={node_id: tree})
        if bounds[node_id] >= 53000:
            raise ValueError("event necessity not established")
    return bounds, probability


class Witness:
    """A fixed action sequence with hindsight, separate from the two policies under test."""
    def choose_route(self, ctx, state, starts):
        pos = ROUTE.index(ctx.last_visited_block) + 1 if ctx.last_visited_block else 0
        return env.RouteChoice(tuple(ctx.graph.nodes[i] for i in ROUTE[pos:]))

    def choose_reward(self, ctx, state, choices, relic):
        owned = state.relic_ids if relic else state.owned_unit_ids
        return next(item for item in choices if item not in owned)

    def choose_event(self, ctx, state, event, suffix):
        # The fixed choice IDs ignore valuation. Shop payments still execute on the real ledger.
        options = env.evaluate_event_options(state, event, ctx.truth_estimator, True, event_tree=ctx.events,
                                             settings=ctx.settings, first_continuation=True,
                                             shop_curve=lambda *_: 0)
        return next(o for o in options if o.candidate_id == EVENTS[event])

    def choose_shop(self, ctx, state, shelf, refresh_count, allow):
        turns = PURCHASES[ctx.current_shop_node.block_id]
        indices = turns[refresh_count]
        goods = tuple(shelf[i] for i in indices)
        remaining = state.gold - sum(state.discount.price(item.base_price) for item in goods)
        refresh = refresh_count + 1 < len(turns)
        fee = ctx.settings.shop_refresh_costs[refresh_count] if refresh else 0
        if remaining < fee or (refresh and not allow) or len(set(indices)) != len(indices):
            raise ValueError("infeasible purchase or refresh")
        pts = sum((ctx.settings.relic_pts if item.is_relic else ctx.settings.unit_pts) * item.collection_count
                  for item in goods) * ctx.settings.score_rates[state.difficulty] // 100
        return env.ShopPlanResult(goods, indices, remaining, refresh, fee, pts, pts)


def witness(episode):
    outcome = env.run_episode(episode, Witness(), seed=SEED)
    if outcome.status != "clear" or outcome.visited_blocks != ROUTE:
        raise ValueError("witness did not complete all five areas")
    return outcome


if __name__ == "__main__":
    bounds, probability = event_requirements()
    print(json.dumps(dict(synthetic=True, excluded_upper=bounds, joint_probability=str(probability))))
    for roll in (0.5, 0.9):
        episode = control(roll)
        result = witness(episode)
        print(json.dumps(dict(synthetic=True, roll=roll, score=result.final_score,
                              seconds=result.elapsed_sec, gold=result.state.gold, events=result.event_choices)))
        for kind in ("path_b_legacy", "path_b_macro_v2"):
            print(json.dumps(dict(synthetic=True, roll=roll, trace=trace_opening(SEED, kind, episode=episode)),
                             ensure_ascii=False, allow_nan=False))
