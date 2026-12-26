#!/usr/bin/env python3
"""Offline A/B benchmark for PCR Labyrinth Path B Macro DP upgrades.

Compares on identical deterministic real-device calibrated 5-area (6/7/7/8/8,
5 START + 31 playable tiles, strictly 0/1/1/2/2 max 6 EX) simulated runs:
  1. baseline        : BaselineHeuristicPolicy (myopic, avoids EX, no refreshes)
  2. path_b_legacy   : legacy Path B defaults (toy 2-item shelf, no regional shop DP,
                       no inter-shop gold inflow, legacy LINK=1 / no battle-gold prior)
  3. path_b_macro_v2 : upgraded macro Path B (full MacroEconomyProfile, regional 6-slot
                       shop DP, Area 4 fixed-relic bitmask, inter-shop gold inflows,
                       wallet-quantized route DP, and score-ceiling early-stop gate)

Also prints a 5-guild comparison table (saren vs labyrinth vs twinkle vs standard vs mercurius)
and reports per-episode wall-clock latency (mean and p95 ms/episode).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from labyrinth_nn.env.macro_sim import MacroSimConfig, generate_macro_episode
from labyrinth_nn.env.run_env import (
    BaselineHeuristicPolicy,
    BenchmarkReport,
    EpisodeOutcome,
    PathBReplayPolicy,
    make_macro_optimized_policy,
    run_episode,
)
from labyrinth_nn.planning.economy import GUILD_ECONOMIES, guild_economy_for


@dataclass(frozen=True)
class PolicyBenchmarkSummary:
    label: str
    guild: str
    target_score: int
    lambda_rate: float
    report: BenchmarkReport
    mean_clear_score: float
    max_clear_score: int
    mean_ex_wins: float
    mean_units: float
    mean_relics: float
    mean_refreshes: float
    mean_latency_ms: float
    p95_latency_ms: float
    wall_time_sec: float


def _build_policy(
    policy_kind: str,
    guild: str,
    *,
    difficulty: int,
    target_score: int,
    lambda_rate: float,
    gold_bucket_size: int,
    shop_gold_step: int,
):
    cfg = MacroSimConfig(difficulty=difficulty, guild=guild, target_score=target_score or 53000)
    profile = cfg.build_economy_profile()
    if policy_kind == "baseline":
        return BaselineHeuristicPolicy()
    if policy_kind == "path_b_legacy":
        return PathBReplayPolicy(
            target_score=target_score,
            lambda_rate=lambda_rate,
            economy_profile=None,
            gold_bucket_size=gold_bucket_size,
            shop_gold_step=shop_gold_step,
            use_regional_shops=False,
            use_score_ceiling_gate=False,
        )
    if policy_kind == "path_b_macro_v2":
        return make_macro_optimized_policy(
            profile,
            target_score=target_score,
            lambda_rate=lambda_rate,
            gold_bucket_size=gold_bucket_size,
            shop_gold_step=shop_gold_step,
            use_regional_shops=True,
            use_score_ceiling_gate=(target_score > 0),
        )
    raise ValueError(f"unknown policy_kind: {policy_kind}")


def _eval_chunk(args: tuple[str, str, int, list[int], int, float, int, int]) -> list[tuple[int, EpisodeOutcome, float]]:
    (
        policy_kind,
        guild,
        difficulty,
        seeds,
        target_score,
        lambda_rate,
        gold_bucket_size,
        shop_gold_step,
    ) = args
    cfg = MacroSimConfig(difficulty=difficulty, guild=guild, target_score=target_score or 53000)
    profile = cfg.build_economy_profile()
    policy = _build_policy(
        policy_kind,
        guild,
        difficulty=difficulty,
        target_score=target_score,
        lambda_rate=lambda_rate,
        gold_bucket_size=gold_bucket_size,
        shop_gold_step=shop_gold_step,
    )
    rows: list[tuple[int, EpisodeOutcome, float]] = []
    for ep_seed in seeds:
        episode = generate_macro_episode(ep_seed, profile=profile, config=cfg)
        t0 = time.perf_counter()
        outcome = run_episode(episode, policy, seed=ep_seed)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        rows.append((ep_seed, outcome, latency_ms))
    return rows


def paired_comparison(reference: dict[int, int], candidate: dict[int, int], target: int) -> dict:
    """Count each opening once, including zero settlements for failed or abandoned runs."""
    if not reference or reference.keys() != candidate.keys():
        raise ValueError("paired policies require the same nonempty seed set")
    deltas = [candidate[i] - score for i, score in reference.items()]
    return {
        "attempts": len(deltas),
        "mean_score_delta": sum(deltas) / len(deltas),
        "higher": sum(d > 0 for d in deltas),
        "equal": deltas.count(0),
        "lower": sum(d < 0 for d in deltas),
        "target_score": target,
        "hits_gained": sum(score < target <= candidate[i] for i, score in reference.items()),
        "hits_lost": sum(candidate[i] < target <= score for i, score in reference.items()),
    }


def summary_json(row: PolicyBenchmarkSummary) -> dict:
    data = asdict(row)
    if row.report.target_hits == 0:
        data["report"]["mean_time_per_target_hit_sec"] = None
    return data


def evaluate_policy(
    label: str,
    policy_kind: str,
    guild: str,
    *,
    episodes: int,
    base_seed: int,
    difficulty: int = 5,
    target_score: int = 0,
    lambda_rate: float = 0.0,
    gold_bucket_size: int = 500,
    shop_gold_step: int = 50,
    workers: int = 1,
    report_target_score: int = 53000,
    pool: ProcessPoolExecutor | None = None,
    scores: dict[int, int] | None = None,
) -> PolicyBenchmarkSummary:
    seeds = [base_seed + i for i in range(episodes)]
    t_wall0 = time.perf_counter()

    if workers <= 1 or episodes <= 4:
        all_rows = _eval_chunk(
            (policy_kind, guild, difficulty, seeds, target_score, lambda_rate, gold_bucket_size, shop_gold_step)
        )
    else:
        n_workers = min(workers, episodes)
        chunks: list[list[int]] = [[] for _ in range(n_workers)]
        for idx, ep_seed in enumerate(seeds):
            chunks[idx % n_workers].append(ep_seed)
        tasks = [
            (policy_kind, guild, difficulty, chunk, target_score, lambda_rate, gold_bucket_size, shop_gold_step)
            for chunk in chunks
            if chunk
        ]
        all_rows = []
        if pool is not None:
            for part in pool.map(_eval_chunk, tasks):
                all_rows.extend(part)
        else:
            with ProcessPoolExecutor(max_workers=len(tasks)) as local_pool:
                for part in local_pool.map(_eval_chunk, tasks):
                    all_rows.extend(part)
        all_rows.sort(key=lambda row: row[0])

    wall_sec = time.perf_counter() - t_wall0
    if scores is not None:
        if [seed for seed, _, _ in all_rows] != seeds:
            raise ValueError("incomplete or duplicate benchmark seeds")
        scores.update((seed, o.final_score if o.status == "clear" else 0) for seed, o, _ in all_rows)
    outcomes = [row[1] for row in all_rows]
    latencies = sorted(row[2] for row in all_rows)
    report = BenchmarkReport.from_outcomes(outcomes, target_score=report_target_score)

    clears = [o for o in outcomes if o.status == "clear"]
    n_clr = len(clears) or 1
    p95_idx = min(len(latencies) - 1, math.ceil(0.95 * len(latencies)) - 1) if latencies else 0

    return PolicyBenchmarkSummary(
        label=label,
        guild=guild,
        target_score=target_score,
        lambda_rate=lambda_rate,
        report=report,
        mean_clear_score=sum(o.final_score for o in clears) / n_clr if clears else 0.0,
        max_clear_score=max((o.final_score for o in clears), default=0),
        mean_ex_wins=sum(o.counts.ex_wins for o in clears) / n_clr if clears else 0.0,
        mean_units=sum(o.counts.units for o in clears) / n_clr if clears else 0.0,
        mean_relics=sum(o.counts.relics for o in clears) / n_clr if clears else 0.0,
        mean_refreshes=sum(o.shop_refreshes for o in clears) / n_clr if clears else 0.0,
        mean_latency_ms=sum(latencies) / len(latencies) if latencies else 0.0,
        p95_latency_ms=latencies[p95_idx] if latencies else 0.0,
        wall_time_sec=wall_sec,
    )


def _fmt_time_per_hit(val: float) -> str:
    return "     inf" if math.isinf(val) else f"{val:7.1f}s"


def _print_table(title: str, rows: list[PolicyBenchmarkSummary]) -> None:
    print(f"\n=== {title} ===")
    header = (
        f"{'Policy / Guild':24s} | {'E[Score]':>8s} | {'ClrAvg':>7s} | {'MaxClr':>6s} | {'Clr%':>5s} | "
        f"{'Abn%':>5s} | {'P>=50k':>6s} | {'P>=53k':>6s} | {'T/Hit':>8s} | "
        f"{'EX':>4s} | {'Unit':>4s} | {'Rel':>4s} | {'Ref':>4s} | {'ms/ep':>6s} | {'p95ms':>6s}"
    )
    print(header)
    print("-" * len(header))
    for s in rows:
        r = s.report
        print(
            f"{s.label:24s} | {r.expected_score:8.1f} | {s.mean_clear_score:7.1f} | {s.max_clear_score:6d} | "
            f"{r.clear_rate * 100:4.1f}% | {r.abandon_rate * 100:4.1f}% | "
            f"{r.p_ge_50k * 100:5.1f}% | {r.p_ge_53k * 100:5.1f}% | "
            f"{_fmt_time_per_hit(r.mean_time_per_target_hit_sec)} | "
            f"{s.mean_ex_wins:4.2f} | {s.mean_units:4.1f} | {s.mean_relics:4.1f} | "
            f"{s.mean_refreshes:4.1f} | {s.mean_latency_ms:6.1f} | {s.p95_latency_ms:6.1f}"
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    default_workers = min(12, os.cpu_count() or 1)
    parser = argparse.ArgumentParser(description="Benchmark PCR Labyrinth Path B Macro DP upgrades.")
    parser.add_argument("--episodes", type=int, default=300, help="Number of simulated 5-area episodes.")
    parser.add_argument("--target-score", type=int, default=53000, help="Target score (0 for pure expected-score mode).")
    parser.add_argument("--lambda-rate", type=float, default=0.0005, help="Time price (hits/sec) for targeted mode.")
    parser.add_argument("--seed", type=int, default=2026, help="Base deterministic RNG seed.")
    parser.add_argument("--guild", type=str, default="saren", help="Primary guild for A/B policy comparison.")
    parser.add_argument("--difficulty", type=int, default=5, help="Labyrinth difficulty (default 5).")
    parser.add_argument("--gold-bucket-size", type=int, default=500, help="Route DP wallet quantization bucket size.")
    parser.add_argument("--shop-gold-step", type=int, default=50, help="Shop DP gold quantization step.")
    parser.add_argument("--workers", type=int, default=default_workers, help="Parallel worker processes.")
    parser.add_argument("--skip-guilds", action="store_true", help="Skip the 4-guild comparison table.")
    parser.add_argument("--json-out", type=str, default="", help="Optional path to save machine-readable JSON summary.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.episodes < 1:
        raise ValueError("--episodes must be positive")
    scores = {}
    guild_key = guild_economy_for(args.guild).key
    report_target = args.target_score if args.target_score > 0 else 53000

    print(
        f"PCR Labyrinth Macro DP Benchmark | episodes={args.episodes} | guild={guild_key} | "
        f"difficulty={args.difficulty} | target={args.target_score} | lambda={args.lambda_rate} | "
        f"gold_bucket={args.gold_bucket_size} | shop_step={args.shop_gold_step} | "
        f"seed={args.seed} | workers={args.workers}",
        flush=True,
    )

    t_start = time.perf_counter()
    policy_rows: list[PolicyBenchmarkSummary] = []
    targeted_rows: list[PolicyBenchmarkSummary] = []
    guild_rows: list[PolicyBenchmarkSummary] = []

    shared_pool = (
        ProcessPoolExecutor(max_workers=min(args.workers, max(1, args.episodes)))
        if args.workers > 1 and args.episodes > 4
        else None
    )
    try:
        # 1. Expected-score mode (T=0) comparison — always run for honest full-clear apples-to-apples A/B.
        for label, kind in (
            ("baseline", "baseline"),
            ("path_b_legacy (T=0)", "path_b_legacy"),
            ("path_b_macro_v2 (T=0)", "path_b_macro_v2"),
        ):
            row = evaluate_policy(
                label,
                kind,
                guild_key,
                episodes=args.episodes,
                base_seed=args.seed,
                difficulty=args.difficulty,
                target_score=0,
                lambda_rate=0.0,
                gold_bucket_size=args.gold_bucket_size,
                shop_gold_step=args.shop_gold_step,
                workers=args.workers,
                report_target_score=report_target,
                pool=shared_pool,
                scores=scores.setdefault(label, {}),
            )
            policy_rows.append(row)
            print(f"  [done] {label:24s} wall={row.wall_time_sec:5.2f}s ({row.mean_latency_ms:5.1f}ms/ep)", flush=True)

        # 2. High-score targeted mode comparison when target_score > 0.
        if args.target_score > 0:
            for label, kind in (
                (f"path_b_legacy (T={args.target_score})", "path_b_legacy"),
                (f"path_b_macro_v2 (T={args.target_score})", "path_b_macro_v2"),
            ):
                row = evaluate_policy(
                    label,
                    kind,
                    guild_key,
                    episodes=args.episodes,
                    base_seed=args.seed,
                    difficulty=args.difficulty,
                    target_score=args.target_score,
                    lambda_rate=args.lambda_rate,
                    gold_bucket_size=args.gold_bucket_size,
                    shop_gold_step=args.shop_gold_step,
                    workers=args.workers,
                    report_target_score=args.target_score,
                    pool=shared_pool,
                    scores=scores.setdefault(label, {}),
                )
                targeted_rows.append(row)
                print(f"  [done] {label:24s} wall={row.wall_time_sec:5.2f}s ({row.mean_latency_ms:5.1f}ms/ep)", flush=True)

        # 3. Guild comparison table using path_b_macro_v2 across 5 distinct guilds.
        if not args.skip_guilds:
            guild_order = ("saren", "labyrinth", "twinkle", "standard", "mercurius")
            for g_key in guild_order:
                if g_key not in GUILD_ECONOMIES:
                    continue
                g_name = GUILD_ECONOMIES[g_key].name
                if g_key == guild_key:
                    base_row = policy_rows[2]
                    guild_rows.append(
                        PolicyBenchmarkSummary(
                            label=f"{g_key} ({g_name})",
                            guild=g_key,
                            target_score=base_row.target_score,
                            lambda_rate=base_row.lambda_rate,
                            report=base_row.report,
                            mean_clear_score=base_row.mean_clear_score,
                            max_clear_score=base_row.max_clear_score,
                            mean_ex_wins=base_row.mean_ex_wins,
                            mean_units=base_row.mean_units,
                            mean_relics=base_row.mean_relics,
                            mean_refreshes=base_row.mean_refreshes,
                            mean_latency_ms=base_row.mean_latency_ms,
                            p95_latency_ms=base_row.p95_latency_ms,
                            wall_time_sec=base_row.wall_time_sec,
                        )
                    )
                else:
                    row = evaluate_policy(
                        f"{g_key} ({g_name})",
                        "path_b_macro_v2",
                        g_key,
                        episodes=args.episodes,
                        base_seed=args.seed,
                        difficulty=args.difficulty,
                        target_score=0,
                        lambda_rate=0.0,
                        gold_bucket_size=args.gold_bucket_size,
                        shop_gold_step=args.shop_gold_step,
                        workers=args.workers,
                        report_target_score=report_target,
                        pool=shared_pool,
                    )
                    guild_rows.append(row)
                    print(f"  [done] {row.label:24s} wall={row.wall_time_sec:5.2f}s ({row.mean_latency_ms:5.1f}ms/ep)", flush=True)
    finally:
        if shared_pool is not None:
            shared_pool.shutdown(wait=True)

    _print_table(f"Policy A/B Comparison — Expected Score Mode (guild={guild_key}, N={args.episodes})", policy_rows)
    if targeted_rows:
        _print_table(
            f"Policy A/B Comparison — High-Score Mode (target={args.target_score}, lambda={args.lambda_rate}, N={args.episodes})",
            [policy_rows[0], *targeted_rows],
        )
    if guild_rows:
        _print_table(f"Guild Comparison — path_b_macro_v2 (T=0, N={args.episodes})", guild_rows)

    total_wall = time.perf_counter() - t_start
    base_ev = policy_rows[0].report.expected_score
    leg_ev = policy_rows[1].report.expected_score
    v2_ev = policy_rows[2].report.expected_score
    print(
        f"\nSummary deltas (T=0, guild={guild_key}): "
        f"macro_v2 vs baseline = {v2_ev - base_ev:+.1f} E[Score] "
        f"({policy_rows[2].mean_clear_score - policy_rows[0].mean_clear_score:+.1f} ClrAvg); "
        f"macro_v2 vs legacy = {v2_ev - leg_ev:+.1f} E[Score] "
        f"({policy_rows[2].mean_clear_score - policy_rows[1].mean_clear_score:+.1f} ClrAvg); "
        f"total wall={total_wall:.2f}s"
    )

    pairs = {}
    for reference, candidate in [(policy_rows[0], policy_rows[2]), (policy_rows[1], policy_rows[2]),
                                 *([tuple(targeted_rows)] if targeted_rows else [])]:
        name = f"{candidate.label} vs {reference.label}"
        pairs[name] = paired_comparison(scores[reference.label], scores[candidate.label], report_target)
        print(f"Paired {name}: {pairs[name]}")

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "config": {k: v for k, v in vars(args).items() if k != "json_out"},
            "paired": pairs,
            "expected_score_mode": [summary_json(r) for r in policy_rows],
            "targeted_mode": [summary_json(r) for r in targeted_rows],
            "guild_comparison": [summary_json(r) for r in guild_rows],
            "total_wall_sec": total_wall,
        }
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        print(f"Saved JSON report to {out_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
