"""Supervised battle losses and held-out temperature scaling."""
from __future__ import annotations

from collections import defaultdict
from itertools import combinations

import torch
from torch import Tensor
from torch.nn import functional as F

from labyrinth_nn.data.sample_schema import OUTCOME_WIN
from labyrinth_nn.models.critic import CriticConfig, TwoTowerBattleCritic
from labyrinth_nn.train.metrics import EVAL_BUCKETS


def compute_pairwise_ranking_loss(outcome_logits, outcome_probs_target, context_ids,
                                  min_diff=0.15, temperature=1.0):
    """Weighted logistic loss over comparable teams, with one vote per qualifying pair."""
    if temperature <= 0 or min_diff < 0:
        raise ValueError("temperature must be positive and min_diff nonnegative")
    if len(context_ids) != len(outcome_logits):
        raise ValueError("one context ID per logit row is required")
    groups = defaultdict(list)
    for i, context in enumerate(context_ids):
        if context:
            groups[context].append(i)
    pairs = [pair for group in groups.values() for pair in combinations(group, 2)]
    if not pairs:
        return 0.0 * outcome_logits.sum()
    i, j = torch.tensor(pairs, device=outcome_logits.device).T
    win = outcome_probs_target[:, OUTCOME_WIN]
    diff = win[i] - win[j]
    valid = (diff.abs() >= min_diff) & (diff != 0)
    margin = outcome_logits[:, 0] - torch.logsumexp(outcome_logits[:, 1:], dim=-1)
    diff = diff[valid]
    gap = margin[i[valid]] - margin[j[valid]]
    losses = diff.abs() * F.softplus(-diff.sign() * gap / temperature)
    return losses.sum() / max(1, losses.numel())


def compute_critic_loss(outputs, batch, config: CriticConfig) -> tuple[Tensor, dict[str, Tensor]]:
    target = batch["outcome_probs_target"].float()
    logits = outputs["outcome_logits"].float()
    labeled = batch.get("has_outcome_target", torch.ones_like(target[:, 0], dtype=torch.bool)).reshape(-1)
    outcome = -(target[labeled] * F.log_softmax(logits[labeled], dim=-1)).sum() / labeled.sum().clamp_min(1)

    mean = outputs["damage_mean"].float().reshape(-1)
    log_std = outputs["damage_log_std"].float().reshape(-1)
    damage_target = batch["mean_damage_ratio"].float().reshape_as(mean)
    damage_mask = batch.get("has_damage_target", torch.ones_like(labeled)).reshape(-1)
    if config.damage_loss_mode != "legacy":
        damage_mask = damage_mask & labeled & (target[:, OUTCOME_WIN] < 0.5)
    mean, log_std, damage_target = mean[damage_mask], log_std[damage_mask], damage_target[damage_mask]
    count = max(1, mean.numel())
    huber = F.huber_loss(mean, damage_target, reduction="sum") / count
    gaussian = 0.0 * log_std.sum()
    if config.damage_loss_mode != "huber_only":
        residual = damage_target - (mean.detach() if config.damage_loss_mode == "masked_nll" else mean)
        gaussian = 0.5 * (residual.square() / torch.exp(2 * log_std) + 2 * log_std).sum() / count
    damage = huber + gaussian

    time_pred = outputs["win_rem_time"].float().reshape(-1)
    has_time = batch["has_win_target"].bool().reshape(-1)
    if has_time.any():
        time = F.huber_loss(time_pred[has_time], batch["mean_win_rem_time"].float().reshape(-1)[has_time])
    else:
        time = 0.0 * time_pred.sum()

    affinity = outputs["unit_affinity"].float()
    slot_mask = batch["team_slot_mask"].float()
    team_logits = (affinity.gather(1, batch["team_roster_pos"]) * slot_mask).sum(1)
    team_logits = team_logits / slot_mask.sum(1).clamp_min(1)
    roster_mask = batch["roster_mask"][labeled].float()
    norm = (affinity[labeled].square() * roster_mask).sum() / roster_mask.sum().clamp_min(1)
    auxiliary = F.binary_cross_entropy_with_logits(team_logits[labeled], target[labeled, OUTCOME_WIN],
                                                   reduction="sum") / labeled.sum().clamp_min(1) + 1e-4 * norm
    ranking = state_value = logits.new_zeros(())
    if config.ranking_loss_weight and "context_id" in batch:
        ranking = compute_pairwise_ranking_loss(logits, target.masked_fill(~labeled[:, None], float("nan")),
                                                batch["context_id"], config.ranking_margin_min_diff,
                                                config.ranking_temperature)
    if config.state_value_loss_weight and "state_value_target" in batch:
        mask = batch.get("has_state_value_target", torch.ones_like(labeled)).reshape(-1)
        state_value = F.binary_cross_entropy_with_logits(outputs["state_value_logit"].float().reshape(-1)[mask],
                                                         batch["state_value_target"].float().reshape(-1)[mask],
                                                         reduction="sum") / mask.sum().clamp_min(1)
    total = (outcome + config.damage_loss_weight * damage + config.time_loss_weight * time
             + config.affinity_loss_weight * auxiliary + config.ranking_loss_weight * ranking
             + config.state_value_loss_weight * state_value)
    return total, {"total_loss": total.detach(), "outcome_loss": outcome.detach(),
                   "damage_loss": damage.detach(), "damage_huber": huber.detach(), "damage_nll": gaussian.detach(),
                   "time_loss": time.detach(), "affinity_loss": auxiliary.detach(),
                   "ranking_loss": ranking.detach(), "state_value_loss": state_value.detach()}


def fit_bucket_calibration(logits, targets, buckets, *, shrinkage=0.05):
    """Fit win log-odds / T + bias. Supply globally temperature-scaled logits when stacking fits."""
    values = torch.as_tensor(logits).detach().to(device="cpu", dtype=torch.float64)
    y = torch.as_tensor(targets).detach().to(device="cpu", dtype=torch.float64)
    if y.ndim == 2:
        y = y[:, 0]
    if not len(y) or len(buckets) != len(y) or len(values) != len(y) or shrinkage < 0:
        raise ValueError("calibration requires aligned, nonempty data and nonnegative shrinkage")
    margin = values[:, 0] - values[:, 1:].logsumexp(1)

    def fit(x, target, anchor, penalty):
        # Optimize log(T) to keep the affine map monotone. Bounds also handle pure-label buckets.
        params = anchor.clone().requires_grad_()
        opt = torch.optim.LBFGS([params], max_iter=60, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            log_t, bias = params.clamp(-8, 8).unbind()
            loss = F.binary_cross_entropy_with_logits(x / log_t.exp() + bias, target)
            loss = loss + penalty * ((log_t.exp() - anchor[0].exp()).square() + (bias - anchor[1]).square())
            loss.backward()
            return loss

        with torch.enable_grad():
            opt.step(closure)
        return params.detach().clamp(-8, 8)

    def export(params):
        return {"temperature": params[0].exp().item(), "bias": params[1].item()}

    global_fit = fit(margin, y, margin.new_zeros(2), 0)
    by_bucket = {}
    for name in EVAL_BUCKETS:
        indices = [i for i, b in enumerate(buckets) if b == name]
        fitted = fit(margin[indices], y[indices], global_fit, shrinkage) if indices else global_fit
        by_bucket[name] = {**export(fitted), "count": len(indices)}
    return {"global": export(global_fit), "buckets": by_bucket, "shrinkage": shrinkage}


def apply_bucket_calibration(probs, buckets, calibration):
    """Reallocate win mass while preserving P(timeout | non-win)."""
    probs = torch.as_tensor(probs)
    if len(buckets) != len(probs):
        raise ValueError("one bucket per probability row is required")
    params = [calibration["buckets"].get(b, calibration["global"]) for b in buckets]
    temperature = probs.new_tensor([p["temperature"] for p in params])
    bias = probs.new_tensor([p["bias"] for p in params])
    other = probs[:, 1:].sum(-1)
    tiny = torch.finfo(probs.dtype).tiny
    log_odds = probs[:, 0].clamp_min(tiny).log() - other.clamp_min(tiny).log()
    win = (log_odds / temperature + bias).sigmoid()
    ratio = torch.where(other[:, None] > 0, probs[:, 1:] / other[:, None].clamp_min(tiny), 0.5)
    return torch.cat((win[:, None], (1 - win[:, None]) * ratio), dim=1)


def batch_to_device(batch, device):
    return {key: value.to(device) if isinstance(value, Tensor) else value for key, value in batch.items()}


def fit_temperature(model: TwoTowerBattleCritic, val_loader, device) -> dict[str, float]:
    """Optimize one scalar on frozen logits. Keep the starting temperature if the fit regresses."""
    was_training = model.training
    model.eval()
    logits, targets = [], []
    try:
        with torch.no_grad():
            for raw in val_loader:
                batch = batch_to_device(raw, device)
                target = batch["outcome_probs_target"]
                mask = batch.get("has_outcome_target")
                values = model(batch)["outcome_logits"]
                if mask is not None:
                    values, target = values[mask.reshape(-1)], target[mask.reshape(-1)]
                if values.shape[0]:
                    logits.append(values.detach().to(device="cpu", dtype=torch.float64))
                    targets.append(target.detach().to(device="cpu", dtype=torch.float64))
    finally:
        model.train(was_training)
    if not logits:
        raise ValueError("temperature calibration needs at least one labeled validation sample")
    values, target = torch.cat(logits), torch.cat(targets)

    def nll(log_t):
        scaled = values / log_t.clamp(-4.0, 4.0).exp()
        return -(target * F.log_softmax(scaled, dim=-1)).sum(-1).mean()

    start = model.log_temperature.detach().to(device="cpu", dtype=torch.float64).clamp(-4.0, 4.0)
    before = nll(start).item()
    with torch.enable_grad():
        log_t = start.clone().requires_grad_()
        optimizer = torch.optim.LBFGS([log_t], lr=0.5, max_iter=50, line_search_fn="strong_wolfe")

        def closure():
            optimizer.zero_grad()
            loss = nll(log_t)
            loss.backward()
            return loss

        optimizer.step(closure)
    with torch.no_grad():
        fitted = log_t.clamp(-4.0, 4.0).to(model.log_temperature.dtype).double()
        after = nll(fitted).item()
        if not after <= before:
            fitted, after = start, before
        model.log_temperature.copy_(fitted)
    return {"temperature": model.log_temperature.exp().item(), "nll_before": before, "nll_after": after}
