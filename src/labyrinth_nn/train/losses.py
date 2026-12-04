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
                                  min_diff=0.15, temperature=1.0, sample_weights=None):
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
    valid = (diff.abs() >= min_diff) & (diff != 0) & torch.isfinite(diff)
    if not valid.any():
        return 0.0 * outcome_logits.sum()
    margin = outcome_logits[:, 0] - torch.logsumexp(outcome_logits[:, 1:], dim=-1)
    iv, jv = i[valid], j[valid]
    diff = diff[valid]
    gap = margin[iv] - margin[jv]
    weight = diff.abs()
    if sample_weights is not None:
        sw = sample_weights.reshape(-1)
        weight = weight * torch.minimum(sw[iv], sw[jv])
    losses = weight * F.softplus(-diff.sign() * gap / temperature)
    return losses.sum() / max(1, losses.numel())


def compute_speed_pairwise_ranking_loss(win_rem_time_pred, win_rem_time_target, outcome_probs_target,
                                        has_win_target, context_ids, min_diff=0.04, min_win_prob=0.5,
                                        scale=10.0, sample_weights=None):
    """Win-conditioned speed pairwise ranking loss weighted by |delta_rem_time| * min(win_i, win_j)."""
    if len(context_ids) != len(win_rem_time_pred):
        raise ValueError("one context ID per row is required")
    groups = defaultdict(list)
    for i, context in enumerate(context_ids):
        if context:
            groups[context].append(i)
    pairs = [pair for group in groups.values() for pair in combinations(group, 2)]
    if not pairs:
        return 0.0 * win_rem_time_pred.sum()
    i, j = torch.tensor(pairs, device=win_rem_time_pred.device).T
    win = outcome_probs_target[:, OUTCOME_WIN]
    t_tgt = win_rem_time_target.reshape(-1)
    t_pred = win_rem_time_pred.reshape(-1)
    has_t = has_win_target.bool().reshape(-1)
    diff = t_tgt[i] - t_tgt[j]
    min_w = torch.minimum(win[i], win[j])
    valid = (has_t[i] & has_t[j] & (min_w >= min_win_prob)
             & (diff.abs() >= min_diff) & (diff != 0) & torch.isfinite(diff) & torch.isfinite(min_w))
    if not valid.any():
        return 0.0 * win_rem_time_pred.sum()
    iv, jv = i[valid], j[valid]
    diff_v = diff[valid]
    gap = t_pred[iv] - t_pred[jv]
    weight = diff_v.abs() * min_w[valid]
    if sample_weights is not None:
        sw = sample_weights.reshape(-1)
        weight = weight * torch.minimum(sw[iv], sw[jv])
    losses = weight * F.softplus(-diff_v.sign() * gap * scale)
    return losses.sum() / max(1, losses.numel())


def compute_critic_loss(outputs, batch, config: CriticConfig) -> tuple[Tensor, dict[str, Tensor]]:
    target = batch["outcome_probs_target"].float()
    logits = outputs["outcome_logits"].float()
    labeled = batch.get("has_outcome_target", torch.ones_like(target[:, 0], dtype=torch.bool)).reshape(-1)
    sample_weights = batch.get("sample_reliability_weight")
    if sample_weights is not None:
        sample_weights = sample_weights.float().reshape(-1).clamp(0.1, 4.0)
    if labeled.any():
        per_row_ce = -(target[labeled] * F.log_softmax(logits[labeled], dim=-1)).sum(-1)
        if sample_weights is not None:
            w_lab = sample_weights[labeled]
            outcome = (per_row_ce * w_lab).sum() / w_lab.sum().clamp_min(1e-6)
        else:
            outcome = per_row_ce.sum() / labeled.sum().clamp_min(1)
    else:
        outcome = 0.0 * logits.sum()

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
    time_target = batch["mean_win_rem_time"].float().reshape(-1)
    has_time = batch["has_win_target"].bool().reshape(-1) & labeled
    if has_time.any():
        time = F.huber_loss(time_pred[has_time], time_target[has_time], delta=0.1 if config.is_v3() else 1.0)
    else:
        time = 0.0 * time_pred.sum()

    time_nll = logits.new_zeros(())
    if config.time_nll_weight and "win_rem_time_log_std" in outputs and has_time.any():
        t_log_std = outputs["win_rem_time_log_std"].float().reshape(-1)
        # Use empirical run std when available, else detached residual squared variance
        resid_sq = (time_target - time_pred.detach()).square()
        if "win_rem_time_std_target" in batch and "has_time_std_target" in batch:
            has_emp = batch["has_time_std_target"].bool().reshape(-1) & has_time
            emp_var = batch["win_rem_time_std_target"].float().reshape(-1).square()
            var_target = torch.where(has_emp, torch.maximum(resid_sq, emp_var), resid_sq)
        else:
            var_target = resid_sq
        time_nll = 0.5 * (var_target[has_time] / torch.exp(2 * t_log_std[has_time]) + 2 * t_log_std[has_time]).mean()

    expected_income = logits.new_zeros(())
    if config.expected_income_loss_weight and labeled.any():
        p_win_pred = F.softmax(logits, dim=-1)[:, OUTCOME_WIN]
        pred_m = p_win_pred * time_pred
        tgt_m = target[:, OUTCOME_WIN] * torch.where(has_time, time_target, torch.zeros_like(time_target))
        expected_income = F.huber_loss(pred_m[labeled], tgt_m[labeled], delta=0.1)

    affinity = outputs["unit_affinity"].float()
    slot_mask = batch["team_slot_mask"].float()
    team_logits = (affinity.gather(1, batch["team_roster_pos"]) * slot_mask).sum(1)
    team_logits = team_logits / slot_mask.sum(1).clamp_min(1)
    roster_mask = batch["roster_mask"][labeled].float()
    norm = (affinity[labeled].square() * roster_mask).sum() / roster_mask.sum().clamp_min(1)
    auxiliary = F.binary_cross_entropy_with_logits(team_logits[labeled], target[labeled, OUTCOME_WIN],
                                                   reduction="sum") / labeled.sum().clamp_min(1) + 1e-4 * norm

    speed_affinity = logits.new_zeros(())
    if config.speed_affinity_loss_weight and "unit_affinity_speed" in outputs:
        aff_spd = outputs["unit_affinity_speed"].float()
        team_spd = (aff_spd.gather(1, batch["team_roster_pos"]) * slot_mask).sum(1) / slot_mask.sum(1).clamp_min(1)
        win_mask = has_time & (target[:, OUTCOME_WIN] >= 0.5)
        if win_mask.any():
            rm_w = batch["roster_mask"][win_mask].float()
            spd_norm = (aff_spd[win_mask].square() * rm_w).sum() / rm_w.sum().clamp_min(1)
            speed_affinity = F.huber_loss(team_spd[win_mask].sigmoid(), time_target[win_mask], delta=0.1) + 1e-4 * spd_norm

    ranking = speed_ranking = state_value = state_value_rem = cluster_loss = logits.new_zeros(())
    if config.ranking_loss_weight and "context_id" in batch:
        ranking = compute_pairwise_ranking_loss(
            logits, target.masked_fill(~labeled[:, None], float("nan")),
            batch["context_id"], config.ranking_margin_min_diff,
            config.ranking_temperature, sample_weights=sample_weights,
        )
    if config.speed_ranking_loss_weight and "context_id" in batch:
        speed_ranking = compute_speed_pairwise_ranking_loss(
            time_pred, time_target, target.masked_fill(~labeled[:, None], float("nan")),
            has_time, batch["context_id"], min_diff=config.speed_ranking_min_diff,
            sample_weights=sample_weights,
        )
    if config.state_value_loss_weight and "state_value_target" in batch:
        mask = batch.get("has_state_value_target", torch.ones_like(labeled)).bool().reshape(-1)
        if mask.any():
            state_value = F.binary_cross_entropy_with_logits(
                outputs["state_value_logit"].float().reshape(-1)[mask],
                batch["state_value_target"].float().reshape(-1)[mask],
                reduction="sum",
            ) / mask.sum().clamp_min(1)
    if config.state_value_rem_time_loss_weight and "state_value_rem_time" in outputs and "state_value_rem_time_target" in batch:
        mask = batch.get("has_state_value_rem_time_target", torch.zeros_like(labeled)).bool().reshape(-1)
        if mask.any():
            state_value_rem = F.huber_loss(
                outputs["state_value_rem_time"].float().reshape(-1)[mask],
                batch["state_value_rem_time_target"].float().reshape(-1)[mask],
                delta=0.1,
            )
    if config.cluster_win_loss_weight and "cluster_win_logits" in outputs and "cluster_win_target" in batch:
        cmask = batch.get("has_cluster_win_target", torch.zeros_like(labeled)).bool().reshape(-1)
        if cmask.any():
            cluster_loss = F.binary_cross_entropy_with_logits(
                outputs["cluster_win_logits"].float()[cmask],
                batch["cluster_win_target"].float()[cmask],
            )

    # Optional teacher-ensemble distillation terms
    distill_kl = distill_time = distill_epi = distill_cluster = logits.new_zeros(())
    if "has_teacher_target" in batch:
        tmask = batch["has_teacher_target"].bool().reshape(-1)
        if tmask.any():
            if config.distill_kl_weight and "teacher_outcome_probs" in batch:
                tp = batch["teacher_outcome_probs"].float()[tmask].clamp(1e-6, 1.0)
                tp = tp / tp.sum(-1, keepdim=True)
                distill_kl = F.kl_div(F.log_softmax(logits[tmask], dim=-1), tp, reduction="batchmean")
            if config.distill_time_weight and "teacher_win_rem_time" in batch:
                distill_time = F.huber_loss(time_pred[tmask], batch["teacher_win_rem_time"].float().reshape(-1)[tmask], delta=0.1)
            if config.distill_epistemic_weight and "p_win_epistemic_std" in outputs and "teacher_p_win_std" in batch:
                distill_epi = F.huber_loss(
                    outputs["p_win_epistemic_std"].float().reshape(-1)[tmask],
                    batch["teacher_p_win_std"].float().reshape(-1)[tmask],
                    delta=0.05,
                )
        if config.distill_cluster_weight and "cluster_win_logits" in outputs and "has_teacher_cluster_target" in batch:
            tcm = batch["has_teacher_cluster_target"].bool().reshape(-1)
            if tcm.any():
                distill_cluster = F.binary_cross_entropy_with_logits(
                    outputs["cluster_win_logits"].float()[tcm],
                    batch["teacher_cluster_win_probs"].float()[tcm],
                )

    total = (outcome
             + config.damage_loss_weight * damage
             + config.time_loss_weight * time
             + config.time_nll_weight * time_nll
             + config.expected_income_loss_weight * expected_income
             + config.affinity_loss_weight * auxiliary
             + config.speed_affinity_loss_weight * speed_affinity
             + config.ranking_loss_weight * ranking
             + config.speed_ranking_loss_weight * speed_ranking
             + config.state_value_loss_weight * state_value
             + config.state_value_rem_time_loss_weight * state_value_rem
             + config.cluster_win_loss_weight * cluster_loss
             + config.distill_kl_weight * distill_kl
             + config.distill_time_weight * distill_time
             + config.distill_epistemic_weight * distill_epi
             + config.distill_cluster_weight * distill_cluster)
    return total, {
        "total_loss": total.detach(), "outcome_loss": outcome.detach(),
        "damage_loss": damage.detach(), "damage_huber": huber.detach(), "damage_nll": gaussian.detach(),
        "time_loss": time.detach(), "time_nll_loss": time_nll.detach(),
        "expected_income_loss": expected_income.detach(),
        "affinity_loss": auxiliary.detach(), "speed_affinity_loss": speed_affinity.detach(),
        "ranking_loss": ranking.detach(), "speed_ranking_loss": speed_ranking.detach(),
        "state_value_loss": state_value.detach(), "state_value_rem_loss": state_value_rem.detach(),
        "cluster_loss": cluster_loss.detach(), "distill_kl_loss": distill_kl.detach(),
        "distill_time_loss": distill_time.detach(), "distill_epi_loss": distill_epi.detach(),
    }


def fit_bucket_calibration(logits, targets, buckets, *, shrinkage=0.05, bucket_names=EVAL_BUCKETS):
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
    for name in bucket_names:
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
