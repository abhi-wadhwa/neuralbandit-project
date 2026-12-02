"""Event diagnostics aggregated within runs before across-seed comparisons."""

from __future__ import annotations

import math

from .aggregate import ReportValidationError, environment_label, experiment_label


def aggregate_adaptation(records) -> tuple[list[dict], list[dict]]:
    raw, per_seed = [], []
    for rec in records:
        events = rec.summary.get("change_events", [])
        if not events:
            continue
        s = rec.summary
        common = {
            "run_id": s["run_id"],
            "algorithm": s["algorithm"],
            "seed": s["seed"],
            "experiment": experiment_label(s),
            "track": s["track"],
            "environment": environment_label(s),
        }
        previous = -1
        regrets, widths, recoveries = [], [], []
        eligible = 0
        for event in events:
            try:
                at = event["round"]
                if (
                    not isinstance(at, int)
                    or isinstance(at, bool)
                    or not previous < at < s["horizon"]
                ):
                    raise ValueError("change rounds must be increasing integers before horizon")
                previous = at
                regret = event["post_change_regret"]
                if not isinstance(regret, (int, float)) or not math.isfinite(regret) or regret < 0:
                    raise ValueError("post-change regret must be finite and nonnegative")
                width = event.get("post_change_window_rounds")
                if width is not None:
                    if not isinstance(width, int) or not 0 < width <= min(5000, s["horizon"] - at):
                        raise ValueError("post-change window size is invalid")
                    if regret > width + 1e-8:
                        raise ValueError("post-change regret exceeds bounded-reward window")
                    widths.append(width)
                regrets.append(float(regret))
                applicable = event.get("recovery_applicable", False)
                censored = event.get("recovery_censored", True)
                if not isinstance(applicable, bool) or not isinstance(censored, bool):
                    raise TypeError("recovery flags must be boolean")
                if applicable:
                    eligible += 1
                    if not censored:
                        recovered_at = event.get("recovery_round")
                        if (
                            not isinstance(recovered_at, int)
                            or not at < recovered_at <= s["horizon"]
                        ):
                            raise ValueError(
                                "uncensored event needs a valid confirming recovery round"
                            )
                        recoveries.append(recovered_at - at)
                if censored and event.get("recovery_round") is not None:
                    raise ValueError("censored recovery cannot have a recovery round")
                raw.append({**common, **event})
            except (KeyError, TypeError, ValueError) as exc:
                raise ReportValidationError([f"Invalid change event in {rec.path}: {exc}"]) from exc
        per_seed.append(
            {
                **common,
                "n_change_events": len(events),
                "post_change_regret_sum": sum(regrets),
                "post_change_regret_mean_per_event": sum(regrets) / len(regrets),
                "observed_post_change_rounds": sum(widths) if len(widths) == len(events) else None,
                "post_change_regret_per_round": sum(regrets) / sum(widths)
                if len(widths) == len(events)
                else None,
                "recovery_eligible_events": eligible,
                "recovery_observed_events": len(recoveries),
                "recovery_censored_events": eligible - len(recoveries),
                "recovered_fraction": len(recoveries) / eligible if eligible else None,
                "recovery_time_mean_observed_only": sum(recoveries) / len(recoveries)
                if recoveries
                else None,
            }
        )
    return raw, per_seed
