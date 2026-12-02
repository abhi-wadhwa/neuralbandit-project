"""Regenerate checked-in experiment plans. No experiment results are generated here."""

from copy import deepcopy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "configs"
OUT.mkdir(exist_ok=True)


def write(name, value):
    (OUT / name).write_text(yaml.safe_dump(value, sort_keys=False), encoding="utf-8")


base = dict(
    schema_version=1,
    experiment="pilot",
    track="pilot",
    seeds=[10, 11, 12],
    horizon=20000,
    device="cpu",
    threads_per_worker=1,
    environment=dict(
        name="synthetic",
        family="abrupt",
        context_dim=20,
        num_actions=7,
        reward="bernoulli_nonlinear",
        change_rounds=[5000, 10000, 15000],
    ),
    agent=dict(
        name="neuralbandit2",
        action_exploration=0.005,
        committee=dict(hidden_sizes=[1, 5, 25, 50, 100], learning_rates=[0.01, 0.1, 1.0]),
        selector=dict(kind="exp3", model_exploration=0.1),
    ),
    logging=dict(interval=1000, checkpoint_interval=5000, full_round_trace=False, diagnostics=True),
)


def variant(label, agent, group=None):
    result = dict(label=label, overrides=dict(agent=agent))
    if group:
        result["tuning_group"] = group
    return result


controls = [
    variant("nb2_original", {}),
    variant("nb2_discounted", dict(selector=dict(kind="discounted_exp3", half_life_rounds=1000))),
    variant("nb2_reset", dict(selector=dict(kind="reset_exp3", reset_interval=5000))),
    variant("nb2_uniform", dict(selector=dict(kind="uniform"))),
]

pilot = deepcopy(base)
pilot["variants"] = controls
write("pilot.yaml", pilot)

smoke = deepcopy(base)
smoke.update(experiment="smoke", track="smoke", seeds=[0, 1], horizon=1000)
smoke["environment"] = dict(
    name="synthetic", family="stationary", context_dim=8, num_actions=3, reward="bernoulli_linear"
)
smoke["agent"]["committee"] = dict(hidden_sizes=[2, 4], learning_rates=[0.1])
smoke["logging"] = dict(
    interval=100, checkpoint_interval=500, full_round_trace=True, diagnostics=True
)
smoke["variants"] = controls[:2]
write("smoke.yaml", smoke)

integration = deepcopy(smoke)
integration.update(experiment="integration", seeds=[4, 5], horizon=2000)
integration["variants"] = controls + [
    variant(n, dict(name=n))
    for n in ("linucb", "discounted_linucb", "linear_cts", "banditron", "neuralbandit3")
]
integration["variants"].append(
    variant(
        "fixed_nb1",
        dict(name="neuralbandit1", committee=dict(hidden_sizes=[5], learning_rates=[0.1])),
    )
)
write("integration.yaml", integration)

covpilot = deepcopy(pilot)
covpilot.update(experiment="covtype_pilot", seeds=[10, 11], horizon=5000)
covpilot["environment"] = dict(name="covtype", family="stationary", data_dir="data/covtype")
covpilot["variants"] = controls[:2] + [variant("linucb", dict(name="linucb"))]
write("covtype_pilot.yaml", covpilot)

families = [
    dict(label="synthetic_" + f, family=f, change_rounds=None)
    for f in ("stationary", "abrupt", "gradual", "irregular")
]
tune = deepcopy(base)
tune.update(experiment="tuning", track="tuning", horizon=100000)
tune["environment"].pop("change_rounds")
tune["environment"].update(
    drift_interval=20000, irregular_min_dwell=10000, irregular_max_dwell=30000, gradual_width=5000
)
tune["environments"] = families
tune["variants"] = [variant("discount_none", {}, "nb2_discounted")]
tune["variants"] += [
    variant(
        f"discount_h{h}",
        dict(selector=dict(kind="discounted_exp3", half_life_rounds=h)),
        "nb2_discounted",
    )
    for h in (250, 1000, 5000, 20000)
]
tune["variants"] += [
    variant(f"reset_r{r}", dict(selector=dict(kind="reset_exp3", reset_interval=r)), "nb2_reset")
    for r in (1000, 5000, 20000)
]
tune["variants"] += [
    variant(
        f"fixed_w{w}",
        dict(name="neuralbandit1", committee=dict(hidden_sizes=[w], learning_rates=[0.1])),
        "fixed_nb1",
    )
    for w in (5, 25, 100)
]
tune["variants"] += [
    variant(f"linucb_a{a}", dict(name="linucb", alpha=a, fit_intercept=True), "linucb")
    for a in (0.1, 1.0, 2.0)
]
tune["variants"] += [
    variant(
        f"dlin_d{d}",
        dict(name="discounted_linucb", alpha=1.0, discount=d, fit_intercept=True),
        "d_linucb",
    )
    for d in (0.99, 0.999, 0.9999)
]
tune["logging"]["checkpoint_interval"] = 25000
write("tune.yaml", tune)

quicktune = deepcopy(tune)
quicktune.update(experiment="pipeline_tuning_only", horizon=5000)
quicktune["environment"].update(
    drift_interval=1000, irregular_min_dwell=750, irregular_max_dwell=1500, gradual_width=300
)
quicktune["environments"] = families[:2]
quicktune["variants"] = quicktune["variants"][:3]
quicktune["logging"]["checkpoint_interval"] = 5000
write("pipeline_tune.yaml", quicktune)

evaluation = deepcopy(base)
evaluation.update(
    experiment="evaluation", track="extension", seeds=list(range(3000, 3010)), horizon=200000
)
evaluation["environment"].pop("change_rounds")
evaluation["environment"].update(
    drift_interval=40000, irregular_min_dwell=20000, irregular_max_dwell=60000, gradual_width=10000
)
evaluation["environments"] = families + [
    dict(
        name="covtype",
        label="covtype_stationary",
        family="stationary",
        data_dir="data/covtype",
        change_rounds=None,
    ),
    dict(
        name="covtype",
        label="covtype_abrupt",
        family="abrupt",
        data_dir="data/covtype",
        change_rounds=None,
        drift_interval=50000,
    ),
]
evaluation["variants"] = deepcopy(controls) + [
    variant(
        "fixed_nb1",
        dict(name="neuralbandit1", committee=dict(hidden_sizes=[25], learning_rates=[0.1])),
    ),
    variant("linucb", dict(name="linucb", fit_intercept=True)),
    variant("d_linucb", dict(name="discounted_linucb", fit_intercept=True)),
    variant("nb3", dict(name="neuralbandit3")),
]
for entry in evaluation["variants"]:
    if entry["label"] in {"nb2_discounted", "nb2_reset", "fixed_nb1", "linucb", "d_linucb"}:
        entry["selection_key"] = entry["label"]
evaluation["logging"]["checkpoint_interval"] = 50000
write("evaluation.yaml", evaluation)

quickeval = deepcopy(evaluation)
quickeval.update(
    experiment="pipeline_evaluation_only", track="pilot", horizon=10000, seeds=[100, 101, 102]
)
quickeval["environment"].update(
    drift_interval=2500, irregular_min_dwell=1500, irregular_max_dwell=3500, gradual_width=500
)
quickeval["environments"] = families
quickeval["variants"] = deepcopy(controls)
quickeval["variants"][1]["selection_key"] = "nb2_discounted"
quickeval["logging"]["checkpoint_interval"] = 5000
write("pipeline_evaluation.yaml", quickeval)

ablations = deepcopy(evaluation)
ablations.update(experiment="ablations")
ablations["environments"] = [families[0], families[3]]
ablations["variants"] = [controls[0], controls[1]] + [
    variant(f"nb2_h{h}", dict(selector=dict(kind="discounted_exp3", half_life_rounds=h)))
    for h in (250, 1000, 5000, 20000)
]
ablations["variants"] += [
    variant("nb2_small_original", dict(committee=dict(hidden_sizes=[5, 25], learning_rates=[0.1]))),
    variant(
        "nb2_small_discounted",
        dict(
            committee=dict(hidden_sizes=[5, 25], learning_rates=[0.1]),
            selector=dict(kind="discounted_exp3", half_life_rounds=1000),
        ),
    ),
]
ablations["variants"][1]["selection_key"] = "nb2_discounted"
write("ablations.yaml", ablations)

reference = deepcopy(base)
reference.update(
    experiment="reference",
    track="reference",
    seeds=list(range(200, 210)),
    horizon=2500000,
    reference_horizon_verified=True,
)
reference["environment"] = dict(
    name="covtype", family="stationary", data_dir="data/covtype", drift_interval=500000
)
reference["environments"] = [
    dict(label="covtype_stationary", family="stationary"),
    dict(label="covtype_abrupt", family="abrupt"),
]
reference["variants"] = [
    controls[0],
    variant("nb3", dict(name="neuralbandit3")),
    variant("banditron", dict(name="banditron")),
    variant("linucb", dict(name="linucb")),
    variant("linear_cts", dict(name="linear_cts")),
]
reference["logging"].update(interval=10000, checkpoint_interval=100000)
write("reference.yaml", reference)
