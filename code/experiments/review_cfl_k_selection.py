"""Additive audit of the frozen development K-selection results; no simulation.

python code/experiments/review_cfl_k_selection.py
Missing journals are reported explicitly and never reconstructed from snapshots.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "code/src"), str(ROOT / "code/experiments")]
import numpy as np
import pandas as pd
import paper_cfl_k_selection as run
from federated_lpv.cluster_count import select_candidates
from federated_lpv.coverage_guard import prediction_source

PREFIX = "paper_cfl_k_selection_review"
OUT = ROOT / "results/tables"


def close(actual, expected):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys()
        for key in expected:
            close(actual[key], expected[key])
    elif isinstance(expected, list):
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected):
            close(a, b)
    elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-13)
    else:
        assert actual == expected


def main():
    cfg = run.preflight()
    frozen = run.require_freeze(False)
    freeze = run.read(run.summary("freeze"))
    execution = run.read(run.summary("execution"))
    selected = run.read(run.summary("selection_lock"))
    evaluation = run.read(run.summary("evaluation"))
    analysis = run.read(run.summary("analysis"))
    assert (
        execution["freeze_sha256"]
        == selected["freeze_sha256"]
        == evaluation["freeze_sha256"]
        == analysis["freeze_sha256"]
        == frozen["sha256"]
    )
    assert selected["execution_sha256"] == run.sha(run.summary("execution"))
    assert evaluation["selection_sha256"] == run.sha(run.summary("selection_lock"))
    assert analysis["evaluation_sha256"] == run.sha(run.summary("evaluation"))
    assert selected["all_k_choices_made_before_evaluation"]
    assert freeze["selector"] == cfg["selector"] and freeze["source_sha256"] == cfg["source_sha256"]
    present = {}
    missing = {}

    def verify(path, expected, allow_missing=False):
        name = path.relative_to(ROOT).as_posix()
        if not path.exists():
            if not allow_missing:
                raise FileNotFoundError(path)
            missing[name] = expected
            return
        assert run.sha(path) == expected, name
        present[name] = expected

    for name, value in {**cfg["source_sha256"], **freeze["provenance"]["files"]}.items():
        verify(ROOT / name, value)
    for name, value in execution["source_sha256"].items():
        verify(OUT / name, value, name.endswith(".jsonl"))
    for manifest in [selected, evaluation]:
        for name, value in manifest["source_sha256"].items():
            verify(OUT / name, value)
    for name, value in analysis["output_sha256"].items():
        verify(ROOT / name, value)
    for kind in ["freeze", "execution", "selection_lock", "evaluation", "analysis", "smoke"]:
        path = run.summary(kind)
        run.read(path)
        present[path.relative_to(ROOT).as_posix()] = run.sha(path)
    before = dict(present)
    states = {}
    attempts = []
    verified_journals = 0
    journal_updates = 0
    for task in run.jobs(cfg):
        seed, k, restart = task
        path = run.job_path(*task)
        p = run.read(path)
        assert p["freeze_sha256"] == frozen["sha256"] and p["status"] == "complete"
        state = run.state_of(p)
        states[task] = state
        assert state["status"] == "converged" and len(state["history"]) == state["round"]
        z = np.array(state["log_parameters"])
        eta = np.array(state["centers"])
        labels = np.array(state["assignments"])
        assert z.shape == (18, 6) and len(labels) == 18 and set(labels).issubset(range(k))
        bounds = np.log(np.asarray(cfg["simulation"]["fit"]["bounds"]).T)
        assert np.all(z >= bounds[0] - 1e-12) and np.all(z <= bounds[1] + 1e-12)
        weights = np.asarray(cfg["simulation"]["sharing"]["weights"])
        penalty = float(np.sum(((z - eta[labels]) * weights) ** 2))
        last = state["history"][-1]
        np.testing.assert_allclose(penalty, last["penalty"], rtol=1e-10, atol=1e-8)
        np.testing.assert_allclose(
            last["objective"], last["data_sse"] + penalty, rtol=1e-11, atol=1e-8
        )
        assert not last["assignments_changed"] and last["all_local_optimizers_converged"]
        assert last["max_log_step"] < cfg["simulation"]["sharing"]["personal_step_tolerance"]
        assert (
            abs(last["objective"] - state["history"][-2]["objective"])
            / max(1.0, abs(state["history"][-2]["objective"]))
            < cfg["simulation"]["sharing"]["personal_relative_tolerance"]
        )
        history = np.array([h["objective"] for h in state["history"]])
        assert np.all(np.diff(history) <= 1e-6 * np.maximum(1.0, history[:-1]))
        for group in set(labels):
            np.testing.assert_allclose(
                eta[group], z[labels == group].mean(axis=0), rtol=1e-12, atol=1e-13
            )
        if "reused_from" not in p:
            assert p["new_local_optimizations"] == 18 * state["round"]
            journal = run.journal_path(path)
            if journal.exists():
                raw = journal.read_bytes()
                assert len(raw) == p["journal_bytes"]
                assert hashlib.sha256(raw).hexdigest() == p["journal_sha256"]
                records = [json.loads(line) for line in raw.splitlines()]
                assert len(records) == p["new_local_optimizations"]
                for i, item in enumerate(records):
                    e = item["payload"]
                    assert run.storage.digest(e) == item["payload_sha256"]
                    assert (
                        e["job"] == path.stem
                        and e["round"] == i // 18 + 1
                        and e["client_index"] == i % 18
                    )
                    assert e["fit"]["available"]
                np.testing.assert_array_equal(
                    np.array([e["payload"]["fit"]["log_parameters"] for e in records[-18:]]), z
                )
                np.testing.assert_allclose(
                    sum(e["payload"]["fit"]["data_sse"] for e in records[-18:]),
                    last["data_sse"],
                    rtol=1e-12,
                )
                verified_journals += 1
                journal_updates += len(records)
        attempts.append(
            dict(
                seed=seed,
                k=k,
                restart=restart,
                key=path.name,
                status=state["status"],
                objective=last["objective"],
                data_sse=last["data_sse"],
                penalty=penalty,
                active_groups=len(set(labels)),
                rounds=state["round"],
                reused="reused_from" in p,
                fit_seconds=p.get("fit_seconds", 0.0),
                new_local_optimizations=p.get("new_local_optimizations", 0),
            )
        )
    best = {}
    choices = []
    ranges = []
    for seed in cfg["seeds"]:
        candidate_fields = [
            "k",
            "restart",
            "key",
            "status",
            "objective",
            "data_sse",
            "penalty",
            "active_groups",
        ]
        items = [{key: a[key] for key in candidate_fields} for a in attempts if a["seed"] == seed]
        replay = select_candidates(items, cfg["restart_seeds"], cfg["selector"])
        saved = run.read(run.selection_path(seed))
        for key in [
            "best_by_k",
            "selection",
            "leave_one_restart_out",
            "restart_sensitivity_complete",
            "restart_choices_agree",
        ]:
            close(saved[key], replay[key])
        assert saved["uses_labels"] is False and saved["uses_test_errors"] is False
        close(selected["decisions"][str(seed)], saved["selection"])
        best[seed] = {
            int(k): states[(seed, int(k), c["restart"])] for k, c in saved["best_by_k"].items()
        }
        s = saved["selection"]
        j = np.asarray(s["raw_objectives"])
        choices.append(
            dict(
                seed=seed,
                selected_k=s["selected_k"],
                active_groups=s["active_groups"],
                chord_gap_k2=s["chord_gaps"][1],
                chord_gap_k3=s["chord_gaps"][2],
                chord_margin_k3_minus_k2=s["chord_gaps"][2] - s["chord_gaps"][1],
                training_gain_3_to_6_percent=100 * (1 - j[-1] / j[2]),
                restart_choices_agree=saved["restart_choices_agree"],
            )
        )
        for cap in [4, 5, 6]:
            y = (j[:cap] - j[cap - 1]) / (j[0] - j[cap - 1])
            gap = 1 - np.linspace(0, 1, cap) - y
            ranges.append(
                dict(
                    seed=seed,
                    diagnostic_max_k=cap,
                    diagnostic_selected_k=int(np.argmax(gap)) + 1,
                    frozen_max_k=6,
                    frozen_selected_k=s["selected_k"],
                    posthoc_diagnostic_only=True,
                )
            )
    rows = []
    fallback = []
    for seed in cfg["seeds"]:
        for index, c in enumerate(run.fleet(cfg, seed)["clients"]):
            p = run.read(run.eval_path(seed, c["client"]))
            assert p["status"] == "complete" and p["freeze_sha256"] == frozen["sha256"]
            assert p["selection_sha256"] == run.sha(run.summary("selection_lock"))
            old = run.read(run.source_path(seed, "eval", c["client"]))
            expected = {
                f"v{v}_{probe}"
                for v in [13, 21, 29]
                if v != c["training_speed"]
                for probe in ["slow", "broadband"]
            }
            assert set(p["cases"]) == expected
            for key, case in p["cases"].items():
                assert case["operating_checks_passed"] and len(case["methods"]) == 19
                for method in [
                    "LocalOE",
                    "NominalPrior",
                    "SharedPrior",
                    "MixedGroups",
                    "OracleFamily",
                ]:
                    for metric in ["yaw_rmse_deg_s", "beta_rmse_deg"]:
                        assert (
                            case["methods"][method][metric]
                            == old["cases"][key]["methods"][method][metric]
                        )
                for k, state in best[seed].items():
                    raw = case["methods"][f"K{k}Raw"]
                    guard = case["methods"][f"K{k}Guard"]
                    label = state["assignments"][index]
                    members = [
                        m
                        for m, g in zip(run.fleet(cfg, seed)["clients"], state["assignments"])
                        if g == label
                    ]
                    speeds = [m["training_speed"] for m in members]
                    route = prediction_source(case["speed"], speeds)
                    assert guard["source_method"] == route["source_method"]
                    assert guard["support_min_mps"] == min(speeds) and guard[
                        "support_max_mps"
                    ] == max(speeds)
                    source = (
                        raw
                        if route["source_method"] == "LearnedGroups"
                        else case["methods"]["SharedPrior"]
                    )
                    for metric in ["yaw_rmse_deg_s", "beta_rmse_deg"]:
                        assert guard[metric] == source[metric]
                    if k in [1, 3]:
                        source = old["cases"][key]["methods"][
                            "SharedPrior" if k == 1 else "LearnedGroups"
                        ]
                        for metric in ["yaw_rmse_deg_s", "beta_rmse_deg"]:
                            assert raw[metric] == source[metric]
                    fallback.append(
                        dict(
                            seed=seed,
                            client=c["client"],
                            k=k,
                            speed=case["speed"],
                            probe=case["probe"],
                            fallback=route["source_method"] == "SharedPrior",
                            raw=raw["yaw_rmse_deg_s"],
                            guarded=guard["yaw_rmse_deg_s"],
                        )
                    )
                chosen = next(x["selected_k"] for x in choices if x["seed"] == seed)
                assert case["methods"]["AutoKRaw"] == case["methods"][f"K{chosen}Raw"]
                assert case["methods"]["AutoKGuard"] == case["methods"][f"K{chosen}Guard"]
                for method, metrics in case["methods"].items():
                    assert np.isfinite(metrics["yaw_rmse_deg_s"]) and metrics["yaw_rmse_deg_s"] >= 0
                    rows.append(
                        dict(
                            seed=seed,
                            client=c["client"],
                            family=c["family"],
                            training_speed=c["training_speed"],
                            speed=case["speed"],
                            probe=case["probe"],
                            method=method,
                            **metrics,
                        )
                    )
    cases = pd.DataFrame(rows)
    keys = ["seed", "client", "speed", "probe", "method"]
    saved_cases = pd.read_csv(OUT / f"{run.PREFIX}_cases.csv")
    pd.testing.assert_frame_equal(
        cases.sort_values(keys).reset_index(drop=True),
        saved_cases[cases.columns].sort_values(keys).reset_index(drop=True),
        check_dtype=False,
        check_exact=False,
        rtol=1e-12,
        atol=1e-14,
    )
    assert len(cases) == 4104 and cases.groupby(["seed", "client", "method"]).size().eq(4).all()
    vehicles = (
        cases.groupby(["seed", "client", "family", "training_speed", "method"])
        .yaw_rmse_deg_s.mean()
        .unstack("method")
    )
    fleets = vehicles.groupby("seed").mean()
    means = fleets.mean()
    summaries = pd.read_csv(OUT / f"{run.PREFIX}_summary.csv").set_index("method")
    assert summaries.complete.all() and summaries.cases.eq(216).all()
    for method in means.index:
        np.testing.assert_allclose(
            means[method], summaries.loc[method, "mean_yaw_rmse_deg_s"], rtol=1e-12, atol=1e-14
        )
    comparisons = []
    for method in ["SharedPrior", "NominalPrior", "K3Guard", "K3Raw"]:
        comparisons.append(
            dict(
                baseline=method,
                gain_percent=100 * (1 - means.AutoKGuard / means[method]),
                fleet_wins=int((fleets.AutoKGuard < fleets[method]).sum()),
                absolute_reduction_deg_s=float((fleets[method] - fleets.AutoKGuard).mean()),
            )
        )
    close(analysis["comparisons"], comparisons)
    method_table = []
    for k in range(1, 7):
        raw = means[f"K{k}Raw"]
        guard = means[f"K{k}Guard"]
        method_table.append(
            dict(
                k=k,
                raw_yaw_rmse_deg_s=raw,
                guarded_yaw_rmse_deg_s=guard,
                guard_gain_vs_shared_percent=100 * (1 - guard / means.SharedPrior),
                guarded_error_increase_vs_k3_percent=100 * (guard / means.K3Guard - 1),
            )
        )
    family = vehicles.groupby("family")[["SharedPrior", "AutoKGuard"]].mean()
    family["gain_percent"] = 100 * (1 - family.AutoKGuard / family.SharedPrior)
    fall = pd.DataFrame(fallback)
    group_rows = []
    for seed in cfg["seeds"]:
        for k, state in best[seed].items():
            labels = state["assignments"]
            members = run.fleet(cfg, seed)["clients"]
            sizes = [labels.count(g) for g in set(labels)]
            ns = [
                len({m["training_speed"] for m, label in zip(members, labels) if label == g})
                for g in set(labels)
            ]
            g = fall[(fall.seed == seed) & (fall.k == k)]
            group_rows.append(
                dict(
                    seed=seed,
                    k=k,
                    active_groups=len(sizes),
                    smallest_group=min(sizes),
                    largest_group=max(sizes),
                    minimum_distinct_training_speeds=min(ns),
                    fallback_primary_cases=int(g.fallback.sum()),
                    fallback_vehicles=int(g[g.fallback].client.nunique()),
                    mean_raw_error=float(g.raw.mean()),
                    mean_guarded_error=float(g.guarded.mean()),
                )
            )
    for row in choices:
        seed = row["seed"]
        f = fleets.loc[seed, [f"K{k}Guard" for k in range(1, 7)]]
        row.update(
            retrospective_best_predictive_k=int(f.idxmin()[1]),
            selected_error_above_retrospective_best_percent=100
            * (fleets.loc[seed, "AutoKGuard"] / f.min() - 1),
        )
    attempts = pd.DataFrame(attempts)
    tables = dict(
        methods=pd.DataFrame(method_table),
        selection=pd.DataFrame(choices),
        range_sensitivity=pd.DataFrame(ranges),
        families=family.reset_index(),
        groups=pd.DataFrame(group_rows),
        fleets=fleets.reset_index(),
    )
    outputs = []
    for name, table in tables.items():
        path = OUT / f"{PREFIX}_{name}.csv"
        run.atomic_csv(path, table)
        outputs.append(path)
    for name, value in before.items():
        assert run.sha(ROOT / name) == value, name
    result = dict(
        kind="additive_snapshot_and_scalar_audit",
        source_snapshot_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        source_sha256=present,
        missing_source_sha256=missing,
        present_source_files_verified=len(present),
        missing_journals=len(missing),
        full_execution_archive_complete=not missing,
        snapshot_and_scalar_checks_passed=True,
        converged_group_attempts=len(attempts),
        new_group_fits=int((~attempts.reused).sum()),
        reused_group_fits=int(attempts.reused.sum()),
        individual_journals_verified=verified_journals,
        individual_client_updates_verified=journal_updates,
        primary_case_method_rows=len(cases),
        primary_vehicles=len(vehicles),
        means_deg_s=means.to_dict(),
        comparisons=comparisons,
        selection=choices,
        automatic_k_equals_fixed_k3=True,
        automatic_guard_changes=0,
        vehicles_improved_vs_shared=int((vehicles.AutoKGuard < vehicles.SharedPrior).sum()),
        vehicles_tied_vs_shared=int((vehicles.AutoKGuard == vehicles.SharedPrior).sum()),
        vehicles_worsened_vs_shared=int((vehicles.AutoKGuard > vehicles.SharedPrior).sum()),
        selected_k3_vehicle_quantiles_deg_s=vehicles[["SharedPrior", "AutoKGuard"]]
        .quantile([0.5, 0.9, 0.95, 1])
        .to_dict(),
        summed_recorded_client_update_seconds=float(attempts.fit_seconds.sum()),
        recorded_new_local_optimizations=int(attempts.new_local_optimizations.sum()),
        source_fitting_runtime=freeze["provenance"]["runtime"],
        review_runtime=run.identity()["runtime"],
        development_only=True,
        posthoc_range_diagnostic_not_a_new_selector=True,
        new_optimizer_calls=0,
        new_simulations=0,
        original_artifacts_unchanged=True,
        review_script_sha256=run.sha(Path(__file__)),
        output_sha256={p.relative_to(ROOT).as_posix(): run.sha(p) for p in outputs},
    )
    run.write(OUT / f"{PREFIX}.json", result)
    print(
        json.dumps(
            {
                k: result[k]
                for k in [
                    "snapshot_and_scalar_checks_passed",
                    "full_execution_archive_complete",
                    "missing_journals",
                    "converged_group_attempts",
                    "primary_vehicles",
                    "means_deg_s",
                    "selection",
                ]
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
