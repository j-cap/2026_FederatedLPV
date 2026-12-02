"""Numerical equivalence, training-only selection, durable resume and routing."""

import copy
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "code/src"), str(ROOT / "code/experiments")]
import paper_cfl_k_selection as run
from federated_lpv import fast_relaxation as fast
from federated_lpv.cluster_count import elbow, select_candidates


def curve(values):
    return {
        i + 1: dict(objective=v, key=f"k{i + 1}", active_groups=i + 1) for i, v in enumerate(values)
    }


def test_elbow_finds_three_without_receiving_labels_or_test_errors():
    result = elbow(curve([100, 70, 50, 48, 47, 46]))
    assert result["selected_k"] == 3 and result["model_key"] == "k3"


@pytest.mark.parametrize(
    "values", [[100] * 6, [100, 99.99, 99.98, 99.97, 99.96, 99.95], [100, 90, 80, 70, 60, 50]]
)
def test_flat_or_linear_curves_keep_shared_prior(values):
    result = elbow(curve(values))
    assert result["selected_k"] == 1


def test_missing_candidate_blocks_selection_and_reversal_keeps_real_model():
    assert elbow(curve([100, 80, 70]))["status"] == "unavailable_incomplete_curve"
    result = elbow(curve([100, 70, 75, 69, 68, 67]))
    assert result["numerical_reversals"] == [3]
    assert result["feasible_envelope"][2] == 70 and result["envelope_model_k"][2] == 2


def test_restart_selection_rejects_unconverged_fit_and_ignores_test_scores():
    rows = []
    for k, obj in enumerate([100, 70, 50, 48, 47, 46], 1):
        for r in [0] if k == 1 else [1701, 1702, 1703]:
            rows.append(
                dict(
                    k=k,
                    restart=r,
                    key=f"{k}_{r}",
                    status="converged",
                    objective=obj,
                    active_groups=k,
                    test_error=999.0,
                    family_ari=0.0,
                )
            )
    rows.append(
        dict(
            k=5,
            restart=1701,
            key="invalid",
            status="budget_exhausted",
            objective=1.0,
            active_groups=5,
        )
    )
    a = select_candidates(
        rows, [1701, 1702, 1703], dict(minimum_relative_gain=0.005, minimum_chord_gap=0.10)
    )
    for row in rows:
        row.update(test_error=0.0, family_ari=1.0)
    b = select_candidates(
        rows, [1701, 1702, 1703], dict(minimum_relative_gain=0.005, minimum_chord_gap=0.10)
    )
    assert a == b and a["selection"]["selected_k"] == 3 and a["restart_choices_agree"]


@pytest.mark.parametrize("speed", [13.0, 21.0, 29.0])
def test_compiled_response_and_jacobian_match_original_and_finite_difference(speed):
    pytest.importorskip("numba")
    fast.require_compiler()
    p = np.array([60.0, 55.0, 0.7, 0.9, 0.4, 0.7])
    q = np.log(p)
    u = 0.01 * np.sin(np.arange(36) * 0.24)[None, :]
    settings = dict(sample_time=0.01, integration_max_step=0.001)
    reference, j = run.fl.response_jacobian(q, p, list(range(6)), u, [speed], [1.2, 1.4], settings)
    prediction, jac = fast.yaw_jacobian(q, u, [speed], [1.2, 1.4], settings)
    np.testing.assert_allclose(prediction, reference, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(jac, j, rtol=1e-8, atol=1e-10)
    for column in range(6):
        a = q.copy()
        b = q.copy()
        a[column] += 1e-5
        b[column] -= 1e-5
        ya = fast.predict(np.exp(a), u, [speed], [1.2, 1.4], 0.01, 0.001)[0, 0, :, 1]
        yb = fast.predict(np.exp(b), u, [speed], [1.2, 1.4], 0.01, 0.001)[0, 0, :, 1]
        np.testing.assert_allclose(jac[:, column], (ya - yb) / 2e-5, rtol=2e-4, atol=1e-9)


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    cfg = run.preflight()
    cfg = copy.deepcopy(cfg)
    cfg["seeds"] = [2301]
    sim = cfg["simulation"]
    sim["fleets"] = sim["fleets"][:1]
    sim["fleets"][0]["clients"] = sim["fleets"][0]["clients"][:6]
    sim.update(duration_s=0.12, taper_s=0.03)
    sim["sharing"]["personal_max_rounds"] = 3
    tables = tmp_path / "tables"
    tables.mkdir()
    raw = tmp_path / "raw"
    raw.mkdir()
    sources = tmp_path / "sources"
    sources.mkdir()
    monkeypatch.setattr(run, "OUT", tables)
    monkeypatch.setattr(run, "RAW", raw)
    monkeypatch.setattr(run, "REPORT", tmp_path / "report/study.html")
    monkeypatch.setattr(run, "_CFG", cfg)
    monkeypatch.setattr(run, "_LOCK", dict(sha256="test-freeze"))
    monkeypatch.setattr(run, "_STOP", None)
    monkeypatch.setattr(
        run, "source_path", lambda s, stage, key: sources / f"{s}_{stage}_{key}.json"
    )
    logs = []
    calls = []
    for i, c in enumerate(sim["fleets"][0]["clients"]):
        q = np.log(c["physical_parameters"])
        logs.append(q)
        run.write(
            run.source_path(2301, "local", c["client"]), dict(local=dict(log_parameters=q.tolist()))
        )

    class Client:
        def __init__(self, index):
            self.index = index

        def fit(self, start, center, weights, max_nfev):
            calls.append(self.index)
            q = logs[self.index]
            penalty = float(np.sum((np.asarray(weights) * (q - center)) ** 2))
            return dict(
                available=True,
                optimizer_converged=True,
                log_parameters=q.tolist(),
                data_sse=1.0,
                objective=1 + penalty,
                prior_penalty=penalty,
                initial_objective=1 + penalty,
                nfev=1,
            )

    monkeypatch.setattr(run, "endpoints", lambda seed: [Client(i) for i in range(6)])
    return cfg, calls


def test_resume_preserves_fsynced_client_update_and_complete_job_does_no_work(tiny, monkeypatch):
    cfg, calls = tiny
    append = run.append_update

    def interrupt(path, event):
        append(path, event)
        if len(calls) == 1:
            raise RuntimeError("interrupted after durable update")

    monkeypatch.setattr(run, "append_update", interrupt)
    with pytest.raises(RuntimeError, match="durable"):
        run.fitting_job((2301, 2, 1701))
    assert calls == [0]
    monkeypatch.setattr(run, "append_update", append)
    run.fitting_job((2301, 2, 1701))
    assert len(calls) == 12 and calls.count(0) == 2
    p = run.load_job(run.job_path(2301, 2, 1701), "test-freeze")
    assert p["state"]["status"] == "converged" and p["state"]["round"] == 2
    monkeypatch.setattr(run, "endpoints", lambda _: pytest.fail("completed job rebuilt endpoints"))
    assert run.fitting_job((2301, 2, 1701))["status"] == "already_complete"


def test_partial_journal_tail_is_preserved_and_complete_prefix_corruption_rejected(
    tiny, monkeypatch
):
    _, calls = tiny
    append = run.append_update

    def interrupt(path, event):
        append(path, event)
        if len(calls) == 1:
            with run.journal_path(path).open("ab") as stream:
                stream.write(b'{"partial":')
            raise RuntimeError("crash")

    monkeypatch.setattr(run, "append_update", interrupt)
    with pytest.raises(RuntimeError):
        run.fitting_job((2301, 2, 1701))
    monkeypatch.setattr(run, "append_update", append)
    run.fitting_job((2301, 2, 1701))
    path = run.job_path(2301, 2, 1701)
    journal = run.journal_path(path)
    assert journal.with_suffix(".partial_tail").read_bytes() == b'{"partial":'
    assert len(calls) == 12
    with journal.open("ab") as stream:
        stream.write(b"bad")
    with pytest.raises(ValueError, match="journal changed"):
        run.load_job(path, "test-freeze")


def test_reused_group_never_initializes_optimizer(tiny, monkeypatch, tmp_path):
    cfg, _ = tiny
    state = run.fl.initialize_personal(
        [np.log(c["physical_parameters"]) for c in run.fleet(cfg, 2301)["clients"]],
        1,
        0,
        cfg["simulation"]["sharing"]["weights"],
    )
    state.update(
        status="converged", round=2, history=[dict(objective=12.0, data_sse=12.0, penalty=0.0)] * 2
    )
    run.write(
        run.source_path(2301, "group", "SharedPrior_all"),
        dict(state=state, status="complete", provenance=dict(runtime={"source": "old"})),
    )
    monkeypatch.setattr(run.fl, "initialize_personal", lambda *a: pytest.fail("refitted reuse"))
    monkeypatch.setattr(run, "ROOT", tmp_path)
    p = run.reuse_job((2301, 1, 0), "test-freeze")
    assert run.state_of(p) == state and p["new_local_optimizations"] == 0


def test_route_copies_shared_fallback_and_restore_has_no_checkpoint_writes(tiny, monkeypatch):
    pytest.importorskip("numba")
    cfg, _ = tiny
    sim = cfg["simulation"]
    seed = 2301
    c = copy.deepcopy(run.fleet(cfg, seed)["clients"][0])
    c["_seed"] = seed
    members = run.fleet(cfg, seed)["clients"]
    own = c["training_speed"]
    v = next(v for v in [13, 21, 29] if v != own)
    p = np.asarray(c["physical_parameters"])
    _, u = run.storage.steering(sim, "slow")
    truth = fast.predict(p, [u], [v], c["geometry_m"], 0.01, 0.001)[0, 0]
    pm = dict(
        beta_peak_deg=float(np.rad2deg(max(abs(truth[:, 0])))),
        ay_peak_mps2=float(max(abs(truth[:, 2] + truth[:, 3]))),
        steering_rate_peak_deg_s=float(np.rad2deg(max(abs(np.diff(np.r_[0, u, 0])))) / 0.01),
    )
    baseline = dict(
        plant_metrics=pm,
        methods={
            m: dict(yaw_rmse_deg_s=0.01, beta_rmse_deg=0.02, optimizer_status="converged")
            for m in [
                "LocalOE",
                "NominalPrior",
                "SharedPrior",
                "MixedGroups",
                "OracleFamily",
                "LearnedGroups",
            ]
        },
    )
    # Singleton groups support only each member's own training speed.
    state = dict(
        log_parameters=[np.log(m["physical_parameters"]).tolist() for m in members],
        assignments=list(range(len(members))),
    )
    result, arrays = run.make_case(c, v, "slow", cfg, {6: state}, 0, 6, baseline)
    assert result["methods"]["K6Guard"]["source_method"] == "SharedPrior"
    assert result["methods"]["AutoKGuard"]["yaw_rmse_deg_s"] == 0.01
    assert run.storage.trace_hash(arrays) == result["trace_sha256"]
    evaluation = run.eval_path(seed, c["client"])
    run.write(
        evaluation,
        dict(
            freeze_sha256="test-freeze", selection_sha256="test-selection", cases={"case": result}
        ),
    )
    run.write(run.source_path(seed, "eval", c["client"]), dict(cases={"case": baseline}))
    before = evaluation.read_bytes()
    monkeypatch.setattr(run, "require_freeze", lambda *a: dict(sha256="test-freeze"))
    monkeypatch.setattr(run, "require_selection", lambda *a: None)
    monkeypatch.setattr(
        run, "selected_models", lambda *a: (dict(selection=dict(selected_k=6)), {6: state})
    )
    sha = run.sha
    monkeypatch.setattr(
        run, "sha", lambda p: "test-selection" if p == run.summary("selection_lock") else sha(p)
    )
    restored = run.restore_evaluation(cfg)
    assert restored["evaluation_arrays_verified"] == 1 and evaluation.read_bytes() == before
    target = run.RAW / "predictions" / str(seed) / f"{c['client']}_case.npz"
    with np.load(target, allow_pickle=False) as data:
        assert run.storage.trace_hash(dict(data)) == result["trace_sha256"]


def test_selection_cannot_start_without_execution_archive(tiny, monkeypatch):
    monkeypatch.setattr(run, "require_freeze", lambda *a: dict(sha256="test-freeze"))
    monkeypatch.setattr(fast, "predict", lambda *a: pytest.fail("selection simulated"))
    with pytest.raises(FileNotFoundError):
        run.select(tiny[0])


def test_failed_first_update_is_preserved_without_spending_other_client_fits(tiny, monkeypatch):
    class FailedClient:
        def fit(self, *args):
            return dict(available=False, optimizer_converged=False, reason="numerical failure")

    class NeverClient:
        def fit(self, *args):
            pytest.fail("continued an unusable restart")

    monkeypatch.setattr(run, "endpoints", lambda _: [FailedClient()] + [NeverClient()] * 5)
    result = run.fitting_job((2301, 2, 1701))
    assert result["status"] == "local_update_failed"
    row = run.candidate((2301, 2, 1701), dict(sha256="test-freeze"))
    assert row["objective"] is None and row["status"] == "local_update_failed"
    assert run.fitting_job((2301, 2, 1701))["status"] == "already_complete"


def test_training_lock_then_evaluation_and_scalar_analysis_without_refitting(
    tiny, monkeypatch, tmp_path
):
    pytest.importorskip("numba")
    cfg, _ = tiny
    seed = 2301
    monkeypatch.setattr(run, "ROOT", tmp_path)
    monkeypatch.setattr(run, "require_freeze", lambda *a: dict(sha256="test-freeze"))
    monkeypatch.setattr(run, "identity", lambda: dict(runtime={"test": True}))
    members = run.fleet(cfg, seed)["clients"]
    logs = [np.log(c["physical_parameters"]) for c in members]
    shared = [q + np.array([0.03, 0, 0, 0, 0, 0]) for q in logs]

    def model(k, restart, objective, z=None):
        state = run.fl.initialize_personal(
            logs if z is None else z, k, restart, cfg["simulation"]["sharing"]["weights"]
        )
        state.update(
            status="converged",
            round=2,
            history=[dict(objective=objective, data_sse=objective - 1.0, penalty=1.0)] * 2,
        )
        return state

    run.write(
        run.source_path(seed, "group", "SharedPrior_all"),
        dict(state=model(1, 0, 100.0, shared), status="complete", provenance=dict(runtime={})),
    )
    for r in cfg["restart_seeds"]:
        run.write(
            run.source_path(seed, "group", f"LearnedGroups_r{r}"),
            dict(
                state=model(3, r, 50.0 + (r - 1701) * 0.01),
                status="complete",
                provenance=dict(runtime={}),
            ),
        )
    run.write(
        run.source_path(seed, "selection", "LearnedGroups"),
        dict(choice=dict(selected="LearnedGroups_r1701")),
    )
    for task in run.jobs(cfg):
        if task[1] in [1, 3]:
            run.reuse_job(task, "test-freeze")
        else:
            objective = {2: 70.0, 4: 48.0, 5: 47.0, 6: 46.0}[task[1]] + (task[2] - 1701) * 0.01
            path = run.job_path(*task)
            run.journal_path(path).touch()
            run.snapshot(
                path,
                dict(
                    status="complete",
                    freeze_sha256="test-freeze",
                    state=model(task[1], task[2], objective),
                ),
            )
    paths = [
        p
        for task in run.jobs(cfg)
        for p in [run.job_path(*task), run.journal_path(run.job_path(*task))]
        if p.exists()
    ]
    run.write(
        run.summary("execution"),
        dict(freeze_sha256="test-freeze", source_sha256={p.name: run.sha(p) for p in paths}),
    )
    # No test checkpoint exists when automatic K is chosen and locked.
    run.select(cfg)
    decision = run.read(run.selection_path(seed))
    assert decision["selection"]["selected_k"] == 3
    for i, c in enumerate(members):
        pars = {
            name: np.exp(shared[i]).tolist()
            for name in ["LocalOE", "NominalPrior", "SharedPrior", "MixedGroups", "OracleFamily"]
        }
        pars["LearnedGroups"] = c["physical_parameters"]
        cases = {}
        for v in [13, 21, 29]:
            if v == c["training_speed"]:
                continue
            for probe in ["slow", "broadband"]:
                result, _ = run.original.evaluate(
                    c, seed, v, probe, cfg["simulation"], pars, {m: "converged" for m in pars}
                )
                cases[f"v{v}_{probe}"] = result
        run.write(run.source_path(seed, "eval", c["client"]), dict(cases=cases))
        run.evaluation_job((seed, c["client"]))
    assert run.evaluate(cfg, workers=1)
    monkeypatch.setattr(fast, "predict", lambda *a, **k: pytest.fail("analysis simulated"))
    monkeypatch.setattr(run.fl.Client, "fit", lambda *a, **k: pytest.fail("analysis fitted"))
    monkeypatch.setattr(run, "report", lambda *a: "<!doctype html><title>test</title>")
    result = run.analyze(cfg)
    assert not result["auto_k_complete"]  # A one-fleet toy is not the three-fleet study.
    assert run.read(run.summary("analysis"))["new_simulations"] == 0
    assert run.status(cfg, dict(sha256="test-freeze"))["all_jobs_finished"]
    decision["selection"]["selected_k"] = 4
    run.write(run.selection_path(seed), decision)
    with pytest.raises(ValueError, match="selection changed"):
        run.require_selection(dict(sha256="test-freeze"))
