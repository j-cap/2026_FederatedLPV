r"""Efficient development sweep of K=1..6; no fresh confirmation is run.

python code\experiments\paper_cfl_k_selection.py preflight
python code\experiments\paper_cfl_k_selection.py smoke
python code\experiments\paper_cfl_k_selection.py freeze
python code\experiments\paper_cfl_k_selection.py run --workers 8
python code\experiments\paper_cfl_k_selection.py select
python code\experiments\paper_cfl_k_selection.py evaluate --workers 8
python code\experiments\paper_cfl_k_selection.py analyze
"""

from __future__ import annotations

import os

for _name in ["OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"]:
    os.environ[_name] = "1"
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import copy
from functools import lru_cache
import hashlib
from importlib.metadata import version, PackageNotFoundError
import io
import json
import multiprocessing
from pathlib import Path
import platform
import signal
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "code/src"), str(ROOT / "code/experiments")]
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from federated_lpv import federated_relaxation as fl
from federated_lpv import fast_relaxation as fast
from federated_lpv.cluster_count import select_candidates
from federated_lpv.coverage_guard import prediction_source
import paper_cfl_heterogeneity as original

PREFIX = "paper_cfl_k_selection"
CONFIG = ROOT / "code/config" / f"{PREFIX}.json"
OUT = ROOT / "results/tables"
RAW = ROOT / "results/data" / PREFIX
REPORT = ROOT / "report/cfl_k_selection.html"
storage = original.storage
_CFG = None
_LOCK = None
_STOP = None
_THREAD_LIMIT = None


def sha(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def summary(kind):
    return OUT / f"{PREFIX}_{kind}.json"


def job_path(seed, k, restart):
    return OUT / f"{PREFIX}_seed{seed}_k{k:02d}_r{restart}.json"


def eval_path(seed, client):
    return OUT / f"{PREFIX}_seed{seed}_eval_{client}.json"


def selection_path(seed):
    return OUT / f"{PREFIX}_seed{seed}_selection.json"


def journal_path(path):
    return path.with_suffix(".jsonl")


def read(path):
    return storage.read_checkpoint(Path(path))


def write(path, value):
    storage.atomic_json(Path(path), value)


def source_path(seed, stage, key):
    return (
        ROOT
        / f"results/tables/paper_cfl_learned_groups_development_complement_seed{seed}_{stage}_{key}.json"
    )


def fleet(cfg, seed):
    return next(f for f in cfg["simulation"]["fleets"] if f["seed"] == seed)


def settings(cfg):
    return original.base.settings(cfg["simulation"])


def preflight():
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    assert cfg["seeds"] == [2301, 2302, 2303] and cfg["candidate_k"] == list(range(1, 7))
    assert cfg["restart_seeds"] == [1701, 1702, 1703] and cfg["condition"] == "complement"
    for name, value in cfg["source_sha256"].items():
        if sha(ROOT / name) != value:
            raise ValueError(f"Frozen source changed: {name}")
    cfg["simulation"] = json.loads((ROOT / "code/config/paper_cfl_heterogeneity.json").read_text())
    assert cfg["simulation"]["seeds"] == cfg["seeds"]
    for seed in cfg["seeds"]:
        ids = [c["client"] for c in fleet(cfg, seed)["clients"]]
        for key in ["SharedPrior_all"] + [f"LearnedGroups_r{r}" for r in cfg["restart_seeds"]]:
            p = read(source_path(seed, "group", key))
            assert p["status"] == "complete" and p["client_ids"] == ids
        for client in ids:
            p = read(source_path(seed, "local", client))
            assert p["status"] == "complete" and p["data"]["operating_checks_passed"]
            assert p["local"]["optimizer_converged"] and p["prior"]["optimizer_converged"]
    return cfg


def identity():
    files = [
        CONFIG,
        Path(__file__),
        ROOT / ".gitattributes",
        ROOT / "code/src/federated_lpv/fast_relaxation.py",
        ROOT / "code/src/federated_lpv/cluster_count.py",
        ROOT / "code/requirements-k-selection.txt",
    ]
    packages = {}
    for name in ["numpy", "scipy", "scikit-learn", "pandas", "threadpoolctl", "numba", "llvmlite"]:
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return dict(
        files={p.relative_to(ROOT).as_posix(): sha(p) for p in files},
        runtime=dict(
            python=platform.python_version(),
            system=platform.system(),
            machine=platform.machine(),
            packages=packages,
        ),
    )


@contextmanager
def lock(path):
    p = RAW / "locks" / path.name
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a+b") as stream:
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def require_freeze(strict_runtime=True):
    if not summary("freeze").exists():
        raise ValueError("Run smoke and freeze first; commit/push the freeze before run.")
    p = read(summary("freeze"))
    now = identity()
    if p["provenance"]["files"] != now["files"]:
        raise ValueError("Frozen code/protocol changed; existing checkpoints preserved")
    if strict_runtime and p["provenance"]["runtime"] != now["runtime"]:
        raise ValueError("Frozen execution runtime changed; restore the original environment")
    return dict(sha256=sha(summary("freeze")), provenance=p["provenance"])


def freeze(cfg):
    fast.require_compiler()
    with lock(summary("workflow")):
        if summary("freeze").exists():
            return require_freeze()
        smoke = read(summary("smoke"))
        if smoke["provenance"] != identity() or not smoke["passed"]:
            raise ValueError("Repeat smoke with the current code and local execution environment")
        write(
            summary("freeze"),
            dict(
                kind="development_only",
                provenance=identity(),
                source_snapshot_commit=cfg["source_snapshot_commit"],
                source_sha256=cfg["source_sha256"],
                selector=cfg["selector"],
                new_group_jobs=36,
                reused_local_fits=54,
                reused_group_fits=12,
                test_errors_used_for_selection=False,
            ),
        )
    return require_freeze()


def jobs(cfg):
    return [
        (s, k, r)
        for s in cfg["seeds"]
        for k in cfg["candidate_k"]
        for r in ([0] if k == 1 else cfg["restart_seeds"])
    ]


def state_of(payload):
    if "reused_from" in payload:
        source = ROOT / payload["reused_from"]["name"]
        if sha(source) != payload["reused_from"]["sha256"]:
            raise ValueError("Reused model changed")
        return read(source)["state"]
    return payload["state"]


def load_job(path, freeze_sha):
    p = read(path)
    if p["freeze_sha256"] != freeze_sha:
        raise ValueError(f"Checkpoint belongs to another protocol: {path.name}")
    if p.get("status") == "complete" and "reused_from" not in p:
        j = journal_path(path)
        if not j.exists() or hashlib.sha256(j.read_bytes()).hexdigest() != p["journal_sha256"]:
            raise ValueError("Completed client-update journal changed")
    return p


def reuse_job(task, freeze_sha):
    seed, k, restart = task
    path = job_path(*task)
    source = source_path(
        seed, "group", "SharedPrior_all" if k == 1 else f"LearnedGroups_r{restart}"
    )
    if path.exists():
        return load_job(path, freeze_sha)
    p = read(source)
    out = dict(
        seed=seed,
        k=k,
        restart=restart,
        status="complete",
        freeze_sha256=freeze_sha,
        reused_from=dict(name=source.relative_to(ROOT).as_posix(), sha256=sha(source)),
        source_runtime=p["provenance"]["runtime"],
        new_local_optimizations=0,
    )
    write(path, out)
    return out


def prepare_records(cfg):
    """Restore once with the ORIGINAL generator; exact source hashes are mandatory."""
    counts = dict(copied=0, regenerated=0, existing=0)
    for seed in cfg["seeds"]:
        for c in fleet(cfg, seed)["clients"]:
            client = c["client"]
            source = read(source_path(seed, "local", client))
            target = RAW / "records" / str(seed) / f"{client}.npz"
            possible = [
                target,
                ROOT
                / f"results/data/paper_cfl_learned_groups/development/complement/{seed}/{client}_training.npz",
                ROOT / f"results/data/paper_cfl_heterogeneity/{seed}/{client}_training.npz",
            ]
            cached = next((p for p in possible if p.exists()), None)
            if cached:
                with np.load(cached, allow_pickle=False) as data:
                    arrays = dict(data)
                category = "existing" if cached == target else "copied"
            else:
                arrays, _ = original.base.generate(
                    c, seed, "training", c["training_speed"], cfg["simulation"]
                )
                category = "regenerated"
            if storage.trace_hash(arrays) != source["data"]["trace_sha256"]:
                raise ValueError(
                    f"Exact training hash mismatch for {seed}/{client}. Use the original "
                    "Windows environment or copy its saved training NPZs; no approximate replacement is accepted."
                )
            if not target.exists():
                storage.save_arrays(target, arrays)
            counts[category] += 1
    return counts


@lru_cache(maxsize=3)
def endpoints(seed):
    clients = []
    for c in fleet(_CFG, seed)["clients"]:
        p = RAW / "records" / str(seed) / f"{c['client']}.npz"
        with np.load(p, allow_pickle=False) as data:
            record = dict(
                speed=c["training_speed"],
                applied_input=data["steering"],
                measured_yaw=data["measured_yaw"],
            )
            expected = read(source_path(seed, "local", c["client"]))["data"]["trace_sha256"]
            if storage.trace_hash(dict(data)) != expected:
                raise ValueError("Training cache changed")
        clients.append(fast.FastClient([record], c["geometry_m"], settings(_CFG)))
    return clients


def compact_fit(fit):
    keys = [
        "available",
        "optimizer_converged",
        "log_parameters",
        "data_sse",
        "objective",
        "prior_penalty",
        "initial_objective",
        "nfev",
        "optimality",
        "near_bound",
        "status",
        "reason",
    ]
    return {k: fit[k] for k in keys if k in fit}


def append_update(path, event):
    raw = (
        json.dumps(
            dict(payload=event, payload_sha256=storage.digest(event)),
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
        + b"\n"
    )
    with journal_path(path).open("ab") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def snapshot(path, payload):
    raw = journal_path(path).read_bytes()
    payload["journal_bytes"] = len(raw)
    payload["journal_sha256"] = hashlib.sha256(raw).hexdigest()
    write(path, payload)


def recover_pending(path, payload):
    journal = journal_path(path)
    raw = journal.read_bytes()
    offset = payload["journal_bytes"]
    if hashlib.sha256(raw[:offset]).hexdigest() != payload["journal_sha256"]:
        raise ValueError("Applied client-update journal prefix changed")
    if raw and not raw.endswith(b"\n"):
        cut = raw.rfind(b"\n") + 1
        if cut < offset:
            raise ValueError("Committed journal truncated")
        tail = journal.with_suffix(".partial_tail")
        tail.write_bytes(raw[cut:])  # Preserve incomplete, uncommitted crash bytes.
        with journal.open("r+b") as stream:
            stream.truncate(cut)
            stream.flush()
            os.fsync(stream.fileno())
        raw = raw[:cut]
    state = payload["state"]
    assert not state["pending"]
    for line in raw[offset:].splitlines():
        item = json.loads(line)
        event = item["payload"]
        if storage.digest(event) != item["payload_sha256"]:
            raise ValueError("Client-update checksum mismatch")
        if event["job"] != path.stem or event["round"] != state["round"] + 1:
            raise ValueError("Client update belongs to another round or job")
        index = str(event["client_index"])
        if event["client_index"] != len(state["pending"]):
            raise ValueError("Nonsequential client journal")
        state["pending"][index] = event["fit"]
        payload["fit_seconds"] += event["seconds"]
        payload["new_local_optimizations"] += 1


def fitting_job(task):
    seed, k, restart = task
    path = job_path(*task)
    with lock(path):
        if path.exists():
            p = load_job(path, _LOCK["sha256"])
            if p["status"] == "complete":
                return dict(job=path.name, status="already_complete")
        else:
            local = [
                read(source_path(seed, "local", c["client"])) for c in fleet(_CFG, seed)["clients"]
            ]
            state = fl.initialize_personal(
                [p["local"]["log_parameters"] for p in local],
                k,
                restart,
                _CFG["simulation"]["sharing"]["weights"],
            )
            p = dict(
                seed=seed,
                k=k,
                restart=restart,
                status="running",
                freeze_sha256=_LOCK["sha256"],
                state=state,
                fit_seconds=0.0,
                new_local_optimizations=0,
            )
            journal_path(path).touch(exist_ok=False)
            snapshot(path, p)
        recover_pending(path, p)
        if any(not fit["available"] for fit in p["state"]["pending"].values()):
            p["state"]["status"] = "local_update_failed"
            p["status"] = "complete"
            snapshot(path, p)
            return dict(job=path.name, status="local_update_failed")
        sh = _CFG["simulation"]["sharing"]
        clients = endpoints(seed)
        state = p["state"]
        while state["status"] == "running":
            for i, client in enumerate(clients):
                if str(i) in state["pending"]:
                    continue
                if _STOP is not None and _STOP.is_set():
                    return dict(job=path.name, status="paused")
                start = time.perf_counter()
                fit = compact_fit(
                    client.fit(
                        state["log_parameters"][i],
                        state["centers"][state["assignments"][i]],
                        sh["weights"],
                        sh["local_round_max_nfev"],
                    )
                )
                seconds = time.perf_counter() - start
                append_update(
                    path,
                    dict(
                        job=path.stem,
                        round=state["round"] + 1,
                        client_index=i,
                        fit=fit,
                        seconds=seconds,
                    ),
                )
                state["pending"][str(i)] = fit
                p["fit_seconds"] += seconds
                p["new_local_optimizations"] += 1
                if not fit["available"]:
                    state["status"] = "local_update_failed"
                    p["status"] = "complete"
                    snapshot(path, p)
                    return dict(job=path.name, status=state["status"])
            fits = [state["pending"][str(i)] for i in range(len(clients))]
            if not all(f["available"] for f in fits):
                state["status"] = "local_update_failed"
                p["status"] = "complete"
                snapshot(path, p)
                return dict(job=path.name, status=state["status"])
            state = fl.finish_personal_round(
                state,
                [fl.client_round_message(f) for f in fits],
                sh["weights"],
                sh,
                all(f["optimizer_converged"] for f in fits),
            )
            p["state"] = state
            if state["status"] != "running":
                p["status"] = "complete"
            snapshot(path, p)
            print(
                json.dumps(
                    dict(
                        seed=seed,
                        k=k,
                        restart=restart,
                        round=state["round"],
                        status=state["status"],
                        objective=state["history"][-1]["objective"],
                    )
                ),
                flush=True,
            )
        return dict(job=path.name, status=state["status"])


def initialize_worker(cfg, frozen, stop):
    global _CFG, _LOCK, _STOP, _THREAD_LIMIT
    _CFG, _LOCK, _STOP = cfg, frozen, stop
    _THREAD_LIMIT = threadpool_limits(limits=1)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    fast.warmup()


def parallel(function, tasks, cfg, frozen, workers):
    context = multiprocessing.get_context("spawn")
    stop = context.Event()
    fast.warmup()  # Populate the compiled disk cache before spawned workers load it.
    pool = ProcessPoolExecutor(
        max_workers=workers,
        mp_context=context,
        initializer=initialize_worker,
        initargs=(cfg, frozen, stop),
    )
    futures = {pool.submit(function, task): task for task in tasks}
    errors = []
    interrupted = False
    try:
        for future in as_completed(futures):
            try:
                print(json.dumps(future.result()), flush=True)
            except Exception as exc:
                errors.append(dict(task=futures[future], error=repr(exc)))
    except KeyboardInterrupt:
        interrupted = True
        stop.set()
        print(
            "Stopping after current client updates; waiting for workers to save and exit.",
            flush=True,
        )
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    if errors:
        path = summary("failures")
        history = read(path)["history"] if path.exists() else []
        history.append(dict(time_unix=time.time(), errors=errors))
        write(path, dict(history=history, freeze_sha256=frozen["sha256"]))
    return not interrupted and not errors


def status(cfg, frozen):
    counts = dict(
        total=0,
        complete=0,
        running=0,
        missing=0,
        converged=0,
        budget_exhausted=0,
        local_update_failed=0,
        reused=0,
    )
    rows = []
    for task in jobs(cfg):
        path = job_path(*task)
        counts["total"] += 1
        if not path.exists():
            counts["missing"] += 1
            continue
        p = load_job(path, frozen["sha256"])
        state = state_of(p)
        counts[p["status"]] += 1
        if p["status"] == "complete":
            counts[state["status"]] = counts.get(state["status"], 0) + 1
        if "reused_from" in p:
            counts["reused"] += 1
        j = journal_path(path)
        pending = 0
        if j.exists() and p["status"] == "running":
            pending = len(j.read_bytes()[p["journal_bytes"] :].splitlines())
        modified = max(path.stat().st_mtime, j.stat().st_mtime if j.exists() else 0)
        rows.append(
            dict(
                seed=task[0],
                k=task[1],
                restart=task[2],
                status=state["status"],
                completed_round=state["round"],
                pending_client_updates=pending,
                seconds_since_checkpoint=round(max(0.0, time.time() - modified), 1),
            )
        )
    return dict(counts=counts, all_jobs_finished=counts["complete"] == counts["total"], jobs=rows)


def run(cfg, workers):
    frozen = require_freeze()
    with lock(summary("workflow")):
        for task in jobs(cfg):
            if task[1] in cfg["reuse_k"]:
                reuse_job(task, frozen["sha256"])
        todo = [
            task
            for task in jobs(cfg)
            if not job_path(*task).exists()
            or load_job(job_path(*task), frozen["sha256"])["status"] != "complete"
        ]
        if todo:
            print(
                json.dumps(
                    dict(training_cache=prepare_records(cfg), new_or_resumed_jobs=len(todo))
                ),
                flush=True,
            )
            if not parallel(fitting_job, todo, cfg, frozen, workers):
                return False
        receipt = status(cfg, frozen)
        if receipt["all_jobs_finished"]:
            outputs = [
                p
                for task in jobs(cfg)
                for p in [job_path(*task), journal_path(job_path(*task))]
                if p.exists()
            ]
            write(
                summary("execution"),
                dict(
                    status="all_attempts_finished",
                    freeze_sha256=frozen["sha256"],
                    numerical_status=receipt["counts"],
                    source_sha256={p.name: sha(p) for p in outputs},
                ),
            )
        print(json.dumps(receipt["counts"], indent=2))
        return receipt["all_jobs_finished"]


def require_execution(frozen):
    p = read(summary("execution"))
    if p["freeze_sha256"] != frozen["sha256"]:
        raise ValueError("Execution freeze changed")
    for name, value in p["source_sha256"].items():
        if sha(OUT / name) != value:
            raise ValueError(f"Execution checkpoint changed: {name}")
    return p


def candidate(task, frozen):
    p = load_job(job_path(*task), frozen["sha256"])
    state = state_of(p)
    last = state["history"][-1] if state["history"] else None
    return dict(
        k=task[1],
        restart=task[2],
        key=job_path(*task).name,
        status=state["status"],
        objective=None if last is None else float(last["objective"]),
        data_sse=None if last is None else float(last["data_sse"]),
        penalty=None if last is None else float(last["penalty"]),
        active_groups=len(set(state["assignments"])),
    )


def select(cfg):
    frozen = require_freeze(False)
    with lock(summary("workflow")):
        require_execution(frozen)
        if summary("selection_lock").exists():
            return require_selection(frozen)
        decisions = {}
        for seed in cfg["seeds"]:
            candidates = [candidate(task, frozen) for task in jobs(cfg) if task[0] == seed]
            chosen = select_candidates(candidates, cfg["restart_seeds"], cfg["selector"])
            p = dict(
                seed=seed,
                freeze_sha256=frozen["sha256"],
                candidates=candidates,
                **chosen,
                uses_labels=False,
                uses_test_errors=False,
                selection_policy="development_endpoint_chord_elbow_at_most_k",
            )
            write(selection_path(seed), p)
            decisions[seed] = chosen["selection"]
        write(
            summary("selection_lock"),
            dict(
                freeze_sha256=frozen["sha256"],
                execution_sha256=sha(summary("execution")),
                source_sha256={
                    selection_path(s).name: sha(selection_path(s)) for s in cfg["seeds"]
                },
                all_k_choices_made_before_evaluation=True,
                decisions=decisions,
            ),
        )
    return require_selection(frozen)


def require_selection(frozen):
    require_execution(frozen)
    p = read(summary("selection_lock"))
    if p["freeze_sha256"] != frozen["sha256"] or p["execution_sha256"] != sha(summary("execution")):
        raise ValueError("Selection parent changed")
    for name, value in p["source_sha256"].items():
        if sha(OUT / name) != value:
            raise ValueError("Training-only selection changed")
    return p


def selected_models(cfg, frozen, seed):
    decision = read(selection_path(seed))
    models = {}
    for k_text, choice in decision["best_by_k"].items():
        k = int(k_text)
        p = load_job(OUT / choice["key"], frozen["sha256"])
        state = state_of(p)
        assert state["status"] == "converged"
        models[k] = state
    if 3 in models:
        old = read(source_path(seed, "selection", "LearnedGroups"))
        assert old["choice"]["selected"] == "LearnedGroups_r" + str(
            decision["best_by_k"]["3"]["restart"]
        )
    return decision, models


def make_case(c, v, probe, cfg, models, index, auto_k, base_case):
    """One batched forecast; K=1/K=3 and all old baseline metrics are reused."""
    sim = cfg["simulation"]
    t, u = storage.steering(sim, probe)
    new_k = [k for k in sorted(models) if k not in [1, 3]]
    pars = [c["physical_parameters"]] + [np.exp(models[k]["log_parameters"][index]) for k in new_k]
    states = fast.predict(
        pars, [u], [v], c["geometry_m"], sim["sample_time"], sim["integration_max_step"]
    )[:, 0]
    truth = states[0]
    arrays = dict(time=t, steering=u, truth=truth)
    metrics = dict(
        beta_peak_deg=float(np.rad2deg(np.max(abs(truth[:, 0])))),
        ay_peak_mps2=float(np.max(abs(truth[:, 2] + truth[:, 3]))),
        steering_rate_peak_deg_s=float(np.rad2deg(np.max(abs(np.diff(np.r_[0, u, 0])))))
        / sim["sample_time"],
    )
    for key in metrics:
        np.testing.assert_allclose(
            metrics[key], base_case["plant_metrics"][key], rtol=1e-9, atol=1e-10
        )
    operating_ok = all(metrics[key] <= bound for key, bound in sim["operating_bounds"].items())
    if not operating_ok:
        raise ValueError("Forecast operating bound failed; no case is discarded")
    errors = {}
    for k in sorted(models):
        if k in [1, 3]:
            old = base_case["methods"]["SharedPrior" if k == 1 else "LearnedGroups"]
            errors[k] = dict(
                yaw_rmse_deg_s=old["yaw_rmse_deg_s"], beta_rmse_deg=old["beta_rmse_deg"]
            )
        else:
            prediction = states[1 + new_k.index(k)]
            arrays[f"predicted_k{k}"] = prediction
            errors[k] = dict(
                yaw_rmse_deg_s=float(
                    np.rad2deg(np.sqrt(np.mean((prediction[:, 1] - truth[:, 1]) ** 2)))
                ),
                beta_rmse_deg=float(
                    np.rad2deg(np.sqrt(np.mean((prediction[:, 0] - truth[:, 0]) ** 2)))
                ),
            )
    rows = {}
    for name in ["LocalOE", "NominalPrior", "SharedPrior", "MixedGroups", "OracleFamily"]:
        old = base_case["methods"][name]
        rows[name] = dict(
            yaw_rmse_deg_s=old["yaw_rmse_deg_s"],
            beta_rmse_deg=old["beta_rmse_deg"],
            source_method=name,
            optimizer_status=old["optimizer_status"],
        )
    raw_guard = {}
    for k, state in models.items():
        group = state["assignments"][index]
        members = fleet(cfg, c["_seed"])["clients"]
        speeds = [m["training_speed"] for m, g in zip(members, state["assignments"]) if g == group]
        route = prediction_source(v, speeds)
        guard = errors[k] if route["source_method"] == "LearnedGroups" else rows["SharedPrior"]
        rows[f"K{k}Raw"] = dict(errors[k], source_method=f"K{k}", optimizer_status="converged")
        rows[f"K{k}Guard"] = dict(
            yaw_rmse_deg_s=guard["yaw_rmse_deg_s"],
            beta_rmse_deg=guard["beta_rmse_deg"],
            source_method=route["source_method"],
            optimizer_status="converged",
            support_min_mps=route["support_min_mps"],
            support_max_mps=route["support_max_mps"],
        )
        raw_guard[k] = (rows[f"K{k}Raw"], rows[f"K{k}Guard"])
    if auto_k is not None:
        rows["AutoKRaw"], rows["AutoKGuard"] = copy.deepcopy(raw_guard[auto_k])
    return dict(
        speed=v,
        probe=probe,
        methods=rows,
        operating_checks_passed=operating_ok,
        plant_metrics=metrics,
        trace_sha256=storage.trace_hash(arrays),
    ), arrays


def evaluation_job(task):
    seed, client = task
    path = eval_path(seed, client)
    with lock(path):
        decision, models = selected_models(_CFG, _LOCK, seed)
        selection_sha = sha(summary("selection_lock"))
        c = dict(next(c for c in fleet(_CFG, seed)["clients"] if c["client"] == client), _seed=seed)
        index = [x["client"] for x in fleet(_CFG, seed)["clients"]].index(client)
        auto_k = decision["selection"].get("selected_k")
        expected = {
            f"v{v}_{p}"
            for v in _CFG["simulation"]["fleet_training_speeds"]
            if v != c["training_speed"]
            for p in ["slow", "broadband"]
        }
        if path.exists():
            p = read(path)
            if p["freeze_sha256"] != _LOCK["sha256"] or p["selection_sha256"] != selection_sha:
                raise ValueError("Evaluation parents changed")
        else:
            p = dict(
                seed=seed,
                client=client,
                family=c["family"],
                training_speed=c["training_speed"],
                freeze_sha256=_LOCK["sha256"],
                selection_sha256=selection_sha,
                status="running",
                cases={},
            )
        if not set(p["cases"]).issubset(expected):
            raise ValueError("Unexpected primary evaluation case")
        if p["status"] == "complete":
            assert set(p["cases"]) == expected
            return dict(seed=seed, client=client, status="already_complete")
        baseline = read(source_path(seed, "eval", client))
        for key in sorted(expected):
            if key in p["cases"]:
                continue
            if _STOP is not None and _STOP.is_set():
                return dict(seed=seed, client=client, status="paused")
            base_case = baseline["cases"][key]
            result, arrays = make_case(
                c, base_case["speed"], base_case["probe"], _CFG, models, index, auto_k, base_case
            )
            storage.save_arrays(RAW / "predictions" / str(seed) / f"{client}_{key}.npz", arrays)
            p["cases"][key] = result
            write(path, p)
        p["status"] = "complete"
        write(path, p)
    return dict(seed=seed, client=client, status="evaluated")


def evaluate(cfg, workers):
    frozen = require_freeze()
    with lock(summary("workflow")):
        require_selection(frozen)
        tasks = [(s, c["client"]) for s in cfg["seeds"] for c in fleet(cfg, s)["clients"]]
        todo = []
        for task in tasks:
            p = eval_path(*task)
            if not p.exists() or read(p)["status"] != "complete":
                todo.append(task)
        if todo and not parallel(evaluation_job, todo, cfg, frozen, workers):
            return False
        for task in tasks:
            p = read(eval_path(*task))
            if p["freeze_sha256"] != frozen["sha256"] or p["selection_sha256"] != sha(
                summary("selection_lock")
            ):
                raise ValueError("Evaluation checkpoint parents changed")
            assert p["status"] == "complete" and len(p["cases"]) == 4
        write(
            summary("evaluation"),
            dict(
                status="complete",
                freeze_sha256=frozen["sha256"],
                selection_sha256=sha(summary("selection_lock")),
                source_sha256={eval_path(*task).name: sha(eval_path(*task)) for task in tasks},
                fitted_models_not_changed=True,
            ),
        )
    return True


def restore_evaluation(cfg):
    frozen = require_freeze()
    require_selection(frozen)
    restored = 0
    for seed in cfg["seeds"]:
        decision, models = selected_models(cfg, frozen, seed)
        for index, c0 in enumerate(fleet(cfg, seed)["clients"]):
            path = eval_path(seed, c0["client"])
            if not path.exists():
                continue
            p = read(path)
            c = dict(c0, _seed=seed)
            if p["freeze_sha256"] != frozen["sha256"] or p["selection_sha256"] != sha(
                summary("selection_lock")
            ):
                raise ValueError("Evaluation parents changed")
            baseline = read(source_path(seed, "eval", c["client"]))
            for key, saved in p["cases"].items():
                target = RAW / "predictions" / str(seed) / f"{c['client']}_{key}.npz"
                if target.exists():
                    with np.load(target, allow_pickle=False) as data:
                        arrays = dict(data)
                else:
                    _, arrays = make_case(
                        c,
                        saved["speed"],
                        saved["probe"],
                        cfg,
                        models,
                        index,
                        decision["selection"].get("selected_k"),
                        baseline["cases"][key],
                    )
                if storage.trace_hash(arrays) != saved["trace_sha256"]:
                    raise ValueError(
                        "Exact reconstruction hash mismatch; use the original evaluation environment"
                    )
                if not target.exists():
                    storage.save_arrays(target, arrays)
                restored += 1
    return dict(evaluation_arrays_verified=restored, checkpoints_modified=False)


def atomic_csv(path, frame):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
    ) as f:
        frame.to_csv(f, index=False)
        f.flush()
        os.fsync(f.fileno())
        temp = Path(f.name)
    storage.replace_pending(temp, path)


def analyze(cfg):
    """Scalar analysis only; never initialize a numerical client or simulate."""
    frozen = require_freeze(False)
    require_selection(frozen)
    execution = read(summary("evaluation"))
    if execution["freeze_sha256"] != frozen["sha256"] or execution["selection_sha256"] != sha(
        summary("selection_lock")
    ):
        raise ValueError("Evaluation manifest parent changed")
    rows = []
    for name, value in execution["source_sha256"].items():
        path = OUT / name
        if sha(path) != value:
            raise ValueError("Evaluation metrics changed")
        p = read(path)
        for case in p["cases"].values():
            for method, m in case["methods"].items():
                rows.append(
                    dict(
                        seed=p["seed"],
                        client=p["client"],
                        family=p["family"],
                        training_speed=p["training_speed"],
                        speed=case["speed"],
                        probe=case["probe"],
                        method=method,
                        **m,
                    )
                )
    cases = pd.DataFrame(rows)
    vehicles = (
        cases.groupby(["seed", "client", "family", "training_speed", "method"])
        .yaw_rmse_deg_s.mean()
        .reset_index()
    )
    fleets = vehicles.groupby(["seed", "method"]).yaw_rmse_deg_s.mean().reset_index()
    methods = (
        ["LocalOE", "NominalPrior", "SharedPrior", "MixedGroups", "OracleFamily"]
        + [f"K{k}{suffix}" for k in range(1, 7) for suffix in ["Raw", "Guard"]]
        + ["AutoKRaw", "AutoKGuard"]
    )
    result = []
    for method in methods:
        c = cases[cases.method == method]
        v = vehicles[vehicles.method == method]
        f = fleets[fleets.method == method]
        complete = len(c) == 216 and len(v) == 54 and len(f) == 3
        result.append(
            dict(
                method=method,
                cases=len(c),
                vehicles=len(v),
                fleets=len(f),
                complete=complete,
                mean_yaw_rmse_deg_s=float(f.yaw_rmse_deg_s.mean()) if complete else None,
            )
        )
    comparisons = []
    pivot = fleets.pivot(index="seed", columns="method", values="yaw_rmse_deg_s")
    if "AutoKGuard" in pivot and pivot.AutoKGuard.notna().all() and len(pivot) == 3:
        for baseline in ["SharedPrior", "NominalPrior", "K3Guard", "K3Raw"]:
            if baseline not in pivot or pivot[baseline].isna().any():
                continue
            comparisons.append(
                dict(
                    baseline=baseline,
                    gain_percent=float(
                        100 * (1 - pivot.AutoKGuard.mean() / pivot[baseline].mean())
                    ),
                    fleet_wins=int((pivot.AutoKGuard < pivot[baseline]).sum()),
                    absolute_reduction_deg_s=float((pivot[baseline] - pivot.AutoKGuard).mean()),
                )
            )
    choices = []
    curves = []
    attempts = []
    groups = []
    from sklearn.metrics import adjusted_rand_score

    for seed in cfg["seeds"]:
        decision = read(selection_path(seed))
        chosen = decision["selection"]
        choices.append(
            dict(
                seed=seed,
                **{
                    k: chosen.get(k)
                    for k in [
                        "status",
                        "selected_cap",
                        "selected_k",
                        "active_groups",
                        "reason",
                        "relative_total_training_reduction",
                        "maximum_chord_gap",
                    ]
                },
                restart_choices_agree=decision["restart_choices_agree"],
            )
        )
        for k in range(1, 7):
            c = decision["best_by_k"].get(str(k))
            curves.append(
                dict(
                    seed=seed,
                    k=k,
                    objective=None if c is None else c["objective"],
                    envelope=None
                    if chosen["status"] != "selected"
                    else chosen["feasible_envelope"][k - 1],
                )
            )
        for task in [t for t in jobs(cfg) if t[0] == seed]:
            c = candidate(task, frozen)
            p = load_job(job_path(*task), frozen["sha256"])
            attempts.append(
                dict(
                    seed=seed,
                    **c,
                    reused="reused_from" in p,
                    new_local_optimizations=p.get("new_local_optimizations", 0),
                    fit_seconds=p.get("fit_seconds", 0),
                )
            )
        _, models = selected_models(cfg, frozen, seed)
        members = fleet(cfg, seed)["clients"]
        for k, state in models.items():
            labels = state["assignments"]
            for g in sorted(set(labels)):
                selected = [m for m, label in zip(members, labels) if label == g]
                speeds = sorted({m["training_speed"] for m in selected})
                groups.append(
                    dict(
                        seed=seed,
                        k=k,
                        group=g,
                        members=len(selected),
                        training_speeds=",".join(map(str, speeds)),
                        support_min=min(speeds),
                        support_max=max(speeds),
                        family_ari=adjusted_rand_score([m["family"] for m in members], labels),
                        training_speed_ari=adjusted_rand_score(
                            [m["training_speed"] for m in members], labels
                        ),
                    )
                )
    tables = dict(
        cases=cases,
        vehicles=vehicles,
        fleets=fleets,
        summary=pd.DataFrame(result),
        comparisons=pd.DataFrame(comparisons),
        selection=pd.DataFrame(choices),
        curves=pd.DataFrame(curves),
        attempts=pd.DataFrame(attempts),
        groups=pd.DataFrame(groups),
    )
    outputs = []
    for name, frame in tables.items():
        path = OUT / f"{PREFIX}_{name}.csv"
        atomic_csv(path, frame)
        outputs.append(path)
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(report(cfg, tables), encoding="utf-8", newline="\n")
    outputs.append(REPORT)
    complete = next(r["complete"] for r in result if r["method"] == "AutoKGuard")
    controls = {c["baseline"]: c for c in comparisons}
    screen = complete and all(
        b in controls and controls[b]["gain_percent"] >= 5 and controls[b]["fleet_wins"] >= 2
        for b in ["SharedPrior", "NominalPrior"]
    )
    write(
        summary("analysis"),
        dict(
            status="development_analysis",
            freeze_sha256=frozen["sha256"],
            evaluation_sha256=sha(summary("evaluation")),
            analysis_runtime=identity()["runtime"],
            auto_k_complete=complete,
            descriptive_development_screen_passed=bool(screen),
            independent_confirmation=False,
            comparisons=comparisons,
            selection=choices,
            new_optimizer_calls=0,
            new_simulations=0,
            output_sha256={p.relative_to(ROOT).as_posix(): sha(p) for p in outputs},
        ),
    )
    return dict(
        auto_k_complete=complete,
        development_screen_passed=bool(screen),
        comparisons=comparisons,
        report=str(REPORT),
    )


def report(cfg, tables):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figs = []
    for kind in ["training", "prediction"]:
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
        for ax, seed in zip(axes, cfg["seeds"]):
            if kind == "training":
                g = tables["curves"][tables["curves"].seed == seed]
                ax.plot(g.k, g.objective, "o--", label="Raw best converged J")
                ax.plot(g.k, g.envelope, "s-", label="Feasible at-most-K envelope")
                ax.set_ylabel("Penalized training objective")
            else:
                g = tables["fleets"][tables["fleets"].seed == seed].set_index("method")
                for suffix, style in [("Raw", "o--"), ("Guard", "s-")]:
                    ax.plot(
                        range(1, 7),
                        [
                            g.loc[f"K{k}{suffix}", "yaw_rmse_deg_s"]
                            if f"K{k}{suffix}" in g.index
                            else np.nan
                            for k in range(1, 7)
                        ],
                        style,
                        label=suffix,
                    )
                ax.set_ylabel("Mean primary yaw RMSE [deg/s]")
            ax.set(title=f"Fleet {seed}", xlabel="Candidate K", xticks=range(1, 7))
            ax.grid(alpha=0.2)
        axes[-1].legend(fontsize=8)
        fig.tight_layout()
        buf = io.StringIO()
        fig.savefig(buf, format="svg", metadata={"Date": None})
        plt.close(fig)
        s = buf.getvalue()
        s = s[s.index("<svg") :]
        for identifier in re_ids(s):
            s = (
                s.replace(f'id="{identifier}"', f'id="{kind}_{identifier}"')
                .replace(f"url(#{identifier})", f"url(#{kind}_{identifier})")
                .replace(f'href="#{identifier}"', f'href="#{kind}_{identifier}"')
            )
        figs.append(s)

    def table(frame):
        return (
            '<div class="scroll">'
            + frame.to_html(index=False, border=0, float_format=lambda x: f"{x:.6g}")
            + "</div>"
        )

    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Development K-selection study</title><style>body{{font:16px/1.6 system-ui;color:#183240;background:#eef3f6;margin:0}}main{{max-width:1180px;margin:auto;padding:28px}}section{{padding:25px;background:white;margin:20px 0;border-radius:10px}}svg{{width:100%;height:auto}}.scroll{{overflow:auto}}table{{border-collapse:collapse;font-size:13px;width:100%}}td,th{{padding:8px;text-align:left;border-bottom:1px solid #d5e0e6}}.note{{border-left:4px solid #b45309;padding:12px;background:#fcf5e9}}</style><main><h1>Choosing the number of learned physical-model priors</h1><p>Development fleets 2301–2303. K=1 is unclustered personalized FL. This study reuses opened cohorts; it is not fresh confirmation.</p><section><h2>Training-only selection</h2><p>For each K, select the lowest converged penalized training objective. A smaller-K solution remains feasible with unused extra centers; the running minimum is an actual retained model, not an interpolated loss. Normalize this at-most-K envelope and choose its largest distance below the endpoint chord. Fall back to K=1 if total training reduction is below 0.5% or normalized chord gap is below 0.10. A missing converged candidate at any K leaves automatic selection unavailable.</p>{table(tables["selection"])}{figs[0]}<p>Leave-one-restart-out choices in the selection JSON measure restart sensitivity only. They are not bootstrap uncertainty or data-resampling stability. Family labels, speed-label agreement and forecast errors do not enter this selector.</p></section><section><h2>Independent forecast scoring after selection</h2><p>Each vehicle supplies one 12-second yaw record; primary testing averages two new probes at its two locally unseen anchor speeds. All K choices are locked before these forecasts. Raw and speed-guarded predictions are both retained. K=1/K=3 and old baseline metrics are attributed copies; new models use the numerically verified compiled RK4 map.</p>{figs[1]}{table(tables["summary"])}{table(tables["comparisons"])}<p class="note">Incomplete method rows have no pooled mean. Three reused fleets provide descriptive development evidence, not an independent performance confirmation. No test error is fed back to choose K or repair an optimizer outcome.</p></section><section><h2>Numerical cost and group diagnostics</h2>{table(tables["attempts"])}{table(tables["groups"])}<p>Convergence failures, unbalanced groups, reduced speed support and post-hoc family/speed ARI remain visible. Different worker counts do not change the locked protocol. Optimizer settings and the model are unchanged apart from compiled arithmetic validated to tight prediction/Jacobian tolerances. Detailed case, vehicle and fleet CSVs accompany this report.</p></section></main></html>"""


def re_ids(svg):
    import re

    return re.findall(r'\bid="([^"]+)"', svg)


def smoke_worker(spec):
    fast.warmup()
    with threadpool_limits(limits=1):
        client = fast.FastClient([spec["record"]], spec["geometry"], spec["settings"])
        result = client.fit(np.log(spec["start"]), np.log(spec["start"]), spec["weights"], 50)
    return dict(
        available=result["available"], converged=result["optimizer_converged"], nfev=result["nfev"]
    )


def smoke(cfg):
    fast.require_compiler()
    start = time.perf_counter()
    fast.warmup()
    warm_seconds = time.perf_counter() - start
    sim = cfg["simulation"]
    p = np.asarray(sim["nominal_parameters"])
    geom = [1.2, 1.4]
    cfgfit = settings(cfg)
    t, u = storage.steering(sim, "training")
    max_y = 0.0
    max_j = 0.0
    for v in [13.0, 21.0, 29.0]:
        short = u[:30][None, :]
        y, j = fl.response_jacobian(np.log(p), p, list(range(6)), short, [v], geom, cfgfit)
        a, b = fast.yaw_jacobian(np.log(p), short, [v], geom, cfgfit)
        np.testing.assert_allclose(a, y, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(b, j, rtol=1e-8, atol=1e-10)
        max_y = max(max_y, float(np.max(abs(a - y))))
        max_j = max(max_j, float(np.max(abs(b - j))))
    tick = time.perf_counter()
    ref, jref = fl.response_jacobian(np.log(p), p, list(range(6)), [u], [21.0], geom, cfgfit)
    reference_seconds = time.perf_counter() - tick
    tick = time.perf_counter()
    compiled, jcompiled = fast.yaw_jacobian(np.log(p), [u], [21.0], geom, cfgfit)
    compiled_seconds = time.perf_counter() - tick
    np.testing.assert_allclose(compiled, ref, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(jcompiled, jref, rtol=1e-8, atol=1e-10)
    clean = fast.predict(
        p, [u[:40]], [21.0], geom, sim["sample_time"], sim["integration_max_step"]
    )[0, 0, :, 1]
    rng = np.random.default_rng(cfg["smoke_seed"])
    measured = clean + rng.normal(0, np.deg2rad(sim["yaw_noise_std_deg_s"]), len(clean))
    spec = dict(
        record=dict(speed=21.0, applied_input=u[:40], measured_yaw=measured),
        geometry=geom,
        settings=cfgfit,
        start=p.tolist(),
        weights=sim["sharing"]["weights"],
    )
    with ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        fit = pool.submit(smoke_worker, spec).result()
    if not fit["available"] or not fit["converged"]:
        raise ValueError("Spawned numerical fit smoke failed")
    result = dict(
        passed=True,
        smoke_seed=cfg["smoke_seed"],
        provenance=identity(),
        scope="numerical_kernel_and_spawned_fit_only",
        max_short_yaw_difference=max_y,
        max_short_jacobian_difference=max_j,
        max_full_yaw_difference=float(np.max(abs(compiled - ref))),
        max_full_jacobian_difference=float(np.max(abs(jcompiled - jref))),
        warmup_seconds=warm_seconds,
        reference_full_record_seconds=reference_seconds,
        compiled_full_record_seconds=compiled_seconds,
        kernel_speedup=reference_seconds / compiled_seconds,
        spawned_fit=fit,
        scientific_group_fits=0,
    )
    write(summary("smoke"), result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=[
            "preflight",
            "smoke",
            "freeze",
            "run",
            "status",
            "select",
            "evaluate",
            "analyze",
            "restore",
        ],
    )
    parser.add_argument("--workers", type=int, default=min(8, max(1, (os.cpu_count() or 2) - 1)))
    parser.add_argument("--kind", choices=["training", "evaluation", "all"], default="all")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    cfg = preflight()
    if args.command == "preflight":
        print(
            json.dumps(
                dict(
                    source_files_verified=len(cfg["source_sha256"]),
                    new_group_jobs=36,
                    reused_local_fits=54,
                    reused_group_fits=12,
                    candidate_k=cfg["candidate_k"],
                    backend=cfg["backend"],
                    independent_confirmation=False,
                ),
                indent=2,
            )
        )
        return
    if args.command == "smoke":
        result = smoke(cfg)
    elif args.command == "freeze":
        result = freeze(cfg)
    elif args.command == "run":
        result = dict(finished=run(cfg, args.workers))
    elif args.command == "status":
        result = (
            status(cfg, require_freeze(False))
            if summary("freeze").exists()
            else dict(status="not_frozen")
        )
    elif args.command == "select":
        result = select(cfg)
    elif args.command == "evaluate":
        result = dict(finished=evaluate(cfg, args.workers))
    elif args.command == "analyze":
        result = analyze(cfg)
    else:
        require_freeze()
        result = {}
        with lock(summary("workflow")):
            if args.kind in ["training", "all"]:
                result["training"] = prepare_records(cfg)
            if args.kind in ["evaluation", "all"]:
                result["evaluation"] = restore_evaluation(cfg)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
