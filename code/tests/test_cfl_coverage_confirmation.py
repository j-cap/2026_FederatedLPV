"""Fresh seed isolation, irreversible evaluation boundary and frozen routing."""
import copy
from concurrent.futures import Future
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'code/src'),str(ROOT/'code/experiments')]
import paper_cfl_coverage_confirmation as run
import analyze_cfl_coverage_confirmation as analysis


@pytest.fixture(scope='module')
def cfg():
    return run.preflight()


def test_fresh_populations_and_frozen_method(cfg):
    previous=run.engine.preflight()
    assert len(run.expected_checkpoints(cfg))==840
    assert len(set(cfg['confirmation_seeds']))==10
    assert set(cfg['confirmation_seeds']).isdisjoint(previous['confirmation_seeds']+previous['simulation']['seeds'])
    assert cfg['learned']==previous['learned'] and cfg['screen']==previous['screen']
    for key in ['fit','sharing','inputs','sample_time','integration_max_step','population','nominal_parameters','starts']:
        assert cfg['simulation'][key]==previous['simulation'][key]
    assert cfg['smoke_seed'] not in cfg['confirmation_seeds']
    assert cfg['rule']==run.routing.preflight()['rule']


def test_scope_restores_original_modules_on_exception():
    e=run.engine
    before=(e.PREFIX,e.OUT,e.RAW,e.identity,e.original.OUT,e.original.RAW)
    with pytest.raises(RuntimeError):
        with run.engine_scope():
            assert e.PREFIX==run.PREFIX
            raise RuntimeError('test interruption')
    assert (e.PREFIX,e.OUT,e.RAW,e.identity,e.original.OUT,e.original.RAW)==before


class ImmediateExecutor:
    """Exercise the orchestrator in one process with deterministic fit stubs."""
    def __init__(self,**kwargs):
        pass
    def __enter__(self):
        return self
    def __exit__(self,*args):
        pass
    def submit(self,fn,*args):
        future=Future()
        try:
            future.set_result(fn(*args))
        except Exception as error:
            future.set_exception(error)
        return future


@pytest.fixture
def tiny(cfg,tmp_path,monkeypatch):
    config=copy.deepcopy(cfg)
    fleet=run.engine.original.population.generate_fleet(cfg['smoke_seed'],config['simulation']['population'],[13,21,29])
    config['confirmation_fleets']=[fleet];config['confirmation_seeds']=[fleet['seed']]
    config['simulation'].update(duration_s=.12,taper_s=.03)
    config['simulation']['sharing']['personal_max_rounds']=3
    config['screen']['confirmation_min_fleets_improved']=1
    provenance=run.identity()
    monkeypatch.setattr(run,'ROOT',tmp_path)
    monkeypatch.setattr(run,'OUT',tmp_path/'tables')
    monkeypatch.setattr(run,'RAW',tmp_path/'raw')
    monkeypatch.setattr(run,'REPORT',tmp_path/'confirmation.html')
    monkeypatch.setattr(run,'identity',lambda:provenance)
    monkeypatch.setattr(run,'ProcessPoolExecutor',ImmediateExecutor)
    calls=[]
    def fit(self,start,center=None,weights=None,max_nfev=None):
        calls.append(max_nfev)
        q=np.log(config['simulation']['nominal_parameters'])+self.geometry[0]*np.array([.002,-.001,.001,0,0,0])
        eta=q if center is None else np.asarray(center)
        w=np.zeros(6) if weights is None else np.asarray(weights)
        penalty=float(np.sum((w*(q-eta))**2))
        return dict(available=True,optimizer_converged=True,log_parameters=q.tolist(),parameters=np.exp(q).tolist(),
            objective=1.+penalty,data_sse=1.,prior_penalty=penalty,initial_objective=1.+penalty,
            nfev=1,optimality=0.,near_bound=[False]*6)
    monkeypatch.setattr(run.engine.fl.Client,'fit',fit)
    return config,provenance,calls


def test_run_requires_freeze_and_rejects_runtime_change(tiny,monkeypatch):
    config,provenance,_=tiny
    with pytest.raises(ValueError,match='freeze'):
        run.run(config,1)
    run.freeze(config)
    changed=copy.deepcopy(provenance)
    changed['runtime']['python_full']='different'
    monkeypatch.setattr(run,'identity',lambda:changed)
    with pytest.raises(ValueError,match='runtime'):
        run.run(config,1)
    assert not list(run.OUT.glob(f'{run.PREFIX}_confirmation_*_seed*.json'))


def test_freeze_rejects_preexisting_fresh_results(tiny):
    config,_,_=tiny
    run.OUT.mkdir(parents=True)
    run.checkpoint('complement',92501,'local','vehicle_00').write_text('{}')
    with pytest.raises(ValueError,match='before freeze'):
        run.freeze(config)


def test_failures_are_archived_without_inventing_completed_results(tiny,monkeypatch):
    config,_,calls=tiny
    run.freeze(config)
    def fail(*args):
        raise RuntimeError('planned interruption')
    monkeypatch.setattr(run,'execute',fail)
    for _ in range(2):
        with pytest.raises(RuntimeError,match='planned interruption'):
            run.run(config,1)
    saved=run.storage.read_checkpoint(run.summary('failures'))
    assert len(saved['events'])==2 and saved['status']=='execution_failed'
    assert not run.summary('execution').exists() and not calls


def test_complete_workflow_reuse_restore_and_scalar_analysis(tiny,monkeypatch):
    config,provenance,calls=tiny
    evaluation=run.engine.eval_job
    observed=[]
    def require_all_routes(*args,**kwargs):
        lock=run.storage.read_checkpoint(run.summary('evaluation_freeze'))
        assert len(lock['source_sha256'])==60
        assert all(run.checkpoint(c,92501,'routing','CoverageGuard').exists() for c in config['conditions'])
        observed.append(1)
        return evaluation(*args,**kwargs)
    monkeypatch.setattr(run.engine,'eval_job',require_all_routes)
    run.freeze(config);run.run(config,1)
    assert len(observed)==24
    assert calls.count(None)==30*5,'The six matched targets must reuse all local/nominal optimizer starts'
    execution=run.storage.read_checkpoint(run.summary('execution'))
    assert execution['job_checkpoints']==84
    before=len(calls)
    run.run(config,1)
    assert len(calls)==before
    # Regenerate two missing ignored arrays from their committed-style inputs.
    client=config['confirmation_fleets'][0]['clients'][0]['client']
    raw=run.RAW/'confirmation'/'complement'/'92501'
    (raw/f'{client}_training.npz').unlink()
    (raw/f'{client}_v21_slow.npz').unlink()
    hashes={p:run.file_hash(p) for p in run.OUT.glob('*.json')}
    with run.engine_scope():
        run.engine.restore(config,run.PHASE)
    assert all(run.file_hash(p)==sha for p,sha in hashes.items())
    assert len(calls)==before
    # Analysis may use another platform, but cannot fit or simulate anything.
    scalar=copy.deepcopy(provenance);scalar['runtime']['system']='scalar_audit_platform'
    def forbidden(*args,**kwargs):
        raise AssertionError('Scalar analysis must not fit or simulate')
    with monkeypatch.context() as context:
        context.setattr(run,'identity',lambda:scalar)
        context.setattr(run.engine.fl.Client,'fit',forbidden)
        context.setattr(run.engine,'evaluate',forbidden)
        analysis.analyze(config,run)
    result=run.storage.read_checkpoint(run.summary('analysis'))
    assert result['primary_vehicles']==18 and result['test_records']==336
    assert result['analysis_runtime']==scalar['runtime']
    assert result['provenance']==execution['provenance']
    assert run.REPORT.exists() and run.summary('audit').exists()
    source=run.checkpoint('complement',92501,'local',client)
    modified=run.storage.read_checkpoint(source);modified['tampered']=True
    run.storage.atomic_json(source,modified)
    with pytest.raises(ValueError,match='changed'):
        analysis.analyze(config,run)


def synthetic_decision(cfg,unguarded_same13=.9,primary_ok=True,oracle_ok=True):
    fleet=pd.DataFrame({m:[1.]*10 for m in run.METHODS},index=range(2501,2511))
    fleet['CoverageGuard']=.8;fleet['LearnedGroups']=.79;fleet['OracleFamily']=.7
    pair=pd.DataFrame([dict(seed=s,method=m,complement=.8,same13=unguarded_same13 if m=='LearnedGroups' else 1.)
                       for s in fleet.index for m in run.METHODS])
    quality=dict(primary_operational=primary_ok,paired_operational=True,primary_oracle_reference=oracle_ok,all_oracle_references=oracle_ok)
    return analysis.decision(fleet,pair,quality,cfg,run)


def test_coverage_cannot_pass_by_only_worsening_the_same_speed_comparator(cfg):
    result=synthetic_decision(cfg,unguarded_same13=.7)
    assert result['primary_confirmed']
    assert result['coverage_comparisons']['guarded_same13']['gain_percent']>0
    assert result['coverage_comparisons']['unguarded_same13']['gain_percent']<0
    assert not result['complementary_coverage_confirmed']


def test_sharing_confirmation_does_not_imply_incremental_safeguard_benefit(cfg):
    result=synthetic_decision(cfg)
    assert result['primary_confirmed'] and result['complementary_coverage_confirmed']
    assert not result['incremental_guard_improvement_confirmed']


def test_oracle_quality_is_reported_separately_from_operational_quality(cfg):
    result=synthetic_decision(cfg,oracle_ok=False)
    assert result['primary_confirmed'] and result['oracle_gain_fraction_retained'] is None
    result=synthetic_decision(cfg,primary_ok=False)
    assert not result['primary_confirmed']


def test_replay_preserves_failed_source_and_exact_metrics_for_the_numerical_gate():
    keys=dict(cohort=run.COHORT,condition='same13',seed=92501,client='vehicle_00',speed=21,probe='slow')
    source=pd.DataFrame([dict(keys,method='SharedPrior',yaw_rmse_deg_s=.123,beta_rmse_deg=.456,optimizer_status='budget_exhausted'),
                         dict(keys,method='LearnedGroups',yaw_rmse_deg_s=.01,beta_rmse_deg=.02,optimizer_status='converged')])
    route=pd.DataFrame([dict({k:v for k,v in keys.items() if k!='probe'},source_method='SharedPrior')])
    guarded=analysis.replay(source,route,run)
    assert guarded.yaw_rmse_deg_s.tolist()==[.123]
    assert guarded.beta_rmse_deg.tolist()==[.456]
    assert guarded.optimizer_status.tolist()==['budget_exhausted']
