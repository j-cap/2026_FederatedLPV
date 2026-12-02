"""Preserve a failed study while evaluating every original primary target."""
import copy
from concurrent.futures import Future
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'code/src'),str(ROOT/'code/experiments')]
import paper_cfl_coverage_primary_recovery as run


class ImmediateExecutor:
    def __init__(self,**kwargs):pass
    def __enter__(self):return self
    def __exit__(self,*args):pass
    def submit(self,fn,*args):
        f=Future()
        try:f.set_result(fn(*args))
        except Exception as error:f.set_exception(error)
        return f


def test_recovery_workflow_from_failed_fits_without_any_new_optimization(tmp_path,monkeypatch):
    s=run.source;sc=copy.deepcopy(s.preflight())
    fleet=s.engine.original.population.generate_fleet(sc['smoke_seed'],sc['simulation']['population'],[13,21,29])
    seed=fleet['seed'];sc['confirmation_fleets']=[fleet];sc['confirmation_seeds']=[seed]
    sc['simulation'].update(duration_s=.12,taper_s=.03)
    sc['simulation']['sharing']['personal_max_rounds']=3
    sc['screen']['confirmation_min_fleets_improved']=1
    fit_provenance=s.identity();fit_provenance['runtime']['system']='source_fitting_platform'
    evaluation_provenance=run.identity()
    monkeypatch.setattr(s,'ROOT',tmp_path);monkeypatch.setattr(s,'OUT',tmp_path/'source_tables')
    monkeypatch.setattr(s,'RAW',tmp_path/'source_raw');monkeypatch.setattr(s,'identity',lambda:fit_provenance)
    monkeypatch.setattr(run,'ROOT',tmp_path);monkeypatch.setattr(run,'OUT',tmp_path/'recovery_tables')
    monkeypatch.setattr(run,'RAW',tmp_path/'recovery_raw');monkeypatch.setattr(run,'REPORT',tmp_path/'recovery.html')
    monkeypatch.setattr(run,'identity',lambda:evaluation_provenance)
    monkeypatch.setattr(run,'ProcessPoolExecutor',ImmediateExecutor)
    def fit(self,start,center=None,weights=None,max_nfev=None):
        q=np.log(sc['simulation']['nominal_parameters'])+self.geometry[0]*np.array([.002,-.001,.001,0,0,0])
        eta=q if center is None else np.asarray(center);w=np.zeros(6) if weights is None else np.asarray(weights)
        penalty=float(np.sum((w*(q-eta))**2))
        return dict(available=True,optimizer_converged=True,log_parameters=q.tolist(),parameters=np.exp(q).tolist(),
            objective=1.+penalty,data_sse=1.,prior_penalty=penalty,initial_objective=1.+penalty,
            nfev=1,optimality=0.,near_bound=[False]*6)
    monkeypatch.setattr(s.engine.fl.Client,'fit',fit)
    for stage in ['local','group']:
        for condition in sc['conditions']:
            keys=[c['client'] for c in fleet['clients']] if stage=='local' else s.group_keys(fleet,sc)
            for key in keys:
                s.execute((stage,s.PHASE,condition,seed,key),sc,fit_provenance)
    # A controlled fixed-budget failure in the secondary condition.
    for restart in sc['learned']['restart_seeds']:
        path=s.checkpoint('same13',seed,'group',f'LearnedGroups_r{restart}')
        p=s.storage.read_checkpoint(path);state=p['state']
        state['status']='budget_exhausted';state['round']=3
        last=copy.deepcopy(state['history'][-1]);last.update(round=3,max_log_step=.01)
        state['history']=state['history'][:2]+[last]
        s.storage.atomic_json(path,p)
    with s.engine_scope(),s.engine.scenario(sc,s.PHASE,'complement') as flat:
        s.engine.selection_job(seed,dict(sc,flat=flat),fit_provenance)
        s.save_routes(sc,'complement',seed,fit_provenance)
    s.storage.atomic_json(s.summary('freeze'),dict(provenance=fit_provenance))
    paths=[p for p in s.expected_checkpoints(sc) if p.exists()]
    sources={p.relative_to(tmp_path).as_posix():s.file_hash(p) for p in paths}
    s.storage.atomic_json(s.summary('failures'),dict(status='execution_failed',saved_checkpoints=sources))
    sources.update({p.relative_to(tmp_path).as_posix():s.file_hash(p) for p in [s.summary('freeze'),s.summary('failures')]})
    cfg=dict(source_commit='isolated_test',source_evidence_sha256=sources,_source_cfg=sc,_fit_provenance=fit_provenance)
    def forbidden(*args,**kwargs):
        raise AssertionError('Recovery must not call an optimizer')
    monkeypatch.setattr(s.engine.fl.Client,'fit',forbidden)
    with pytest.raises(ValueError,match='freeze'):
        run.run(cfg,1)
    report=run.audit(cfg)
    assert report['unavailable_learned_models']==[dict(condition='same13',seed=seed,eligible_restarts=0,selection_saved=False)]
    run.freeze(cfg)
    altered=copy.deepcopy(evaluation_provenance);altered['runtime']['system']='different_evaluation_platform'
    with pytest.raises(ValueError,match='runtime'):
        run.require_lock(altered)
    run.run(cfg,1)
    checkpoint=run.checkpoint(seed,fleet['clients'][0]['client'])
    p=run.storage.read_checkpoint(checkpoint)
    assert p['provenance']==fit_provenance
    assert p['evaluation_provenance']==evaluation_provenance
    assert p['provenance_scope']=='source_fitting'
    hashes={p:run.file_hash(p) for p in run.OUT.glob('*.json')}
    run.run(cfg,1)
    assert hashes=={p:run.file_hash(p) for p in hashes}
    client=fleet['clients'][0]['client']
    (run.RAW/str(seed)/f'{client}_v21_slow.npz').unlink()
    run.restore(cfg)
    assert hashes=={p:run.file_hash(p) for p in hashes}
    # A distinct analysis runtime must never overwrite fit/evaluation provenance.
    analysis_provenance=copy.deepcopy(evaluation_provenance)
    analysis_provenance['runtime']['system']='scalar_analysis_platform'
    with monkeypatch.context() as context:
        context.setattr(run,'identity',lambda:analysis_provenance)
        context.setattr(s.engine,'evaluate',forbidden)
        run.analyze(cfg)
    analysis=run.storage.read_checkpoint(run.summary('analysis'))
    assert analysis['primary_vehicles']==18 and analysis['forecast_cases']==252
    assert analysis['provenance']==evaluation_provenance
    assert analysis['source_fitting_provenance']==fit_provenance
    assert analysis['analysis_runtime']==analysis_provenance['runtime']
    assert not analysis['decision']['full_confirmation_complete']
    assert analysis['decision']['paired_endpoint']=='unavailable'
    assert all(run.file_hash(tmp_path/name)==sha for name,sha in sources.items())
    assert not list(s.OUT.glob(s.PREFIX+'_confirmation_*_eval_*.json'))
    # A checksummed but incomplete inventory must still be rejected.
    original=run.storage.read_checkpoint(run.summary('execution'))
    changed=copy.deepcopy(original);changed['source_sha256'].pop(next(iter(changed['source_sha256'])))
    run.storage.atomic_json(run.summary('execution'),changed)
    with pytest.raises(ValueError,match='Missing'):
        run.verify_execution(cfg,evaluation_provenance)
    run.storage.atomic_json(run.summary('execution'),original)
    path=s.checkpoint('complement',seed,'local',client)
    changed=s.storage.read_checkpoint(path);changed['tampered']=True
    s.storage.atomic_json(path,changed)
    with pytest.raises(ValueError,match='Archived source changed'):
        run.verify_source(cfg)


@pytest.mark.parametrize('quality',[True,False])
def test_primary_evidence_cannot_be_labelled_a_complete_paired_confirmation(quality):
    sc=dict(screen=dict(primary_controls=['SharedPrior','NominalPrior'],other_controls=['LocalOE','MixedGroups'],
        min_gain_percent=5,confirmation_min_fleets_improved=8,bootstrap_seed=552910,bootstrap_repetitions=10000))
    fleet=pd.DataFrame({m:[1.]*10 for m in run.source.METHODS})
    fleet.CoverageGuard=.8
    result=run.primary_decision(fleet,quality,sc)
    assert result['primary_endpoint_supported']==quality
    assert result['paired_endpoint']=='unavailable' and not result['full_confirmation_complete']
