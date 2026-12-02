r"""Evaluate the original complementary primary endpoint from frozen fits.

No optimizer is called. Original confirmation files remain unchanged.
Windows: python code\experiments\paper_cfl_coverage_primary_recovery.py audit
         python code\experiments\paper_cfl_coverage_primary_recovery.py freeze
         python code\experiments\paper_cfl_coverage_primary_recovery.py run --workers 8
         python code\experiments\paper_cfl_coverage_primary_recovery.py analyze
         python code\experiments\paper_cfl_coverage_primary_recovery.py restore
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from contextlib import contextmanager
import copy
import html
import json
import multiprocessing
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'code/src'),str(ROOT/'code/experiments')]
import paper_cfl_coverage_confirmation as source
import analyze_cfl_coverage_confirmation as scalar
import numpy as np
import pandas as pd

PREFIX='paper_cfl_coverage_primary_recovery'
CONFIG=ROOT/'code/config'/f'{PREFIX}.json'
OUT=ROOT/'results/tables'
RAW=ROOT/'results/data'/PREFIX
REPORT=ROOT/'report/cfl_coverage_primary_recovery.html'
storage=source.storage
file_hash=source.file_hash


def summary(kind):
    return OUT/f'{PREFIX}_{kind}.json'


def checkpoint(seed,client):
    return OUT/f'{PREFIX}_seed{seed}_eval_{client}.json'


def preflight():
    cfg=json.loads(CONFIG.read_text(encoding='utf-8'))
    assert cfg['kind']=='primary_endpoint_execution_recovery' and cfg['conditions']==['complement']
    assert cfg['paired_endpoint']=='unavailable_due_to_same13_restart_failures'
    verify_source(cfg)
    cfg['_source_cfg']=source.preflight()
    cfg['_fit_provenance']=source.require_lock(source.identity(),False)['provenance']
    if list(source.OUT.glob(f'{source.PREFIX}_confirmation_*_eval_*.json')):
        raise ValueError('Original test predictions already exist; inspect before recovery')
    return cfg


def verify_source(cfg):
    for name,sha in cfg['source_evidence_sha256'].items():
        if file_hash(ROOT/name)!=sha:
            raise ValueError(f'Archived source changed: {name}')


def identity():
    previous=source.identity()
    return dict(files={**previous['files'],CONFIG.relative_to(ROOT).as_posix():file_hash(CONFIG),
                       Path(__file__).relative_to(ROOT).as_posix():file_hash(Path(__file__))},runtime=previous['runtime'])


@contextmanager
def lock(target):
    original=source.engine.original
    previous=original.RAW;original.RAW=RAW
    try:
        with original.task_lock(target):
            yield
    finally:
        original.RAW=previous


def audit(cfg):
    sc=cfg['_source_cfg'];fit_provenance=cfg['_fit_provenance']
    groups=[];locals_=[];eligibility=[]
    with source.engine_scope():
        for condition in sc['conditions']:
            for fleet in sc['confirmation_fleets']:
                seed=fleet['seed'];candidates={}
                for c in fleet['clients']:
                    p=source.engine.load(source.checkpoint(condition,seed,'local',c['client']),fit_provenance,False)
                    if p['status']!='complete':
                        raise ValueError('Source local fitting is incomplete')
                    if condition=='same13' and c['training_speed']==13:
                        paired=source.engine.load(source.checkpoint('complement',seed,'local',c['client']),fit_provenance,False)
                        if any(p[k]!=paired[k] for k in ['data','local','prior']):
                            raise ValueError('Matched target record/fit changed')
                    locals_.append(dict(condition=condition,seed=seed,client=c['client'],
                        local_converged=p['local']['optimizer_converged'],prior_converged=p['prior']['optimizer_converged'],
                        operating_checks_passed=p['data']['operating_checks_passed']))
                for key in source.group_keys(fleet,sc):
                    p=source.engine.load(source.checkpoint(condition,seed,'group',key),fit_provenance,False)
                    s=p['state'];h=s['history']
                    if p['status']!='complete' or s['pending']:
                        raise ValueError('Source group fitting is incomplete')
                    groups.append(dict(condition=condition,seed=seed,key=key,status=s['status'],rounds=s['round'],
                        objective=h[-1]['objective'],max_log_step=h[-1]['max_log_step'],
                        relative_objective_change=abs(h[-1]['objective']-h[-2]['objective'])/max(1.,abs(h[-2]['objective'])) if len(h)>1 else None,
                        assignments_changed=h[-1]['assignments_changed'],local_optimizers_converged=h[-1]['all_local_optimizers_converged']))
                    if key.startswith('LearnedGroups_'):
                        candidates[key]=p
                eligible=[k for k,p in candidates.items() if p['state']['status']=='converged']
                saved=source.checkpoint(condition,seed,'selection','LearnedGroups')
                eligibility.append(dict(condition=condition,seed=seed,eligible_restarts=len(eligible),selection_saved=saved.exists()))
                if saved.exists():
                    p=source.engine.load(saved,fit_provenance,False)
                    if p['choice']!=source.engine.choose_restart(candidates):
                        raise ValueError('Saved source selection changed')
                if condition=='complement':
                    if not eligible or not saved.exists():
                        raise ValueError('Primary fleet has no valid saved learned model')
                    route=source.engine.load(source.checkpoint(condition,seed,'routing','CoverageGuard'),fit_provenance,False)
                    expected=source.route_payload(sc,condition,seed,fit_provenance,False)
                    if route['rows']!=expected['rows'] or route['parents']!=expected['parents']:
                        raise ValueError('Frozen primary routing changed')
    for kind,frame in [('source_groups',pd.DataFrame(groups)),('source_locals',pd.DataFrame(locals_)),('source_eligibility',pd.DataFrame(eligibility))]:
        source.routing.atomic_csv(OUT/f'{PREFIX}_{kind}.csv',frame)
    bad=[x for x in eligibility if x['eligible_restarts']==0]
    result=dict(status='fit_archive_verified_primary_models_available',source_commit=cfg['source_commit'],
        source_files_verified=len(cfg['source_evidence_sha256']),local_checkpoints=len(locals_),group_checkpoints=len(groups),
        unavailable_learned_models=bad,original_full_confirmation_complete=False,
        paired_endpoint='unavailable',primary_fleets=len(sc['confirmation_fleets']),
        source_fitting_provenance=fit_provenance,audit_runtime=identity()['runtime'],new_optimizer_calls=0,new_simulations=0)
    storage.atomic_json(summary('source_audit'),result)
    print(json.dumps({k:v for k,v in result.items() if k not in ['source_fitting_provenance','audit_runtime']},indent=2))
    return result


def require_lock(provenance,strict_runtime=True):
    if not summary('freeze').exists():
        raise ValueError('Run freeze and commit/push the recovery lock before evaluation')
    p=storage.read_checkpoint(summary('freeze'))
    if p['provenance']['files']!=provenance['files'] or (strict_runtime and p['provenance']['runtime']!=provenance['runtime']):
        raise ValueError('Recovery code/config/evaluation runtime changed')
    return p


def freeze(cfg):
    provenance=identity()
    with lock(OUT/f'{PREFIX}_workflow'):
        if summary('freeze').exists():
            require_lock(provenance)
            print('recovery_already_frozen');return
        if list(OUT.glob(f'{PREFIX}_seed*_eval_*.json')):
            raise ValueError('Recovery forecasts exist before freeze')
        audit(cfg)
        storage.atomic_json(summary('freeze'),dict(status='primary_recovery_frozen',provenance=provenance,
            source_evidence_sha256=cfg['source_evidence_sha256'],fitting_provenance=cfg['_fit_provenance'],
            fleets=[f['seed'] for f in cfg['_source_cfg']['confirmation_fleets']],conditions=['complement'],
            screen=cfg['_source_cfg']['screen'],paired_endpoint='unavailable',original_failure_preserved=True))
        print('recovery_frozen: commit/push the freeze, then run')


def load_evaluation(path,provenance,fit_provenance,strict_runtime=True):
    p=storage.read_checkpoint(path)
    actual=p['evaluation_provenance']
    if actual['files']!=provenance['files'] or (strict_runtime and actual['runtime']!=provenance['runtime']):
        raise ValueError('Evaluation checkpoint code/runtime changed')
    if p['provenance']!=fit_provenance or p['provenance_scope']!='source_fitting':
        raise ValueError('Source fitting provenance changed')
    return p


def context_parameters(cfg,seed,client):
    sc=cfg['_source_cfg']
    with source.engine.scenario(sc,source.PHASE,'complement') as flat:
        c=source.engine.original.client_for(flat,seed,client)
        scoped=dict(sc,flat=flat)
        pars,statuses,parents=source.engine.parameters(seed,c,scoped,cfg['_fit_provenance'],False)
    return c,scoped,pars,statuses,parents


def evaluate_client(seed,client,cfg,provenance):
    target=checkpoint(seed,client)
    with source.engine.threadpool_limits(limits=1),lock(target),source.engine_scope():
        c,scoped,pars,statuses,parents=context_parameters(cfg,seed,client)
        p=load_evaluation(target,provenance,cfg['_fit_provenance']) if target.exists() else dict(seed=seed,key=client,
            status='running',parents=parents,provenance=cfg['_fit_provenance'],provenance_scope='source_fitting',
            evaluation_provenance=provenance,cases={})
        if p['parents']!=parents:
            raise ValueError('Frozen model parents changed')
        if p['status']=='complete':
            return dict(seed=seed,client=client,status='already_complete')
        for speed in scoped['flat']['evaluation_speeds']:
            for probe in ['slow','broadband']:
                case=f'v{speed}_{probe}'
                if case in p['cases']:
                    continue
                record,arrays=source.engine.evaluate(seed,c,speed,probe,scoped,pars,statuses,source.PHASE,'complement')
                storage.save_arrays(RAW/str(seed)/f'{client}_{case}.npz',arrays)
                p['cases'][case]=record;storage.atomic_json(target,p)
                print(json.dumps(dict(seed=seed,client=client,saved=case)),flush=True)
        p['status']='complete';storage.atomic_json(target,p)
    return dict(seed=seed,client=client,status='complete')


def targets(cfg):
    return [(f['seed'],c['client']) for f in cfg['_source_cfg']['confirmation_fleets'] for c in f['clients']]


def verify_execution(cfg,provenance):
    p=storage.read_checkpoint(summary('execution'))
    if p['provenance']['files']!=provenance['files'] or p['freeze_sha256']!=file_hash(summary('freeze')):
        raise ValueError('Recovery execution code/freeze changed')
    expected={checkpoint(seed,key).relative_to(ROOT).as_posix() for seed,key in targets(cfg)}
    if set(p['source_sha256'])!=expected:
        raise ValueError('Missing primary fleet/vehicle')
    for name,sha in p['source_sha256'].items():
        if file_hash(ROOT/name)!=sha:
            raise ValueError(f'Evaluation changed: {name}')
    return p


def run(cfg,workers):
    provenance=identity();require_lock(provenance)
    with lock(OUT/f'{PREFIX}_workflow'):
        if summary('execution').exists():
            verify_execution(cfg,provenance);print('execution_already_complete');return
        with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
            for future in as_completed([pool.submit(evaluate_client,seed,key,cfg,provenance) for seed,key in targets(cfg)]):
                print(json.dumps(future.result()),flush=True)
        files={}
        for seed,key in targets(cfg):
            path=checkpoint(seed,key)
            if load_evaluation(path,provenance,cfg['_fit_provenance'])['status']!='complete':
                raise ValueError('Incomplete evaluation')
            files[path.relative_to(ROOT).as_posix()]=file_hash(path)
        verify_source(cfg)
        storage.atomic_json(summary('execution'),dict(status='execution_complete',provenance=provenance,
            freeze_sha256=file_hash(summary('freeze')),source_sha256=files,source_fitting_provenance=cfg['_fit_provenance'],
            original_full_confirmation_complete=False,paired_endpoint='unavailable',new_optimizer_calls=0))
        print('execution_complete: commit/push evaluation JSON, then analyze')


class PrimaryView:
    engine=source.engine;PHASE=source.PHASE;COHORT=source.COHORT
    engine_scope=staticmethod(source.engine_scope)
    group_keys=staticmethod(source.group_keys)
    route_payload=staticmethod(source.route_payload)
    @staticmethod
    def checkpoint(condition,seed,stage,key):
        return checkpoint(seed,key) if stage=='eval' else source.checkpoint(condition,seed,stage,key)


def primary_decision(fleets,quality,sc):
    comparisons={m:scalar.comparison(fleets[m],fleets.CoverageGuard,sc,source)
                 for m in ['SharedPrior','NominalPrior','LocalOE','MixedGroups','LearnedGroups']}
    screen=sc['screen'];ok=quality
    for m in screen['primary_controls']:
        c=comparisons[m]
        ok &= c['gain_percent']>=screen['min_gain_percent'] and c['fleets_improved']>=screen['confirmation_min_fleets_improved'] and c['fleet_bootstrap_ci_deg_s'][0]>0
    for m in screen['other_controls']:
        ok &= comparisons[m]['gain_percent']>0
    return dict(primary_endpoint_supported=bool(ok),primary_numerical_and_operating_checks_passed=bool(quality),
        comparisons=comparisons,paired_endpoint='unavailable',full_confirmation_complete=False,
        incremental_guard_improvement_supported=bool(quality and comparisons['LearnedGroups']['fleet_bootstrap_ci_deg_s'][0]>0),
        interpretation='Original primary metric, fleets, models, routing and thresholds; execution amended after training failure and before test evaluation. Paired coverage is unavailable.')


def analyze(cfg):
    provenance=identity();require_lock(provenance,False)
    with lock(OUT/f'{PREFIX}_workflow'):
        execution=verify_execution(cfg,provenance)
        for seed,key in targets(cfg):
            load_evaluation(checkpoint(seed,key),provenance,cfg['_fit_provenance'],False)
        sc=copy.deepcopy(cfg['_source_cfg']);sc['conditions']=['complement']
        cases,routes,assignments,optim,local_audit,training_ok=scalar.collect(sc,PrimaryView(),cfg['_fit_provenance'])
        guarded=scalar.replay(cases,routes,source)
        all_cases=pd.concat([cases,guarded[cases.columns]],ignore_index=True)
        primary=all_cases[(all_cases.region=='peer_observed')&all_cases.method.isin(source.METHODS)]
        if not primary.groupby(['seed','client','method']).size().eq(4).all():
            raise ValueError('Primary case count changed')
        vehicles=primary.groupby(['seed','client','family','training_speed','method']).yaw_rmse_deg_s.mean().unstack('method')[source.METHODS].reset_index().rename_axis(columns=None)
        if len(vehicles)!=len(targets(cfg)):
            raise ValueError('Primary vehicle missing')
        fleets=vehicles.groupby('seed')[source.METHODS].mean()
        selected=optim[optim.selected & optim.operational]
        quality=bool(training_ok['complement'] and cases.operating_checks_passed.all() and selected.status.eq('converged').all())
        verdict=primary_decision(fleets,quality,sc)
        valid=all_cases[all_cases.method.isin(source.METHODS)]
        by_speed=valid.groupby(['seed','client','speed','method']).yaw_rmse_deg_s.mean().groupby(['seed','speed','method']).mean().reset_index()
        fallback=guarded[(guarded.region=='peer_observed')&(guarded.source_method=='SharedPrior')]
        frames=dict(cases=all_cases,vehicles=vehicles,fleets=fleets.reset_index(),
            families=vehicles.groupby(['seed','family'])[source.METHODS].mean().reset_index(),
            training_speeds=vehicles.groupby(['seed','training_speed'])[source.METHODS].mean().reset_index(),
            quantiles=vehicles[source.METHODS].quantile([.5,.9,.95,1]).rename_axis('quantile').reset_index(),
            fleet_quantiles=vehicles.groupby('seed')[source.METHODS].quantile([.5,.9,.95,1]).rename_axis(['seed','quantile']).reset_index(),
            query_speeds=by_speed,routes=routes,primary_fallbacks=fallback,optimization=optim,assignments=assignments,local_audit=local_audit)
        outputs=[]
        for name,frame in frames.items():
            target=OUT/f'{PREFIX}_{name}.csv';source.routing.atomic_csv(target,frame);outputs.append(target)
        table=lambda x:x.to_html(index=False,border=0,float_format=lambda x:f'{x:.6g}')
        mean=fleets.mean().rename('Yaw RMSE [deg/s]').rename_axis('method').reset_index()
        text='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Recovered primary endpoint</title><style>body{font:17px/1.6 system-ui;color:#183342;background:#edf2f5}main{max-width:1100px;margin:auto;background:white;padding:28px}table{border-collapse:collapse;font-size:14px}td,th{padding:8px;border-bottom:1px solid #ddd}section{overflow:auto}pre{white-space:pre-wrap}</style><main><h1>Recovered complementary primary endpoint</h1><p>The original full confirmation stopped because same13 fleets 2506 and 2509 had no eligible restart. Its failure is preserved. This execution amendment evaluates all original complementary fleets, with no refitting, case exclusion or changed metric. Paired coverage remains unavailable. Source fitting and forecast-evaluation runtimes are recorded separately.</p>'''
        text+=f'<h2>Primary fleet means</h2><section>{table(mean)}{table(fleets.reset_index())}</section><pre>{html.escape(json.dumps(verdict,indent=2))}</pre>'
        text+=f'<h2>Families and error distribution</h2><section>{table(vehicles.groupby("family")[source.METHODS].mean().reset_index())}{table(frames["quantiles"])}</section>'
        text+=f'<h2>All query speeds, including extrapolation</h2><section>{table(by_speed.groupby(["speed","method"]).yaw_rmse_deg_s.mean().unstack("method").reset_index())}</section>'
        text+=f'<p>Primary fallback cases: {len(fallback)}. Incremental safeguard benefit is distinct from the learned-sharing benefit. A positive fleet mean establishes no family, individual, extrapolation or closed-loop guarantee. Matched tanh/relaxation plant assumptions remain in force.</p></main></html>'
        REPORT.parent.mkdir(parents=True,exist_ok=True);REPORT.write_text(text,encoding='utf-8',newline='\n');outputs.append(REPORT)
        verify_execution(cfg,provenance)
        verify_source(cfg)
        storage.atomic_json(summary('analysis'),dict(status='primary_analysis_complete',decision=verdict,
            provenance=execution['provenance'],analysis_runtime=provenance['runtime'],source_fitting_provenance=cfg['_fit_provenance'],
            execution_sha256=file_hash(summary('execution')),means_deg_s=fleets.mean().to_dict(),primary_vehicles=len(vehicles),
            forecast_cases=len(guarded),primary_fallback_cases=len(fallback),new_optimizer_calls=0,new_simulations=0,
            output_sha256={p.relative_to(ROOT).as_posix():file_hash(p) for p in outputs}))
        print(json.dumps(dict(status='primary_analysis_complete',decision=verdict,report=str(REPORT))))


def restore(cfg):
    provenance=identity();require_lock(provenance)
    before={p:file_hash(p) for p in OUT.glob(f'{PREFIX}_*.json')};count=0
    with lock(OUT/f'{PREFIX}_workflow'),source.engine_scope():
        for seed,key in targets(cfg):
            target=checkpoint(seed,key)
            if not target.exists():
                continue
            p=load_evaluation(target,provenance,cfg['_fit_provenance'])
            c,scoped,pars,statuses,parents=context_parameters(cfg,seed,key)
            if p['parents']!=parents:
                raise ValueError('Source model parents changed')
            for case,record in p['cases'].items():
                target=RAW/str(seed)/f'{key}_{case}.npz'
                if target.exists():
                    with np.load(target,allow_pickle=False) as saved:
                        arrays=dict(saved)
                else:
                    _,arrays=source.engine.evaluate(seed,c,record['speed'],record['probe'],scoped,pars,statuses,source.PHASE,'complement')
                if storage.trace_hash(arrays)!=record['trace_sha256']:
                    raise ValueError('Exact forecast restore mismatch; use the evaluation platform/runtime')
                if not target.exists():
                    storage.save_arrays(target,arrays)
                count+=1
    if any(file_hash(p)!=sha for p,sha in before.items()):
        raise ValueError('Restore changed a manifest')
    print(json.dumps(dict(status='evaluation_arrays_verified',traces=count,new_optimizer_calls=0)))


def smoke(cfg):
    sc=copy.deepcopy(cfg['_source_cfg']);sc['simulation'].update(duration_s=.12,taper_s=.03)
    seed=sc['smoke_seed'];flat=sc['simulation']
    c=source.engine.original.population.generate_fleet(seed,flat['population'],[13,21,29])['clients'][0]
    pars={m:flat['nominal_parameters'] for m in source.engine.METHODS}
    pars['Exact']=c['physical_parameters']
    status={m:'converged' for m in pars};status['Exact']='reference'
    record,arrays=source.engine.evaluate(seed,c,21,'slow',dict(sc,flat=flat),pars,status,source.PHASE,'complement')
    assert set(record['methods'])==set(source.engine.METHODS+['Exact'])
    assert record['methods']['Exact']['yaw_rmse_deg_s']<1e-10
    assert record['trace_sha256']==storage.trace_hash(arrays)
    return dict(status='forward_evaluation_smoke_passed',smoke_seed=seed,new_optimizer_calls=0,
                original_confirmation_cases_evaluated=0,spawned_process=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['preflight','audit','smoke','freeze','run','analyze','restore'])
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args()
    if args.workers<1:
        parser.error('--workers must be positive')
    cfg=preflight()
    if args.command=='preflight':
        print(json.dumps(dict(status='preflight_passed',vehicles=len(targets(cfg)),forecast_cases=len(targets(cfg))*14,
                             new_optimizer_calls=0,paired_endpoint='unavailable')))
    elif args.command=='audit':
        audit(cfg)
    elif args.command=='smoke':
        with ProcessPoolExecutor(max_workers=1,mp_context=multiprocessing.get_context('spawn')) as pool:
            result=pool.submit(smoke,cfg).result()
        storage.atomic_json(summary('smoke'),dict(result,provenance=identity()))
        print(json.dumps(result))
    elif args.command=='freeze':
        freeze(cfg)
    elif args.command=='run':
        run(cfg,args.workers)
    elif args.command=='analyze':
        analyze(cfg)
    else:
        restore(cfg)


if __name__=='__main__':
    main()
