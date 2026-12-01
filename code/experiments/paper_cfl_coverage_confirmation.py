r"""Fresh-fleet confirmation of the frozen coverage safeguard.

Windows: python code\experiments\paper_cfl_coverage_confirmation.py preflight
         python code\experiments\paper_cfl_coverage_confirmation.py smoke
         python code\experiments\paper_cfl_coverage_confirmation.py freeze
         python code\experiments\paper_cfl_coverage_confirmation.py run --workers 5
         python code\experiments\paper_cfl_coverage_confirmation.py analyze
         python code\experiments\paper_cfl_coverage_confirmation.py restore
Commit/push the freeze before run, and execution checkpoints before analyze.
"""
from __future__ import annotations

import os
for variable in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:
    os.environ[variable]='1'
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
from contextlib import contextmanager
import copy
import json
import multiprocessing
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'code/src'),str(ROOT/'code/experiments')]
import numpy as np
import paper_cfl_learned_groups as engine
import paper_cfl_coverage_guard_posthoc as routing

PREFIX='paper_cfl_coverage_confirmation'
CONFIG=ROOT/'code/config'/f'{PREFIX}.json'
OUT=ROOT/'results/tables'
RAW=ROOT/'results/data'/PREFIX
REPORT=ROOT/'report/cfl_coverage_confirmation.html'
PHASE='confirmation'
COHORT='fresh_confirmation'
METHODS=list(routing.METHODS)
storage=engine.storage
file_hash=engine.file_hash
_ENGINE_IDENTITY=engine.identity


def preflight():
    cfg=json.loads(CONFIG.read_text(encoding='utf-8'))
    for name,sha in cfg['source_sha256'].items():
        if file_hash(ROOT/name)!=sha:
            raise ValueError(f'Frozen source changed: {name}')
    previous=json.loads(engine.CONFIG.read_text(encoding='utf-8'))
    cfg['simulation']=engine.original.preflight()
    assert cfg['study_kind']=='prospective_fleet_confirmation'
    assert cfg['confirmation_seeds']==list(range(2501,2511))
    excluded=cfg['simulation']['seeds']+previous['confirmation_seeds']
    assert cfg['excluded_previous_seeds']==excluded
    assert set(cfg['confirmation_seeds']).isdisjoint(excluded)
    assert cfg['smoke_seed']==92501 and cfg['smoke_seed'] not in excluded+cfg['confirmation_seeds']
    assert cfg['conditions']==['complement','same13']
    assert cfg['learned']==previous['learned'] and cfg['screen']==previous['screen']
    assert cfg['primary_method']=='CoverageGuard' and cfg['rule']==routing.preflight()['rule']
    assert cfg['secondary_checks']==dict(families=True,primary_quantiles=[.5,.9,.95,1.],all_query_speeds=True,
        compare_both_paired_conditions=True,coverage_requires_unguarded_same13_comparator=True,
        oracle_is_reference_only=True,incremental_guard_gain_is_separate=True)
    assert [f['seed'] for f in cfg['confirmation_fleets']]==cfg['confirmation_seeds']
    bounds=np.asarray(cfg['simulation']['fit']['bounds'])
    for fleet in cfg['confirmation_fleets']:
        generated=engine.original.population.generate_fleet(fleet['seed'],cfg['simulation']['population'],
                                                           cfg['simulation']['fleet_training_speeds'])
        engine.validate_fleet(fleet,generated)
        assert len(fleet['clients'])==18
        assert {c['family'] for c in fleet['clients']}=={'Compact','Sport','SUV'}
        for client in fleet['clients']:
            theta=np.asarray(client['physical_parameters'])
            assert np.all(theta>bounds[:,0]) and np.all(theta<bounds[:,1])
    return cfg


def identity():
    old=_ENGINE_IDENTITY()
    paths=[CONFIG,Path(__file__),ROOT/'code/experiments/analyze_cfl_coverage_confirmation.py',
           Path(routing.__file__),Path(routing.coverage_guard.__file__)]
    return dict(files={**old['files'],**{p.relative_to(ROOT).as_posix():file_hash(p) for p in paths}},
                runtime=old['runtime'])


def summary(kind):
    return OUT/f'{PREFIX}_{kind}.json'


def checkpoint(condition,seed,stage,key):
    return OUT/f'{PREFIX}_{PHASE}_{condition}_seed{seed}_{stage}_{key}.json'


@contextmanager
def engine_scope():
    # Each spawned worker establishes its own bindings; no dependency on fork.
    saved={k:getattr(engine,k) for k in ['PREFIX','OUT','RAW','identity']}
    original_saved={k:getattr(engine.original,k) for k in ['OUT','RAW']}
    engine.PREFIX=PREFIX;engine.OUT=OUT;engine.RAW=RAW;engine.identity=identity
    engine.original.OUT=OUT;engine.original.RAW=RAW
    try:
        yield
    finally:
        for key,value in saved.items():
            setattr(engine,key,value)
        for key,value in original_saved.items():
            setattr(engine.original,key,value)


@contextmanager
def workflow_lock():
    with engine_scope(),engine.original.task_lock(OUT/f'{PREFIX}_workflow'):
        yield


def require_lock(provenance,strict_runtime=True):
    if not summary('freeze').exists():
        raise ValueError('Run freeze and commit/push its lock before confirmation')
    lock=storage.read_checkpoint(summary('freeze'))
    if lock['provenance']['files']!=provenance['files'] or (strict_runtime and lock['provenance']['runtime']!=provenance['runtime']):
        raise ValueError('Frozen confirmation code/protocol/runtime changed')
    return lock


def freeze(cfg):
    provenance=identity()
    with workflow_lock():
        if summary('freeze').exists():
            require_lock(provenance)
            print(json.dumps(dict(status='confirmation_already_frozen')))
            return
        if list(OUT.glob(f'{PREFIX}_{PHASE}_*_seed*.json')):
            raise ValueError('Fresh results exist before freeze; preserve and inspect them')
        storage.atomic_json(summary('freeze'),dict(status='confirmation_frozen',provenance=provenance,
            implementation_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=CONFIG.parents[2],text=True).strip(),
            confirmation_seeds=cfg['confirmation_seeds'],previous_seeds=cfg['excluded_previous_seeds'],
            primary_method=cfg['primary_method'],rule=cfg['rule'],screen=cfg['screen'],
            secondary_checks=cfg['secondary_checks'],previous_data_pooled=False))
        print(json.dumps(dict(status='confirmation_frozen',next='Commit and push this lock, then run.')))


def group_keys(fleet,cfg):
    return list(engine.original.blocks(fleet))+[f'LearnedGroups_r{s}' for s in cfg['learned']['restart_seeds']]


def expected_checkpoints(cfg):
    paths=[]
    for condition in cfg['conditions']:
        for fleet in cfg['confirmation_fleets']:
            seed=fleet['seed']
            paths.extend(checkpoint(condition,seed,'local',c['client']) for c in fleet['clients'])
            paths.extend(checkpoint(condition,seed,'group',key) for key in group_keys(fleet,cfg))
            paths.extend(checkpoint(condition,seed,stage,key) for stage,key in [('selection','LearnedGroups'),('routing','CoverageGuard')])
            paths.extend(checkpoint(condition,seed,'eval',key) for key in engine.target_ids(cfg,PHASE,seed,condition))
    return paths


def route_payload(cfg,condition,seed,provenance,strict_runtime=True):
    import pandas as pd
    selection_path=checkpoint(condition,seed,'selection','LearnedGroups')
    selection=engine.load(selection_path,provenance,strict_runtime)
    selected_path=checkpoint(condition,seed,'group',selection['choice']['selected'])
    learned=engine.load(selected_path,provenance,strict_runtime)
    if learned['state']['status']!='converged':
        raise ValueError('Selected learned restart is not converged')
    fleet=next(f for f in cfg['confirmation_fleets'] if f['seed']==seed)
    speeds={c['client']:(c['training_speed'] if condition=='complement' else 13.) for c in fleet['clients']}
    assigned=dict(zip(learned['client_ids'],learned['state']['assignments']))
    if set(assigned)!=set(speeds) or len(learned['client_ids'])!=len(speeds):
        raise ValueError('Incomplete selected-group membership')
    catalog={(condition,seed,key):dict(group=int(g),group_speeds=[speeds[k] for k,h in assigned.items() if h==g],
                                    fleet_speeds=list(speeds.values())) for key,g in assigned.items()}
    queries=pd.DataFrame([dict(condition=condition,seed=seed,client=key,speed=v)
        for key in engine.target_ids(cfg,PHASE,seed,condition) for v in cfg['simulation']['evaluation_speeds']])
    routes=routing.make_routes(queries,catalog,COHORT,cfg['rule']['speed_atol_mps'])
    return dict(rows=routes.to_dict(orient='records'),parents={p.name:file_hash(p) for p in [selection_path,selected_path]})


def save_routes(cfg,condition,seed,provenance):
    target=checkpoint(condition,seed,'routing','CoverageGuard')
    with engine.original.task_lock(target):
        data=route_payload(cfg,condition,seed,provenance)
        if target.exists():
            old=engine.load(target,provenance)
            if old['rows']!=data['rows'] or old['parents']!=data['parents']:
                raise ValueError('Frozen routing changed')
        else:
            storage.atomic_json(target,dict(engine.original.start_payload(seed,'CoverageGuard',provenance),
                                           status='complete',**data))


def evaluation_freeze(cfg,provenance):
    paths=[p for p in expected_checkpoints(cfg) if '_eval_' not in p.name]
    sources={p.relative_to(ROOT).as_posix():file_hash(p) for p in paths}
    target=summary('evaluation_freeze')
    if target.exists():
        old=storage.read_checkpoint(target)
        if old['provenance']!=provenance or old['source_sha256']!=sources:
            raise ValueError('Pre-evaluation model/routing lock changed')
    else:
        if any(p.exists() for p in expected_checkpoints(cfg) if '_eval_' in p.name):
            raise ValueError('Evaluation exists before model/routing freeze')
        storage.atomic_json(target,dict(status='models_and_routes_frozen',provenance=provenance,
            source_sha256=sources,confirmation_freeze_sha256=file_hash(summary('freeze'))))


def execute(job,cfg,provenance):
    with engine_scope():
        return engine.execute(job,cfg,provenance)


def verify_execution(provenance,strict_runtime=False):
    result=storage.read_checkpoint(summary('execution'))
    if result['provenance']['files']!=provenance['files'] or (strict_runtime and result['provenance']['runtime']!=provenance['runtime']):
        raise ValueError('Execution code/protocol/runtime changed')
    if file_hash(summary('freeze'))!=result['confirmation_freeze_sha256']:
        raise ValueError('Confirmation freeze changed')
    for name,sha in result['source_sha256'].items():
        if file_hash(ROOT/name)!=sha:
            raise ValueError(f'Execution evidence changed: {name}')
    return result


def run(cfg,workers):
    provenance=identity();require_lock(provenance)
    with workflow_lock():
        if summary('execution').exists():
            verify_execution(provenance,strict_runtime=True)
            print(json.dumps(dict(status='execution_already_complete')))
            return
        stage='local'
        try:
            with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
                for stage in ['local','group']:
                    for condition in cfg['conditions']:
                        jobs=[(stage,PHASE,condition,f['seed'],key) for f in cfg['confirmation_fleets'] for key in
                            ([c['client'] for c in f['clients']] if stage=='local' else group_keys(f,cfg))]
                        for future in as_completed([pool.submit(execute,job,cfg,provenance) for job in jobs]):
                            print(json.dumps(future.result()),flush=True)
                stage='selection_and_routing'
                for condition in cfg['conditions']:
                    with engine.scenario(cfg,PHASE,condition) as flat:
                        for fleet in cfg['confirmation_fleets']:
                            engine.selection_job(fleet['seed'],dict(cfg,flat=flat),provenance)
                            save_routes(cfg,condition,fleet['seed'],provenance)
                evaluation_freeze(cfg,provenance)
                stage='eval'
                jobs=[('eval',PHASE,condition,f['seed'],key) for condition in cfg['conditions']
                      for f in cfg['confirmation_fleets'] for key in engine.target_ids(cfg,PHASE,f['seed'],condition)]
                for future in as_completed([pool.submit(execute,job,cfg,provenance) for job in jobs]):
                    print(json.dumps(future.result()),flush=True)
            sources={}
            for p in expected_checkpoints(cfg):
                if engine.load(p,provenance)['status']!='complete':
                    raise ValueError(f'Incomplete checkpoint: {p.name}')
                sources[p.relative_to(ROOT).as_posix()]=file_hash(p)
            sources[summary('evaluation_freeze').relative_to(ROOT).as_posix()]=file_hash(summary('evaluation_freeze'))
            storage.atomic_json(summary('execution'),dict(status='execution_complete',provenance=provenance,
                confirmation_freeze_sha256=file_hash(summary('freeze')),source_sha256=sources,
                job_checkpoints=len(expected_checkpoints(cfg)),previous_data_pooled=False))
        except Exception as error:
            previous=storage.read_checkpoint(summary('failures')) if summary('failures').exists() else dict(events=[])
            previous['events'].append(dict(stage=stage,error_type=type(error).__name__,reason=str(error)))
            previous.update(status='execution_failed',provenance=provenance,
                saved_checkpoints={p.relative_to(ROOT).as_posix():file_hash(p) for p in expected_checkpoints(cfg) if p.exists()})
            storage.atomic_json(summary('failures'),previous)
            raise
    print(json.dumps(dict(status='execution_complete',next='Commit/push JSON checkpoints, then analyze.')))


def smoke(cfg):
    short=copy.deepcopy(cfg['simulation']);short.update(duration_s=.25,taper_s=.05)
    fleet=engine.original.population.generate_fleet(cfg['smoke_seed'],short['population'],short['fleet_training_speeds'])
    c=fleet['clients'][0]
    arrays,_=engine.original.base.generate(c,cfg['smoke_seed'],'training',c['training_speed'],short)
    endpoint=engine.fl.Client([dict(speed=c['training_speed'],applied_input=arrays['steering'],measured_yaw=arrays['state'][:,1])],
                              c['geometry_m'],engine.original.base.settings(short))
    q=np.log(c['physical_parameters']);res,jac=endpoint.residual(q,True)
    assert np.max(abs(res))<1e-10
    direction=np.array([.3,-.2,.1,0,.2,-.1]);h=1e-5
    np.testing.assert_allclose((endpoint.residual(q+h*direction)-endpoint.residual(q-h*direction))/(2*h),
                               jac@direction,rtol=2e-5,atol=1e-6)
    fit=endpoint.fit(q+1e-3,np.log(short['nominal_parameters']),short['sharing']['weights'],max_nfev=20)
    assert fit['available'] and fit['objective']<=fit['initial_objective']
    assert routing.coverage_guard.prediction_source(21,[13,29])['source_method']=='LearnedGroups'
    assert routing.coverage_guard.prediction_source(21,[13,13])['source_method']=='SharedPrior'
    with tempfile.TemporaryDirectory() as directory:
        target=Path(directory)/'roundtrip.json';storage.atomic_json(target,dict(label='Compact / Sport / SUV — β'))
        assert storage.read_checkpoint(target)['label'].endswith('β')
    with engine_scope():
        assert engine.PREFIX==PREFIX and engine.RAW==RAW
    return dict(status='smoke_passed',smoke_seed=cfg['smoke_seed'],spawn_worker=True,
                analytic_jacobian_checked=True,production_fits=0,production_test_predictions=0)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['preflight','smoke','freeze','run','analyze','restore'])
    parser.add_argument('--workers',type=int,default=5)
    args=parser.parse_args()
    if args.workers<1:
        parser.error('--workers must be positive')
    cfg=preflight()
    if args.command=='preflight':
        print(json.dumps(dict(status='preflight_passed',fleets=10,vehicles=180,paired_targets=60,
            conditions=cfg['conditions'],primary_cases=720,test_records=3360,job_checkpoints=len(expected_checkpoints(cfg)),
            rule=cfg['rule'],requires_freeze=True,new_fits=0)))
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
        import analyze_cfl_coverage_confirmation
        analyze_cfl_coverage_confirmation.analyze(cfg,sys.modules[__name__])
    else:
        require_lock(identity())
        with workflow_lock():
            engine.restore(cfg,PHASE)


if __name__=='__main__':
    main()
