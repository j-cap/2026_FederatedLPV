r"""Post-hoc coverage routing of frozen forecasts; no fitting or simulation.

python code\experiments\paper_cfl_coverage_guard_posthoc.py preflight
python code\experiments\paper_cfl_coverage_guard_posthoc.py run
python code\experiments\paper_cfl_coverage_guard_posthoc.py analyze
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'code/src'),str(ROOT/'code/experiments')]
import numpy as np
import pandas as pd
import paper_cfl_learned_groups as fitted
from federated_lpv import coverage_guard

PREFIX='paper_cfl_coverage_guard_posthoc'
CONFIG=ROOT/'code/config'/f'{PREFIX}.json'
OUT=ROOT/'results/tables'
RAW=ROOT/'results/data'/PREFIX
REPORT=ROOT/'report/cfl_coverage_guard_posthoc.html'
CASE_KEYS=['cohort','condition','seed','client','speed','probe']
ROUTE_KEYS=CASE_KEYS[:-1]
METHODS=['LocalOE','NominalPrior','SharedPrior','MixedGroups','LearnedGroups','CoverageGuard','OracleFamily']
storage=fitted.storage
file_hash=fitted.file_hash


def preflight():
    cfg=json.loads(CONFIG.read_text(encoding='utf-8'))
    assert cfg['study_kind']=='posthoc_diagnostic' and not cfg['pool_cohorts']
    assert cfg['cohorts']==['development','confirmation']
    assert cfg['rule']==dict(inside_method='LearnedGroups',outside_method='SharedPrior',
        support='closed_interval_of_assigned_group_training_speeds',speed_atol_mps=1e-10)
    for name,sha in cfg['source_sha256'].items():
        if file_hash(ROOT/name)!=sha:
            raise ValueError(f'Frozen source changed: {name}')
    return cfg


def identity():
    return dict(files={p.relative_to(ROOT).as_posix():file_hash(p)
                       for p in [CONFIG,Path(__file__),Path(coverage_guard.__file__)]},
                runtime=fitted.identity()['runtime'])


def path(kind):
    return OUT/f'{PREFIX}_{kind}.json'


def source_metadata(cohort):
    # Whitelist public metadata before returning anything to the router.
    if cohort=='development':
        fleets=json.loads(fitted.original.CONFIG.read_text(encoding='utf-8'))['fleets']
    else:
        fleets=json.loads(fitted.CONFIG.read_text(encoding='utf-8'))['confirmation_fleets']
    return {f['seed']:{c['client']:float(c['training_speed']) for c in f['clients']} for f in fleets}


def read_source(cfg,cohort):
    execution=storage.read_checkpoint(fitted.summary_path(cohort,'execution'))
    analysis=storage.read_checkpoint(fitted.summary_path(cohort,'analysis'))
    assert execution['status']=='execution_complete' and analysis['status']=='analysis_complete'
    assert execution['provenance']==analysis['provenance']
    assert execution['provenance']['files']==fitted.identity()['files']
    assert file_hash(fitted.summary_path(cohort,'execution'))==analysis['execution_sha256']
    locked={**execution['source_sha256'],**analysis['output_sha256']}
    for name,sha in locked.items():
        if file_hash(ROOT/name)!=sha:
            raise ValueError(f'Source evidence changed: {name}')
    frame=pd.read_csv(fitted.OUT/f'{fitted.PREFIX}_{cohort}_cases.csv')
    keys=['condition','seed','client','speed','probe']
    assert not frame.duplicated(keys+['method']).any()
    assert set(frame.method)==set(fitted.METHODS+['Exact'])
    assert frame.groupby(keys).size().eq(7).all()
    assert np.isfinite(frame[['yaw_rmse_deg_s','beta_rmse_deg']]).all().all()
    metadata=source_metadata(cohort)
    assert set(frame.seed)==set(metadata)
    catalog={}
    for condition in ['complement','same13']:
        for seed,original_speeds in metadata.items():
            speeds={k:(v if condition=='complement' else 13.) for k,v in original_speeds.items()}
            selection=storage.read_checkpoint(fitted.checkpoint_path(cohort,condition,seed,'selection','LearnedGroups'))
            group=storage.read_checkpoint(fitted.checkpoint_path(cohort,condition,seed,'group',selection['choice']['selected']))
            assert group['state']['status']=='converged'
            assert set(group['client_ids'])==set(speeds)
            assigned=dict(zip(group['client_ids'],group['state']['assignments']))
            assert len(assigned)==len(speeds)
            for client,g in assigned.items():
                catalog[(condition,seed,client)]=dict(group=int(g),
                    group_speeds=[speeds[k] for k,h in assigned.items() if h==g],fleet_speeds=list(speeds.values()))
    return frame,catalog,analysis


def make_routes(frame,catalog,cohort,atol=1e-10):
    """Decisions consume identifiers and query speed, never output/error columns."""
    metadata=frame[['condition','seed','client','speed']].drop_duplicates().sort_values(['condition','seed','client','speed'])
    rows=[]
    for condition,seed,client,speed in metadata.itertuples(index=False,name=None):
        entry=catalog[(condition,seed,client)]
        choice=coverage_guard.prediction_source(speed,entry['group_speeds'],atol)
        fleet_low,fleet_high=min(entry['fleet_speeds']),max(entry['fleet_speeds'])
        rows.append(dict(cohort=cohort,condition=condition,seed=int(seed),client=client,speed=float(speed),
            group=entry['group'],outside_fleet_support=not(fleet_low-atol<=speed<=fleet_high+atol),**choice))
    return pd.DataFrame(rows)


def apply_routes(frame,routes,cohort):
    """Replay the selected whole-case error; routing is constant over both probes."""
    source=frame.copy()
    source['cohort']=cohort
    if source.duplicated(CASE_KEYS+['method']).any():
        raise ValueError('Duplicate source forecast')
    if routes.duplicated(ROUTE_KEYS).any():
        raise ValueError('Duplicate route')
    cases=source[CASE_KEYS].drop_duplicates()
    chosen=cases.merge(routes,on=ROUTE_KEYS,how='left',validate='many_to_one')
    if chosen.source_method.isna().any():
        raise ValueError('Missing source route')
    guarded=chosen.merge(source,left_on=CASE_KEYS+['source_method'],right_on=CASE_KEYS+['method'],
                         how='left',validate='one_to_one')
    if guarded.method.isna().any():
        raise ValueError('Selected frozen prediction is missing')
    if not guarded.optimizer_status.eq('converged').all():
        raise ValueError('Guard source model is not converged')
    guarded['method']='CoverageGuard'
    return guarded


def atomic_csv(target,frame):
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',newline='',prefix=target.name+'.',suffix='.tmp',
                                     dir=target.parent,delete=False) as stream:
        pending=Path(stream.name)
        frame.to_csv(stream,index=False,lineterminator='\n')
        stream.flush();os.fsync(stream.fileno())
    storage.replace_pending(pending,target)


@contextmanager
def stage_lock(stage):
    RAW.mkdir(parents=True,exist_ok=True)
    with (RAW/f'{stage}.lock').open('a+b') as stream:
        if stream.tell()==0:
            stream.write(b'0');stream.flush()
        stream.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(stream.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name=='nt':
                msvcrt.locking(stream.fileno(),msvcrt.LK_UNLCK,1)
            else:
                fcntl.flock(stream.fileno(),fcntl.LOCK_UN)


def run(cfg):
    provenance=identity()
    with stage_lock('run'):
        if path('execution').exists():
            p=storage.read_checkpoint(path('execution'))
            if p['provenance']['files']!=provenance['files']:
                raise ValueError('Routing code/protocol changed; original checkpoint preserved')
            for name,sha in p['output_sha256'].items():
                if file_hash(ROOT/name)!=sha:
                    raise ValueError('Saved routing table changed')
            print(json.dumps(dict(status='routing_already_complete',study_kind='posthoc_diagnostic')))
            return
        before={ROOT/name:file_hash(ROOT/name) for name in cfg['source_sha256']}
        frames=[]
        for cohort in cfg['cohorts']:
            source,catalog,_=read_source(cfg,cohort)
            frames.append(make_routes(source,catalog,cohort,cfg['rule']['speed_atol_mps']))
        routes=pd.concat(frames,ignore_index=True)
        target=OUT/f'{PREFIX}_routes.csv'
        atomic_csv(target,routes)
        assert before=={p:file_hash(p) for p in before}
        storage.atomic_json(path('execution'),dict(status='routing_complete',study_kind='posthoc_diagnostic',
            independent_confirmation=False,provenance=provenance,source_sha256=cfg['source_sha256'],
            route_count=len(routes),new_optimizer_calls=0,new_simulations=0,
            output_sha256={target.relative_to(ROOT).as_posix():file_hash(target)}))
        print(json.dumps(dict(status='routing_complete',route_count=len(routes),
            next='Commit and push routes/checkpoint, then run analyze.')))


def interval(values,cfg):
    values=np.asarray(values,float)
    spec=cfg['bootstrap']
    rng=np.random.default_rng(spec['seed'])
    indices=rng.integers(0,len(values),size=(spec['repetitions'],len(values)))
    return np.quantile(values[indices].mean(axis=1),[.025,.975]).tolist()


def summarize(v,pair,cfg):
    fleet=v.groupby('seed')[METHODS].mean()
    mean=fleet.mean()
    comparisons={}
    for control in ['LearnedGroups','SharedPrior','NominalPrior','LocalOE','MixedGroups']:
        delta=fleet[control]-fleet.CoverageGuard
        comparisons[control]=dict(mean_reduction_deg_s=float(delta.mean()),
            gain_percent=float(100*(1-mean.CoverageGuard/mean[control])),
            fleets_improved=int((delta>0).sum()),vehicles_improved=int((v.CoverageGuard<v[control]).sum()),
            descriptive_fleet_interval_deg_s=interval(delta,cfg))
    pm=pair.groupby('method')[['complement','same13']].mean()
    guard_pair=pair[pair.method=='CoverageGuard'].groupby('seed')[['complement','same13']].mean()
    contrast=guard_pair.same13-guard_pair.complement
    family=v.groupby('family')[METHODS].mean()
    gap=float(mean.SharedPrior-mean.OracleFamily)
    return dict(means_deg_s=mean.to_dict(),comparisons=comparisons,
        oracle_gain_fraction_retained=float((mean.SharedPrior-mean.CoverageGuard)/gap) if gap>0 else None,
        paired_condition_means_deg_s=pm.to_dict(orient='index'),
        paired_guard_coverage=dict(gain_percent=float(100*(1-guard_pair.complement.mean()/guard_pair.same13.mean())),
            fleets_improved=int((contrast>0).sum()),descriptive_fleet_interval_deg_s=interval(contrast,cfg)),
        family_means_deg_s=family.to_dict(orient='index'),
        quantiles_deg_s={str(k):x for k,x in v[METHODS].quantile([.5,.9,.95,1]).to_dict(orient='index').items()})


def analyze(cfg):
    provenance=identity()
    with stage_lock('analyze'):
        execution=storage.read_checkpoint(path('execution'))
        if execution['provenance']['files']!=provenance['files']:
            raise ValueError('Routing code/protocol changed')
        for name,sha in execution['output_sha256'].items():
            if file_hash(ROOT/name)!=sha:
                raise ValueError('Routing checkpoint changed')
        routes=pd.read_csv(OUT/f'{PREFIX}_routes.csv')
        all_vehicles,all_pairs,all_regions,all_routing,all_fallbacks=[],[],[],[],[]
        summaries={}
        for cohort in cfg['cohorts']:
            source,catalog,original_analysis=read_source(cfg,cohort)
            actual=routes[routes.cohort==cohort].reset_index(drop=True)
            expected=make_routes(source,catalog,cohort,cfg['rule']['speed_atol_mps'])
            pd.testing.assert_frame_equal(actual,expected,check_dtype=False,check_exact=False,rtol=1e-12,atol=1e-12)
            guarded=apply_routes(source,actual,cohort)
            base=source[source.method!='Exact'].copy();base['cohort']=cohort
            combined=pd.concat([base,guarded[base.columns]],ignore_index=True)
            primary=combined[(combined.condition=='complement')&(combined.region=='peer_observed')]
            assert primary.groupby(['seed','client','method']).size().eq(4).all()
            vehicles=primary.groupby(['cohort','seed','client','family','training_speed','method']).yaw_rmse_deg_s.mean().unstack('method')[METHODS].reset_index().rename_axis(columns=None)
            paired=combined[(combined.original_training_speed==13)&combined.speed.isin([21,29])]
            assert paired.groupby(['condition','seed','client','method']).size().eq(4).all()
            pair=paired.groupby(['cohort','seed','client','family','method','condition']).yaw_rmse_deg_s.mean().unstack('condition').reset_index().rename_axis(columns=None)
            region=combined.groupby(['cohort','condition','seed','client','region','method']).yaw_rmse_deg_s.mean().groupby(['cohort','condition','seed','region','method']).mean().reset_index()
            route_counts=guarded.groupby(['cohort','condition','region','source_method','outside_fleet_support']).size().rename('case_count').reset_index()
            fallback=guarded[(guarded.condition=='complement')&(guarded.region=='peer_observed')&(guarded.source_method=='SharedPrior')]
            all_vehicles.append(vehicles);all_pairs.append(pair);all_regions.append(region);all_routing.append(route_counts)
            all_fallbacks.append(fallback[CASE_KEYS+['family','group','support_min_mps','support_max_mps','source_method','yaw_rmse_deg_s']])
            result=summarize(vehicles,pair,cfg)
            result.update(independent_confirmation=False,original_source_decision=original_analysis['decision'],
                primary_fallback_case_count=len(fallback),
                primary_fallback_clients=fallback[['seed','client','family']].drop_duplicates().to_dict(orient='records'),
                total_case_count=len(guarded),fallback_case_count=int(guarded.source_method.eq('SharedPrior').sum()))
            summaries[cohort]=result
        vehicles=pd.concat(all_vehicles,ignore_index=True)
        frames=dict(vehicles=vehicles,
            fleets=vehicles.groupby(['cohort','seed'])[METHODS].mean().reset_index(),
            families=vehicles.groupby(['cohort','seed','family'])[METHODS].mean().reset_index(),
            paired_vehicles=pd.concat(all_pairs,ignore_index=True),
            paired_fleets=pd.concat(all_pairs,ignore_index=True).groupby(['cohort','seed','method'])[['complement','same13']].mean().reset_index(),
            regions=pd.concat(all_regions,ignore_index=True),routing_counts=pd.concat(all_routing,ignore_index=True),
            primary_fallbacks=pd.concat(all_fallbacks,ignore_index=True))
        outputs=[]
        for name,frame in frames.items():
            target=OUT/f'{PREFIX}_{name}.csv';atomic_csv(target,frame);outputs.append(target)
        sections=[]
        for cohort,s in summaries.items():
            mean=pd.Series(s['means_deg_s'],name='Mean yaw-rate RMSE [deg/s]').to_frame()
            pair=pd.DataFrame.from_dict(s['paired_condition_means_deg_s'],orient='index')
            sections.append(f'<h2>{cohort}: primary unseen-speed prediction</h2><div class="scroll">{mean.to_html(border=0)}</div>'
                f'<p>Primary forecasts falling back: {s["primary_fallback_case_count"]}. Client list: {s["primary_fallback_clients"]}.</p>'
                f'<h3>Paired low-speed targets</h3><div class="scroll">{pair.to_html(border=0)}</div>'
                f'<h3>Descriptive comparisons</h3><pre>{json.dumps(s["comparisons"],indent=2)}</pre>')
        report='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Coverage safeguard: post-hoc diagnostic</title><style>body{font:17px/1.6 system-ui;background:#edf2f5;color:#193443}main{max-width:1080px;margin:auto;background:white;padding:30px}table{border-collapse:collapse;width:100%;font-size:14px}td,th{padding:9px;border-bottom:1px solid #ddd;text-align:left}.scroll{overflow:auto}pre{white-space:pre-wrap}.note{background:#fff0d6;padding:16px}</style><main>
<h1>Coverage safeguard: post-hoc diagnostic</h1><p class="note">This rule was proposed after inspecting the failed confirmation. All intervals are descriptive. No new confirmation or change to the original failed decision is claimed.</p>
<p>Use LearnedGroups inside the closed interval of its assigned group's training speeds; otherwise use the same vehicle's frozen SharedPrior prediction. Apply the rule to both conditions and all speeds. Only group membership, observed training speeds and the requested speed enter routing.</p>
<p>A single observed speed supports that speed only. Bracketing speeds support interpolation. Beyond the full fleet's observed range every group falls back to SharedPrior; that baseline is also extrapolating, so the guard is not an accuracy or safety certificate.</p>
'''+''.join(sections)+f'''<h2>Routing and primary fallback cases</h2><div class="scroll">{frames['routing_counts'].to_html(index=False,border=0)}{frames['primary_fallbacks'].to_html(index=False,border=0)}</div>
<h2>Interpretation limits</h2><p>Check both sides of the paired comparison: falling back can improve the complementary condition and worsen the same-speed condition. A larger coverage contrast alone is not evidence that every prediction improves. Family means, tails and regions are saved separately. The source confirmation's incomplete oracle references remain labelled in its original report. SharedPrior and selected LearnedGroups forecasts used by this guard are converged.</p>
<p>Stored whole-case errors can be replayed exactly because speed and routing are constant within each test case. This does not test switching models during a changing-speed rollout, closed-loop stability or real nonlinear model mismatch. Original models, assignments, source cases and frozen results are unchanged. No optimizer or simulator is called.</p></main></html>'''
        REPORT.parent.mkdir(parents=True,exist_ok=True);REPORT.write_text(report,encoding='utf-8',newline='\n');outputs.append(REPORT)
        for name,sha in cfg['source_sha256'].items():
            assert file_hash(ROOT/name)==sha
        storage.atomic_json(path('analysis'),dict(status='posthoc_diagnostic_complete',study_kind='posthoc_diagnostic',
            independent_confirmation=False,provenance=execution['provenance'],analysis_runtime=provenance['runtime'],
            execution_sha256=file_hash(path('execution')),cohorts=summaries,new_optimizer_calls=0,new_simulations=0,
            output_sha256={p.relative_to(ROOT).as_posix():file_hash(p) for p in outputs}))
        print(json.dumps(dict(status='posthoc_diagnostic_complete',independent_confirmation=False,
            cohorts={k:dict(means_deg_s=v['means_deg_s'],primary_fallback_case_count=v['primary_fallback_case_count'])
                     for k,v in summaries.items()},report=str(REPORT)),indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['preflight','run','analyze'])
    args=parser.parse_args();cfg=preflight()
    if args.command=='preflight':
        print(json.dumps(dict(status='preflight_passed',study_kind='posthoc_diagnostic',
            independent_confirmation=False,cohorts=cfg['cohorts'],new_optimizer_calls=0,new_simulations=0)))
    elif args.command=='run':
        run(cfg)
    else:
        analyze(cfg)


if __name__=='__main__':
    main()
