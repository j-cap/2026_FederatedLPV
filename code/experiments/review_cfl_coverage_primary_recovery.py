"""Audit and summarize archived primary forecasts without simulation or fitting.

python code/experiments/review_cfl_coverage_primary_recovery.py
Writes additive review artifacts only; frozen producer outputs stay unchanged.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

import paper_cfl_coverage_primary_recovery as run


def close(actual,expected):
    if isinstance(expected,dict):
        assert actual.keys()==expected.keys()
        for key in expected:close(actual[key],expected[key])
    elif isinstance(expected,list):
        assert len(actual)==len(expected)
        for a,b in zip(actual,expected):close(a,b)
    elif isinstance(expected,(int,float)) and not isinstance(expected,bool):
        np.testing.assert_allclose(actual,expected,rtol=1e-12,atol=1e-14)
    else:
        assert actual==expected,(actual,expected)


def main():
    cfg=run.preflight();identity=run.identity()
    freeze=run.require_lock(identity,False)
    execution=run.verify_execution(cfg,identity)
    analysis=run.storage.read_checkpoint(run.summary('analysis'))
    assert execution['provenance']==freeze['provenance']==analysis['provenance']
    assert execution['source_fitting_provenance']==analysis['source_fitting_provenance']==cfg['_fit_provenance']
    assert run.file_hash(run.summary('execution'))==analysis['execution_sha256']
    assert not analysis['decision']['full_confirmation_complete']
    assert analysis['decision']['paired_endpoint']=='unavailable'
    for name,sha in analysis['output_sha256'].items():
        assert run.file_hash(run.ROOT/name)==sha,name
    before={**cfg['source_evidence_sha256'],**execution['source_sha256'],**analysis['output_sha256'],
        **{p.relative_to(run.ROOT).as_posix():run.file_hash(p) for p in
           [run.summary('freeze'),run.summary('execution'),run.summary('analysis')]}}
    for seed,client in run.targets(cfg):
        p=run.load_evaluation(run.checkpoint(seed,client),identity,cfg['_fit_provenance'],False)
        assert p['status']=='complete' and p['evaluation_provenance']==execution['provenance']
        assert set(p['cases'])=={f'v{v}_{probe}' for v in cfg['_source_cfg']['simulation']['evaluation_speeds'] for probe in ['slow','broadband']}
    sc=copy.deepcopy(cfg['_source_cfg']);sc['conditions']=['complement']
    cases,routes,assignments,optim,local_audit,training_ok=run.scalar.collect(sc,run.PrimaryView(),cfg['_fit_provenance'])
    guarded=run.scalar.replay(cases,routes,run.source)
    keys=run.source.routing.CASE_KEYS
    for method in ['LearnedGroups','SharedPrior']:
        a=guarded[guarded.source_method==method]
        b=cases[cases.method==method]
        joint=a.merge(b,on=keys,suffixes=('_guard','_source'),validate='one_to_one')
        for metric in ['yaw_rmse_deg_s','beta_rmse_deg']:
            assert np.array_equal(joint[metric+'_guard'],joint[metric+'_source'])
    combined=pd.concat([cases,guarded[cases.columns]],ignore_index=True)
    saved=pd.read_csv(run.OUT/f'{run.PREFIX}_cases.csv')
    order=keys+['method']
    pd.testing.assert_frame_equal(combined.sort_values(order).reset_index(drop=True),
        saved[combined.columns].sort_values(order).reset_index(drop=True),check_dtype=False,check_exact=False,rtol=1e-12,atol=1e-14)
    assert combined.operating_checks_passed.all()
    assert len(guarded)==analysis['forecast_cases']==2520
    assert len(combined)==20160 and len(routes)==1260
    primary=combined[(combined.region=='peer_observed')&combined.method.isin(run.source.METHODS)]
    assert primary.groupby(['seed','client','method']).size().eq(4).all()
    vehicles=primary.groupby(['seed','client','family','training_speed','method']).yaw_rmse_deg_s.mean().unstack('method')[run.source.METHODS].reset_index().rename_axis(columns=None)
    assert len(vehicles)==analysis['primary_vehicles']==180
    old_v=pd.read_csv(run.OUT/f'{run.PREFIX}_vehicles.csv')
    pd.testing.assert_frame_equal(vehicles,old_v[vehicles.columns],check_dtype=False,check_exact=False,rtol=1e-12,atol=1e-14)
    fleets=vehicles.groupby('seed')[run.source.METHODS].mean()
    assert fleets.index.tolist()==cfg['_source_cfg']['confirmation_seeds']
    quality=bool(training_ok['complement'] and optim[optim.selected & optim.operational].status.eq('converged').all())
    verdict=run.primary_decision(fleets,quality,sc)
    close(verdict,analysis['decision']);close(fleets.mean().to_dict(),analysis['means_deg_s'])
    comparisons=pd.DataFrame([dict(control=m,**{k:v for k,v in c.items() if k!='fleet_bootstrap_ci_deg_s'},
        ci_lower_deg_s=c['fleet_bootstrap_ci_deg_s'][0],ci_upper_deg_s=c['fleet_bootstrap_ci_deg_s'][1],
        vehicles_improved=int((vehicles.CoverageGuard<vehicles[m]).sum()),vehicles_tied=int((vehicles.CoverageGuard==vehicles[m]).sum()))
        for m,c in verdict['comparisons'].items()])
    families=vehicles.groupby('family')[run.source.METHODS].mean().reset_index()
    families['guard_gain_vs_shared_percent']=100*(1-families.CoverageGuard/families.SharedPrior)
    families['fleet_wins_vs_shared']=[int((z.CoverageGuard<z.SharedPrior).sum()) for _,z in
        vehicles.groupby(['seed','family'])[run.source.METHODS].mean().reset_index().groupby('family')]
    fallback=guarded[(guarded.region=='peer_observed')&(guarded.source_method=='SharedPrior')]
    changed=vehicles[vehicles.CoverageGuard!=vehicles.LearnedGroups].copy()
    support=routes[['seed','client','group','support_min_mps','support_max_mps','group_distinct_speeds']].drop_duplicates()
    changed=changed.merge(support,on=['seed','client'],validate='one_to_one')
    changed=changed.merge(fallback.groupby(['seed','client']).size().rename('fallback_cases'),on=['seed','client'],validate='one_to_one')
    changed['guard_change_percent']=100*(changed.CoverageGuard/changed.LearnedGroups-1)
    assert len(changed)==6 and len(fallback)==analysis['primary_fallback_cases']==16
    valid=combined[combined.method.isin(run.source.METHODS)]
    region=valid.groupby(['seed','client','region','method'])[['yaw_rmse_deg_s','beta_rmse_deg']].mean().groupby(['seed','region','method']).mean()
    regions=region.groupby(['region','method']).mean().reset_index()
    extra=region.xs('fleet_extrapolation',level='region').yaw_rmse_deg_s.unstack('method').mean()
    assert np.isclose(extra.CoverageGuard,extra.SharedPrior,rtol=1e-14,atol=1e-16)
    worst=vehicles.loc[vehicles.CoverageGuard.idxmax()]
    worst_fleet=next(f for f in sc['confirmation_fleets'] if f['seed']==int(worst.seed))
    truth={c['client']:c for c in worst_fleet['clients']}
    selection=run.storage.read_checkpoint(run.source.checkpoint('complement',int(worst.seed),'selection','LearnedGroups'))
    selected_group=run.storage.read_checkpoint(run.source.checkpoint('complement',int(worst.seed),'group',selection['choice']['selected']))
    group=selected_group['state']['assignments'][selected_group['client_ids'].index(worst.client)]
    members=[dict(client=k,family=truth[k]['family'],training_speed=truth[k]['training_speed'])
        for k,g in zip(selected_group['client_ids'],selected_group['state']['assignments']) if g==group]
    group_speeds=[m['training_speed'] for m in members]
    quantiles=vehicles[run.source.METHODS].quantile([.5,.9,.95,1.])
    outputs=[]
    for name,frame in dict(comparisons=comparisons,families=families,guard_changes=changed,regions=regions).items():
        path=run.OUT/f'{run.PREFIX}_review_{name}.csv';run.source.routing.atomic_csv(path,frame);outputs.append(path)
    summary=dict(status='integrity_verified_primary_supported_paired_unavailable',
        input_manifest_sha256={p.relative_to(run.ROOT).as_posix():run.file_hash(p) for p in
            [run.CONFIG,run.summary('freeze'),run.summary('execution'),run.summary('analysis'),run.source.summary('failures')]},
        review_script_sha256=run.file_hash(Path(__file__)),review_runtime=identity['runtime'],
        evaluation_runtime=execution['provenance']['runtime'],source_fitting_runtime=cfg['_fit_provenance']['runtime'],
        source_files_verified=len(cfg['source_evidence_sha256']),evaluation_checkpoints_verified=len(execution['source_sha256']),
        producer_outputs_verified=len(analysis['output_sha256']),forecast_cases=len(guarded),case_method_rows=len(combined),primary_vehicles=len(vehicles),
        source_parents_and_training_only_selection_verified=True,exact_routed_metric_copy_verified=True,primary_metric_and_decision_recomputed=True,
        original_artifacts_unchanged=True,decision=verdict,means_deg_s=fleets.mean().to_dict(),
        unguarded_vs_shared=run.scalar.comparison(fleets.SharedPrior,fleets.LearnedGroups,sc,run.source),
        guard_changed_vehicles=len(changed),guard_vehicles_improved=int((changed.CoverageGuard<changed.LearnedGroups).sum()),
        guard_vehicles_worsened=int((changed.CoverageGuard>changed.LearnedGroups).sum()),
        guard_fleets_improved=int((fleets.CoverageGuard<fleets.LearnedGroups).sum()),guard_fleets_worsened=int((fleets.CoverageGuard>fleets.LearnedGroups).sum()),
        primary_quantiles_deg_s={str(k):v for k,v in quantiles.to_dict(orient='index').items()},
        worst_guard_vehicle={k:worst[k] for k in ['client','family']},
        worst_guard_vehicle_seed=int(worst.seed),worst_guard_vehicle_rmse_deg_s=float(worst.CoverageGuard),
        same_vehicle_shared_rmse_deg_s=float(worst.SharedPrior),same_vehicle_error_ratio=float(worst.CoverageGuard/worst.SharedPrior),
        worst_guard_group=dict(selected_restart=selection['choice']['selected'],group=int(group),members=members,
            support_min_mps=min(group_speeds),support_max_mps=max(group_speeds),family_labels_used_retrospectively=True),
        fleet_extrapolation_means_deg_s=extra.to_dict(),guard_extrapolation_change_vs_unguarded_percent=float(100*(extra.CoverageGuard/extra.LearnedGroups-1)),
        oracle_gain_fraction_retained=float((fleets.SharedPrior.mean()-fleets.CoverageGuard.mean())/(fleets.SharedPrior.mean()-fleets.OracleFamily.mean())),
        new_optimizer_calls=0,new_simulations=0,
        output_sha256={p.relative_to(run.ROOT).as_posix():run.file_hash(p) for p in outputs})
    assert all(run.file_hash(run.ROOT/name)==sha for name,sha in before.items())
    run.storage.atomic_json(run.summary('result_review'),summary)
    print(json.dumps({k:summary[k] for k in ['status','source_files_verified','evaluation_checkpoints_verified','forecast_cases','primary_vehicles','means_deg_s','unguarded_vs_shared','guard_vehicles_improved','guard_vehicles_worsened','guard_extrapolation_change_vs_unguarded_percent']},indent=2))


if __name__=='__main__':main()
