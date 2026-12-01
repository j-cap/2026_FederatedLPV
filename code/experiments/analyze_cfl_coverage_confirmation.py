"""Read frozen fresh-fleet checkpoints without fitting or simulation."""
from __future__ import annotations

import html
import json

import numpy as np
import pandas as pd


def collect(cfg,study,provenance):
    e=study.engine
    rows=[];assignments=[];optimization=[];local_audit=[];routes=[]
    training_ok={c:True for c in cfg['conditions']}
    with study.engine_scope():
        for condition in cfg['conditions']:
            with e.scenario(cfg,study.PHASE,condition) as flat:
                scoped=dict(cfg,flat=flat)
                for fleet in cfg['confirmation_fleets']:
                    seed=fleet['seed'];truth={c['client']:c for c in fleet['clients']}
                    for c in e.original.fleet_for(flat,seed)['clients']:
                        local=e.load(study.checkpoint(condition,seed,'local',c['client']),provenance,False)
                        if local['status']!='complete':
                            raise ValueError('Incomplete local fit')
                        if condition=='same13' and truth[c['client']]['training_speed']==13:
                            paired=e.load(study.checkpoint('complement',seed,'local',c['client']),provenance,False)
                            if any(local[k]!=paired[k] for k in ['data','local','prior']):
                                raise ValueError('Paired target training record or local fit changed')
                        training_ok[condition] &= bool(local['data']['operating_checks_passed'])
                        for method in ['local','prior']:
                            fit=local[method]
                            ok=bool(fit['available'] and fit['optimizer_converged'])
                            training_ok[condition] &= ok
                            local_audit.append(dict(condition=condition,seed=seed,client=c['client'],method=method,
                                converged=ok,nfev=fit['nfev'],reused='reused_from' in local,near_bound=json.dumps(fit['near_bound'])))
                    selection=e.load(study.checkpoint(condition,seed,'selection','LearnedGroups'),provenance,False)
                    candidates={f'LearnedGroups_r{r}':e.load(study.checkpoint(condition,seed,'group',f'LearnedGroups_r{r}'),provenance,False)
                                for r in cfg['learned']['restart_seeds']}
                    if selection['choice']!=e.choose_restart(candidates):
                        raise ValueError('Selection differs from the frozen training-only rule')
                    for key in study.group_keys(fleet,cfg):
                        p=e.load(study.checkpoint(condition,seed,'group',key),provenance,False)
                        state=p['state'];is_learned=key.startswith('LearnedGroups_')
                        if p['status']!='complete' or state['pending']:
                            raise ValueError('Incomplete group optimization')
                        optimization.append(dict(condition=condition,seed=seed,group=key,
                            selected=(key==selection['choice']['selected'] if is_learned else True),
                            operational=not key.startswith('OracleFamily_'),status=state['status'],
                            rounds=state['round'],objective=state['history'][-1]['objective'],
                            communication_float64=state['communication_float64'],active_groups=len(set(state['assignments']))))
                    selected=candidates[selection['choice']['selected']]
                    labels=selected['state']['assignments']
                    families=[truth[k]['family'] for k in selected['client_ids']]
                    speeds=[truth[k]['training_speed'] if condition=='complement' else 13 for k in selected['client_ids']]
                    for i,key in enumerate(selected['client_ids']):
                        assignments.append(dict(condition=condition,seed=seed,client=key,family=truth[key]['family'],
                            training_speed=speeds[i],group=labels[i],selected_restart=selection['choice']['selected'],
                            family_ari=e.adjusted_rand_score(families,labels),speed_ari=e.adjusted_rand_score(speeds,labels)))
                    saved=e.load(study.checkpoint(condition,seed,'routing','CoverageGuard'),provenance,False)
                    expected=study.route_payload(cfg,condition,seed,provenance,False)
                    if saved['rows']!=expected['rows'] or saved['parents']!=expected['parents']:
                        raise ValueError('Routing no longer matches training-speed metadata')
                    routes.extend(saved['rows'])
                    for key in e.target_ids(cfg,study.PHASE,seed,condition):
                        c=e.original.client_for(flat,seed,key)
                        _,_,parents=e.parameters(seed,c,scoped,provenance,False)
                        p=e.load(study.checkpoint(condition,seed,'eval',key),provenance,False)
                        expected_cases={f'v{v}_{probe}' for v in flat['evaluation_speeds'] for probe in ['slow','broadband']}
                        if p['status']!='complete' or p['parents']!=parents or set(p['cases'])!=expected_cases:
                            raise ValueError('Incomplete or stale evaluation')
                        for record in p['cases'].values():
                            if set(record['methods'])!=set(e.METHODS+['Exact']):
                                raise ValueError('Missing source method')
                            if record['methods']['Exact']['yaw_rmse_deg_s']>1e-10:
                                raise ValueError('Exact-model numerical reference failed')
                            for method,metrics in record['methods'].items():
                                errors=np.array([metrics['yaw_rmse_deg_s'],metrics['beta_rmse_deg']])
                                if not np.isfinite(errors).all() or (errors<0).any():
                                    raise ValueError('Nonfinite or negative error; no exclusions allowed')
                                rows.append(dict(cohort=study.COHORT,condition=condition,seed=seed,client=key,
                                    family=truth[key]['family'],original_training_speed=truth[key]['training_speed'],
                                    training_speed=c['training_speed'],speed=record['speed'],probe=record['probe'],
                                    region=record['region'],operating_checks_passed=record['operating_checks_passed'],method=method,**metrics))
    return pd.DataFrame(rows),pd.DataFrame(routes),pd.DataFrame(assignments),pd.DataFrame(optimization),pd.DataFrame(local_audit),training_ok


def replay(source,routes,study):
    keys=study.routing.CASE_KEYS;route_keys=study.routing.ROUTE_KEYS
    if source.duplicated(keys+['method']).any() or routes.duplicated(route_keys).any():
        raise ValueError('Duplicate source forecast or routing decision')
    chosen=source[keys].drop_duplicates().merge(routes,on=route_keys,how='left',validate='many_to_one')
    if chosen.source_method.isna().any():
        raise ValueError('Missing route')
    guard=chosen.merge(source,left_on=keys+['source_method'],right_on=keys+['method'],how='left',validate='one_to_one')
    if guard.method.isna().any():
        raise ValueError('Missing selected forecast')
    # Preserve a failed source's status: never repair convergence using test data.
    # The numerical gate then fails while its observed errors remain reportable.
    guard['method']='CoverageGuard'
    return guard


def comparison(control,test,cfg,study):
    if not control.index.equals(test.index) or not np.isfinite([control,test]).all():
        raise ValueError('Unpaired or nonfinite fleet comparison')
    delta=control-test
    return dict(gain_percent=float(100*(1-test.mean()/control.mean())),
        absolute_reduction_deg_s=float(delta.mean()),fleets_improved=int((delta>0).sum()),
        fleet_bootstrap_ci_deg_s=study.engine.paired_interval(delta,cfg))


def decision(fleets,pairs,quality,cfg,study):
    screen=cfg['screen'];threshold=screen['confirmation_min_fleets_improved']
    comparisons={m:comparison(fleets[m],fleets.CoverageGuard,cfg,study)
                 for m in ['SharedPrior','NominalPrior','LocalOE','MixedGroups','LearnedGroups']}
    primary=quality['primary_operational']
    for name in screen['primary_controls']:
        c=comparisons[name]
        primary &= c['gain_percent']>=screen['min_gain_percent'] and c['fleets_improved']>=threshold and c['fleet_bootstrap_ci_deg_s'][0]>0
    for name in screen['other_controls']:
        primary &= comparisons[name]['gain_percent']>0
    paired={m:pairs[pairs.method==m].set_index('seed')[cfg['conditions']].sort_index() for m in study.METHODS}
    coverage={name:comparison(paired[m].same13,paired['CoverageGuard'].complement,cfg,study)
              for name,m in [('guarded_same13','CoverageGuard'),('unguarded_same13','LearnedGroups')]}
    coverage_passed=quality['paired_operational'] and all(c['gain_percent']>screen['coverage_min_gain_percent'] and
        c['fleets_improved']>=threshold and c['fleet_bootstrap_ci_deg_s'][0]>0 for c in coverage.values())
    incremental=comparisons['LearnedGroups']
    means=fleets.mean();gap=float(means.SharedPrior-means.OracleFamily)
    return dict(status=('guarded_sharing_and_coverage_confirmed' if primary and coverage_passed else
                        'guarded_sharing_confirmed' if primary else 'primary_not_confirmed'),
        primary_confirmed=bool(primary),complementary_coverage_confirmed=bool(coverage_passed),
        incremental_guard_improvement_confirmed=bool(quality['primary_operational'] and incremental['fleet_bootstrap_ci_deg_s'][0]>0),
        primary_comparisons=comparisons,coverage_comparisons=coverage,quality=quality,
        oracle_gain_fraction_retained=float((means.SharedPrior-means.CoverageGuard)/gap)
            if gap>0 and quality['primary_oracle_reference'] else None,
        interpretation='Fresh fleets only. Primary sharing, paired coverage and incremental safeguard benefit are separate claims. Family, tail and extrapolation outcomes always accompany the means.')


def analyze(cfg,study):
    provenance=study.identity();study.require_lock(provenance,strict_runtime=False)
    with study.workflow_lock():
        execution=study.verify_execution(provenance)
        expected_sources={p.relative_to(study.ROOT).as_posix() for p in study.expected_checkpoints(cfg)}
        expected_sources.add(study.summary('evaluation_freeze').relative_to(study.ROOT).as_posix())
        if set(execution['source_sha256'])!=expected_sources:
            raise ValueError('Execution source inventory is incomplete or unexpected')
        model_lock=study.storage.read_checkpoint(study.summary('evaluation_freeze'))
        if model_lock['provenance']!=execution['provenance'] or model_lock['confirmation_freeze_sha256']!=study.file_hash(study.summary('freeze')):
            raise ValueError('Pre-evaluation freeze no longer matches execution')
        for name,sha in model_lock['source_sha256'].items():
            if study.file_hash(study.ROOT/name)!=sha:
                raise ValueError('Models/routing changed after evaluation freeze')
        source,routes,assignments,optimization,local_audit,training_ok=collect(cfg,study,provenance)
        guarded=replay(source,routes,study)
        combined=pd.concat([source,guarded[source.columns]],ignore_index=True)
        expected_targets=sum(len(f['clients']) for f in cfg['confirmation_fleets'])
        expected_cases=sum(len(study.engine.target_ids(cfg,study.PHASE,f['seed'],c)) for f in cfg['confirmation_fleets']
                           for c in cfg['conditions'])*len(cfg['simulation']['evaluation_speeds'])*2
        if len(guarded)!=expected_cases or not source.groupby(study.routing.CASE_KEYS).size().eq(7).all():
            raise ValueError('Unexpected complete-case count')
        primary=combined[(combined.condition=='complement')&(combined.region=='peer_observed')&combined.method.isin(study.METHODS)]
        if not primary.groupby(['seed','client','method']).size().eq(4).all():
            raise ValueError('Primary target count changed')
        vehicles=primary.groupby(['seed','client','family','training_speed','method']).yaw_rmse_deg_s.mean().unstack('method')[study.METHODS].reset_index().rename_axis(columns=None)
        if len(vehicles)!=expected_targets:
            raise ValueError('Missing primary vehicle')
        fleet=vehicles.groupby('seed')[study.METHODS].mean()
        pair_cases=combined[(combined.original_training_speed==13)&combined.speed.isin([21,29])&combined.method.isin(study.METHODS)]
        if not pair_cases.groupby(['condition','seed','client','method']).size().eq(4).all():
            raise ValueError('Paired case count changed')
        pairs=pair_cases.groupby(['seed','client','family','method','condition']).yaw_rmse_deg_s.mean().unstack('condition').reset_index().rename_axis(columns=None)
        if pairs[cfg['conditions']].isna().any().any():
            raise ValueError('Unmatched paired target')
        unchanged=pairs[pairs.method.isin(['LocalOE','NominalPrior'])]
        np.testing.assert_allclose(unchanged.complement,unchanged.same13,rtol=1e-12,atol=1e-14)
        paired_fleets=pairs.groupby(['seed','method'])[cfg['conditions']].mean().reset_index()
        selected=optimization[optimization.selected]
        ops=selected[selected.operational]
        primary_ops=ops[ops.condition=='complement']
        comp=combined[combined.condition=='complement']
        oracle=selected[~selected.operational]
        quality=dict(primary_operational=bool(training_ok['complement'] and comp.operating_checks_passed.all() and primary_ops.status.eq('converged').all()),
            paired_operational=bool(all(training_ok.values()) and combined.operating_checks_passed.all() and ops.status.eq('converged').all()),
            primary_oracle_reference=bool(oracle[oracle.condition=='complement'].status.eq('converged').all()),
            all_oracle_references=bool(oracle.status.eq('converged').all()))
        verdict=decision(fleet,paired_fleets,quality,cfg,study)
        valid=combined[combined.method.isin(study.METHODS)]
        regions=valid.groupby(['condition','seed','client','region','method']).yaw_rmse_deg_s.mean().groupby(['condition','seed','region','method']).mean().reset_index()
        query_speeds=valid.groupby(['condition','seed','client','speed','method']).yaw_rmse_deg_s.mean().groupby(['condition','seed','speed','method']).mean().reset_index()
        fallback=guarded[guarded.source_method=='SharedPrior']
        frames=dict(cases=combined,vehicles=vehicles,fleets=fleet.reset_index(),
            families=vehicles.groupby(['seed','family'])[study.METHODS].mean().reset_index(),
            training_speeds=vehicles.groupby(['seed','training_speed'])[study.METHODS].mean().reset_index(),
            quantiles=vehicles[study.METHODS].quantile(cfg['secondary_checks']['primary_quantiles']).rename_axis('quantile').reset_index(),
            fleet_quantiles=vehicles.groupby('seed')[study.METHODS].quantile(cfg['secondary_checks']['primary_quantiles']).rename_axis(['seed','quantile']).reset_index(),
            paired_vehicles=pairs,paired_fleets=paired_fleets,regions=regions,query_speeds=query_speeds,
            routes=routes,routing_counts=guarded.groupby(['condition','speed','source_method','outside_fleet_support']).size().rename('case_count').reset_index(),
            primary_fallbacks=fallback[(fallback.condition=='complement')&(fallback.region=='peer_observed')],
            optimization=optimization,assignments=assignments,local_audit=local_audit)
        outputs=[]
        for name,frame in frames.items():
            target=study.OUT/f'{study.PREFIX}_{name}.csv';study.routing.atomic_csv(target,frame);outputs.append(target)
        table=lambda x:x.to_html(index=False,border=0,float_format=lambda v:f'{v:.6g}')
        means=fleet.mean().rename('Mean yaw-rate RMSE [deg/s]').rename_axis('method').reset_index()
        families=vehicles.groupby('family')[study.METHODS].mean().reset_index()
        paired_mean=pairs.groupby('method')[cfg['conditions']].mean().reset_index()
        failed=selected[selected.status!='converged']
        report='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Fresh-fleet coverage safeguard confirmation</title><style>body{font:17px/1.6 system-ui;color:#183342;background:#edf2f5}main{max-width:1120px;margin:auto;background:white;padding:28px}table{border-collapse:collapse;font-size:14px;width:100%}td,th{padding:8px;border-bottom:1px solid #ddd;text-align:left}.scroll{overflow:auto}pre{white-space:pre-wrap}.note{background:#fff1d9;padding:14px}</style><main>
<h1>Fresh-fleet coverage safeguard confirmation</h1>
<p>New fleets only; earlier development and failed confirmation results are not pooled. Fitting, training-only restart selection and the speed-interval routing rule were locked before execution. Models and routes for both conditions were frozen before opening test forecasts.</p>
'''+f'<p><b>Result: {html.escape(verdict["status"])}</b></p>'
        report+=f'<h2>Primary unseen-speed prediction</h2><div class="scroll">{table(means)}{table(fleet.reset_index())}</div>'
        report+='<p>Four records per vehicle, averaged within vehicle and fleet. Independent replication units are fleets. The primary method is CoverageGuard. Comparisons with SharedPrior and NominalPrior require at least 5% mean improvement, 8/10 fleet wins and a positive lower 95% paired fleet bootstrap bound; pooled LocalOE and MixedGroups must also improve.</p>'
        report+=f'<h2>Separate decisions and numerical checks</h2><pre>{html.escape(json.dumps(verdict,indent=2))}</pre>'
        report+=f'<h2>Matched low-speed targets</h2><div class="scroll">{table(paired_mean)}</div>'
        report+='<p class="note">Coverage support must beat both guarded and unguarded same-speed comparators. Show both conditions: changing the fallback comparator can increase their contrast without improving the complementary condition. Incremental benefit over unguarded LearnedGroups is a separate endpoint; a primary sharing result alone does not establish that the safeguard itself helped.</p>'
        report+=f'<h2>Families and primary error distribution</h2><div class="scroll">{table(families)}{table(frames["quantiles"])}</div>'
        report+=f'<h2>All query speeds, including 9/33 m/s</h2><div class="scroll">{table(query_speeds.groupby(["condition","speed","method"]).yaw_rmse_deg_s.mean().unstack("method").reset_index())}</div>'
        report+=f'<h2>Routing and primary fallback cases</h2><div class="scroll">{table(frames["routing_counts"])}{table(frames["primary_fallbacks"][["seed","client","family","speed","probe","source_method","yaw_rmse_deg_s"]])}</div>'
        report+=f'<h2>Selected fits with convergence failures</h2><div class="scroll">{table(failed)}</div>'
        report+='<p>OracleFamily is a privileged diagnostic reference, not an optimal bound. Its convergence is reported separately and never repairs or vetoes the operational comparisons. Unconverged operational source fits fail the relevant numerical gate; no vehicle is excluded. No passing family, tail or extrapolation guarantee is inferred from a fleet-average gain. The matched tanh/relaxation plant, known geometry and constant-speed forecast cases do not establish Pacejka mismatch tolerance, within-rollout switching behavior or closed-loop benefit.</p></main></html>'
        study.REPORT.parent.mkdir(parents=True,exist_ok=True)
        study.REPORT.write_text(report,encoding='utf-8',newline='\n');outputs.append(study.REPORT)
        study.verify_execution(provenance)
        study.storage.atomic_json(study.summary('analysis'),dict(status='analysis_complete',study_kind='prospective_fleet_confirmation',
            independent_confirmation=True,previous_data_pooled=False,provenance=execution['provenance'],analysis_runtime=provenance['runtime'],
            execution_sha256=study.file_hash(study.summary('execution')),decision=verdict,means_deg_s=fleet.mean().to_dict(),
            primary_vehicles=len(vehicles),test_records=len(guarded),primary_fallback_cases=len(frames['primary_fallbacks']),
            primary_fallback_vehicles=frames['primary_fallbacks'][['seed','client']].drop_duplicates().to_dict(orient='records'),
            output_sha256={p.relative_to(study.ROOT).as_posix():study.file_hash(p) for p in outputs}))
        study.storage.atomic_json(study.summary('audit'),dict(status='frozen_evidence_verified',source_files_verified=len(execution['source_sha256']),
            whole_case_routing=True,exact_source_metrics_reused=True,selected_sources_retained_even_if_nonconverged=True,
            matched_target_data_and_local_fits_verified=True,training_only_selection_verified=True,pre_evaluation_routes_verified=True,
            source_execution_sha256=study.file_hash(study.summary('execution')),analysis_sha256=study.file_hash(study.summary('analysis')),
            fitting_runtime=execution['provenance']['runtime'],analysis_runtime=provenance['runtime'],new_optimizer_calls=0,new_simulations=0))
        print(json.dumps(dict(status='analysis_complete',decision=verdict['status'],report=str(study.REPORT))))
