"""Audit the frozen ten-fleet result, including failures, without new fitting.

python code/experiments/analyze_cfl_confirmation_review.py
"""
from __future__ import annotations
import json
import math
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
import paper_cfl_learned_groups as run


def main():
    cfg=run.preflight()
    root,out=run.ROOT,run.OUT
    prefix=f'{run.PREFIX}_confirmation'
    paths={kind:run.summary_path('confirmation',kind) for kind in ['execution','analysis','freeze']}
    execution=run.storage.read_checkpoint(paths['execution'])
    analysis=run.storage.read_checkpoint(paths['analysis'])
    freeze=run.storage.read_checkpoint(paths['freeze'])
    assert execution['status']=='execution_complete' and freeze['status']=='confirmation_frozen'
    assert execution['provenance']==freeze['provenance']==analysis['provenance']
    assert execution['provenance']['files']==run.identity()['files']
    assert analysis['execution_sha256']==run.file_hash(paths['execution'])
    locked={**freeze['development_sha256'],**execution['source_sha256'],**analysis['output_sha256'],
            **{p.relative_to(root).as_posix():run.file_hash(p) for p in paths.values()}}
    for name,sha in locked.items():
        assert run.file_hash(root/name)==sha,f'Frozen evidence changed: {name}'
    assert len(execution['source_sha256'])==820
    assert len(freeze['development_sha256'])==260
    assert set(cfg['confirmation_seeds']).isdisjoint(cfg['simulation']['seeds'])
    payloads,hashes={},{}

    def checkpoint(path):
        if path.name in payloads:
            return payloads[path.name]
        p=run.storage.read_checkpoint(path)
        payloads[path.name]=p
        hashes[path.name]=run.file_hash(path)
        assert p['status']=='complete'
        for name,sha in p.get('parents',{}).items():
            checkpoint(out/name)
            assert hashes[name]==sha,f'Checkpoint parent changed: {name}'
        return p

    for name in execution['source_sha256']:
        p=checkpoint(root/name)
        assert p['provenance']==execution['provenance'],'Mixed fitting code or runtime'
    local_count=selected_fit_entries=0
    group_rows=[]
    for name,p in payloads.items():
        if '_local_' in name:
            local_count+=1
            assert p['data']['operating_checks_passed']
            for key in ['local','prior']:
                assert p[key]['available'] and p[key]['optimizer_converged']
                assert np.isfinite(p[key]['objective'])
                selected_fit_entries+=1
        elif '_group_' in name:
            s=p['state']
            assert s['status'] in ['converged','budget_exhausted'] and not s['pending']
            assert len(s['history'])==s['round']
            if s['status']=='converged':
                assert s['history'][-1]['all_local_optimizers_converged']
            else:
                assert s['round']==cfg['simulation']['sharing']['personal_max_rounds']
            values=np.array([h['objective'] for h in s['history']])
            assert np.all(np.diff(values)<=1e-6*np.maximum(1.,abs(values[:-1])))
            assert s['communication_float64']==len(p['client_ids'])*(6+13*s['round'])
            group_rows.append(dict(file=name,key=p['key'],seed=p['seed'],
                condition='same13' if '_same13_' in name else 'complement',
                status=s['status'],rounds=s['round'],last_max_log_step=s['history'][-1]['max_log_step']))
    assert (local_count,selected_fit_entries,len(group_rows))==(360,720,200)
    budget=[r for r in group_rows if r['status']=='budget_exhausted']
    selected_baseline_budget=[r for r in budget if not r['key'].startswith('LearnedGroups_')]
    assert len(budget)==10 and len(selected_baseline_budget)==3
    assert all(r['condition']=='same13' and r['key']=='OracleFamily_Sport' for r in selected_baseline_budget)
    assert all(r['status']=='converged' for r in group_rows if r['condition']=='complement'
               and not r['key'].startswith('LearnedGroups_'))
    methods=run.METHODS
    vehicle_rows,pair_rows,grouping,coverage_holes=[],[],[],[]
    case_count=0
    selected_learned=0
    for fleet in cfg['confirmation_fleets']:
        seed=fleet['seed']
        meta={c['client']:c for c in fleet['clients']}
        for condition in cfg['conditions']:
            def path(stage,key):
                return run.checkpoint_path('confirmation',condition,seed,stage,key)
            selection=checkpoint(path('selection','LearnedGroups'))
            candidates={f'LearnedGroups_r{r}':checkpoint(path('group',f'LearnedGroups_r{r}'))
                        for r in cfg['learned']['restart_seeds']}
            assert selection['choice']==run.choose_restart(candidates)
            chosen=candidates[selection['choice']['selected']]
            assert chosen['state']['status']=='converged'
            selected_learned+=1
            labels=chosen['state']['assignments']
            families=[meta[k]['family'] for k in chosen['client_ids']]
            speeds=[meta[k]['training_speed'] if condition=='complement' else 13 for k in chosen['client_ids']]
            grouping.append(dict(condition=condition,seed=seed,selected=selection['choice']['selected'],
                family_ari=adjusted_rand_score(families,labels),group_sizes=[labels.count(g) for g in range(3)]))
            if condition=='complement':
                for group in range(3):
                    ids=[k for k,g in zip(chosen['client_ids'],labels) if g==group]
                    support=sorted({meta[k]['training_speed'] for k in ids})
                    if support!=[13,21,29]:
                        coverage_holes.append(dict(seed=seed,group=group,clients=ids,training_speeds=support,
                            families=[meta[k]['family'] for k in ids]))
        for c in fleet['clients']:
            cid=c['client']
            ep=checkpoint(run.checkpoint_path('confirmation','complement',seed,'eval',cid))
            expected={f'v{v}_{p}' for v in cfg['simulation']['evaluation_speeds'] for p in ['slow','broadband']}
            assert set(ep['cases'])==expected
            chosen_cases=[]
            for record in ep['cases'].values():
                case_count+=1
                assert record['operating_checks_passed']
                assert set(record['methods'])==set(methods+['Exact'])
                assert record['methods']['Exact']['yaw_rmse_deg_s']<=1e-10
                for m in methods+['Exact']:
                    values=[record['methods'][m]['yaw_rmse_deg_s'],record['methods'][m]['beta_rmse_deg']]
                    assert np.isfinite(values).all() and min(values)>=0
                if record['speed'] in [13,21,29] and record['speed']!=c['training_speed']:
                    chosen_cases.append(record)
            assert len(chosen_cases)==4
            row=dict(seed=seed,client=cid,family=c['family'],training_speed=c['training_speed'],
                **{m:math.fsum(r['methods'][m]['yaw_rmse_deg_s'] for r in chosen_cases)/4 for m in methods})
            vehicle_rows.append(row)
            if c['training_speed']!=13:
                continue
            a=checkpoint(run.checkpoint_path('confirmation','complement',seed,'local',cid))
            b=checkpoint(run.checkpoint_path('confirmation','same13',seed,'local',cid))
            assert a['data']['trace_sha256']==b['data']['trace_sha256']
            assert a['local']==b['local'] and a['prior']==b['prior']
            same=checkpoint(run.checkpoint_path('confirmation','same13',seed,'eval',cid))
            assert set(same['cases'])==expected
            for case,record in same['cases'].items():
                case_count+=1
                assert record['operating_checks_passed']
                assert set(record['methods'])==set(methods+['Exact'])
                assert record['methods']['Exact']['yaw_rmse_deg_s']<=1e-10
                np.testing.assert_allclose(list(record['plant_metrics'].values()),
                    list(ep['cases'][case]['plant_metrics'].values()),rtol=1e-12,atol=1e-14)
                for m in methods+['Exact']:
                    values=[record['methods'][m]['yaw_rmse_deg_s'],record['methods'][m]['beta_rmse_deg']]
                    assert np.isfinite(values).all() and min(values)>=0
            for m in methods:
                same_mean=math.fsum(r['methods'][m]['yaw_rmse_deg_s'] for r in same['cases'].values()
                                   if r['speed'] in [21,29])/4
                if m in ['LocalOE','NominalPrior']:
                    np.testing.assert_allclose(row[m],same_mean,rtol=1e-12,atol=1e-14)
                pair_rows.append(dict(seed=seed,client=cid,family=c['family'],method=m,
                                      complement=row[m],same13=same_mean))
    assert selected_learned==20 and case_count==3360
    assert len(vehicle_rows)==180 and len(pair_rows)==360
    v=pd.DataFrame(vehicle_rows)
    saved=pd.read_csv(out/f'{prefix}_vehicles.csv')
    assert v[['seed','client','family','training_speed']].equals(saved[['seed','client','family','training_speed']])
    np.testing.assert_allclose(v[methods],saved[methods],rtol=1e-12,atol=1e-14)
    fleet=v.groupby('seed')[methods].mean()
    means=fleet.mean()
    for m in methods:
        np.testing.assert_allclose(means[m],analysis['means_deg_s'][m],rtol=1e-12,atol=1e-14)
    pair=pd.DataFrame(pair_rows)
    pf=pair[pair.method=='LearnedGroups'].groupby('seed')[cfg['conditions']].mean()
    independent=run.decision(fleet,pf,False,cfg,'confirmation')
    assert independent['status']==analysis['decision']['status']=='no_automatic_progression'
    for control in cfg['screen']['primary_controls']+cfg['screen']['other_controls']:
        for field in ['gain_percent','absolute_reduction_deg_s','fleet_bootstrap_ci_deg_s']:
            np.testing.assert_allclose(independent['comparisons'][control][field],
                analysis['decision']['comparisons'][control][field],rtol=1e-12,atol=1e-14)
    for field in ['gain_percent','absolute_reduction_deg_s','fleet_bootstrap_ci_deg_s']:
        np.testing.assert_allclose(independent['coverage'][field],analysis['decision']['coverage'][field],rtol=1e-12,atol=1e-14)
    without_numerical_failure=run.decision(fleet,pf,True,cfg,'confirmation')
    assert not without_numerical_failure['compatible_sharing_passed']
    assert not without_numerical_failure['complementary_coverage_passed']
    assert coverage_holes==[dict(seed=2402,group=1,clients=['vehicle_07','vehicle_08'],
        training_speeds=[13],families=['Sport','Sport'])]
    family=v.groupby('family')[methods].mean()
    family_gain=100*(1-family.LearnedGroups/family.SharedPrior)
    v['absolute_loss_deg_s']=v.LearnedGroups-v.SharedPrior
    wins={m:int((v.LearnedGroups<v[m]).sum()) for m in methods if m!='LearnedGroups'}
    assert wins==analysis['vehicle_wins']
    worst=v.sort_values('absolute_loss_deg_s',ascending=False).head(8)
    restart_diagnostic=[]
    for r in cfg['learned']['restart_seeds']:
        p=checkpoint(run.checkpoint_path('confirmation','complement',2402,'group',f'LearnedGroups_r{r}'))
        s=p['state']
        entry=dict(restart=r,converged=s['status']=='converged',training_objective=s['history'][-1]['objective'],targets={})
        for cid in ['vehicle_07','vehicle_08']:
            i=p['client_ids'].index(cid)
            q=np.array(s['log_parameters'][i])
            distances=np.sum(((q-np.array(s['centers']))*np.array(cfg['simulation']['sharing']['weights']))**2,axis=1)
            entry['targets'][cid]=dict(assigned_group=s['assignments'][i],parameters=np.exp(q).tolist(),
                                       weighted_center_distances=distances.tolist())
        restart_diagnostic.append(entry)
    for name,sha in locked.items():
        assert run.file_hash(root/name)==sha,f'Review modified frozen evidence: {name}'
    result=dict(status='integrity_audit_passed_confirmation_criteria_failed',
        checkpoint_count=820,development_lock_files_verified=260,selected_fit_entries=720,
        group_jobs=200,group_jobs_converged=190,budget_exhausted=budget,
        selected_baselines_budget_exhausted=selected_baseline_budget,selected_learned_jobs_converged=20,
        test_records=3360,primary_records=720,paired_targets=60,
        decision=analysis['decision'],statistical_gate_if_numerical_checks_were_complete=without_numerical_failure,
        means_deg_s=means.to_dict(),vehicle_wins=wins,fleet_means_deg_s=fleet.to_dict(orient='index'),
        family_means_deg_s=family.to_dict(orient='index'),family_gain_vs_shared_percent=family_gain.to_dict(),
        paired_means_deg_s=pair.groupby('method')[cfg['conditions']].mean().to_dict(orient='index'),
        paired_vehicle_wins=pair.assign(win=pair.complement<pair.same13).groupby('method').win.sum().astype(int).to_dict(),
        quantiles_deg_s={str(k):x for k,x in v[methods].quantile([.5,.9,.95,1]).to_dict(orient='index').items()},
        grouping=grouping,groups_without_full_anchor_support=coverage_holes,
        worst_individual_losses=worst.to_dict(orient='records'),seed2402_restarts=restart_diagnostic,
        fitting_provenance=execution['provenance'],review_runtime=run.identity()['runtime'],
        new_optimizer_calls=0,new_simulations=0,
        source_sha256={**{p.relative_to(root).as_posix():run.file_hash(p) for p in paths.values()},
                       run.CONFIG.relative_to(root).as_posix():run.file_hash(run.CONFIG)})
    method_rows='\n'.join(f'| {m} | {means[m]:.6f} | {wins.get(m,"—")} |' for m in methods)
    family_rows='\n'.join(f'| {f} | {family.loc[f,"SharedPrior"]:.6f} | {family.loc[f,"LearnedGroups"]:.6f} | {family_gain[f]:.1f}% |'
                          for f in ['Compact','Sport','SUV'])
    fleet_rows='\n'.join(f'| {s} | {fleet.loc[s,"SharedPrior"]:.6f} | {fleet.loc[s,"LearnedGroups"]:.6f} | {100*(1-fleet.loc[s,"LearnedGroups"]/fleet.loc[s,"SharedPrior"]):.1f}% |' for s in fleet.index)
    budget_rows='\n'.join(f'| {r["condition"]} | {r["seed"]} | {r["key"]} | {r["rounds"]} |' for r in budget)
    doc=root/'docs/cfl_learned_groups_confirmation_review.md'
    doc.write_text(f'''# Learned vehicle groups: ten-fleet confirmation review

The frozen confirmation criteria are not met. The method improves average
prediction error, but both primary confidence intervals and the coverage
confidence interval include zero. Three selected reference baselines also
exhaust their iteration budget. Preserve this result as a failed confirmation;
do not merge it with development to claim confirmation success.

## Primary comparison

Ten fresh fleets, 180 vehicles, and 720 unseen-speed test records were evaluated.
Each vehicle contributes two probes at each of its two locally unobserved anchor
speeds. The independent replication units are the ten fleets.

| Method | Mean clean yaw-rate RMSE [deg/s] | Vehicles improved by LearnedGroups / 180 |
|---|---:|---:|
{method_rows}

LearnedGroups improves the pooled mean by 9.9% over SharedPrior, 10.7% over
NominalPrior, 35.9% over LocalOE and 14.7% over MixedGroups. It beats the shared
and nominal priors in 8/10 fleets, satisfying the mean and fleet-count parts
of the frozen screen. However, the paired fleet-bootstrap 95% interval for
the absolute improvement over SharedPrior is [-0.000476, 0.001859] deg/s and
the interval versus NominalPrior is [-0.000442, 0.001896] deg/s. Both fail the
predeclared positive-lower-bound requirement.

| Fleet | Shared prior [deg/s] | Learned groups [deg/s] | Reduction |
|---|---:|---:|---:|
{fleet_rows}

OracleFamily improves over SharedPrior by 25.5% and wins all ten fleet means.
LearnedGroups retains only 38.8% of that pooled oracle improvement, compared
with 84.4% in development. Thus the useful oracle partition remains evident,
while the present hard learned grouping does not attain it reliably.

## Family and individual behavior

| Family | Shared prior [deg/s] | Learned groups [deg/s] | Reduction |
|---|---:|---:|---:|
{family_rows}

Compact becomes worse on average. Overall, 116/180 vehicles improve over
SharedPrior, while some individual losses are large. The 90th percentile
improves from 0.020007 to 0.014203 deg/s, but the maximum worsens from 0.131796
to 0.159117 deg/s. Average and upper-tail improvements therefore coexist with
poor worst-case transfer.

## Paired coverage comparison

The 60 original low-speed targets keep identical local training arrays,
LocalOE fits and nominal-prior fits across conditions. Both conditions have
the same 18 physical vehicles and 216 seconds of data per fleet.

LearnedGroups improves from 0.018718 to 0.016017 deg/s with complementary
peers: a 14.4% pooled reduction. Nine of ten fleet means and 40/60 target
vehicles improve. The paired fleet-bootstrap interval is [-0.002504,
0.007210] deg/s and therefore fails the frozen coverage criterion.

## A concrete failure mechanism: fleet 2402

The selected converged solution isolates vehicle_07 and vehicle_08, both sport
vehicles trained at 13 m/s, in a two-client group containing only 13 m/s data.
This is the only selected complementary-condition group that lacks one or
more anchor speeds. Its members have no complementary-speed peer support
inside their group. Four other sport clients are grouped with the compact
clients. Family labels here are retrospective diagnostics only.

The two low-speed sport vehicles obtain unseen-speed errors of 0.065402 and
0.052024 deg/s, versus 0.024087 and 0.015898 under SharedPrior. The fleet mean
becomes 58.5% worse than SharedPrior. All three restarts for this fleet converge;
the failure is not caused by an exhausted optimizer budget.

The selected restart's training objective is 21405.10, versus 21409.49 for
another converged restart, a gap of only about 0.021%. Its local models are
very close to their assigned center despite poor extrapolation. For example,
their front relaxation estimates are about 0.875/0.846 m against generating
values of 0.4 m. Nearest-center distance alone would look confident here.
The stored alternatives expose training-objective ambiguity; no alternative
is selected using its test outcomes in this review.

Other losses occur even in groups spanning all three speeds, so lack of
coverage is a concrete failure mode rather than a complete explanation of
every error.

## Numerical completeness

190/200 group jobs converge. Ten jobs reach the frozen 80-round limit:

| Condition | Fleet | Job | Rounds |
|---|---:|---|---:|
{budget_rows}

Seven are unselected learned restarts. The other three are selected same-speed
OracleFamily_Sport baselines in fleets 2404, 2409 and 2410. All twenty selected
learned models and all complementary-condition fixed controls converge.
The original global numerical gate correctly fails because of these reference
baselines. Even if that numerical flag is set aside diagnostically, both
statistical confidence-interval gates still fail. Numerical cleanup alone
cannot establish the intended claim from the current selected predictions.

Any subsequent optimizer continuation should preserve these checkpoints and
the objective, apply a uniform numerical policy to exhausted jobs, and be
reported as a continuation audit. It must not be used to relabel this frozen
finite-budget confirmation as a fresh successful confirmation.

## Integrity and next step

All 820 checkpoint payloads, execution/source hashes and parent links verify.
The 260 development files covered by the freeze lock match. All 720 selected
local/prior fit entries are converged, including reused copies; all 3360 test
records pass operating checks. Independent scalar reconstruction agrees with
the saved report. No fit, simulation, reassignment, alternative prediction
evaluation or case exclusion is performed by this review.

The next method question is whether sharing should require complementary
operating-region support as well as local parameter similarity. A narrow
training-data-based safeguard could use the shared prior when an assigned
group lacks support for the requested unobserved speed, or enforce coverage
when forming groups. It uses observable speed metadata rather than family
labels or test errors. Its treatment of assignment uncertainty also needs
attention because other covered groups still fail on some vehicles.

These are prospective design directions motivated by the opened confirmation
data. They require a new frozen protocol and fresh validation. Keep the current
negative confirmation and its compact-client limitations visible. Closed-loop
benefit and nonlinear model mismatch remain untested.

To reproduce this review after pulling the committed analysis:

```bat
python code\\experiments\\analyze_cfl_confirmation_review.py
git add docs/cfl_learned_groups_confirmation_review.md
git add results/tables/paper_cfl_learned_groups_confirmation_review.json
git commit -m "Review failed learned-groups confirmation criteria"
git push origin main
```
''',encoding='utf-8',newline='\n')
    result['review_sha256']=run.file_hash(doc)
    result['review_code_sha256']=run.file_hash(Path(__file__))
    run.storage.atomic_json(out/f'{prefix}_review.json',result)
    print(json.dumps({k:result[k] for k in ['status','decision','group_jobs_converged','selected_learned_jobs_converged','means_deg_s']},indent=2))


if __name__=='__main__':
    main()
