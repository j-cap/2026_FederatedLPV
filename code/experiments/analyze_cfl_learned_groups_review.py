"""Independently audit the completed development comparison without refitting.

python code/experiments/analyze_cfl_learned_groups_review.py
"""
from __future__ import annotations
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score
import paper_cfl_learned_groups as run


def main():
    cfg = run.preflight()
    root, out = run.ROOT, run.OUT
    prefix = f'{run.PREFIX}_development'
    execution_path = run.summary_path('development', 'execution')
    analysis_path = run.summary_path('development', 'analysis')
    execution = run.storage.read_checkpoint(execution_path)
    analysis = run.storage.read_checkpoint(analysis_path)
    assert execution['status'] == 'execution_complete'
    assert execution['provenance']['files'] == run.identity()['files']
    assert analysis['provenance'] == execution['provenance']
    assert analysis['execution_sha256'] == run.file_hash(execution_path)
    locked = {**execution['source_sha256'], **analysis['output_sha256'],
              execution_path.relative_to(root).as_posix():run.file_hash(execution_path),
              analysis_path.relative_to(root).as_posix():run.file_hash(analysis_path)}
    for name, sha in locked.items():
        assert run.file_hash(root/name) == sha, f'Frozen evidence changed: {name}'
    assert len(execution['source_sha256']) == 246
    payloads, hashes = {}, {}

    def checkpoint(path):
        if path.name in payloads:
            return payloads[path.name]
        p = run.storage.read_checkpoint(path)
        payloads[path.name] = p
        hashes[path.name] = run.file_hash(path)
        assert p['status'] == 'complete'
        for name, sha in p.get('parents', {}).items():
            checkpoint(out/name)
            assert hashes[name] == sha, f'Changed parent: {name}'
        return p

    for name in execution['source_sha256']:
        p = checkpoint(root/name)
        assert p['provenance'] == execution['provenance'], 'Mixed fitting runtimes or code'
    new = {name:p for name,p in payloads.items() if name.startswith(prefix+'_')}
    local_entries = group_jobs = selected_fit_entries = 0
    for name, p in new.items():
        if '_local_' in name:
            local_entries += 1
            assert p['data']['operating_checks_passed']
            for method in ['local','prior']:
                fit = p[method]
                assert fit['available'] and fit['optimizer_converged']
                assert np.isfinite(fit['objective'])
                selected_fit_entries += 1
        elif '_group_' in name:
            group_jobs += 1
            s = p['state']
            assert s['status'] == 'converged' and not s['pending']
            assert len(s['history']) == s['round']
            assert s['history'][-1]['all_local_optimizers_converged']
            assert len(s['assignments']) == len(p['client_ids'])
            objectives = np.array([h['objective'] for h in s['history']])
            assert np.all(np.diff(objectives) <= 1e-6*np.maximum(1.,abs(objectives[:-1])))
            assert s['communication_float64'] == len(p['client_ids'])*(6+13*s['round'])
    assert (local_entries, selected_fit_entries, group_jobs) == (108,216,60)
    methods = run.METHODS
    vehicles, paired, grouping = [], [], []
    test_records = baseline_metric_entries = paired_targets = 0
    for fleet in cfg['simulation']['fleets']:
        seed = fleet['seed']
        for condition in cfg['conditions']:
            key = lambda stage, name: run.checkpoint_path('development',condition,seed,stage,name)
            selection = checkpoint(key('selection','LearnedGroups'))
            candidates = {f'LearnedGroups_r{r}':checkpoint(key('group',f'LearnedGroups_r{r}'))
                          for r in cfg['learned']['restart_seeds']}
            assert selection['choice'] == run.choose_restart(candidates)
            chosen = candidates[selection['choice']['selected']]
            truth = {c['client']:c for c in fleet['clients']}
            labels = chosen['state']['assignments']
            families = [truth[k]['family'] for k in chosen['client_ids']]
            speeds = [truth[k]['training_speed'] if condition=='complement' else 13 for k in chosen['client_ids']]
            assert len(set(labels)) == 3
            if condition == 'complement':
                for group in set(labels):
                    assert {v for v,g in zip(speeds,labels) if g==group} == {13,21,29}
            grouping.append(dict(condition=condition, seed=seed,
                family_ari=adjusted_rand_score(families,labels), speed_ari=adjusted_rand_score(speeds,labels),
                group_sizes=[labels.count(g) for g in range(3)]))
        for c in fleet['clients']:
            client = c['client']
            cp = checkpoint(run.checkpoint_path('development','complement',seed,'eval',client))
            expected = {f'v{v}_{p}' for v in cfg['simulation']['evaluation_speeds'] for p in ['slow','broadband']}
            assert set(cp['cases']) == expected
            original = checkpoint(out/f'{run.SOURCE_PREFIX}_seed{seed}_eval_{client}.json')
            records = []
            for case, record in cp['cases'].items():
                test_records += 1
                assert record['operating_checks_passed']
                assert set(record['methods']) == set(methods+['Exact'])
                assert record['methods']['Exact']['yaw_rmse_deg_s'] <= 1e-10
                for m in methods+['Exact']:
                    values = [record['methods'][m]['yaw_rmse_deg_s'],record['methods'][m]['beta_rmse_deg']]
                    assert np.isfinite(values).all() and min(values)>=0
                    if m != 'LearnedGroups':
                        np.testing.assert_allclose(values,[original['cases'][case]['methods'][m]['yaw_rmse_deg_s'],
                            original['cases'][case]['methods'][m]['beta_rmse_deg']],rtol=1e-12,atol=1e-14)
                        baseline_metric_entries += 1
                if record['speed'] in [13,21,29] and record['speed']!=c['training_speed']:
                    records.append(record)
            assert len(records)==4
            vehicles.append(dict(seed=seed,client=client,family=c['family'],training_speed=c['training_speed'],
                **{m:math.fsum(r['methods'][m]['yaw_rmse_deg_s'] for r in records)/4 for m in methods}))
            if c['training_speed'] != 13:
                continue
            paired_targets += 1
            a = checkpoint(run.checkpoint_path('development','complement',seed,'local',client))
            b = checkpoint(run.checkpoint_path('development','same13',seed,'local',client))
            assert a['data']['trace_sha256'] == b['data']['trace_sha256']
            assert a['local']==b['local'] and a['prior']==b['prior']
            same = checkpoint(run.checkpoint_path('development','same13',seed,'eval',client))
            assert set(same['cases']) == expected
            for case,record in same['cases'].items():
                test_records += 1
                assert record['operating_checks_passed']
                assert record['methods']['Exact']['yaw_rmse_deg_s'] <= 1e-10
                assert record['speed']==cp['cases'][case]['speed'] and record['probe']==cp['cases'][case]['probe']
                np.testing.assert_allclose(list(record['plant_metrics'].values()),
                    list(cp['cases'][case]['plant_metrics'].values()),rtol=1e-12,atol=1e-14)
            for m in methods:
                comp_mean = math.fsum(r['methods'][m]['yaw_rmse_deg_s'] for r in records)/4
                same_mean = math.fsum(r['methods'][m]['yaw_rmse_deg_s'] for r in same['cases'].values()
                                      if r['speed'] in [21,29])/4
                if m in ['LocalOE','NominalPrior']:
                    np.testing.assert_allclose(comp_mean,same_mean,rtol=1e-12,atol=1e-14)
                paired.append(dict(seed=seed,client=client,family=c['family'],method=m,
                                   complement=comp_mean,same13=same_mean))
    assert (test_records,baseline_metric_entries,paired_targets)==(1008,4536,18)
    v = pd.DataFrame(vehicles)
    saved = pd.read_csv(out/f'{prefix}_vehicles.csv').sort_values(['seed','client'])
    expected_v = v.sort_values(['seed','client'])
    assert saved[['seed','client','family','training_speed']].equals(expected_v[['seed','client','family','training_speed']].reset_index(drop=True))
    np.testing.assert_allclose(saved[methods],expected_v[methods],rtol=1e-12,atol=1e-14)
    means = v[methods].mean()
    for m in methods:
        np.testing.assert_allclose(means[m],analysis['means_deg_s'][m],rtol=1e-12,atol=1e-14)
    pairs = pd.DataFrame(paired)
    coverage_table = pairs.groupby('method')[cfg['conditions']].mean()
    coverage_table['gain_percent'] = 100*(1-coverage_table.complement/coverage_table.same13)
    pair_fleets = pairs[pairs.method=='LearnedGroups'].groupby('seed')[cfg['conditions']].mean()
    fleets = v.groupby('seed')[methods].mean()
    recalculated = run.decision(fleets,pair_fleets,True,cfg,'development')
    assert recalculated['status']==analysis['decision']['status']
    for control in cfg['screen']['primary_controls']+cfg['screen']['other_controls']:
        for field in ['gain_percent','absolute_reduction_deg_s']:
            np.testing.assert_allclose(recalculated['comparisons'][control][field],
                                      analysis['decision']['comparisons'][control][field],rtol=1e-12)
    family = v.groupby('family')[methods].mean()
    strata = v.groupby(['seed','family'])[methods].mean()
    gains = 100*(1-family.LearnedGroups/family.SharedPrior)
    wins = {m:int((v.LearnedGroups<v[m]).sum()) for m in methods if m!='LearnedGroups'}
    assert wins==analysis['vehicle_wins']
    result = dict(status='independent_development_audit_passed',checkpoint_count=246,
        selected_fit_entries=216,group_jobs_converged=60,learned_restarts_converged=18,
        test_records=1008,primary_records=216,paired_targets=18,baseline_metric_entries_verified=4536,
        decision=analysis['decision'],means_deg_s=means.to_dict(),vehicle_wins=wins,
        family_means_deg_s=family.to_dict(orient='index'),family_gain_vs_shared_percent=gains.to_dict(),
        family_fleet_gain_vs_shared_percent={f'{s}_{f}':float(x) for (s,f),x in
            (100*(1-strata.LearnedGroups/strata.SharedPrior)).items()},
        paired_means_deg_s=coverage_table.to_dict(orient='index'),
        paired_vehicle_wins=pairs.assign(win=pairs.complement<pairs.same13).groupby('method').win.sum().astype(int).to_dict(),
        grouping=grouping,quantiles_deg_s={str(k):x for k,x in v[methods].quantile([.5,.9,.95,1]).to_dict(orient='index').items()},
        fitting_provenance=execution['provenance'],review_runtime=run.identity()['runtime'],
        new_optimizer_calls=0,new_simulations=0,
        source_sha256={**locked,run.CONFIG.relative_to(root).as_posix():run.file_hash(run.CONFIG)})
    for name,sha in locked.items():
        assert run.file_hash(root/name)==sha, f'Review modified frozen evidence: {name}'
    doc = root/'docs/cfl_learned_groups_result_review.md'
    method_rows='\n'.join(f'| {m} | {means[m]:.6f} | {wins.get(m,"—")} |' for m in methods)
    family_rows='\n'.join(f'| {f} | {family.loc[f,"SharedPrior"]:.6f} | {family.loc[f,"LearnedGroups"]:.6f} | {gains[f]:.1f}% |'
                          for f in ['Compact','Sport','SUV'])
    coverage_rows='\n'.join(f'| {s} | {pair_fleets.loc[s,"complement"]:.6f} | {pair_fleets.loc[s,"same13"]:.6f} | {100*(1-pair_fleets.loc[s,"complement"]/pair_fleets.loc[s,"same13"]):.1f}% |'
                            for s in fleets.index)
    group_rows='\n'.join(f'| {g["condition"]} | {g["seed"]} | {g["family_ari"]:.3f} | {g["group_sizes"]} |' for g in grouping)
    doc.write_text(f'''# Learned vehicle groups: development result review

The predeclared development screen passes for both compatible sharing and
complementary-speed coverage. This supports freezing the current method and
running the reserved ten-fleet confirmation without further tuning.

## Primary unseen-speed prediction

| Method | Mean clean yaw RMSE [deg/s] | Vehicles improved by LearnedGroups / 54 |
|---|---:|---:|
{method_rows}

LearnedGroups reduces error by 31.8% versus SharedPrior, 31.5% versus
NominalPrior, 40.6% versus LocalOE and 33.6% versus MixedGroups. It improves
each comparison in all three fleets. It retains 84.4% of the observed oracle
improvement over SharedPrior; its mean error is 9.4% above OracleFamily.
The absolute reduction versus SharedPrior is 0.002471 deg/s.

These are 216 primary test records nested within 54 vehicles and three fleets.
The three fleets, rather than the individual records, are the independent
replication units. Three-fleet bootstrap intervals are descriptive, and this
is a development result rather than completed confirmation.

| Family | Shared prior [deg/s] | Learned groups [deg/s] | Reduction |
|---|---:|---:|---:|
{family_rows}

Eight of nine family/fleet means improve versus SharedPrior. Compact in fleet
2303 worsens by 18.8%, and only 8/18 compact vehicles improve, compared with
16/18 sport and 14/18 SUV vehicles. Thus pooled family means do not imply
uniform client benefit. Overall, 38/54 vehicles improve versus SharedPrior.
The fleet-wide 90th percentile improves from 0.018468 to 0.011598 deg/s,
while the largest individual absolute deterioration is 0.004586 deg/s.

## Matched coverage control

The same eighteen low-speed target vehicles keep exactly the same training
arrays, LocalOE fits and nominal-prior fits. Both conditions retain 18 records
of 12 seconds per fleet. Only the peers' training speeds change. Targets are
evaluated on the same probes at 21/29 m/s.

| Fleet | Complementary peers [deg/s] | Same-speed peers [deg/s] | Reduction |
|---|---:|---:|---:|
{coverage_rows}

Across the paired targets, LearnedGroups improves from 0.015954 to 0.011094
deg/s, a 30.5% reduction. All three fleet means and 17/18 target vehicles
improve. LocalOE and NominalPrior are identical between conditions, verifying
that target data and these controls are matched.

OracleFamily also benefits from complementary peers by 23.8%, despite fixed
family assignments. This supports a coverage contribution beyond merely
changing learned assignments. LearnedGroups retrains both assignments and
centers, so its total coverage gain combines both effects; the two percentages
are not an additive decomposition.

## Grouping diagnostics

| Condition | Fleet | Family ARI | Group sizes |
|---|---:|---:|---|
{group_rows}

All selected learned solutions have three active groups. Every complementary
group spans all three training speeds. Complementary-condition family ARI is
0.693, 1.000 and 0.828; speed ARI is near zero or negative. The assignments
therefore show family-related structure across operating speeds. Same-speed
family recovery is weaker. These are retrospective diagnostics: labels do not
enter initialization, updates, restart selection or progression decisions.

## Integrity and scope

All 246 result checkpoints pass payload, source, runtime-consistency and parent
checks. All 60 group jobs, including all 18 learned restarts, converge. All
216 selected local/prior fit entries are converged, including reused copies.
All 1008 test records pass operating checks. The 4536 frozen baseline metric
entries agree with the original diagnostic. Independent scalar reconstruction
agrees with the committed analysis. The original Windows analysis manifest is
preserved. This review runs no optimizers or simulations.

This supports learned compatible sharing and complementary-speed prediction
in the present controlled population. K=3 is prescribed. The plant remains
the matched tanh/relaxation model with known geometry; unseen physical classes,
nonlinear Pacejka mismatch and closed-loop benefit are not established.
Absolute yaw errors remain small. Weak friction identification and compact
client losses remain limitations to report rather than reasons to remove cases.

## Next step

Freeze the current algorithm, restarts, weights and endpoints, then run the
already reserved ten independent confirmation fleets. Keep all existing
controls, paired targets and tail reporting. No further method change is
needed before this confirmation. The confirmation lock must be made in the
original fitting environment (Windows, Python 3.12.15 and the saved package
versions); scalar analysis can be performed elsewhere.

The execution, commit/push and analysis commands are in
[the experiment protocol](cfl_learned_groups_experiment.md#confirmation-after-development-review).

To reproduce only this review:

```bat
python code\\experiments\\analyze_cfl_learned_groups_review.py
git add docs/cfl_learned_groups_result_review.md
git add results/tables/paper_cfl_learned_groups_development_review.json
git commit -m "Review learned vehicle groups development results"
git push origin main
```
''',encoding='utf-8',newline='\n')
    result['review_sha256']=run.file_hash(doc)
    result['review_code_sha256']=run.file_hash(Path(__file__))
    run.storage.atomic_json(out/f'{prefix}_review.json',result)
    print(json.dumps(dict(status=result['status'],decision=result['decision']['status'],
                         means_deg_s=result['means_deg_s'],paired_vehicle_wins=result['paired_vehicle_wins']),indent=2))


if __name__=='__main__':
    main()
