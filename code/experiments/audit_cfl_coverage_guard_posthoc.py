"""Verify post-hoc coverage routing, exact replay and archived evidence.

Optional --replay-root checks an isolated reconstruction against all saved
diagnostic files, including its execution and analysis manifests.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

import paper_cfl_coverage_guard_posthoc as guard


def audit(replay_root=None):
    cfg=guard.preflight()
    execution=guard.storage.read_checkpoint(guard.path('execution'))
    analysis=guard.storage.read_checkpoint(guard.path('analysis'))
    assert execution['provenance']['files']==guard.identity()['files']
    assert analysis['provenance']==execution['provenance']
    assert analysis['execution_sha256']==guard.file_hash(guard.path('execution'))
    assert not execution['independent_confirmation'] and not analysis['independent_confirmation']
    assert execution['new_optimizer_calls']==analysis['new_optimizer_calls']==0
    assert execution['new_simulations']==analysis['new_simulations']==0
    validation=guard.storage.read_checkpoint(guard.path('validation'))
    for name,sha in validation['protocol_sha256'].items():
        assert guard.file_hash(guard.ROOT/name)==sha,name
    files={**execution['output_sha256'],**analysis['output_sha256'],
        guard.path('execution').relative_to(guard.ROOT).as_posix():guard.file_hash(guard.path('execution')),
        guard.path('analysis').relative_to(guard.ROOT).as_posix():guard.file_hash(guard.path('analysis'))}
    for name,sha in files.items():
        assert guard.file_hash(guard.ROOT/name)==sha,name
        if replay_root is not None:
            assert guard.file_hash(replay_root/name)==sha,name
    checks=[]
    routes=pd.read_csv(guard.OUT/f'{guard.PREFIX}_routes.csv')
    saved_vehicles=pd.read_csv(guard.OUT/f'{guard.PREFIX}_vehicles.csv')
    assert len(routes)==execution['route_count']==2184
    for cohort in cfg['cohorts']:
        source,catalog,old=guard.read_source(cfg,cohort)
        actual=routes[routes.cohort==cohort].reset_index(drop=True)
        expected=guard.make_routes(source,catalog,cohort,cfg['rule']['speed_atol_mps'])
        pd.testing.assert_frame_equal(actual,expected,check_dtype=False)
        guarded=guard.apply_routes(source,actual,cohort)
        for method in ['LearnedGroups','SharedPrior']:
            a=guarded[guarded.source_method==method]
            b=source[source.method==method].assign(cohort=cohort)
            paired=a.merge(b,on=guard.CASE_KEYS,suffixes=('_guard','_source'),validate='one_to_one')
            for metric in ['yaw_rmse_deg_s','beta_rmse_deg']:
                assert paired[metric+'_guard'].equals(paired[metric+'_source'])
        primary=guarded[(guarded.condition=='complement')&(guarded.region=='peer_observed')]
        expected_means=primary.groupby(['seed','client']).yaw_rmse_deg_s.mean().sort_index()
        saved=saved_vehicles[saved_vehicles.cohort==cohort].set_index(['seed','client']).CoverageGuard.sort_index()
        pd.testing.assert_series_equal(expected_means,saved,check_names=False,rtol=1e-12,atol=1e-15)
        assert old['decision']==analysis['cohorts'][cohort]['original_source_decision']
        checks.append(dict(cohort=cohort,replayed_cases=len(guarded),routes=len(actual),
            original_decision=old['decision']['status'],selected_sources_converged=True,
            exact_case_metric_copy=True,primary_means_verified=True))
    assert not routes.duplicated(guard.ROUTE_KEYS).any()
    payload=dict(status='posthoc_diagnostic_integrity_passed',independent_confirmation=False,
        audit_script_sha256=guard.file_hash(Path(__file__)),original_evidence_unchanged=True,
        source_manifest_sha256=cfg['source_sha256'],cohorts=checks,new_optimizer_calls=0,new_simulations=0,
        output_files_verified=len(files),
        source_analysis_runtime=analysis['analysis_runtime'],
        audit_runtime=guard.identity()['runtime'],
        execution_sha256=guard.file_hash(guard.path('execution')),
        analysis_sha256=guard.file_hash(guard.path('analysis')))
    if replay_root is not None:
        payload['isolated_replay']=dict(status='all_diagnostic_files_hash_identical',files_verified=len(files))
    guard.storage.atomic_json(guard.path('audit'),payload)
    print(json.dumps(payload,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay-root',type=Path)
    args=parser.parse_args()
    audit(args.replay_root)
