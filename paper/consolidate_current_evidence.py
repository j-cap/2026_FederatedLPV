"""Collect the current evidence without pooling different protocols or refitting."""
import hashlib
import json
from pathlib import Path
import subprocess

import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/tables/fl_lpv_consolidation_2026_12_02.json'


def load(name):
    value=json.loads((ROOT/name).read_text(encoding='utf-8'))
    if 'payload' in value:
        raw=json.dumps(value['payload'],sort_keys=True,separators=(',',':'),allow_nan=False).encode()
        assert hashlib.sha256(raw).hexdigest()==value['payload_sha256'],name
        return value['payload']
    return value


def main():
    names=['paper/main.tex','paper/oe_confirmation_numbers.tex','paper/oe_control_numbers.tex',
        'paper/oe_transient_numbers.tex','results/tables/paper_oe_lpv_confirmation_analysis.json',
        'results/tables/paper_oe_lpv_confirmation_fleet_summary.csv',
        'results/tables/paper_oe_lqi_validation_analysis.json',
        'results/tables/paper_oe_transient_benchmark_summary.csv',
        'results/tables/paper_federated_relaxation_peers_finish_analysis.json',
        'results/tables/paper_federated_relaxation_peers_finish_summary.csv',
        'report/federated_relaxation_consolidation.html','report/personalized_id_paper_discussion.html',
        'results/tables/paper_cfl_learned_groups_confirmation_analysis.json',
        'results/tables/paper_cfl_coverage_primary_recovery_analysis.json',
        'results/tables/paper_cfl_coverage_primary_recovery_result_review.json',
        'docs/cfl_coverage_primary_result_review.md']
    before={n:hashlib.sha256((ROOT/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest() for n in names}
    oe=load('results/tables/paper_oe_lpv_confirmation_analysis.json')
    assert oe['primary_confirmation_supported'] and oe['all_primary_equivalence_pass']
    assert oe['primary_fleets']==oe['requested_fleets']==10 and not oe['failures']
    frame=pd.read_csv(ROOT/'results/tables/paper_oe_lpv_confirmation_fleet_summary.csv')
    primary=frame[(frame.condition=='ClosedOE4') & (frame.region=='unseen')].pivot(index='seed',columns='method',values='matrix')
    assert len(primary)==10 and not primary.isna().any().any()
    means=(100*primary.mean()).to_dict()
    assert round(means['Federated'],2)==2.05 and round(means['Global'],2)==4.48 and round(means['SmoothLocal'],2)==3.94
    ctrl=load('results/tables/paper_oe_lqi_validation_analysis.json')
    control=[dict(scenario=x['scenario'],method=x['method'],cases=x['cases'],feasible=x['feasible'],
        sideslip_violations=x['sideslip_violations'],mean_yaw_rmse_deg_s=x['fleet_rmse']['mean']) for x in ctrl['summary']]
    pairs=[dict(scenario=x['scenario'],baseline=x['baseline'],fleet_wins=x['fleet_wins'],
        mean_paired_gain_percent=x['paired_fleet_percent']['mean'],mean_absolute_gain_deg_s=x['paired_fleet_absolute_deg_s']['mean'])
        for x in ctrl['pairs'] if x['baseline'] in ['NominalLTI','Global']]
    transient=pd.read_csv(ROOT/'results/tables/paper_oe_transient_benchmark_summary.csv')
    grouped=transient[(transient.family=='all') & (transient.method=='Federated')]
    assert int(grouped.cases.sum())==int(grouped.feasible.sum())==900
    scheduled=[x for x in control if x['method']=='Federated']
    assert sum(x['cases'] for x in scheduled)==sum(x['feasible'] for x in scheduled)==600
    finish=load('results/tables/paper_federated_relaxation_peers_finish_analysis.json')
    assert finish['all_same_speed_converged']
    peer=pd.read_csv(ROOT/'results/tables/paper_federated_relaxation_peers_finish_summary.csv')
    peer=peer[peer.region=='target_unseen_anchor']
    m=peer.groupby('method').yaw_rmse_deg_s.mean()
    prior=dict(development_fleets=int(peer.seed.nunique()),targets=27,means_deg_s=m.to_dict(),
        nominal_gain_over_local_percent=float(100*(1-m.NominalPrior/m.LocalOE)),
        complementary_gain_over_nominal_percent=float(100*(1-m.Complementary/m.NominalPrior)),
        complementary_gain_over_same_speed_percent=float(100*(1-m.Complementary/m.SameSpeedAfter)),
        complementary_absolute_gain_over_same_speed_deg_s=float(m.SameSpeedAfter-m.Complementary),
        all_same_speed_fits_numerically_closed=True,independent_confirmation=False)
    recent=load('results/tables/paper_cfl_coverage_primary_recovery_analysis.json')
    review=load('results/tables/paper_cfl_coverage_primary_recovery_result_review.json')
    assert recent['decision']==review['decision']
    assert recent['decision']['primary_endpoint_supported'] and not recent['decision']['full_confirmation_complete']
    value=dict(kind='scope_and_evidence_consolidation',date='2026-12-02',
        source_snapshot_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        sources_sha256=before,new_optimizer_calls=0,new_simulations=0,
        pipelines_are_distinct=True,cohorts_and_metrics_pooled=False,
        oe_lpv=dict(primary_fleets=10,vehicles=300,local_oe_fits=830,unseen_matrix_error_percent=means,
            gains_are_mean_paired_fleet_percent={b:float(100*(1-primary.Federated/primary[b]).mean()) for b in ['RestrictedLocal','SmoothLocal','Global']},
            primary_intervals=oe['primary_intervals'],primary_supported=True,control_is_same_fleet_supporting_evaluation=True,
            control=control,control_comparisons=pairs,total_feasible_grouped_control_runs=1500),
        physical_prior_peer_development=prior,
        compact_sport_suv=dict(primary_fleets=10,vehicles=recent['primary_vehicles'],means_deg_s=recent['means_deg_s'],
            decision=recent['decision'],guard_changed_vehicles=review['guard_changed_vehicles'],
            guard_vehicles_improved=review['guard_vehicles_improved'],guard_vehicles_worsened=review['guard_vehicles_worsened'],
            family_and_tail_limitations_preserved=True,source_review='docs/cfl_coverage_primary_result_review.md'),
        paper_disposition='Focus the paper on continuous-time physical identification with learned group-specific priors and the latest Compact/Sport/SUV evidence. The existing OE-to-LPV LaTeX needs a substantive method and story rewrite; keep its matrix-error and LQI evidence separate.')
    assert all(hashlib.sha256((ROOT/n).read_bytes().replace(b'\r\n',b'\n')).hexdigest()==sha for n,sha in before.items())
    OUT.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps(dict(output=str(OUT),source_files_verified=len(before),new_optimizer_calls=0,new_simulations=0,
        oe_unseen_matrix_error_percent=means,physical_prior_development=prior),indent=2))


if __name__=='__main__':main()
