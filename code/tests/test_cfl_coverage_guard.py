"""Coverage eligibility, outcome-blind routing and exact frozen-case replay."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/'code/src'),str(ROOT/'code/experiments')]
from federated_lpv.coverage_guard import prediction_source
import paper_cfl_coverage_guard_posthoc as run


@pytest.mark.parametrize('query,speeds,method',[
    (13,[13,13],'LearnedGroups'),
    (21,[13,13],'SharedPrior'),
    (29,[13,13],'SharedPrior'),
    (13,[29,13],'LearnedGroups'),
    (29,[29,13],'LearnedGroups'),
    (17,[29,13],'LearnedGroups'),
    (9,[13,21,29],'SharedPrior'),
    (33,[13,21,29],'SharedPrior'),
    (13+1e-12,[13],'LearnedGroups'),
    (13+1e-7,[13],'SharedPrior'),
])
def test_observed_support_includes_interpolation_but_not_extrapolation(query,speeds,method):
    assert prediction_source(query,speeds)['source_method']==method


@pytest.mark.parametrize('query,speeds,atol',[
    (0,[13],1e-10),(np.nan,[13],1e-10),(np.inf,[13],1e-10),
    (21,[],1e-10),(21,[13,np.nan],1e-10),(21,[-13],1e-10),
    (21,[13],-1),(21,[13],np.inf),
])
def test_invalid_metadata_is_rejected(query,speeds,atol):
    with pytest.raises(ValueError):
        prediction_source(query,speeds,atol)


@pytest.fixture
def example():
    rows=[]
    catalog={}
    for condition,speeds in [('complement',[13,29]),('same13',[13,13])]:
        catalog[(condition,1,'target')]=dict(group=0,group_speeds=speeds,fleet_speeds=speeds)
        for speed in [13,21,33]:
            for probe in ['slow','broadband']:
                for method,number in [('LearnedGroups',2.),('SharedPrior',9.),('Exact',0.)]:
                    rows.append(dict(condition=condition,seed=1,client='target',speed=speed,
                        probe=probe,method=method,family='arbitrary-label',yaw_rmse_deg_s=number,
                        beta_rmse_deg=number/2,optimizer_status='converged'))
    return pd.DataFrame(rows),catalog


def test_routing_cannot_depend_on_families_or_errors(example):
    frame,catalog=example
    a=run.make_routes(frame,catalog,'development')
    poisoned=frame.copy()
    poisoned['family']='changed'
    poisoned['yaw_rmse_deg_s']=np.nan
    poisoned['beta_rmse_deg']=np.inf
    poisoned['optimizer_status']='not-used-for-routing'
    b=run.make_routes(poisoned.sample(frac=1,random_state=8),catalog,'development')
    pd.testing.assert_frame_equal(a,b)


def test_both_conditions_and_probes_replay_the_chosen_prediction_exactly(example):
    frame,catalog=example
    before=frame.copy(deep=True)
    routes=run.make_routes(frame,catalog,'development')
    guarded=run.apply_routes(frame,routes,'development')
    assert len(guarded)==12
    for row in guarded.itertuples():
        expected=frame[(frame.condition==row.condition)&(frame.speed==row.speed)&
                       (frame.probe==row.probe)&(frame.method==row.source_method)].iloc[0]
        assert row.yaw_rmse_deg_s==expected.yaw_rmse_deg_s
        assert row.beta_rmse_deg==expected.beta_rmse_deg
    # The same query must obey the same rule in the same-speed control too.
    assert set(guarded[(guarded.condition=='same13')&(guarded.speed==21)].source_method)=={'SharedPrior'}
    assert set(guarded[(guarded.condition=='complement')&(guarded.speed==21)].source_method)=={'LearnedGroups'}
    assert set(guarded[guarded.speed==33].source_method)=={'SharedPrior'}
    pd.testing.assert_frame_equal(frame,before)


@pytest.mark.parametrize('failure',['duplicate_route','missing_route','duplicate_prediction','missing_prediction','unconverged_prediction'])
def test_incomplete_or_ambiguous_evidence_is_rejected(example,failure):
    frame,catalog=example
    routes=run.make_routes(frame,catalog,'development')
    if failure=='duplicate_route':
        routes=pd.concat([routes,routes.iloc[[0]]],ignore_index=True)
    elif failure=='missing_route':
        routes=routes.iloc[1:]
    elif failure=='duplicate_prediction':
        frame=pd.concat([frame,frame.iloc[[0]]],ignore_index=True)
    elif failure=='missing_prediction':
        frame=frame[~((frame.speed==33)&(frame.method=='SharedPrior'))]
    else:
        frame.loc[frame.method=='SharedPrior','optimizer_status']='budget_exhausted'
    with pytest.raises(ValueError):
        run.apply_routes(frame,routes,'development')


def test_saved_fleet_metadata_reproduces_the_diagnosed_support_gap():
    cfg=run.preflight()
    frame,catalog,_=run.read_source(cfg,'confirmation')
    routes=run.make_routes(frame,catalog,'confirmation')
    primary=frame[(frame.condition=='complement')&(frame.region=='peer_observed')]
    keys=['condition','seed','client','speed']
    routed=primary[keys+['probe']].drop_duplicates().merge(routes,on=keys,validate='many_to_one')
    unsupported=routed[routed.source_method=='SharedPrior']
    assert len(unsupported)==8
    assert set(zip(unsupported.seed,unsupported.client))=={(2402,'vehicle_07'),(2402,'vehicle_08')}
    assert unsupported.support_min_mps.eq(13).all() and unsupported.support_max_mps.eq(13).all()
    # This is a regression check of observed metadata; the routing rule has no seed/family exception.
    assert set(routes[routes.speed.isin([9,33])].source_method)=={'SharedPrior'}
