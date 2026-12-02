"""Build an offline discussion document from frozen continuous-time results.

Run from the repository root: python paper/prepare_continuous_time_discussion.py
No model fitting, trajectory restoration, simulation or source-result editing.
"""
from __future__ import annotations

import hashlib
import html
from html.parser import HTMLParser
import io
import json
from pathlib import Path
import re
import subprocess
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PREFIX = 'paper_cfl_coverage_primary_recovery'
OUT = ROOT / 'report/continuous_time_identification_discussion.html'
RECEIPT = ROOT / 'results/tables/continuous_time_discussion_validation.json'
METHODS = ['LocalOE', 'NominalPrior', 'SharedPrior', 'MixedGroups',
           'LearnedGroups', 'CoverageGuard', 'OracleFamily']
LABELS = {'LocalOE': 'Local OE', 'NominalPrior': 'Nominal prior',
          'SharedPrior': 'Shared prior', 'MixedGroups': 'Mixed groups',
          'LearnedGroups': 'Learned groups', 'CoverageGuard': 'Learned groups + guard',
          'OracleFamily': 'Oracle family reference'}
TEAL, INK, MUTED, AMBER = '#087f87', '#183240', '#607481', '#b45309'
FIGURES = []


def digest(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def checkpoint(name):
    data = json.loads((ROOT / name).read_text(encoding='utf-8'))
    if 'payload' in data:
        canonical = json.dumps(data['payload'], sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
        assert hashlib.sha256(canonical).hexdigest() == data['payload_sha256'], name
        return data['payload']
    return data


def checked_data():
    analysis = checkpoint(f'results/tables/{PREFIX}_analysis.json')
    review = checkpoint(f'results/tables/{PREFIX}_result_review.json')
    execution = checkpoint(f'results/tables/{PREFIX}_execution.json')
    recovery = checkpoint('code/config/paper_cfl_coverage_primary_recovery.json')
    config = checkpoint('code/config/paper_cfl_coverage_confirmation.json')
    plant = checkpoint('code/config/paper_cfl_heterogeneity.json')
    peer_finish = checkpoint('results/tables/paper_federated_relaxation_peers_finish_analysis.json')
    earlier = checkpoint('results/tables/paper_cfl_learned_groups_confirmation_analysis.json')
    pinned = {**plant['source_sha256'], **config['source_sha256'],
              **recovery['source_evidence_sha256'], **execution['source_sha256'],
              **analysis['output_sha256'], **review['output_sha256']}
    for name in ['docs/continuous_time_paper_story.md', 'docs/cfl_coverage_primary_result_review.md',
                 'docs/cfl_coverage_confirmation.md', 'docs/cfl_coverage_primary_recovery.md',
                 'code/config/paper_cfl_coverage_primary_recovery.json',
                 'code/config/paper_cfl_coverage_confirmation.json',
                 'code/config/paper_cfl_heterogeneity.json',
                 'results/tables/paper_federated_relaxation_peers_finish_summary.csv',
                 'results/tables/paper_federated_relaxation_peers_finish_analysis.json',
                 'results/tables/paper_cfl_learned_groups_confirmation_analysis.json',
                 f'results/tables/{PREFIX}_analysis.json', f'results/tables/{PREFIX}_result_review.json',
                 f'results/tables/{PREFIX}_execution.json']:
        pinned[name] = digest(ROOT / name)
    for name, sha in pinned.items():
        assert digest(ROOT / name) == sha, name
    tables = {name: pd.read_csv(ROOT / f'results/tables/{PREFIX}_{name}.csv') for name in
              ['cases', 'vehicles', 'fleets', 'families', 'training_speeds', 'query_speeds',
               'review_families', 'review_guard_changes', 'review_comparisons', 'source_groups',
               'source_eligibility', 'source_locals', 'assignments']}
    cases, vehicles, fleets = (tables[k] for k in ['cases', 'vehicles', 'fleets'])
    primary = cases[(cases.region == 'peer_observed') & cases.method.isin(METHODS)]
    assert primary.groupby(['seed', 'client', 'method']).size().eq(4).all()
    rebuilt = primary.groupby(['seed', 'client', 'family', 'training_speed', 'method']).yaw_rmse_deg_s.mean().unstack('method')
    actual = vehicles.set_index(['seed', 'client', 'family', 'training_speed'])
    np.testing.assert_allclose(rebuilt[METHODS].sort_index(), actual[METHODS].sort_index(), rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(vehicles.groupby('seed')[METHODS].mean(), fleets.set_index('seed')[METHODS], rtol=1e-12, atol=1e-14)
    assert fleets.seed.tolist() == config['confirmation_seeds'] == list(range(2501, 2511))
    assert len(vehicles) == 180 and len(cases) == 20160
    assert cases.operating_checks_passed.all()
    assert analysis['decision'] == review['decision']
    assert analysis['decision']['primary_endpoint_supported']
    assert not analysis['decision']['full_confirmation_complete']
    assert not analysis['decision']['incremental_guard_improvement_supported']
    means = fleets[METHODS].mean()
    for method in METHODS:
        np.testing.assert_allclose(means[method], analysis['means_deg_s'][method], rtol=1e-12)
    assert peer_finish['all_same_speed_converged']
    peers = pd.read_csv(ROOT / 'results/tables/paper_federated_relaxation_peers_finish_summary.csv')
    peers = peers[peers.region == 'target_unseen_anchor']
    assert peers.seed.nunique() == 3
    return dict(analysis=analysis, review=review, config=config, plant=plant, tables=tables,
                peers=peers, earlier=earlier, sources=pinned, means=means,
                source_snapshot_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip())


def svg(fig, name, label):
    b = io.StringIO()
    fig.savefig(b, format='svg', bbox_inches='tight', pad_inches=.18, metadata={'Date': None})
    plt.close(fig)
    value = b.getvalue(); value = value[value.index('<svg'):]
    for old in re.findall(r'\bid="([^"]+)"', value):
        new = name + '_' + old
        value = value.replace(f'id="{old}"', f'id="{new}"').replace(f'url(#{old})', f'url(#{new})')
        value = value.replace(f'href="#{old}"', f'href="#{new}"')
    value = value.replace('<svg ', f'<svg role="img" aria-label="{html.escape(label, quote=True)}" ', 1)
    ET.fromstring(value)
    return value


def equation(name, lines, label):
    with plt.rc_context({'svg.fonttype': 'path'}):
        fig = plt.figure(figsize=(11, .46 * len(lines) + .25))
        ax = fig.add_axes([0, 0, 1, 1]); ax.axis('off')
        artists = [ax.text(.01, 1-(i+.70)/(len(lines)+.30), '$'+line+'$', fontsize=14,
                           va='center', color=INK) for i, line in enumerate(lines)]
        fig.canvas.draw(); renderer = fig.canvas.get_renderer()
        assert all(fig.bbox.contains(*p) for a in artists for p in a.get_window_extent(renderer).get_points()), name
        return '<div class="equation">' + svg(fig, name, label) + '</div>'


def style_axis(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_color('#c7d4da')
    ax.tick_params(colors=INK, labelsize=10)
    ax.grid(axis='x', color='#e8eef1', linewidth=.8)
    ax.set_axisbelow(True)


def figure(name, fig, caption):
    FIGURES.append(name)
    return '<figure id="fig-'+name+'">'+svg(fig, 'plot_'+name, caption)+'<figcaption>'+html.escape(caption)+'</figcaption></figure>'


def charts(d):
    means, t, review = d['means'], d['tables'], d['review']
    charts = {}
    fig, ax = plt.subplots(figsize=(7.1, 3.8))
    colors = [TEAL if m == 'CoverageGuard' else '#9cabb4' if m == 'OracleFamily' else '#607d8b' for m in METHODS]
    bars = ax.barh([LABELS[m] for m in METHODS], [means[m] for m in METHODS], color=colors, height=.60)
    bars[-1].set_edgecolor('#546c79')
    for bar, m in zip(bars, METHODS):
        ax.text(bar.get_width()+.00022, bar.get_y()+bar.get_height()/2, f'{means[m]:.6f}', va='center', fontsize=10)
    ax.invert_yaxis(); ax.set_xlim(0, .0167); ax.set_xlabel('Mean clean yaw prediction RMSE [deg/s] — lower is better')
    style_axis(ax); fig.tight_layout()
    charts['primary'] = figure('primary', fig, 'Primary endpoint, all ten fresh fleets. Bars are means, not confidence intervals. The oracle uses privileged family labels and is a diagnostic reference.')
    rows = [('SharedPrior', 'Shared prior − combined method'), ('NominalPrior', 'Nominal prior − combined method'),
            ('LearnedGroups', 'Unguarded groups − combined method')]
    fig, ax = plt.subplots(figsize=(7.1, 3.1))
    for i, (method, label) in enumerate(rows):
        c = d['analysis']['decision']['comparisons'][method]
        lo, hi = c['fleet_bootstrap_ci_deg_s']; x = c['absolute_reduction_deg_s']
        color = TEAL if lo > 0 else AMBER
        ax.errorbar(x, i, xerr=[[x-lo], [hi-x]], fmt='o', capsize=5, color=color, lw=2, ms=7)
    ax.set_yticks(range(3), [x[1] for x in rows]); ax.invert_yaxis()
    ax.axvline(0, color=INK, lw=1, ls='--'); ax.set_xlim(-.00025, .0026)
    ax.set_xlabel('Absolute RMSE reduction [deg/s]; point estimate and 95% interval')
    style_axis(ax); fig.tight_layout()
    charts['intervals'] = figure('intervals', fig, 'Whole fleets are resampled in the paired bootstrap. Positive values favor the combined method. The guard-only interval crosses zero; its added benefit is not established.')
    fleets = t['fleets']; gains = 100*(1-fleets.CoverageGuard/fleets.SharedPrior)
    fig, ax = plt.subplots(figsize=(10.2, 3.1))
    ax.bar(fleets.seed.astype(str), gains, color=[TEAL if x > 0 else AMBER for x in gains], width=.63)
    ax.axhline(0, color=INK, lw=.9)
    for i, x in enumerate(gains): ax.text(i, x+(1.1 if x >= 0 else -1.3), f'{x:+.1f}%', ha='center', va='bottom' if x >= 0 else 'top', fontsize=10)
    ax.set_ylim(min(gains)-8, max(gains)+8); ax.set_ylabel('Reduction versus SharedPrior [%]'); ax.set_xlabel('Independent fleet seed')
    style_axis(ax); ax.grid(axis='y', color='#e8eef1'); ax.grid(axis='x', visible=False); fig.tight_layout()
    charts['fleets'] = figure('fleets', fig, 'Every original complementary fleet is retained. Nine improve; fleet 2510 worsens by 19.0%. The headline 13.9% is a ratio of grand means, not the average of these ten percentages.')
    vehicles = t['vehicles']; fig, ax = plt.subplots(figsize=(6.3, 5.0))
    for family, marker, color in [('Compact', 'o', '#477ea4'), ('Sport', '^', '#7b6097'), ('SUV', 's', '#6c8c59')]:
        g = vehicles[vehicles.family == family]
        ax.scatter(g.SharedPrior, g.CoverageGuard, s=30, marker=marker, c=color, alpha=.72, label=family, linewidths=.4, edgecolors='white')
    lower = float(vehicles[['SharedPrior', 'CoverageGuard']].min().min()) * .7
    upper = float(vehicles[['SharedPrior', 'CoverageGuard']].max().max()) * 1.6
    assert lower > 0
    ax.plot([lower, upper], [lower, upper], '--', color=INK, lw=1)
    worst = vehicles.loc[vehicles.CoverageGuard.idxmax()]
    ax.scatter([worst.SharedPrior], [worst.CoverageGuard], s=135, facecolors='none', edgecolors=AMBER, linewidth=1.6)
    ax.text(.00048, .105, 'Above diagonal: worse\nBelow diagonal: better', fontsize=10, va='top')
    ax.set(xscale='log', yscale='log', xlim=(lower, upper), ylim=(lower, upper), xlabel='SharedPrior: vehicle mean RMSE [deg/s]', ylabel='Combined method: vehicle mean RMSE [deg/s]')
    ax.legend(loc='lower right', frameon=False); style_axis(ax); fig.tight_layout()
    charts['vehicles'] = figure('vehicles', fig, 'All 180 vehicle means, shown on logarithmic axes. The combined method improves 124, ties 2 and worsens 54 vehicles against SharedPrior. The outlined Compact vehicle exposes a large remaining transfer failure.')
    fam = t['review_families'].set_index('family').loc[['Compact', 'Sport', 'SUV']]
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    g = fam.guard_gain_vs_shared_percent
    ax.barh(g.index, g.values, color=[TEAL if x > 0 else AMBER for x in g], height=.53)
    for i, x in enumerate(g): ax.text(x+(1.0 if x >= 0 else -1), i, f'{x:+.1f}%', va='center', ha='left' if x >= 0 else 'right', fontsize=11)
    ax.axvline(0, color=INK, lw=1); ax.set_xlim(-23, 35); ax.invert_yaxis(); ax.set_xlabel('Family mean reduction versus SharedPrior [%]')
    style_axis(ax); fig.tight_layout()
    charts['families'] = figure('families', fig, 'Sport and SUV improve in mean; Compact worsens by 11.7%. Family labels are used retrospectively for analysis, not for learned assignments.')
    speed = t['query_speeds'].groupby(['speed', 'method']).yaw_rmse_deg_s.mean().unstack('method')
    fig, ax = plt.subplots(figsize=(10.2, 3.4))
    ax.axvspan(9, 13, color='#f4ece2', alpha=.65); ax.axvspan(29, 33, color='#f4ece2', alpha=.65)
    for m, color, marker, ls in [('SharedPrior', '#657e8b', 's', '--'), ('LearnedGroups', '#927247', '^', ':'), ('CoverageGuard', TEAL, 'o', '-')]:
        ax.plot(speed.index, speed[m], color=color, marker=marker, linestyle=ls, label=LABELS[m], lw=1.8, ms=5)
    ax.set_xticks(speed.index); ax.set(xlabel='Constant query speed [m/s]', ylabel='Mean yaw RMSE [deg/s]'); ax.legend(frameon=False, ncol=3, fontsize=10)
    style_axis(ax); ax.grid(axis='y', color='#e8eef1'); fig.tight_layout()
    charts['speeds'] = figure('speeds', fig, 'All vehicles and both probes at each query speed, including locally observed cases. This differs from the primary unseen-anchor subset. Shaded regions lie outside fleet training coverage; the guard equals SharedPrior at 9 and 33 m/s.')
    return charts


def table(headers, rows, numeric=False):
    head = ''.join('<th scope="col">'+html.escape(str(v))+'</th>' for v in headers)
    body = ''.join('<tr>'+''.join(('<th scope="row">' if i == 0 else '<td>')+html.escape(str(v))+('</th>' if i == 0 else '</td>') for i, v in enumerate(row))+'</tr>' for row in rows)
    return '<div class="table-scroll"><table'+(' class="numeric"' if numeric else '')+'><thead><tr>'+head+'</tr></thead><tbody>'+body+'</tbody></table></div>'


def overview():
    return '''<figure class="overview"><svg viewBox="0 0 1000 340" role="img" aria-label="Local yaw records feed personalized physical identification; a server learns prior centers and assignments; speed support selects the forecast source" xmlns="http://www.w3.org/2000/svg">
<defs><marker id="overview_arrow" markerWidth="9" markerHeight="9" refX="8" refY="4.5" orient="auto"><path d="M0 0 L9 4.5 L0 9Z" fill="#607481"/></marker></defs>
<rect x="12" y="18" width="304" height="303" rx="13" fill="#eff6f8" stroke="#c6d9e1"/><text x="33" y="49" font-size="18" font-weight="650" fill="#183240">On each vehicle</text>
<rect x="33" y="68" width="262" height="82" rx="7" fill="white" stroke="#c6d9e1"/><text x="48" y="94" font-size="16" fill="#183240">12 s at one speed</text><text x="48" y="120" font-size="14" fill="#526b79">Yaw + applied steering + speed</text><text x="48" y="140" font-size="14" fill="#526b79">Known geometry and initial state</text>
<path d="M164 151 V174" stroke="#607481" stroke-width="2" marker-end="url(#overview_arrow)"/><rect x="33" y="178" width="262" height="107" rx="7" fill="white" stroke="#c6d9e1"/><text x="48" y="205" font-size="16" fill="#183240">Continuous-time physical OE</text><text x="48" y="231" font-size="14" fill="#526b79">Own six-parameter model θᵢ</text><text x="48" y="253" font-size="14" fill="#526b79">Yaw loss + group prior penalty</text><text x="48" y="275" font-size="14" fill="#526b79">Measured trajectories stay local</text>
<rect x="392" y="110" width="251" height="154" rx="12" fill="#e6f4f2" stroke="#81b5b4"/><text x="411" y="141" font-size="18" font-weight="650" fill="#183240">Server: learned priors</text><text x="411" y="171" font-size="15" fill="#183240">K = 3 centers and assignments</text><text x="411" y="198" font-size="14" fill="#526b79">Nearest-center reassignment</text><text x="411" y="220" font-size="14" fill="#526b79">Mean log-parameter centers</text><text x="411" y="245" font-size="14" fill="#526b79">No shared vehicle parameter vector</text>
<path d="M296 202 H389" stroke="#607481" stroke-width="2" marker-end="url(#overview_arrow)"/><text x="328" y="168" font-size="12" fill="#526b79">log θᵢ, loss</text><path d="M392 242 H319" stroke="#607481" stroke-width="2" marker-end="url(#overview_arrow)"/><text x="332" y="265" font-size="12" fill="#526b79">prior center</text>
<rect x="713" y="18" width="275" height="303" rx="13" fill="#f7f5ef" stroke="#ded5c0"/><text x="733" y="49" font-size="18" font-weight="650" fill="#183240">Forecast for this vehicle</text><text x="733" y="83" font-size="15" fill="#183240">Query speed inside group interval?</text><rect x="733" y="104" width="235" height="66" rx="7" fill="white" stroke="#c6d9e1"/><text x="746" y="130" font-size="15" fill="#087f87">Yes → learned-group fit θᵢ</text><text x="746" y="154" font-size="13" fill="#526b79">Personalized to this vehicle</text><rect x="733" y="191" width="235" height="66" rx="7" fill="white" stroke="#c6d9e1"/><text x="746" y="217" font-size="15" fill="#b45309">No → SharedPrior fit θᵢ</text><text x="746" y="241" font-size="13" fill="#526b79">Also personalized to this vehicle</text><text x="733" y="289" font-size="13" fill="#526b79">Eligibility from speed metadata only</text>
<path d="M644 187 H709" stroke="#607481" stroke-width="2" marker-end="url(#overview_arrow)"/></svg><figcaption>Conceptual workflow. Sharing learns regularization centers; each vehicle retains its own physical parameters. The forecast rule selects between two fits for the same vehicle.</figcaption></figure>'''


def render(d):
    t, review, means, plant = d['tables'], d['review'], d['means'], d['plant']
    plots = charts(d)
    params = [('C_f/m', 'Front small-slip stiffness / mass', 'm/s² per rad', '15–150'),
              ('C_r/m', 'Rear small-slip stiffness / mass', 'm/s² per rad', '15–150'),
              ('m/I_z', 'Mass / yaw inertia', '1/m²', '0.25–1.6'),
              ('μ', 'Friction / force-cap scale', 'dimensionless', '0.4–1.5'),
              ('σ_f', 'Front force-relaxation length', 'm', '0.15–1.5'),
              ('σ_r', 'Rear force-relaxation length', 'm', '0.15–1.5')]
    state = equation('eq_state', [r'\mathbf{x}_i=(\beta_i,r_i,q_{f,i},q_{r,i})^{\mathsf{T}},\qquad q_{j,i}=F_{yj,i}/m_i',
                      r'\boldsymbol{\theta}_i=(p_{1,i},p_{2,i},p_{3,i},\mu_i,\sigma_{f,i},\sigma_{r,i})^{\mathsf{T}}',
                      r'p_{1,i}=C_{f,i}/m_i,\quad p_{2,i}=C_{r,i}/m_i,\quad p_{3,i}=m_i/I_{z,i}'],
                     'States: sideslip, yaw rate, and front/rear lateral forces divided by mass. Six physical ratios and relaxation parameters are fitted per vehicle.')
    model = equation('eq_model', [r'\dot\beta=(q_f+q_r)/v-r,\qquad \dot r=p_3(l_fq_f-l_rq_r)',
                    r'\dot q_f=(v/\sigma_f)(q_f^\star-q_f),\qquad \dot q_r=(v/\sigma_r)(q_r^\star-q_r)',
                    r'q_f^\star=a_f\tanh(p_1\alpha_f/a_f),\qquad q_r^\star=a_r\tanh(p_2\alpha_r/a_r)',
                    r'\alpha_f=\delta-\beta-l_fr/v,\qquad \alpha_r=-\beta+l_rr/v',
                    r'a_f=\mu g l_r/(l_f+l_r),\qquad a_r=\mu g l_f/(l_f+l_r)'],
                    'Continuous-time bicycle dynamics with tanh tire targets and first-order front/rear force relaxation. Speed enters the equations explicitly.')
    local = equation('eq_local', [r'y_{i,k}=r_{i,k}+\epsilon_{i,k},\quad \epsilon_{i,k}\sim\mathcal{N}(0,s_r^2),\quad \mathbf{z}_i=\log\boldsymbol{\theta}_i',
                    r'L_i(\mathbf{z}_i)=\sum_{k=0}^{N}\left[(\hat r_{i,k}(\exp\mathbf{z}_i)-y_{i,k})/s_r\right]^2'],
                    'Local output-error loss is the sum of squared simulated yaw residuals divided by the yaw noise standard deviation; parameters are fitted in log coordinates.')
    objective = equation('eq_objective', [r'\min_{\{\mathbf{z}_i\in\mathcal{Z},c_i\},\{\boldsymbol{\eta}_g\}}\ \sum_{i=1}^{M}\left[L_i(\mathbf{z}_i)+\|\mathbf{W}(\mathbf{z}_i-\boldsymbol{\eta}_{c_i})\|_2^2\right]',
                        r'\mathbf{W}=\operatorname{diag}(10,10,10,0,4,4),\qquad c_i\in\{1,2,3\}'],
                        'Joint objective sums local yaw loss and quadratic log-parameter deviations from assigned group centers. Three groups are fixed; the friction weight is zero.')
    updates = equation('eq_updates', [r'\mathbf{z}_i^{t+1}\ \approx\ \operatorname{arg\,min}_{\mathbf{z}\in\mathcal{Z}}\left[L_i(\mathbf{z})+\|\mathbf{W}(\mathbf{z}-\boldsymbol{\eta}_{c_i^t}^{t})\|_2^2\right]',
                      r'c_i^{t+1}=\operatorname{arg\,min}_{g}\|\mathbf{W}(\mathbf{z}_i^{t+1}-\boldsymbol{\eta}_g^t)\|_2^2',
                      r'\boldsymbol{\eta}_g^{t+1}=\frac{1}{|\mathcal{I}_g^{t+1}|}\sum_{i\in\mathcal{I}_g^{t+1}}\mathbf{z}_i^{t+1}'],
                      'Alternate local personalized fits, nearest-center assignments, and group means of fitted log parameters. An empty group retains its previous center.')
    metric = equation('eq_metric', [r'E_{f,i,v,p}^{m}=\sqrt{\frac{1}{N+1}\sum_{k=0}^{N}(\hat r_{f,i,k}^{m}(v,p)-r_{f,i,k}^{\mathrm{clean}}(v,p))^2}',
                     r'e_{f,i}^{m}=\frac{1}{4}\sum_{v\in\mathcal{V}\setminus\{v_{f,i}\}}\sum_{p=1}^{2} E_{f,i,v,p}^{m},\quad \mathcal{V}=\{13,21,29\}',
                     r'\overline{E}^{m}=\frac{1}{10}\sum_{f=1}^{10}\frac{1}{18}\sum_{i=1}^{18}e_{f,i}^{m},\qquad G_b=100(1-\overline{E}^{\mathrm{guard}}/\overline{E}^{b})'],
                     'Primary metric: clean yaw RMSE in each case, mean of four unseen-anchor cases per vehicle, mean over 18 vehicles per fleet, and mean over ten fleets. Gain is a ratio of the resulting grand means.')
    method_table = table(['Method', 'What is fitted / shared', 'Question answered'], [
        ('Local OE', 'Independent six-parameter fit; no penalty', 'How far does the structured local model go alone?'),
        ('NominalPrior', 'Independent fit with a fixed engineering center', 'Does learned sharing improve on strong local regularization?'),
        ('SharedPrior', 'Personalized fits around one learned center for all 18 vehicles', 'Is one population prior sufficient?'),
        ('MixedGroups', 'Three fixed six-client groups, each balanced over families and speeds', 'Is useful grouping better than equally sized mixed partitions?'),
        ('LearnedGroups', 'K=3 centers and assignments learned from local parameter updates', 'Can compatible sharing be learned without family labels?'),
        ('CoverageGuard', 'LearnedGroups inside assigned support; otherwise same vehicle’s SharedPrior fit', 'Does the complete operational rule beat the primary controls?'),
        ('OracleFamily', 'Three known family partitions; personalized fits within each', 'Privileged reference for one useful partition; not an optimum bound'),
        ('Exact', 'Generating model used only to score simulation accuracy', 'Numerical reference; excluded from method rankings')])
    main_rows = []
    for m in METHODS:
        comp = d['analysis']['decision']['comparisons'].get(m)
        main_rows.append((LABELS[m], f'{means[m]:.6f}', '—' if comp is None else f'{comp["gain_percent"]:.2f}%',
                          '—' if comp is None else f'{comp["fleets_improved"]}/10'))
    result_table = table(['Method', 'Yaw RMSE [deg/s]', 'Combined method reduction vs row', 'Fleet wins vs row'], main_rows, True)
    interval_rows = []
    for m in ['SharedPrior', 'NominalPrior', 'LearnedGroups']:
        c = d['analysis']['decision']['comparisons'][m]; lo, hi = c['fleet_bootstrap_ci_deg_s']
        interval_rows.append((LABELS[m]+' minus combined method', f'{c["absolute_reduction_deg_s"]:.6f}', f'[{lo:.6f}, {hi:.6f}]', 'Positive interval' if lo > 0 else 'Crosses zero'))
    interval_table = table(['Paired comparison', 'Absolute reduction [deg/s]', '95% fleet bootstrap interval', 'Interpretation'], interval_rows, True)
    family_rows = []
    for f in ['Compact', 'Sport', 'SUV']:
        row = t['review_families'].set_index('family').loc[f]; v = t['vehicles'][t['vehicles'].family == f]
        family_rows.append((f, f'{row.SharedPrior:.6f}', f'{row.CoverageGuard:.6f}', f'{row.guard_gain_vs_shared_percent:+.2f}%',
                            f'{int(row.fleet_wins_vs_shared)}/10', f'{int((v.CoverageGuard<v.SharedPrior).sum())}/60'))
    family_table = table(['Family', 'SharedPrior', 'Combined method', 'Mean reduction', 'Family fleet wins', 'Vehicle wins'], family_rows, True)
    quantile_rows = [(label, f'{review["primary_quantiles_deg_s"][key]["SharedPrior"]:.6f}',
                     f'{review["primary_quantiles_deg_s"][key]["CoverageGuard"]:.6f}') for key, label in
                     [('0.5', 'Median'), ('0.9', 'p90'), ('0.95', 'p95'), ('1.0', 'Maximum')]]
    quantile_table = table(['Vehicle statistic', 'SharedPrior [deg/s]', 'Combined method [deg/s]'], quantile_rows, True)
    anchors = plant['population']['anchors']
    anchor_table = table(['Family anchor', 'Mass [kg]', 'Yaw inertia [kg m²]', 'l_f / l_r [m]'],
                         [(f, a['mass_kg'], a['inertia_kg_m2'], f'{a["geometry_m"][0]:.2f} / {a["geometry_m"][1]:.2f}') for f, a in anchors.items()], True)
    inputs_table = table(['Signal', 'Frequencies [Hz]', 'Relative weights', 'Phases [rad]'],
                         [(key, ', '.join(map(str, val['frequencies_hz'])), ', '.join(map(str, val['weights'])), ', '.join(map(str, val['phases_rad']))) for key, val in plant['inputs'].items()])
    peer_means = d['peers'].groupby('method').yaw_rmse_deg_s.mean()
    peer_table = table(['Related-family development method', 'Mean unseen-anchor RMSE [deg/s]'],
                      [(label, f'{peer_means[m]:.6f}') for m, label in [('LocalOE', 'Local OE'), ('NominalPrior', 'Fixed nominal prior'),
                        ('SameSpeedAfter', 'Learned prior, same-speed peers'), ('Complementary', 'Learned prior, complementary-speed peers')]], True)
    group_table = table(['Member', 'Retrospective family', 'Training speed [m/s]'],
                        [(v['client'], v['family'], v['training_speed']) for v in review['worst_guard_group']['members']])
    source_names = ['docs/continuous_time_paper_story.md', 'docs/cfl_coverage_primary_result_review.md',
                    'code/src/federated_lpv/physical_ct_oe.py', 'code/src/federated_lpv/tire_relaxation.py',
                    'code/src/federated_lpv/federated_relaxation.py', 'code/src/federated_lpv/coverage_guard.py',
                    'code/config/paper_cfl_coverage_confirmation.json', f'results/tables/{PREFIX}_analysis.json',
                    f'results/tables/{PREFIX}_result_review.json']
    source_table = table(['Repository source', 'SHA-256 (line-ending normalized)'], [(n, d['sources'][n]) for n in source_names])
    payload = dict(date='2026-12-02', source_snapshot_commit=d['source_snapshot_commit'],
                   means_deg_s=means.to_dict(), primary_decision=d['analysis']['decision'],
                   fleet_means=t['fleets'].to_dict(orient='records'), family_means=t['review_families'].to_dict(orient='records'),
                   vehicle_quantiles=review['primary_quantiles_deg_s'], unguarded_vs_shared=review['unguarded_vs_shared'],
                   source_hashes={n: d['sources'][n] for n in source_names})
    evidence = json.dumps(payload, indent=2, allow_nan=False).replace('<', '\\u003c')
    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="description" content="Continuous-time personalized federated vehicle identification: model, group-prior algorithm, experimental comparisons, frozen results and limits.">
<title>Continuous-time vehicle identification — paper discussion</title>
<style>
:root{{--ink:{INK};--muted:{MUTED};--teal:{TEAL};--amber:{AMBER};--line:#d5e0e6;--pale:#edf6f5;--paper:#fff}}
*{{box-sizing:border-box}}html{{scroll-behavior:smooth;scroll-padding-top:82px}}body{{margin:0;background:#edf2f5;color:var(--ink);font:17px/1.65 system-ui,-apple-system,"Segoe UI",sans-serif}}main{{max-width:1180px;margin:auto;padding:28px 28px 70px}}header{{background:#163542;color:white;border-radius:15px;padding:38px 40px}}header .eyebrow{{color:#8fdbd4}}h1{{font-size:clamp(29px,4vw,44px);line-height:1.13;letter-spacing:-.025em;margin:12px 0 18px;max-width:950px}}h2{{font-size:27px;line-height:1.25;letter-spacing:-.01em;margin:0 0 18px}}h3{{font-size:19px;line-height:1.35;margin:25px 0 9px}}p{{margin:12px 0}}.eyebrow{{font-size:12px;text-transform:uppercase;letter-spacing:.11em;font-weight:700;color:var(--teal)}}.lead{{font-size:20px;line-height:1.55;max-width:95ch}}header .meta{{font-size:13px;color:#c4d9e1;margin-top:22px}}.top-actions{{display:flex;flex-wrap:wrap;gap:12px;align-items:center;margin-top:20px}}button{{font:inherit;border:1px solid #b5cdd1;background:white;color:var(--ink);border-radius:7px;padding:7px 13px;cursor:pointer;font-size:14px}}button:hover{{background:#edf6f5}}button:focus-visible,a:focus-visible,input:focus-visible,summary:focus-visible{{outline:3px solid #c78d3c;outline-offset:3px}}nav{{position:sticky;top:0;z-index:5;display:flex;gap:6px;overflow-x:auto;background:rgba(237,242,245,.97);padding:14px 0 12px;border-bottom:1px solid var(--line)}}nav a{{white-space:nowrap;color:var(--ink);background:white;border:1px solid var(--line);border-radius:6px;padding:5px 10px;text-decoration:none;font-size:13px}}section{{background:white;border:1px solid var(--line);border-radius:12px;margin:22px 0;padding:31px 34px}}.section-kicker{{display:block;font-size:12px;color:var(--teal);font-weight:750;letter-spacing:.09em;text-transform:uppercase;margin-bottom:8px}}.claim{{border-left:5px solid var(--teal);padding:15px 20px;background:var(--pale);margin:18px 0}}.boundary{{border-left:5px solid #ba8435;background:#fbf5e9;padding:14px 20px;margin:18px 0}}.grid{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:26px;align-items:start}}.cards{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:15px;margin-top:23px}}.card{{border:1px solid var(--line);background:#f8fbfc;border-radius:9px;padding:16px}}.card strong{{display:block;color:var(--teal);font-size:30px;line-height:1.2;margin-bottom:7px}}.card span{{font-size:14px;line-height:1.5;display:block}}figure{{margin:20px 0;min-width:0}}figure>svg,.equation>svg{{display:block;width:100%;height:auto}}figcaption,.small{{font-size:14px;color:var(--muted);line-height:1.55}}figcaption{{margin-top:8px}}.equation{{padding:8px 11px;margin:18px 0;background:#f7fafb;border:1px solid #e5edf0;border-radius:7px;overflow-x:auto}}.equation svg{{min-width:650px}}.table-scroll{{overflow:auto;max-width:100%;margin:16px 0}}table{{border-collapse:collapse;width:100%;font-size:14px;line-height:1.5}}thead th{{background:#eef4f7;font-weight:650}}td,th{{text-align:left;vertical-align:top;padding:10px 12px;border-bottom:1px solid var(--line)}}tbody th{{font-weight:600}}.numeric td{{font-variant-numeric:tabular-nums}}td:last-child{{min-width:90px}}ul,ol{{padding-left:23px}}li{{margin:8px 0}}code{{font:13px/1.5 ui-monospace,"Cascadia Code",Consolas,monospace;overflow-wrap:anywhere}}pre{{background:#eef4f7;padding:15px;border-radius:7px;overflow:auto;white-space:pre;font:13px/1.6 ui-monospace,Consolas,monospace}}details{{border-top:1px solid var(--line);margin:20px 0;padding-top:14px}}summary{{font-size:16px;font-weight:650;cursor:pointer}}a{{color:var(--teal)}}.status-list{{display:grid;grid-template-columns:150px 1fr;gap:8px 18px;font-size:15px;margin:18px 0}}.status-list dt{{font-weight:700;color:var(--teal)}}.status-list dd{{margin:0}}.status-list dt.open{{color:var(--amber)}}.route-demo{{background:#f4f8fa;border:1px solid var(--line);border-radius:9px;padding:18px;margin:20px 0}}.demo-controls{{display:flex;gap:20px;flex-wrap:wrap;align-items:center}}fieldset{{margin:0;padding:8px 13px;border:1px solid #b5c9d2;border-radius:6px}}legend{{font-size:13px}}label{{font-size:14px}}input[type=range]{{width:220px;max-width:100%;accent-color:var(--teal)}}input[type=checkbox]{{accent-color:var(--teal)}}.route-demo svg{{width:100%;height:auto;display:block;margin:10px 0}}output{{display:block;font-weight:650;min-height:1.7em}}.demo-query{{display:flex;gap:12px;align-items:center;flex-wrap:wrap}}.footnote{{border-top:1px solid var(--line);padding-top:18px;color:var(--muted);font-size:13px}}.nowrap{{white-space:nowrap}}
@media(max-width:760px){{main{{padding:14px 12px 40px}}header{{padding:26px 23px}}section{{padding:23px 18px}}.grid,.cards{{grid-template-columns:1fr}}h2{{font-size:23px}}body{{font-size:16px}}.status-list{{grid-template-columns:1fr;gap:3px}}.status-list dd{{margin-bottom:10px}}.equation svg{{min-width:620px}}.demo-controls{{gap:12px}}}}
@media(prefers-reduced-motion:reduce){{html{{scroll-behavior:auto}}}}
@media print{{@page{{size:A4;margin:16mm 15mm}}body{{background:white;font-size:10pt;line-height:1.5}}main{{padding:0;max-width:none}}header{{background:white;color:var(--ink);padding:0;border-radius:0}}header .eyebrow,header .meta{{color:var(--muted)}}h1{{font-size:25pt}}h2{{font-size:17pt}}h3{{font-size:12pt}}nav,.top-actions,.demo-controls{{display:none}}section{{border:0;border-radius:0;padding:18px 0;margin:0}}figure,.card,.equation,.claim,.boundary,tr{{break-inside:avoid}}figure{{margin:14px 0}}figcaption,.small{{font-size:9pt}}table{{font-size:8.5pt}}td,th{{padding:6px 7px}}.equation svg{{min-width:0}}.grid{{grid-template-columns:1fr;gap:12px}}.cards{{gap:10px}}.table-scroll{{overflow:visible}}.route-demo{{padding:10px}}a{{color:inherit;text-decoration:none}}.source-hashes{{font-size:7pt}}}}
.source-hashes th,.source-hashes td{{overflow-wrap:anywhere;word-break:break-word;font-size:12px}}
@media screen and (max-width:760px){{figure{{overflow-x:auto}}figure>svg{{min-width:580px}}.overview>svg{{min-width:850px}}}}
@media print{{.source-hashes th,.source-hashes td{{font-size:7.5pt}}}}
</style></head><body><main>
<header><div class="eyebrow">Paper discussion · continuous-time physical-model direction</div>
<h1>Learning compatible priors for personalized vehicle identification</h1>
<p class="lead">Can heterogeneous vehicles improve each other’s speed-dependent physical models when each supplies only a short yaw-rate record at one speed?</p>
<p>The latest evidence supports a fleet-average prediction benefit from learned group priors with a fixed speed-support rule. This document explains the model, algorithm, comparisons and qualifications needed to assess that result.</p>
<div class="meta">Jakob Weber · discussion basis for colleagues · evidence snapshot 2 December 2026<br>Continuous-time model direction initiated by Markus Gurtner · simulation study · no new fitting for this document</div>
<div class="top-actions"><button type="button" id="print">Print / save as PDF</button><button type="button" id="download">Download numerical summary</button></div></header>
<nav aria-label="Document sections"><a href="#problem">1 · Idea</a><a href="#model">2 · Model</a><a href="#method">3 · Method</a><a href="#protocol">4 · Experiment</a><a href="#results">5 · Results</a><a href="#limits">6 · Transfer &amp; coverage</a><a href="#history">7 · Evidence sequence</a><a href="#paper">8 · Paper discussion</a><a href="#sources">9 · Sources</a></nav>

<section id="problem"><span class="section-kicker">01 · Research problem</span><h2>The information is local; useful prior knowledge is distributed</h2>
<p>A vehicle needs a lateral-dynamics model beyond the speed at which it was identified. Here it supplies just one 12-second steering/yaw record. The continuous-time physical equations already prescribe how speed enters the dynamics. What remains uncertain is the vehicle’s parameter vector.</p>
<p>A nominal engineering prior can reduce variance in that short-record fit. A prior learned from the fleet can adapt to its actual dynamics, but one population center can pull different vehicles toward an unsuitable compromise. The proposed method learns several centers and lets each vehicle keep its own parameters.</p>
<div class="claim"><strong>Working paper claim.</strong> With locally narrow speed data from heterogeneous vehicles, learned-group sharing with a fixed speed-support rule improves fleet-average yaw-rate prediction at locally unseen speeds within fleet coverage, compared with one learned shared prior, a fixed nominal prior and local-only identification.</div>
<div class="cards"><div class="card"><strong>13.9%</strong><span>Lower primary mean error than one learned shared prior; 9/10 fleet wins.</span></div><div class="card"><strong>180 vehicles</strong><span>Ten fresh fleets, each with Compact, Sport and SUV variants.</span></div><div class="card"><strong>Prediction</strong><span>The supported endpoint. Closed-loop benefit for this learned-prior method remains open.</span></div></div>
{overview()}
<h3>Why the continuous-time model changes the argument</h3>
<p>Markus’s proposal replaced a flexible collection of speed-map coefficients with a compact physical parameterization. A local physical model can generalize in speed without observations at every query speed. We therefore ask what learned sharing adds beyond that strong local structure and a fixed prior. Missing directions in the older seven-function LPV basis are not the central explanation for these latest results.</p>
<p class="small">Scope of this document: the latest continuous-time physical-model and learned-prior pipeline. The existing LaTeX still describes the earlier local-OE-to-LPV-map estimator; its matrix-error and LQI numbers are not used as validation here.</p></section>

<section id="model"><span class="section-kicker">02 · Vehicle model and observation assumptions</span><h2>A personalized continuous-time bicycle model</h2>
<p>The latest implementation extends the four-parameter physical model with front and rear lateral-force relaxation. The four dynamic states are sideslip β, yaw rate r, and mass-normalized axle forces q<sub>f</sub>, q<sub>r</sub>. Vehicle index i is suppressed in the dynamics below.</p>
{state}{model}
<p>Here δ is the known applied steering angle, v is the known positive speed, l<sub>f</sub> and l<sub>r</sub> are known distances from the center of gravity to the axles, and g = 9.81 m/s². The static axle loads define the force caps. The tanh law provides nonlinear saturation; σ/v is the corresponding force-relaxation time constant. Internal angles and yaw rates are in radians and rad/s.</p>
    {table(['Estimated coordinate', 'Meaning', 'Units', 'Fit bounds', 'Nominal center'], [(*row, f'{value:.6g}') for row, value in zip(params, plant['nominal_parameters'])])}
<p>The identified quantities include ratios, not absolute mass, inertia and tire stiffness separately. In particular, prediction accuracy does not establish recovery of all physical quantities.</p>
<div class="grid"><div><h3>What each estimator receives</h3><ul><li>Noisy yaw-rate samples y<sub>i,k</sub>.</li><li>The applied steering sequence, constant record speed and known geometry.</li><li>A deliberately settled, known zero initial state.</li><li>Public bounds, starts, noise scale and penalty weights.</li></ul></div><div><h3>What remains latent or reserved</h3><ul><li>Sideslip and front/rear axle-force states are simulated, not measured for fitting.</li><li>Generating parameters and clean state trajectories are used only for evaluation.</li><li>Family labels do not enter learned grouping or restart selection.</li><li>No test output, test RMSE or oracle family assignment is used to tune the fit.</li></ul></div></div>
<div class="boundary"><strong>Matched-model assumption.</strong> Both plant and estimator use the tanh/relaxation model. The true friction is 0.9 and the true relaxation lengths are 0.4/0.7 m for every vehicle. These lengths are estimated by the fitter, but heterogeneity in their true values is not tested. This is a CFL-FF population adaptation, not a replay of its original Pacejka plant.</div>
<details><summary>From the CFL-FF population to this simulator</summary><p>Family anchors and hierarchical variation are inherited from the CFL-FF setup. Small-slip stiffness is mapped from its lateral tire coefficients using C<sub>j</sub> = B<sub>j</sub>C<sub>j,tire</sub> μ F<sub>zj</sub>. The Pacejka E coefficient does not enter this small-slip slope or the tanh force law. Payload changes mass, yaw inertia and center-of-gravity geometry before stiffness and parameter ratios are formed.</p>{anchor_table}<p>These are design anchors, not the realized means of the sampled fleets. Variation includes family log scale 0.03, mass/inertia correlation 0.72, client log scale 0.02, additive tire-coefficient variation, payload fraction 0–0.25, payload position −0.20 to 0.25 wheelbases relative to the unloaded center of gravity, and tire-condition factors 0.85–1.10. Geometry varies between vehicles but is supplied to each estimator.</p></details></section>

<section id="method"><span class="section-kicker">03 · Identification and federated learning</span><h2>Share a prior; retain an individual model</h2>
<p>For a candidate positive parameter vector, the continuous-time equations are integrated from the known initial state using that vehicle’s applied steering and speed. Output-error identification minimizes simulated yaw residuals over the whole record; measured yaw is not fed back into a predictor during the rollout.</p>
{local}
<p>The yaw noise standard deviation is s<sub>r</sub> = 0.03 deg/s, converted to radians internally. All records have the same length and sampling interval. A group center η<sub>g</sub> is a six-component vector in log-parameter coordinates. The joint training objective is:</p>
{objective}
<p>The box ℤ contains the logarithms of the positive parameter bounds. The penalty expresses regularization, not a calibrated probability distribution. The zero weight on μ leaves friction unregularized and excludes it from group distances; weak excitation means its reliable recovery is not a result of this experiment.</p>
<h3>Alternating client/server updates</h3>{updates}
<ol><li><strong>Initialize locally.</strong> Run bounded multistart Local OE. Initialize K=3 groups with weighted K-means on selected local log-parameter estimates.</li><li><strong>Update each vehicle.</strong> Solve its own nonlinear yaw-loss-plus-prior problem with the current assigned center.</li><li><strong>Update the server.</strong> Reassign vehicles to the nearest weighted center and recompute each nonempty center as the mean of its members’ log parameters. Empty groups retain their previous center.</li><li><strong>Repeat and select.</strong> Keep every restart outcome. Select the lowest final penalized training objective among converged restarts, using a deterministic tie break.</li></ol>
<div class="grid"><div><h3>Information exchange</h3><p>Each local update sends six fitted log parameters and one scalar data-loss value. The server returns a six-component assigned center. Training-speed metadata determines group support. Measured trajectories remain on clients.</p><p class="small">The scalar loss accounts for the shared objective. These messages are not a formal privacy guarantee, and the experiment does not evaluate a secure deployment or a new general-purpose FL optimizer.</p></div><div><h3>Numerical protocol</h3><p>K is fixed to three; the number of groups is not learned. Restart seeds are 1701–1703. The cap is 80 outer rounds and 50 function evaluations per local round update. Standalone local fits allow 150 evaluations. Outer convergence requires stable assignments, relative objective change below 10⁻⁶, maximum log-parameter movement below 0.001 and converged local solves.</p><p class="small">A fixed K=3 reflects the designed population size in families. Its suitability for unknown real-fleet complexity remains an open question.</p></div></div>
<h3>The speed-support rule</h3><p>For the assigned group, collect its members’ training speeds. Use that vehicle’s LearnedGroups fit if the query speed lies between their minimum and maximum, inclusive. Otherwise use that same vehicle’s SharedPrior fit. A single observed group speed supports only that speed. The numerical tolerance is 10⁻¹⁰ m/s.</p>
<div class="route-demo"><p><strong>Explore the rule.</strong> Change the group’s observed speeds and query speed. This illustrates eligibility only; it does not calculate forecast error.</p><div class="demo-controls"><fieldset><legend>Group training speeds</legend><label><input class="group-speed" type="checkbox" value="13" checked> 13 m/s</label> <label><input class="group-speed" type="checkbox" value="21" checked> 21 m/s</label> <label><input class="group-speed" type="checkbox" value="29"> 29 m/s</label></fieldset><div class="demo-query"><label for="query">Query speed</label><input id="query" type="range" min="9" max="33" step="0.5" value="29"><span id="query-value">29.0 m/s</span></div></div><svg id="support-demo" viewBox="0 0 850 105" role="img" aria-label="Speed support illustration"><line x1="45" y1="47" x2="805" y2="47" stroke="#9eb4bf" stroke-width="3"/><line id="interval" x1="172" y1="47" x2="425" y2="47" stroke="#087f87" stroke-width="12" stroke-linecap="round"/><g id="anchors"></g><line id="query-line" x1="678" x2="678" y1="15" y2="70" stroke="#b45309" stroke-width="3"/><text x="45" y="95" font-size="14" fill="#607481">9 m/s</text><text x="753" y="95" font-size="14" fill="#607481">33 m/s</text></svg><output id="route-result" aria-live="polite">29.0 m/s is outside [13, 21]: use this vehicle’s SharedPrior fit.</output><noscript><p>The interactive controls require JavaScript. The displayed example is a group trained at 13 and 21 m/s with a 29 m/s query, which falls back to SharedPrior.</p></noscript></div>
<p>The rule is frozen before evaluation and uses membership and speed metadata only. It adds no fit and no simulator call; saved whole-case forecast errors are copied from the selected source. Routing is constant during each constant-speed test. Continuous driving with online switching is not evaluated.</p></section>

<section id="protocol"><span class="section-kicker">04 · Experiment and comparisons</span><h2>A controlled test of useful sharing beyond local physics</h2>
<div class="grid"><div><h3>Fresh primary cohort</h3><ul><li>Ten independently generated fleets, seeds 2501–2510.</li><li>18 vehicles per fleet: six Compact, six Sport, six SUV.</li><li>Two vehicles per family at each training speed: 13, 21 and 29 m/s.</li><li>One 12-second record per vehicle; 216 seconds of recorded data per fleet.</li><li>Sampling at 0.01 s; RK4 internal step at most 0.001 s.</li></ul></div><div><h3>Prediction evaluation</h3><ul><li>New slow and broadband steering probes, distinct from training.</li><li>Seven query speeds: 9, 13, 17, 21, 25, 29 and 33 m/s.</li><li>Primary: the two other anchor speeds for each vehicle.</li><li>720 primary cases per method; 2,520 cases over the full grid.</li><li>Clean yaw-rate truth scores forecasts. Test noise is not the primary target.</li></ul></div></div>
<p>All vehicles contribute their own training record. This evaluates personalized cross-speed prediction for participating vehicles, not transfer of a frozen library to wholly new vehicles. Excitation is prescribed and open loop; the 12-second budget is a controlled simulation constraint, not a claim about a standard commissioning procedure.</p>
<details><summary>Exact excitation and operating checks</summary><p>Each input is the weighted sum of the sinusoids below, multiplied by a one-second sin² taper at both ends and normalized to a steering peak of 0.35 deg. The training yaw observations include independent zero-mean Gaussian noise with standard deviation 0.03 deg/s.</p>{inputs_table}<p>Saved training and forecast checks require peak |β| ≤ 5 deg, peak |a<sub>y</sub>| ≤ 6 m/s² and peak steering-rate magnitude ≤ 30 deg/s. All complementary operational fits and forecast checks pass. These are tested operating bounds, not a robust stability or safety certificate.</p></details>
<h3>What each comparison isolates</h3>{method_table}
<p>NominalPrior uses the geometric mean of 6,000 independent population-design draws (2,000 per family), generated before fitting these confirmation vehicles. It has engineering knowledge of the designed population, including centers of 0.9 for friction and 0.4/0.7 m for the common true relaxation lengths. It is intentionally a strong fixed-prior baseline; it uses no confirmation fit or test output.</p>
<p>MixedGroups is a controlled, stratified partition: every six-client group contains two vehicles per family and two records per training speed. It matches the group count and average group size; learned groups can be unbalanced or have fewer active groups. Its construction uses labels as a benchmark design, not as an input to LearnedGroups. OracleFamily supplies a privileged reference partition; it need not outperform every learned solution on every vehicle.</p>
<h3>Primary metric and statistical unit</h3>{metric}
<p>Each E is a separate full-record RMSE; the endpoint averages these errors rather than taking one RMSE over concatenated records. Ten fleets are the independent replication units. A paired bootstrap resamples whole fleets 10,000 times with fixed seed 552910 and forms intervals for the mean absolute baseline-minus-combined difference.</p>
<p>Primary success requires at least 5% lower pooled mean error than <em>each</em> of SharedPrior and NominalPrior, at least 8/10 fleet wins against each, positive lower 95% paired fleet-bootstrap bounds, lower pooled means than Local OE and MixedGroups, and passing operational numerical and operating checks. The 5% margin applies to the point estimate, not the lower confidence bound.</p>
<div class="boundary"><strong>Primary and paired coverage endpoints are distinct.</strong> A second condition places the same 18 physical vehicles entirely at 13 m/s. Its six unchanged low-speed targets reuse their exact local records and local/nominal fits, so changing only peers’ speeds would test complementary versus same-speed sharing. Learned restarts for fleets 2506 and 2509 do not converge within the fixed budget. The full paired coverage endpoint is therefore unavailable; those fleets are not removed.</div></section>

<section id="results"><span class="section-kicker">05 · Latest primary results</span><h2>Learned compatible priors improve the fleet mean</h2>
<p>The combined method reaches <strong>0.007672 deg/s</strong> mean primary yaw error, versus <strong>0.008908 deg/s</strong> for SharedPrior. This is a <strong>13.87%</strong> reduction, or <strong>0.001236 deg/s</strong> in absolute terms. It improves 9/10 fleet means. All ten complementary fleets and all 180 vehicles are included.</p>
{result_table}
{plots['primary']}{plots['intervals']}{interval_table}
<p>The primary comparison passes its frozen criteria against both learned SharedPrior and fixed NominalPrior. The absolute improvement is small in yaw-rate units under this controlled low-amplitude test; no steering, path-tracking or deployment saving is inferred from its percentage alone.</p>
{plots['fleets']}
<h3>Family and vehicle variation</h3>{family_table}
<div class="grid"><div>{plots['families']}{quantile_table}</div><div>{plots['vehicles']}</div></div>
<p>Most vehicles improve, but the result is not uniform: 124 improve, two tie through fallback and 54 worsen against SharedPrior. The vehicle median, p90 and p95 improve, while the maximum rises from 0.088125 to 0.095323 deg/s. Compact improves in 45/60 vehicle means and 8/10 family-fleet means, yet its pooled family mean worsens because of a large adverse case.</p>
<details><summary>Retrospective grouping diagnostics and per-fleet means</summary><p>Family agreement and training-speed agreement are diagnostics only. A label match is not a criterion for selecting a restart or repairing a group.</p>{table(['Fleet', 'Family ARI', 'Training-speed ARI'], [(int(seed), f'{g.family_ari.iloc[0]:.3f}', f'{g.speed_ari.iloc[0]:.3f}') for seed, g in t['assignments'].groupby('seed')], True)}{table(['Fleet', 'SharedPrior', 'LearnedGroups', 'Combined method', 'Reduction vs SharedPrior'], [(int(r.seed), f'{r.SharedPrior:.6f}', f'{r.LearnedGroups:.6f}', f'{r.CoverageGuard:.6f}', f'{100*(1-r.CoverageGuard/r.SharedPrior):+.2f}%') for r in t['fleets'].itertuples()], True)}</details></section>

<section id="limits"><span class="section-kicker">06 · Coverage, harmful transfer and scope</span><h2>Support does not certify compatibility</h2>
<h3>The guard has a mixed incremental effect</h3>
<p>The guard changes 16 of 720 primary cases across six vehicles in three fleets. Three vehicles improve and three worsen; fleet means improve in 2502 and 2510 and worsen in 2508. Its direct comparison against unguarded LearnedGroups gives a <strong>3.47% mean reduction</strong>, with absolute interval <strong>[−0.000068, 0.000820] deg/s</strong>. The interval crosses zero.</p>
<p>Unguarded LearnedGroups itself improves by 10.78% against SharedPrior, with 8/10 fleet wins, but its interval is [−0.000549, 0.002208] deg/s. The different pass/fail outcomes against SharedPrior do not establish that the guard alone improves prediction. The supported primary finding concerns the combined operational method.</p>
<details><summary>Every vehicle changed by the guard</summary>{table(['Fleet / vehicle', 'Family', 'Group speed interval', 'Affected cases', 'Unguarded RMSE', 'Guarded RMSE', 'Error change'], [(f'{int(r.seed)} / {r.client}', r.family, f'[{r.support_min_mps:g}, {r.support_max_mps:g}] m/s', int(r.fallback_cases), f'{r.LearnedGroups:.6f}', f'{r.CoverageGuard:.6f}', f'{r.guard_change_percent:+.1f}%') for r in t['review_guard_changes'].itertuples()], True)}<p class="small">Error change is (guarded/unguarded − 1) × 100%; negative values improve. Case counts refer to primary speed/probe combinations.</p></details>
<h3>A Compact failure inside a fully covered group</h3><div class="boundary"><strong>Fleet 2510, Compact vehicle_13.</strong> The combined method has primary RMSE <strong>0.095323 deg/s</strong>, versus <strong>0.015915 deg/s</strong> for its own SharedPrior fit: a factor of <strong>5.99</strong>. Its learned group contains all six Sport clients and this Compact client, spanning 13, 21 and 29 m/s. The speed rule therefore keeps the learned model. Its oracle-family reference is 0.013896 deg/s.</div>
<p>This is evidence that interval support and suitable sharing partners are different properties. Convergence, full speed coverage and family-mean gains do not prevent an individual harmful-transfer outcome. No label-based repair or case exclusion is applied.</p>
<details><summary>Membership of the adverse vehicle’s selected group</summary>{group_table}<p class="small">Labels are inspected after fitting. This membership is not evidence that labels were available to the estimator.</p></details>
<h3>Outside fleet training coverage</h3>{plots['speeds']}
<p>At 9 and 33 m/s all group fits fall back to SharedPrior. Their combined error is <strong>0.016580 deg/s</strong>, compared with <strong>0.015725 deg/s</strong> for unguarded LearnedGroups: the guard increases extrapolation error by <strong>5.44%</strong>. It equals SharedPrior there by construction. The demonstrated benefit concerns locally unseen anchor speeds inside fleet coverage, not superior prediction beyond the fleet range.</p>
<h3>Boundaries of the current evidence</h3><ul><li><strong>Model assumptions:</strong> matched tanh/relaxation dynamics, known geometry, known zero initial state, fixed record speeds and Gaussian yaw noise.</li><li><strong>Parameter interpretation:</strong> μ is weakly excited and unregularized; full six-parameter recovery is not demonstrated. True relaxation lengths are common to all vehicles.</li><li><strong>Population and deployment:</strong> simulated fleets, contributing clients, no measured-data test or frozen-library transfer to wholly held-out vehicles.</li><li><strong>Control:</strong> no heterogeneous closed-loop benefit, safe switching result or scheduled stability guarantee follows from these forecasts.</li><li><strong>Algorithm scope:</strong> fixed K=3 and frozen penalties; no demonstrated optimal group count, calibrated uncertainty or universal clustering requirement.</li></ul></section>

<section id="history"><span class="section-kicker">07 · How the evidence developed</span><h2>The positive result has a bounded history</h2>
<p>The model and comparison design evolved. Keeping the stages separate explains why the latest prediction claim is stronger than an exploratory mean improvement, while the full original confirmation remains incomplete.</p>
{table(['Stage', 'Evidence and outcome', 'Role in the paper'], [
('Physical-model direction', 'Markus’s four-parameter continuous-time model, then yaw-only identification and two additional relaxation lengths', 'Motivates a strong physical local baseline; speed dependence is supplied by the equations'),
('Matched peer-speed development, seeds 1301–1303', '27 target vehicles; complementary peers vs the same peers at the target speed; all nine same-speed fits eventually converged', 'Exploratory mechanism evidence, separate population'),
('Broad-family development, seeds 2301–2303', 'Compact/Sport/SUV learned grouping; promising development results', 'Design development, not independent confirmation'),
('Unguarded confirmation, seeds 2401–2410', '9.9% mean gain vs SharedPrior, but interval crosses zero and original criteria fail', 'Retained negative outcome'),
('Guard replay on opened cohorts', 'Speed-support rule evaluated after those results were opened', 'Post-hoc design evidence, not fresh confirmation'),
('Fresh guard cohort, seeds 2501–2510', 'All complementary fits converge; same13 learned fits for two fleets exhaust the fixed budget', 'Valid complementary models; incomplete paired endpoint'),
('Primary-only recovery before test evaluation', 'Evaluate all ten original complementary fleets with fixed models, rule, metric and thresholds', 'Supported recovered primary endpoint; no refitting or exclusions')])}
<h3>What the earlier matched peer-speed study adds</h3>{peer_table}
<p>In that three-fleet development study, the fixed nominal prior already improves over Local OE by <strong>45.7%</strong>. Complementary learned sharing adds <strong>7.0%</strong> over the nominal prior and <strong>4.1%</strong> over same-speed sharing, an absolute 0.000169 deg/s. Only 15/27 vehicle means improve in the latter contrast; gains mainly occur for targets trained at 13 m/s.</p>
<p>Targets retain the same local record, peers retain their identities, and recorded durations are matched. Changing peer speed also changes response amplitude, sensitivity and signal-to-noise ratio. These reused three fleets support a small conditional effect of the speed intervention; they do not prove that geometric coverage explains most of the benefit over Local OE. The nominal center, fleet size and population differ from the latest study, so comparing 7.0% with 14.6% is not a causal estimate of increased heterogeneity.</p>
<details><summary>What the primary-only recovery changed</summary><p>The source archive contains 360 local checkpoints, 200 group attempts and 30 saved selection/routing checkpoints. The two same13 learned failures persist. The runner originally stopped before creating test forecasts. A documented amendment then evaluated all ten valid complementary fleets under a new output namespace, before primary prediction outcomes were opened.</p><p>The recovery made no parameter fit, optimizer extension, seed replacement, case exclusion, restart reselection, weight tuning or stopping-rule change. Its primary definition and thresholds remain unchanged. The saved source failure and incomplete paired endpoint remain part of the evidence. All 100 complementary group attempts converge; same13 has 87 converged and 13 budget-exhausted group attempts, including six learned and seven oracle-family attempts.</p><p>The existing result review verifies 592 pinned source files, 180 recovery evaluation checkpoints and 14 producer outputs. This document verifies the frozen scalar inputs and reconstructs its reported primary means; it does not regenerate ignored trajectories.</p></details></section>

<section id="paper"><span class="section-kicker">08 · Paper framing and discussion</span><h2>A focused identification contribution</h2>
<p><strong>Candidate title:</strong> Learning Compatible Priors for Personalized Vehicle Identification from Limited Speed Data.</p>
<p>The continuous-time physical model is the modeling foundation. The contribution should be positioned around how compatible priors are learned and evaluated for personalized identification under local data limits. Algorithmic novelty relative to existing clustered/personalized FL requires a dedicated literature comparison; this document does not establish a new general-purpose clustering algorithm.</p>
<ol><li><strong>Method contribution:</strong> a trajectory-local, personalized physical identification formulation with learned group regularization centers and an explicit speed-support inference rule.</li><li><strong>Empirical contribution:</strong> a controlled heterogeneous-fleet evaluation against local-only, fixed-prior, shared-prior and mixed-group controls, showing a fresh-cohort primary prediction benefit and exposing where compatibility and speed support fail.</li></ol>
<h3>Claim–evidence agreement</h3><dl class="status-list"><dt>Supported</dt><dd>The combined method improves the stated fleet-average primary forecast endpoint against the two main priors on all ten included complementary fleets.</dd><dt class="open">Limited evidence</dt><dd>The earlier matched peer study supports a modest speed-intervention benefit on three development fleets.</dd><dt class="open">Unresolved</dt><dd>Independent incremental guard benefit and the full fresh-cohort paired coverage endpoint.</dd><dt class="open">Not established</dt><dd>Individual guarantees, superior out-of-fleet extrapolation, robustness to arbitrary model mismatch, full parameter recovery or heterogeneous closed-loop benefit.</dd></dl>
<h3>Suggested manuscript structure</h3><p>Problem and local data constraints → continuous-time model and observations → personalized group-prior objective and updates → comparisons and frozen protocol → primary results → family/vehicle failures and coverage diagnostics → limits and conclusions. The figures above supply the core mean, paired, fleet, family and individual views without importing older coefficient-map control results.</p>
<h3>Decisions for the colleague discussion</h3><ol><li><strong>Scientific emphasis:</strong> is the added value of learned compatible priors, at an absolute improvement of 0.001236 deg/s over SharedPrior in this test, a sufficient identification contribution?</li><li><strong>Role of coverage:</strong> should the paper retain the modest development contrast and explicitly incomplete fresh paired endpoint, or does a stronger coverage-mechanism claim need a separately designed study?</li><li><strong>Role of the guard:</strong> should it remain a practical component of the tested method, with mixed direct evidence, rather than a standalone contribution?</li><li><strong>Next evidence target:</strong> if additional work is needed, should it address harmful transfer, robustness to model mismatch, new vehicles, or closed-loop value? Each is a different claim and should have its own protocol.</li></ol>
<p>No further fitting on the opened cohorts is needed to report the current bounded identification result. Any added experiment should answer one selected question rather than combine several new claims.</p></section>

<section id="sources"><span class="section-kicker">09 · Reproducibility and source record</span><h2>One offline file, backed by frozen repository evidence</h2>
<p>This document embeds all figures, equations, styles, numerical summary and the small support-rule demonstration. It uses no external fonts, scripts, images, data requests or network services. The full reading content remains available without JavaScript; JavaScript enables the support demonstration, summary download and print convenience.</p>
<p>The HTML is generated from committed scalar outputs and the inspected implementation. Its builder checks source hashes, checkpoint payload checksums, primary case counts, case-to-vehicle and vehicle-to-fleet aggregation, and the saved decision flags. It performs no fitting or simulation and preserves all source files.</p>
<details><summary>Source files and hashes</summary><div class="source-hashes">{source_table}</div><p class="small">Snapshot commit: <code>{d['source_snapshot_commit']}</code>. The companion validation JSON records the complete set of {len(d['sources'])} checked input hashes, the builder hash and the output hash. Source line endings are normalized before hashing, matching the experiment convention.</p></details>
<details><summary>Rebuild the discussion document locally</summary><p>From the repository root in the existing Conda environment:</p><pre>git pull --ff-only origin main
conda activate federated_lpv
python paper\\prepare_continuous_time_discussion.py
start report\\continuous_time_identification_discussion.html</pre><p>The builder needs the repository’s existing NumPy, pandas and Matplotlib dependencies. It does not need ignored trajectory arrays. To archive a deliberately regenerated document:</p><pre>git add paper/prepare_continuous_time_discussion.py report/continuous_time_identification_discussion.html results/tables/continuous_time_discussion_validation.json
git commit -m "Update continuous-time identification discussion document"
git push origin main</pre></details>
<p class="footnote">Discussion draft · 2 December 2026 · Current primary evidence is the recovered ten-fleet continuous-time physical-model study. Full paired coverage remains unavailable. Manuscript and frozen experimental artifacts are unchanged by this document.</p></section>
</main><script id="evidence" type="application/json">{evidence}</script>
<script>
(()=>{{
  const q=document.getElementById('query'), out=document.getElementById('route-result');
  const boxes=[...document.querySelectorAll('.group-speed')], ns='http://www.w3.org/2000/svg';
  const X=v=>45+(v-9)/24*760;
  function update(){{
    let speeds=boxes.filter(b=>b.checked).map(b=>+b.value);
    boxes.forEach(b=>b.disabled=speeds.length===1 && b.checked);
    const v=+q.value, low=Math.min(...speeds), high=Math.max(...speeds), inside=low-1e-10<=v && v<=high+1e-10;
    document.getElementById('query-value').textContent=v.toFixed(1)+' m/s';
    const interval=document.getElementById('interval');interval.setAttribute('x1',X(low));interval.setAttribute('x2',X(high));
    const line=document.getElementById('query-line');line.setAttribute('x1',X(v));line.setAttribute('x2',X(v));line.setAttribute('stroke',inside?'#087f87':'#b45309');
    const anchors=document.getElementById('anchors');anchors.replaceChildren();
    [13,21,29].forEach(s=>{{let c=document.createElementNS(ns,'circle');c.setAttribute('cx',X(s));c.setAttribute('cy',47);c.setAttribute('r',7);c.setAttribute('fill',speeds.includes(s)?'#087f87':'#d0dde4');c.setAttribute('stroke','white');c.setAttribute('stroke-width',2);anchors.append(c);let text=document.createElementNS(ns,'text');text.setAttribute('x',X(s));text.setAttribute('y',83);text.setAttribute('text-anchor','middle');text.setAttribute('font-size',14);text.setAttribute('fill','#526b79');text.textContent=s+' m/s';anchors.append(text);}});
    out.textContent=v.toFixed(1)+' m/s is '+(inside?'inside':'outside')+' ['+low+', '+high+']: use this vehicle’s '+(inside?'LearnedGroups':'SharedPrior')+' fit.';
    out.style.color=inside?'#087f87':'#b45309';
  }}
  q.addEventListener('input',update);boxes.forEach(b=>b.addEventListener('change',update));update();
  document.getElementById('print').addEventListener('click',()=>window.print());
  let closed=[];window.addEventListener('beforeprint',()=>{{closed=[...document.querySelectorAll('details:not([open])')];closed.forEach(e=>e.open=true);}});window.addEventListener('afterprint',()=>closed.forEach(e=>e.open=false));
  document.getElementById('download').addEventListener('click',()=>{{const blob=new Blob([document.getElementById('evidence').textContent],{{type:'application/json'}});const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download='continuous_time_identification_summary.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}});
}})();
</script></body></html>'''


class OfflineCheck(HTMLParser):
    def __init__(self):
        super().__init__(); self.ids = []; self.hrefs = []; self.tags = []; self.external = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs); self.tags.append(tag)
        if 'id' in attrs: self.ids.append(attrs['id'])
        if 'href' in attrs: self.hrefs.append(attrs['href'])
        for key in ['src', 'srcset']:
            if key in attrs: self.external.append((tag, key, attrs[key]))
        if tag in ['link', 'iframe', 'object', 'embed']: self.external.append((tag, '', ''))


def main():
    FIGURES.clear()
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'svg.fonttype': 'path',
                         'svg.hashsalt': 'ct-physical-discussion-2026-12-02', 'axes.labelcolor': INK,
                         'text.color': INK, 'axes.titlesize': 12})
    d = checked_data(); content = render(d)
    parser = OfflineCheck(); parser.feed(content)
    assert len(parser.ids) == len(set(parser.ids))
    assert not parser.external, parser.external
    assert all(x.startswith('#') and x[1:] in parser.ids for x in parser.hrefs)
    assert not re.search(r'@import|\bfetch\s*\(|XMLHttpRequest|<script[^>]+src=', content)
    for value in re.findall(r'<svg\b.*?</svg>', content, re.S): ET.fromstring(value)
    assert len(FIGURES) == 6 and parser.tags.count('section') == 9
    for name, sha in d['sources'].items(): assert digest(ROOT / name) == sha, name
    OUT.parent.mkdir(exist_ok=True); OUT.write_text(content, encoding='utf-8', newline='\n')
    receipt = dict(kind='continuous_time_discussion_document', date='2026-12-02',
                   source_snapshot_commit=d['source_snapshot_commit'], source_sha256=d['sources'],
                   generator_sha256=digest(Path(__file__)), output_sha256={OUT.relative_to(ROOT).as_posix(): digest(OUT)},
                   source_files_verified=len(d['sources']), primary_vehicles=180, primary_cases_per_method=720,
                   independent_fleets=10, means_deg_s=d['means'].to_dict(), figures=FIGURES,
                   self_contained=True, external_runtime_resources=0, unique_html_and_svg_ids=True,
                   primary_supported=True, full_paired_confirmation_complete=False,
                   new_optimizer_calls=0, new_simulations=0, original_artifacts_unchanged=True)
    RECEIPT.write_text(json.dumps(receipt, indent=2, allow_nan=False)+'\n', encoding='utf-8', newline='\n')
    print(json.dumps({k: receipt[k] for k in ['source_files_verified', 'primary_vehicles', 'independent_fleets',
                                            'figures', 'self_contained', 'new_optimizer_calls', 'new_simulations']}, indent=2))
    print(OUT)


if __name__ == '__main__':
    main()
