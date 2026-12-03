# Continuous-time manuscript assets and import snapshot

The active manuscript is maintained in
[j-cap/2026_FederatedLPV_Paper](https://github.com/j-cap/2026_FederatedLPV_Paper).
Edit LaTeX and captions there or in its linked Overleaf project. This directory
retains the snapshot imported from code commit `5a9110c` and the numerical
asset-generation workflow. Its LaTeX and upload bundle reproduce that initial
snapshot; they do not track later edits in the paper repository. See
[the repository workflow](../docs/paper_repository.md).

The imported draft is **Personalized Federated Identification of Continuous-Time
Vehicle Dynamics**. Its method, abstract, results, figures and implementation
notes follow the [revised outline and claim-evidence map](../docs/continuous_time_manuscript_plan.md).
The draft is a clean reading copy with black text and an anonymous author block.

The ten-fleet headline describes the supplied-K=3 guarded method. Automatic
K=1-6 selection is reported separately as three-fleet development evidence.
Fresh confirmation of the complete adaptive pipeline remains pending. The
adverse vehicle/family results and the incomplete paired coverage endpoint
remain explicit. See [the integration record](continuous_time_integration.json).

## Build and verify

From the repository root:

```bash
python paper/prepare_continuous_time_manuscript.py --check
make -C paper
```

If the manuscript assets need regeneration:

```bash
python paper/prepare_continuous_time_manuscript.py --write
python paper/prepare_continuous_time_manuscript.py --check
make -C paper
```

The generator reads frozen JSON/CSV outputs. It performs no fitting or
simulation. It verifies its source lock and writes four vector figures in
`paper/figures`, `continuous_time_numbers.tex` and the asset manifest.

The outputs are `2026_FederatedLPV_identification_draft.pdf` and
`implementation_details.pdf`. Main document: `main.tex`. Companion document:
`implementation_details.tex`. Both use only files inside `paper` and can be
compiled in an Overleaf project without the experiment repository.
The unmodified IEEEtran conference class remains included.

## Overleaf handoff

Create the compact source bundle with `make -C paper bundle` or run
`python paper/package_continuous_time_overleaf.py` after building.

The compact upload bundle contains both `.tex` documents, the numerical include,
IEEEtran, the four current PDF figures and a short build note. The source and
asset locks remain in this repository. After synchronization set `main.tex` as
the main document. Compile `implementation_details.tex` separately to read the
numerical and protocol notes. The bundle does not change author metadata or
collaborator access.

## Historical studies

The preceding OE-to-LPV draft and its full build instructions are preserved at
commit `3fe8303973997f654ff4a928e679138ac62fb2d1`. That estimator used measured
states, a scheduling basis and coefficient-map regression. Its matrix-error,
centralized-equivalence and LQI results do not support the present yaw-only
physical-prior estimator. Earlier experiment outputs, generators and figure
locks remain unchanged for provenance. Their `prepare_oe_*` and historical
integration checkers build or check the earlier studies, not this draft.
