# Paper and experiment repositories

The manuscript is maintained in
[j-cap/2026_FederatedLPV_Paper](https://github.com/j-cap/2026_FederatedLPV_Paper).
Only that repository should be imported into the new Overleaf project.

| Repository | Authoritative content |
|---|---|
| `2026_FederatedLPV` | Experiment code, protocols, frozen fits, outputs, audits and figure generators |
| `2026_FederatedLPV_Paper` | Active LaTeX, references, captions, numerical include and publication figures |

The paper repository initially imports eight publication inputs byte for byte
from code commit `5a9110cdc79daf0c6f76585eaade080c1c42af34`. They comprise
`main.tex`, `implementation_details.tex`, `continuous_time_numbers.tex`,
`IEEEtran.cls` and four PDF figures. Its `SOURCE_BUNDLE.json` records their
original paths, hashes and source commit. Both documents compile using only
paper-repository files.

## Overleaf import

Create a new Overleaf project from the GitHub repository
`j-cap/2026_FederatedLPV_Paper`. Select `main.tex` as the main document and
pdfLaTeX as the compiler. Compile `implementation_details.tex` separately to
read the companion notes. Keep the existing Overleaf project as an archive.
No change to the original experiment repository or its remote is needed.

## Local paper checkout

```bat
git clone https://github.com/j-cap/2026_FederatedLPV_Paper.git
cd 2026_FederatedLPV_Paper
git pull --ff-only origin main
```

Make manuscript edits in this checkout or in the new linked Overleaf project.
Pull before editing and synchronize before switching tools. Commit local edits
with the paper repository's documented Git commands.

## Numerical and figure updates

Run experiments and verify their provenance in the code repository. Keep
execution checkpoints and audits here. After the new evidence is accepted,
transfer the intended numerical include and figure PDFs into the paper repo
and record their source experiment commit. Review affected captions and claims
in the active manuscript before committing and synchronizing it.

The code repository's `paper/` directory retains the import snapshot and
generators for reproducibility. Its old `main.tex`, companion LaTeX and compact
upload bundle must not overwrite subsequent manuscript edits in the paper repo.
The initial split changes neither scientific content nor experimental outputs.
