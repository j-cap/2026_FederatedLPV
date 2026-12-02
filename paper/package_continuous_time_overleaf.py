"""Package the complete active LaTeX source without experimental archives."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

PAPER = Path(__file__).resolve().parent
FILES = [
    "main.tex",
    "implementation_details.tex",
    "continuous_time_numbers.tex",
    "IEEEtran.cls",
    "figures/ct_method_overview.pdf",
    "figures/ct_fixed_k_fleet_differences.pdf",
    "figures/ct_k_development.pdf",
    "figures/ct_vehicle_transfer.pdf",
]
README = """Personalized Federated Identification of Continuous-Time Vehicle Dynamics

Main document: main.tex. Compiler: pdfLaTeX. No shell escape is needed.
Compile implementation_details.tex separately for the companion notes.
All dependencies beyond standard LaTeX packages are included.

The headline results are the ten-fleet fixed-K=3 primary benchmark.
Automatic K=1-6 selection is a separate three-fleet development study.
Fresh confirmation of the complete adaptive pipeline remains pending.

The previous OE-to-LPV coefficient-map/LQI manuscript is preserved in Git
at commit 3fe8303973997f654ff4a928e679138ac62fb2d1.

The bundle manifest checks the actual bytes of each included source/figure.
Full experimental evidence, source locks and generators stay in the code repo.
"""


def main():
    assets = json.loads((PAPER / "continuous_time_assets.json").read_text())
    for path in FILES:
        if not (PAPER / path).is_file():
            raise FileNotFoundError(path)
    for path, digest in assets["output_sha256"].items():
        actual = hashlib.sha256(
            (PAPER.parent / path).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
        if actual != digest:
            raise ValueError(f"Manuscript asset changed: {path}")
    items = {name: (PAPER / name).read_bytes() for name in FILES}
    manifest = {
        "kind": "continuous_time_overleaf_source_bundle",
        "main_document": "main.tex",
        "companion_document": "implementation_details.tex",
        "fresh_adaptive_confirmation": "pending",
        "sha256": {
            name: hashlib.sha256(data).hexdigest() for name, data in items.items()
        },
    }
    items["SOURCE_BUNDLE.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    items["OVERLEAF_README.txt"] = README.encode()
    target = PAPER / "continuous_time_overleaf.zip"
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in items.items():
            info = zipfile.ZipInfo(name, date_time=(2026, 12, 2, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, data)
    with zipfile.ZipFile(target) as archive:
        assert archive.testzip() is None
        for name, digest in manifest["sha256"].items():
            assert hashlib.sha256(archive.read(name)).hexdigest() == digest
    print(
        json.dumps(
            {
                "status": "verified",
                "bundle": target.name,
                "files": len(items),
                "bytes": target.stat().st_size,
            }
        )
    )


if __name__ == "__main__":
    main()
