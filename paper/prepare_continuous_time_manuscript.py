"""Prepare the continuous-time draft from frozen numerical evidence only.

No experiment modules, optimizers or vehicle simulators are imported. Run from
any directory with --write to generate assets or --check to verify them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
FIGURES = PAPER / "figures"
MAP = PAPER / "continuous_time_claim_evidence_map.json"
LOCK = PAPER / "continuous_time_source_lock.json"
MANIFEST = PAPER / "continuous_time_assets.json"
PREFIX = "results/tables/"
EXTRA = [
    "code/config/paper_cfl_heterogeneity.json",
    PREFIX + "paper_cfl_coverage_primary_recovery_fleets.csv",
    PREFIX + "paper_cfl_coverage_primary_recovery_vehicles.csv",
    PREFIX + "paper_cfl_coverage_primary_recovery_review_families.csv",
    PREFIX + "paper_cfl_k_selection_curves.csv",
    PREFIX + "paper_cfl_k_selection_review_methods.csv",
    PREFIX + "paper_cfl_k_selection_review_selection.csv",
    PREFIX + "paper_cfl_k_selection_review_range_sensitivity.csv",
]
METHODS = [
    "LocalOE",
    "NominalPrior",
    "SharedPrior",
    "MixedGroups",
    "LearnedGroups",
    "CoverageGuard",
    "OracleFamily",
]
LABELS = [
    "Local OE",
    "Nominal prior",
    "Shared prior",
    "Mixed groups",
    "Learned groups, raw",
    "Learned groups, guarded",
    "Oracle family",
]
BLUE, ORANGE, TEAL = "#255c91", "#b76828", "#207e77"


def sha(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def read(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if "payload_sha256" in data:
        encoded = json.dumps(
            data["payload"], sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
        if hashlib.sha256(encoded).hexdigest() != data["payload_sha256"]:
            raise ValueError(f"Invalid payload digest: {path.name}")
        return data["payload"]
    return data


def evidence():
    mapping = read(MAP)
    # main.tex is intentionally rewritten. Its planning-snapshot hash remains
    # in the historical map; all experimental inputs must still match.
    sources = {
        p: h for p, h in mapping["source_sha256"].items() if p != "paper/main.tex"
    }
    for path, digest in sources.items():
        if sha(ROOT / path) != digest:
            raise ValueError(f"Planning evidence changed: {path}")
    sources.update({p: sha(ROOT / p) for p in EXTRA})
    sources[MAP.relative_to(ROOT).as_posix()] = sha(MAP)
    sources[Path(__file__).relative_to(ROOT).as_posix()] = sha(Path(__file__))
    fixed = read(ROOT / (PREFIX + "paper_cfl_coverage_primary_recovery_analysis.json"))
    review = read(
        ROOT / (PREFIX + "paper_cfl_coverage_primary_recovery_result_review.json")
    )
    development = read(ROOT / (PREFIX + "paper_cfl_k_selection_review.json"))
    fleets = pd.read_csv(
        ROOT / (PREFIX + "paper_cfl_coverage_primary_recovery_fleets.csv")
    )
    vehicles = pd.read_csv(
        ROOT / (PREFIX + "paper_cfl_coverage_primary_recovery_vehicles.csv")
    )
    curves = pd.read_csv(ROOT / (PREFIX + "paper_cfl_k_selection_curves.csv"))
    methods = pd.read_csv(ROOT / (PREFIX + "paper_cfl_k_selection_review_methods.csv"))
    selection = pd.read_csv(
        ROOT / (PREFIX + "paper_cfl_k_selection_review_selection.csv")
    )
    assert len(fleets) == 10 and len(vehicles) == 180
    assert not vehicles[METHODS].isna().any().any()
    np.testing.assert_allclose(
        fleets[METHODS].mean(), [fixed["means_deg_s"][m] for m in METHODS], rtol=1e-13
    )
    np.testing.assert_allclose(
        vehicles.groupby("seed")[METHODS].mean(),
        fleets.set_index("seed")[METHODS],
        rtol=1e-13,
    )
    assert selection["selected_k"].tolist() == [3, 3, 3]
    assert development["automatic_k_equals_fixed_k3"]
    assert development["development_only"]
    assert fixed["decision"]["primary_endpoint_supported"]
    assert not fixed["decision"]["full_confirmation_complete"]
    return (
        sources,
        mapping,
        fixed,
        review,
        development,
        fleets,
        vehicles,
        curves,
        methods,
        selection,
    )


def save(fig, name):
    path = FIGURES / name
    fig.savefig(
        path,
        bbox_inches="tight",
        pad_inches=0.035,
        metadata={
            "Creator": "Frozen-evidence manuscript preparation",
            "CreationDate": None,
            "ModDate": None,
        },
    )
    plt.close(fig)
    return path


def overview():
    fig, ax = plt.subplots(figsize=(7.1, 2.45))
    ax.set(xlim=(0, 10), ylim=(0, 3.25))
    ax.axis("off")

    def box(x, y, w, h, title, body, color):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.06,rounding_size=0.06",
                lw=0.8,
                edgecolor=color,
                facecolor="#f7f9fb",
            )
        )
        ax.text(
            x + w / 2,
            y + h - 0.18,
            title,
            ha="center",
            va="top",
            fontsize=9,
            weight="bold",
            color=color,
        )
        ax.text(
            x + w / 2,
            y + 0.18,
            body,
            ha="center",
            va="bottom",
            fontsize=8.2,
            linespacing=1.5,
        )

    def arrow(a, b, label=None, offset=(0, 0)):
        ax.annotate(
            "",
            xy=b,
            xytext=a,
            arrowprops={"arrowstyle": "->", "lw": 0.9, "color": "#384651"},
        )
        if label:
            ax.text(
                (a[0] + b[0]) / 2 + offset[0],
                (a[1] + b[1]) / 2 + offset[1],
                label,
                ha="center",
                va="center",
                fontsize=7.6,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8},
            )

    box(
        0.08,
        1.65,
        2.55,
        1.4,
        "Each vehicle i",
        "Local steering and yaw record\nKnown speed and geometry\nBounded physical OE fit",
        BLUE,
    )
    box(
        3.35,
        1.65,
        2.9,
        1.4,
        "Federated prior learning",
        "Individual log parameters retained\nAssignments and mean centers\nOne or several learned priors",
        TEAL,
    )
    box(
        7.05,
        1.65,
        2.8,
        1.4,
        "Personalized forecast",
        "Group fit within speed support\nOwn SharedPrior fit otherwise\nLocally unseen query speed",
        BLUE,
    )
    box(
        3.35,
        0.1,
        2.9,
        0.92,
        "Training-only count selection",
        "K = 1,...,6; objective elbow",
        ORANGE,
    )
    arrow((2.67, 2.55), (3.3, 2.55), r"$z_i, L_i$", (0, 0.15))
    arrow((3.3, 1.94), (2.67, 1.94), r"$\eta_{c_i}$", (0, -0.15))
    arrow((6.3, 2.4), (7.0, 2.4), "fitted\nmodels", (0, 0.23))
    arrow((4.25, 1.59), (4.25, 1.07))
    arrow((5.35, 1.07), (5.35, 1.59))
    ax.text(
        1.35,
        0.65,
        "Measured trajectories stay local",
        ha="center",
        fontsize=8,
        color=BLUE,
    )
    ax.text(
        8.43,
        0.65,
        "Labels and test errors do not select K",
        ha="center",
        fontsize=8,
        color=ORANGE,
    )
    return save(fig, "ct_method_overview.pdf")


def fleet_plot(fleets, fixed):
    fig, ax = plt.subplots(figsize=(3.45, 3.05))
    y = np.arange(len(fleets))
    for baseline, color, marker, shift, label in [
        ("SharedPrior", BLUE, "o", -0.12, "Shared prior"),
        ("NominalPrior", ORANGE, "s", 0.12, "Nominal prior"),
    ]:
        differences = (fleets[baseline] - fleets.CoverageGuard) * 1000
        ax.scatter(
            differences, y + shift, s=22, c=color, marker=marker, label=label, zorder=3
        )
        c = fixed["decision"]["comparisons"][baseline]
        low, high = np.array(c["fleet_bootstrap_ci_deg_s"]) * 1000
        mean = c["absolute_reduction_deg_s"] * 1000
        ax.errorbar(
            mean,
            11 + shift,
            xerr=[[mean - low], [high - mean]],
            color=color,
            fmt=marker,
            markersize=4.5,
            capsize=2,
            lw=1.1,
        )
    ax.axvline(0, color=".4", linestyle="--", linewidth=0.8)
    ax.axhline(10, color=".8", linewidth=0.6)
    ax.set(
        yticks=[*y, 11],
        yticklabels=[*fleets.seed.astype(str), "Mean / 95% CI"],
        xlabel=r"Baseline RMSE $-$ guarded RMSE ($10^{-3}$ deg/s)",
        ylabel="Fleet",
    )
    ax.invert_yaxis()
    ax.grid(axis="x", color=".9", linewidth=0.5)
    ax.legend(loc="upper left", fontsize=7.3, frameon=False)
    fig.tight_layout(pad=0.5)
    return save(fig, "ct_fixed_k_fleet_differences.pdf")


def k_plot(curves, methods, selection):
    fig, axs = plt.subplots(1, 2, figsize=(7.1, 2.65))
    colors = [BLUE, ORANGE, TEAL]
    for (seed, d), color in zip(curves.groupby("seed", sort=True), colors):
        d = d.sort_values("k")
        env = d.envelope.to_numpy()
        scaled = (env - env[-1]) / (env[0] - env[-1])
        axs[0].plot(
            d.k, scaled, marker="o", markersize=3.5, color=color, label=str(seed)
        )
        selected = int(selection.set_index("seed").loc[seed, "selected_k"])
        axs[0].plot(
            selected, scaled[selected - 1], marker="*", markersize=10, color=color
        )
    axs[0].plot([1, 6], [1, 0], "--", color=".55", lw=0.8, label="Endpoint chord")
    axs[0].set(
        xlabel="Maximum number of centers",
        ylabel="Normalized training objective",
        xticks=range(1, 7),
    )
    axs[0].legend(fontsize=7, frameon=False, handlelength=1.5, labelspacing=0.3)
    axs[0].set_title("(a) Training-only choices", fontsize=9)
    axs[1].plot(
        methods.k,
        methods.raw_yaw_rmse_deg_s * 1000,
        "s--",
        color=ORANGE,
        markersize=4,
        label="Raw groups",
    )
    axs[1].plot(
        methods.k,
        methods.guarded_yaw_rmse_deg_s * 1000,
        "o-",
        color=BLUE,
        markersize=4,
        label="Speed-guarded groups",
    )
    axs[1].axhline(
        methods.iloc[0].guarded_yaw_rmse_deg_s * 1000,
        color=".4",
        linestyle=":",
        label="Shared prior",
    )
    chosen = methods.loc[methods.k == 3].iloc[0].guarded_yaw_rmse_deg_s * 1000
    axs[1].plot(
        3, chosen, marker="*", color=TEAL, markersize=11, label="Automatic K = 3"
    )
    axs[1].set(
        xlabel="Number of fitted centers",
        ylabel=r"Mean yaw RMSE ($10^{-3}$ deg/s)",
        xticks=range(1, 7),
    )
    axs[1].legend(
        fontsize=7,
        frameon=True,
        facecolor="white",
        framealpha=1,
        edgecolor="none",
        handlelength=1.7,
        labelspacing=0.3,
    )
    axs[1].set_title("(b) Forecasts after selection", fontsize=9)
    for ax in axs:
        ax.grid(color=".9", linewidth=0.5)
    fig.tight_layout(pad=0.6, w_pad=1.2)
    return save(fig, "ct_k_development.pdf")


def transfer_plot(vehicles):
    fig, ax = plt.subplots(figsize=(3.45, 2.9))
    for family, color, marker in [
        ("Compact", ORANGE, "s"),
        ("Sport", BLUE, "o"),
        ("SUV", TEAL, "^"),
    ]:
        d = vehicles.loc[vehicles.family == family]
        ax.scatter(
            d.SharedPrior,
            d.CoverageGuard,
            s=15,
            color=color,
            marker=marker,
            alpha=0.8,
            linewidths=0.3,
            label=family,
        )
    lo = 0.001
    hi = 0.13
    ax.plot([lo, hi], [lo, hi], "--", color=".4", lw=0.8)
    worst = vehicles.loc[(vehicles.CoverageGuard / vehicles.SharedPrior).idxmax()]
    ax.annotate(
        "5.99-fold error",
        (worst.SharedPrior, worst.CoverageGuard),
        xytext=(0.0032, 0.068),
        fontsize=7.5,
        arrowprops={"arrowstyle": "->", "color": ".35", "lw": 0.7},
    )
    ax.set(
        xscale="log",
        yscale="log",
        xlim=(lo, hi),
        ylim=(lo, hi),
        xlabel="Shared-prior yaw RMSE (deg/s)",
        ylabel="Guarded yaw RMSE (deg/s)",
    )
    ax.text(
        0.95,
        0.05,
        "Below line: improvement",
        transform=ax.transAxes,
        ha="right",
        fontsize=7.5,
    )
    ax.legend(fontsize=7, frameon=False, loc="upper left", handletextpad=0.2)
    ax.grid(which="major", color=".9", linewidth=0.5)
    fig.tight_layout(pad=0.5)
    return save(fig, "ct_vehicle_transfer.pdf")


def numbers(fixed, development):
    values = {
        "CTGuardMean": (fixed["means_deg_s"]["CoverageGuard"], 6),
        "CTSharedMean": (fixed["means_deg_s"]["SharedPrior"], 6),
        "CTNominalMean": (fixed["means_deg_s"]["NominalPrior"], 6),
        "CTDevMean": (development["means_deg_s"]["AutoKGuard"], 6),
        "CTDevGain": (development["comparisons"][0]["gain_percent"], 2),
    }
    for key, baseline in [
        ("Shared", "SharedPrior"),
        ("Nominal", "NominalPrior"),
        ("Guard", "LearnedGroups"),
    ]:
        c = fixed["decision"]["comparisons"][baseline]
        values["CTGain" + key] = (c["gain_percent"], 2)
        values["CTAbs" + key] = (c["absolute_reduction_deg_s"], 6)
        values["CTCI" + key + "Low"] = (c["fleet_bootstrap_ci_deg_s"][0], 6)
        values["CTCI" + key + "High"] = (c["fleet_bootstrap_ci_deg_s"][1], 6)
    content = "% Generated from frozen continuous-time evidence. Do not edit by hand.\n"
    for name, (value, digits) in values.items():
        content += f"\\newcommand{{\\{name}}}{{{value:.{digits}f}}}\n"
    rows = []
    for method, label in zip(METHODS, LABELS):
        mean = fixed["means_deg_s"][method]
        if method == "CoverageGuard":
            gain = "--"
            wins = "--"
        else:
            gain = f"{100 * (1 - fixed['means_deg_s']['CoverageGuard'] / mean):.2f}"
            wins = (
                str(fixed["decision"]["comparisons"][method]["fleets_improved"])
                if method != "OracleFamily"
                else "--"
            )
        rows.append(f"{label} & {mean:.6f} & {gain} & {wins} \\\\")
    content += "\\newcommand{\\CTPrimaryRows}{%\n" + "\n".join(rows) + "\n}\n"
    return content


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    (
        sources,
        _mapping,
        fixed,
        _review,
        development,
        fleets,
        vehicles,
        curves,
        methods,
        selection,
    ) = evidence()
    numerical = numbers(fixed, development)
    if LOCK.exists():
        if read(LOCK)["source_sha256"] != sources:
            raise ValueError(
                "Manuscript inputs changed; inspect and explicitly renew the source lock"
            )
    elif not args.write:
        raise ValueError("No source lock; run --write first")
    if args.write:
        FIGURES.mkdir(parents=True, exist_ok=True)
        plt.rcParams.update(
            {
                "font.family": "serif",
                "font.serif": ["STIXGeneral"],
                "mathtext.fontset": "stix",
                "font.size": 8.5,
                "axes.labelsize": 8.5,
                "xtick.labelsize": 7.8,
                "ytick.labelsize": 7.8,
                "pdf.fonttype": 42,
                "axes.spines.top": False,
                "axes.spines.right": False,
            }
        )
        outputs = [
            overview(),
            fleet_plot(fleets, fixed),
            k_plot(curves, methods, selection),
            transfer_plot(vehicles),
        ]
        path = PAPER / "continuous_time_numbers.tex"
        path.write_text(numerical, encoding="utf-8")
        outputs.append(path)
        LOCK.write_text(
            json.dumps(
                {
                    "kind": "continuous_time_manuscript_source_lock",
                    "version": 1,
                    "source_sha256": sources,
                    "hash_normalization": "CRLF to LF",
                    "new_simulations": 0,
                    "new_optimizer_calls": 0,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        MANIFEST.write_text(
            json.dumps(
                {
                    "kind": "continuous_time_manuscript_assets",
                    "version": 1,
                    "source_lock_sha256": sha(LOCK),
                    "output_sha256": {
                        p.relative_to(ROOT).as_posix(): sha(p) for p in outputs
                    },
                    "fixed_k_primary_fleets": 10,
                    "development_k_fleets": 3,
                    "adaptive_fresh_result": None,
                    "planning_map_sha256": sha(MAP),
                    "new_simulations": 0,
                    "new_optimizer_calls": 0,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    manifest = read(MANIFEST)
    assert manifest["source_lock_sha256"] == sha(LOCK)
    assert (PAPER / "continuous_time_numbers.tex").read_text() == numerical
    for path, digest in manifest["output_sha256"].items():
        if sha(ROOT / path) != digest:
            raise ValueError(f"Generated asset changed: {path}")
    print(
        json.dumps(
            {
                "status": "verified",
                "source_files": len(sources),
                "assets": len(manifest["output_sha256"]),
                "fixed_k_primary_fleets": 10,
                "development_fleets": 3,
                "new_simulations": 0,
                "new_optimizer_calls": 0,
            }
        )
    )


if __name__ == "__main__":
    main()
