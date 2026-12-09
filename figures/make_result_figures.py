"""Result figures of the report (Fig. 3, per-finding detection; Fig. 5, INSPECT), drawn from results/heldout_scores.json.

Run from the repository root:  python figures/make_result_figures.py
"""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures"

INK, MUTED, GRID, RULE = "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
INDIGO = "#4a3aa7"
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "text.color": INK, "axes.labelcolor": INK,
                     "axes.edgecolor": RULE, "xtick.color": INK, "ytick.color": INK, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42, "svg.fonttype": "none"})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", pad_inches=0.04, dpi=300)
    plt.close(fig)

MODELS = [("stage2", "Matched organ (ours)", INDIGO), ("gigaheart", "GigaHeart", "#4dbbd5"),
          ("ctdinov2", "CT-pretrained DINOv2", "#8491b4"), ("merlin", "Merlin", "#91d1c2")]
NAMES = {"Arterial wall calcification": "Arterial calcification", "Coronary artery wall calcification": "Coronary calcification",
         "Pulmonary fibrotic sequela": "Fibrotic sequela", "Mosaic attenuation pattern": "Mosaic attenuation",
         "Interlobular septal thickening": "Septal thickening", "arterial_wall_calcification": "Arterial calcification",
         "coronary_artery_wall_calcification": "Coronary calcification", "atherosclerosis_aorta": "Aortic atherosclerosis",
         "nodulegr1cm": "Nodule > 1 cm", "cancer_lung": "Lung cancer", "infection_lung": "Lung infection",
         "scarring_lung": "Lung scarring", "calcification_lung": "Lung calcification", "groundglass": "Ground glass",
         "bronchial_wall_thickening": "Bronchial wall thickening", "interstitial_lung_disease": "Interstitial lung disease",
         "1_month_mortality": "Death, 1 month", "6_month_mortality": "Death, 6 months", "12_month_mortality": "Death, 12 months",
         "1_month_readmission": "Readmission, 1 month", "6_month_readmission": "Readmission, 6 months",
         "12_month_readmission": "Readmission, 12 months"}
nice = lambda t: NAMES.get(t, t.replace("_", " ").capitalize() if t.islower() else t)


def scores():
    return {c["cohort"]: (c, next(iter(c["sets"].values()))) for c in json.load(open(ROOT / "results/heldout_scores.json"))}


def style(ax):
    ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0); ax.tick_params(axis="x", length=2, labelsize=6.5)


def per_task(ax, r, order, ours_label=None):
    for y, j in enumerate(order):
        vals = [r["per_task"][k][j]["auroc"] for k, _, _ in MODELS]
        ax.plot([min(vals), max(vals)], [y, y], color=GRID, lw=1.6, solid_capstyle="round", zorder=1)
        for (k, _, c), v in list(zip(MODELS, vals))[::-1]:
            ours = k == "stage2"
            ax.scatter([v], [y], s=34 if ours else 9, color=c, edgecolor="white", linewidth=0.5, zorder=3 if ours else 4)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([nice(r["tasks"][j]) for j in order], fontsize=6.6)
    ax.set_ylim(-0.8, len(order) - 0.2)
    style(ax)


def fig_detection():
    S = scores()
    fig = plt.figure(figsize=(7.2, 4.3))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.82], height_ratios=[1, 1], wspace=0.95, hspace=0.75)
    axes = [fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[:, 1])]
    for ax, key, title in zip(axes, ("ctrate", "radchest"), ("CT-RATE, 16 findings", "RAD-ChestCT, 22 findings (external)")):
        c, r = S[key]
        order = sorted(range(len(r["tasks"])), key=lambda j: r["per_task"]["stage2"][j]["auroc"])
        per_task(ax, r, order)
        ax.set_xlim(0.5, 1.0); ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        ax.set_xlabel(f"AUROC, {c['split']} split ({c['n_scans']:,} scans)", fontsize=6.8)
        ax.set_title(title, fontsize=7.5, loc="left", pad=5, color="#0b0b0b")
    for row, key, title in ((0, "ctrate", "Mean AUROC, CT-RATE"), (1, "radchest", "Mean AUROC, RAD-ChestCT")):
        bx = fig.add_subplot(gs[row, 2]); c, r = S[key]
        for y, (k, lab, col) in zip(range(len(MODELS) - 1, -1, -1), MODELS):
            m = r["macro"][k]
            bx.plot(m["ci"], [y, y], color=col, lw=1.3, solid_capstyle="round", alpha=0.55)
            bx.scatter([m["auroc"]], [y], s=28 if k == "stage2" else 16, color=col, edgecolor="white", linewidth=0.6, zorder=3)
            bx.text(m["ci"][1] + 0.004, y, f"{m['auroc']:.3f}", va="center", ha="left", fontsize=6.6,
                    fontweight="bold" if k == "stage2" else "normal")
        bx.set_yticks(range(len(MODELS) - 1, -1, -1)); bx.set_yticklabels([m[1] for m in MODELS], fontsize=6.4)
        bx.get_yticklabels()[0].set_color(INDIGO)
        lo = min(r["macro"][k]["ci"][0] for k, _, _ in MODELS)
        bx.set_xlim(lo - 0.008, max(r["macro"][k]["ci"][1] for k, _, _ in MODELS) + 0.03); bx.set_ylim(-0.6, len(MODELS) - 0.4)
        d = r["macro_diff_stage2_minus"][max(MODELS[1:], key=lambda m: r["macro"][m[0]]["auroc"])[0]]
        bx.set_title(title, fontsize=7.5, loc="left", pad=5, color="#0b0b0b")
        bx.set_xlabel(f"ours minus the closest: +{d['diff']:.3f} [{d['ci'][0]:.3f}, {d['ci'][1]:.3f}]", fontsize=6.4, color=MUTED)
        style(bx)
    h = [plt.Line2D([], [], marker="o", ls="", ms=5 if k == "stage2" else 3.5, color=c, label=l) for k, l, c in MODELS]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, -0.045), ncol=4, fontsize=6.4, frameon=False,
               handletextpad=0.1, columnspacing=1.4)
    fig.text(0.02, -0.075, "Encoder after Stage 2, frozen. One L2-regularised logistic probe per finding, fitted on the official training split. "
             "Bars, 95% bootstrap CI.", fontsize=6, color=MUTED)
    save(fig, "R1_detection")


def fig_inspect():
    c, r = scores()["inspect"]
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    order = [5, 4, 3, 2, 1, 0]
    models = [("stage2", "17 organs (ours)", INDIGO)] + MODELS[1:]
    for y, j in enumerate(order):
        vals = [r["per_task"][k][j]["auroc"] for k, _, _ in models]
        ax.plot([min(vals), max(vals)], [y, y], color=GRID, lw=1.6, solid_capstyle="round", zorder=1)
        ci = r["per_task"]["stage2"][j]["ci"]
        ax.plot(ci, [y - 0.24, y - 0.24], color=INDIGO, lw=0.8, alpha=0.6, marker="|", ms=3, mew=0.8)
        for (k, _, col), v in list(zip(models, vals))[::-1]:
            ours = k == "stage2"
            ax.scatter([v], [y], s=38 if ours else 10, color=col, edgecolor="white", linewidth=0.5, zorder=3 if ours else 4)
        ax.text(1.005, y, f"{vals[0]:.3f}", va="center", ha="left", fontsize=6.6, color=INDIGO, fontweight="bold")
    ax.axhline(2.5, color=RULE, lw=0.6)
    ax.set_yticks(range(6)); ax.set_yticklabels([nice(r["tasks"][j]) for j in order], fontsize=6.8)
    ax.set_xlim(0.5, 1.0); ax.set_ylim(-0.7, 5.6)
    ax.set_xlabel(f"AUROC, INSPECT {c['split']} split ({c['n_scans']:,} scans)", fontsize=6.8)
    ax.set_title("Death and readmission, INSPECT", fontsize=7.5, loc="left", pad=5, color="#0b0b0b")
    style(ax)
    h = [plt.Line2D([], [], marker="o", ls="", ms=5 if k == "stage2" else 3.5, color=col, label=l) for k, l, col in models]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, -0.12), ncol=4, fontsize=6.2, frameon=False,
               handletextpad=0.1, columnspacing=1.2)
    fig.text(0.02, -0.17, "Encoder after Stage 2, frozen. Whisker, 95% bootstrap CI of ours.", fontsize=6, color=MUTED)
    save(fig, "R2_inspect")


if __name__ == "__main__":
    fig_detection(); fig_inspect()
