"""Fig. 4 of the report: per-finding AUROC difference, organ-specific readout minus the whole-scan CLS embedding of the
same CT-pretrained DINOv3 backbone, with 95% bootstrap CIs, from results/heldout_scores.json.

Run from the repository root:  python figures/make_readout_ablation.py   (writes figures/readout_ablation.svg)
"""
import json
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

# ---------- AUROC difference dot plot ----------
SHORT = {"Arterial wall calcification": "Arterial calcification", "Coronary artery wall calcification": "Coronary calcification",
         "Pulmonary fibrotic sequela": "Fibrotic sequela", "Mosaic attenuation pattern": "Mosaic attenuation",
         "Interlobular septal thickening": "Septal thickening", "arterial_wall_calcification": "Arterial calcification",
         "coronary_artery_wall_calcification": "Coronary calcification", "atherosclerosis_aorta": "Aortic atherosclerosis",
         "nodulegr1cm": "Nodule > 1 cm", "cancer_lung": "Lung cancer", "infection_lung": "Lung infection",
         "scarring_lung": "Lung scarring", "calcification_lung": "Lung calcification", "groundglass": "Ground glass",
         "bronchial_wall_thickening": "Bronchial wall thickening", "interstitial_lung_disease": "Interstitial lung disease"}
nice = lambda t: SHORT.get(t, t.replace("_", " ").capitalize())

data = {c["cohort"]: (c, next(iter(c["sets"].values()))) for c in json.load(open(ROOT / "results/heldout_scores.json"))}

INK, BODY, MUTED, GRID, ZERO = "#1b1d2e", "#4a4d5e", "#6f6e66", "#e3e2dc", "#1b1d2e"
ORGAN, NS = "#4a3aa7", "#8a887f"          # CI above zero / CI includes zero
FONT = "Inter, Arial, sans-serif"

W, H = 1664, 690
LABEL_W, PLOT_W, GAP = 280, 512, 80
TOP, ROW = 92, 24
XMIN, XMAX = -0.18, 0.18
TICKS = [-0.15, -0.10, -0.05, 0, 0.05, 0.10, 0.15]


def rows_of(key):
    c, s = data[key]
    rows = []
    for j, t in enumerate(s["tasks"]):
        d = s["per_task_diff_stage2_minus"]["ctdinov3_cls"][j]
        rows.append(dict(name=nice(t), diff=d["diff"], lo=d["ci"][0], hi=d["ci"][1],
                         ours=s["per_task"]["stage2"][j]["auroc"], cls=s["per_task"]["ctdinov3_cls"][j]["auroc"]))
    return c, sorted(rows, key=lambda r: -r["diff"])


out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="{FONT}">']
t = lambda x, y, s, size=22, fill=INK, anchor="start", weight=400: out.append(
    f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">{escape(s)}</text>')

S = {k: rows_of(k) for k in ("ctrate", "radchest")}
look = {k: {r["name"]: r for r in S[k][1]} for k in S}
pe, cc, cc_r = look["ctrate"]["Pericardial effusion"], look["ctrate"]["Coronary calcification"], look["radchest"]["Coronary calcification"]
# callouts, both in the CT-RATE panel, whose left half is free: (finding, first box row, lines)
CALLOUTS = [("Pericardial effusion", 1.4, ["Organ-specific helps", "Pericardial effusion", f"{pe['cls']:.3f} \u2192 {pe['ours']:.3f}"]),
            ("Coronary calcification", 10.4, ["About the same", "Coronary calcification", f"{cc['cls']:.3f} \u2192 {cc['ours']:.3f}"])]
RINGED = {"ctrate": {"Pericardial effusion", "Coronary calcification"}, "radchest": {"Coronary calcification"}}

for p, (key, title) in enumerate((("ctrate", "CT-RATE, 16 findings"), ("radchest", "RAD-ChestCT, 22 findings (external hospital)"))):
    c, rows = S[key]
    x0 = p * (LABEL_W + PLOT_W + GAP) + LABEL_W
    sx = lambda v: x0 + (v - XMIN) / (XMAX - XMIN) * PLOT_W
    y_end = TOP + len(rows) * ROW
    t(x0 - LABEL_W, 28, title, 24, INK, weight=600)
    n_better = sum(r["lo"] > 0 for r in rows)
    t(x0 - LABEL_W, 60, f"Organ-specific better (95% CI above 0): {n_better} of {len(rows)}", 20, MUTED)
    for v in TICKS:
        out.append(f'<line x1="{sx(v):.1f}" x2="{sx(v):.1f}" y1="{TOP - 6}" y2="{y_end}" stroke="{GRID if v else ZERO}" stroke-width="{1 if v else 2}"/>')
        t(sx(v), y_end + 28, f"{v:+.2f}".replace("+0.00", "0"), 18, MUTED, "middle")
    t(sx(0) - 10, y_end + 56, "\u2190 whole scan better", 18, MUTED, "end")
    t(sx(0) + 10, y_end + 56, "organ-specific better \u2192", 18, MUTED, "start")
    pos = {}
    for i, r in enumerate(rows):
        y = TOP + i * ROW + ROW / 2
        hit = r["name"] in RINGED[key]
        t(x0 - 16, y + 6, r["name"], 19, INK if hit else BODY, "end", 600 if hit else 400)
        sig = r["lo"] > 0
        col = ORGAN if sig else NS
        out.append(f'<line x1="{sx(r["lo"]):.1f}" x2="{sx(r["hi"]):.1f}" y1="{y:.1f}" y2="{y:.1f}" stroke="{col}" stroke-width="2" stroke-linecap="round" opacity="0.55"/>')
        out.append(f'<circle cx="{sx(r["diff"]):.1f}" cy="{y:.1f}" r="7" fill="{col if sig else "#FBFBF8"}" stroke="{col}" stroke-width="2.5"/>')
        pos[r["name"]] = (sx(r["diff"]), y)
        if hit:
            out.append(f'<circle cx="{sx(r["diff"]):.1f}" cy="{y:.1f}" r="13" fill="none" stroke="{INK}" stroke-width="1.5"/>')
            if key == "radchest":  # same finding on the external set: whole scan slightly ahead, labelled in its own row
                t(sx(r["hi"]) + 14, y + 6, f"{r['cls']:.3f} → {r['ours']:.3f}", 17, BODY)
    if key != "ctrate":
        continue
    for name, row, lines in CALLOUTS:
        bx, by = sx(-0.172), TOP + row * ROW
        bw, bh = sx(-0.012) - bx, len(lines) * 24 + 14
        out.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh}" rx="6" fill="#FBFBF8" stroke="{INK}" stroke-width="1.5"/>')
        for k, line in enumerate(lines):
            t(bx + 12, by + 25 + k * 24, line, 18 if k == 0 else 17, INK if k == 0 else BODY, weight=600 if k == 0 else 400)
        hx, hy = pos[name]
        ax, ay = bx + bw, by + bh / 2 if hy > by + bh else by + 12
        dx, dy = hx - ax, hy - ay
        d = (dx * dx + dy * dy) ** 0.5
        out.append(f'<path d="M{ax:.1f},{ay:.1f} L{hx - dx / d * 13:.1f},{hy - dy / d * 13:.1f}" stroke="{INK}" stroke-width="1.5" fill="none"/>')
    # legend under the CT-RATE axis, where the shorter panel leaves room
    lx, ly = x0 - LABEL_W, y_end + 110
    t(lx, ly, "Each dot: AUROC of organ-specific minus whole-scan features for one finding.", 18, BODY)
    out.append(f'<circle cx="{lx + 8}" cy="{ly + 30}" r="7" fill="{ORGAN}" stroke="{ORGAN}" stroke-width="2.5"/>')
    t(lx + 24, ly + 36, "95% CI above 0", 18, BODY)
    out.append(f'<circle cx="{lx + 218}" cy="{ly + 30}" r="7" fill="#FBFBF8" stroke="{NS}" stroke-width="2.5"/>')
    t(lx + 234, ly + 36, "95% CI includes 0", 18, BODY)
    out.append(f'<line x1="{lx + 432}" x2="{lx + 472}" y1="{ly + 30}" y2="{ly + 30}" stroke="{NS}" stroke-width="2" opacity="0.7"/>')
    t(lx + 482, ly + 36, "95% bootstrap CI", 18, BODY)
    t(lx, ly + 72, "Callout numbers: AUROC, whole scan \u2192 organ-specific.", 18, BODY)
out.append("</svg>")
svg = "\n".join(out)
(HERE / "readout_ablation.svg").write_text(svg)
print("svg bytes", len(svg.encode()))
