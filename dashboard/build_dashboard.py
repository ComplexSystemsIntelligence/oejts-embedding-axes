"""Build the static results dashboard (docs/index.html) from the result tables.

Usage, from the repository root, after the notebook has written outputs/:

    python dashboard/build_dashboard.py

Every figure behind the selectors is computed here with plotly and embedded in
the page as JSON; the page only swaps figures. plotly.min.js is written next to
index.html, so the page works offline and on GitHub Pages.
"""
import html
import json
import os
import re

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
TAB = os.path.join(OUT, "tables")
DOCS = os.path.join(ROOT, "docs")
REPO = "https://github.com/ComplexSystemsIntelligence/oejts-embedding-axes"
COLAB = "https://colab.research.google.com/github/ComplexSystemsIntelligence/oejts-embedding-axes/blob/main/oejts_axes_v2.ipynb"

SCALES = ["IE", "SN", "FT", "JP"]
NAMES = {"IE": "Introversion–Extraversion", "SN": "Sensing–Intuition",
         "FT": "Feeling–Thinking", "JP": "Judging–Perceiving"}
POS = {"IE": "E", "SN": "N", "FT": "T", "JP": "P"}
COL = {"IE": "#0072B2", "SN": "#E69F00", "FT": "#009E73", "JP": "#CC79A7", "none": "#C8C8C8"}
GREY, DARK = "#8A8F94", "#222222"
MODELS = {"gemini": "Gemini Embedding 2", "qwen3": "Qwen3-Embedding-8B",
          "bge_m3": "BGE-M3", "mpnet": "all-mpnet-base-v2"}
MCOL = {"gemini": "#222222", "qwen3": "#0072B2", "bge_m3": "#E69F00", "mpnet": "#9A9A9A"}
FONT = dict(family="Helvetica Neue, Helvetica, Arial, sans-serif", size=13, color=DARK)
TAU = 0.35

MAC = dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}\s*$",
                      open(os.path.join(OUT, "results_macros.tex"), encoding="utf-8").read(), flags=re.M))
MAC = {k: v.replace("{,}", ",").replace("\\ensuremath{-}", "\u2212") for k, v in MAC.items()}


def rd(name, index=None):
    t = pd.read_csv(os.path.join(TAB, name))
    if index == "first":
        t = t.set_index(t.columns[0])
    elif index:
        t = t.set_index(index)
    return t


def layout(fig, xtitle=None, ytitle=None, height=440, **kw):
    kw.setdefault("legend", dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    fig.update_layout(template="simple_white", font=FONT, height=height,
                      margin=dict(l=10, r=20, t=40, b=10), hoverlabel=dict(font_size=12), **kw)
    if xtitle is not None:
        fig.update_xaxes(title_text=xtitle)
    if ytitle is not None:
        fig.update_yaxes(title_text=ytitle)
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    return fig


def js(fig):
    return json.loads(fig.to_json())


PANELS = []


def panel(pid, title, text, figs, controls=None, html_block=None):
    PANELS.append(dict(id=pid, title=title, text=text, figs=figs, controls=controls or [], html=html_block))


def opts(pairs):
    return [dict(value=v, label=l) for v, l in pairs]


def grouped_bars(rows, ytitle, height=440, legend_below=False):
    """rows: list of (label, colour, values over SCALES, hover-extra or None)."""
    fig = go.Figure()
    for lab, c, vals, extra in rows:
        fig.add_trace(go.Bar(x=SCALES, y=vals, name=lab, marker_color=c, customdata=extra,
                             hovertemplate=lab + "<br>%{x}: %{y:.2f}" + ("<br>%{customdata}" if extra is not None else "")
                                           + "<extra></extra>"))
    fig.update_layout(barmode="group")
    kw = dict(legend=dict(orientation="h", y=-0.1, yanchor="top", x=0)) if legend_below else {}
    return js(layout(fig, None, ytitle, height=height, **kw))


# ------------------------------------------------------------------ data
items = rd("heldout_item_scores_primary.csv")
items["label"] = items["left"] + " ↔ " + items["right"]
items["dom_class"] = np.where((items["dominance"] > TAU) & (items["emp_dominant"] != "TIE"), items["emp_dominant"], "none")
primary = pd.read_csv(os.path.join(OUT, "results_primary.csv")).set_index("scale")
summary = rd("encoder_summary.csv", "backend")

# ------------------------------------------------------------------ 1. criterion alignment
figs = {}
for k in SCALES:
    fig = go.Figure()
    for cls in ["none"] + SCALES:
        sub = items[items["dom_class"] == cls]
        fig.add_trace(go.Scatter(
            x=sub[f"s_{k}"], y=sub[f"p_{k}"], mode="markers",
            name=("dominant " + cls) if cls != "none" else "no clearly dominant dichotomy",
            marker=dict(size=8, color=COL[cls], opacity=0.85, line=dict(width=0.5, color="white")),
            text=sub["label"], customdata=np.c_[sub["emp_dominant"], sub["pred_dominant"]],
            hovertemplate="<b>%{text}</b><br>group difference %{x:.2f}<br>projection %{y:.3f}"
                          "<br>largest recorded difference: %{customdata[0]}<br>largest projection: %{customdata[1]}<extra></extra>"))
    r = primary.loc[k]
    fig.add_annotation(xref="paper", yref="paper", x=0.01, y=0.98, showarrow=False, align="left",
                       text=f"Spearman ρ = {r.spearman_rho:.2f} [{r.rho_ci_lo:.2f}, {r.rho_ci_hi:.2f}]",
                       font=dict(size=14), bgcolor="rgba(255,255,255,0.85)")
    fig.add_hline(y=0, line_color="#ddd")
    fig.add_vline(x=0, line_color="#ddd")
    figs[k] = js(layout(fig, f"recorded group difference toward {POS[k]} (scale points)",
                        f"projection on the {k} axis", height=500))
panel("alignment", "Axis projections track the recorded group differences",
      f"Each point is one of the {MAC['nHeld']} held-out candidate items of the OEJTS development archive. "
      "The x-axis shows the difference between the two self-reported type groups recorded for the item; "
      "the y-axis shows the projection of the item's contrast vector onto the axis estimated from the "
      f"{MAC['nDefining']} defining items (Gemini Embedding 2). Colour marks the dichotomy with the largest "
      f"recorded difference when it exceeds {TAU} scale points. Hover over a point to read the item.",
      figs, [dict(id="scale", label="Dichotomy", options=opts([(k, NAMES[k]) for k in SCALES]))])

# ------------------------------------------------------------------ 2. embedding planes
figs = {}
plane_opts = []
for a in range(4):
    for b in range(a + 1, 4):
        ka, kb = SCALES[a], SCALES[b]
        fig = go.Figure()
        for cls in ["none"] + SCALES:
            sub = items[items["dom_class"] == cls]
            fig.add_trace(go.Scatter(
                x=sub[f"p_{ka}"], y=sub[f"p_{kb}"], mode="markers",
                name=("dominant " + cls) if cls != "none" else "no clearly dominant dichotomy",
                marker=dict(size=8, color=COL[cls], opacity=0.85 if cls != "none" else 0.6,
                            line=dict(width=0.5, color="white")),
                text=sub["label"],
                hovertemplate="<b>%{text}</b><br>" + ka + " %{x:.3f}<br>" + kb + " %{y:.3f}<extra></extra>"))
        fig.add_hline(y=0, line_color="#ddd")
        fig.add_vline(x=0, line_color="#ddd")
        figs[f"{ka}-{kb}"] = js(layout(fig, f"projection on the {ka} axis", f"projection on the {kb} axis", height=520))
        plane_opts.append((f"{ka}-{kb}", f"{ka} × {kb}"))
panel("planes", "Held-out items in the planes spanned by pairs of axes",
      "The four axes are nearly orthogonal although no orthogonality is imposed "
      f"(largest off-diagonal cosine {MAC['gramMaxOff']}). Items spread along the axis of their empirically "
      "dominant dichotomy. Colouring uses the recorded group differences for display only; it enters no estimate.",
      figs, [dict(id="plane", label="Plane", options=opts(plane_opts))])

# ------------------------------------------------------------------ 3. association structure
M = np.array([[stats.spearmanr(items[f"p_{a}"], items[f"s_{b}"]).statistic for b in SCALES] for a in SCALES])
fig = go.Figure(go.Heatmap(z=M, x=SCALES, y=SCALES, zmin=-1, zmax=1, colorscale="RdBu_r",
                           text=np.round(M, 2), texttemplate="%{text:.2f}", textfont=dict(size=15),
                           colorbar=dict(title="ρ"),
                           hovertemplate="axis %{y} vs criterion %{x}: ρ = %{z:.2f}<extra></extra>"))
fig.update_yaxes(autorange="reversed")
fig_heat = js(layout(fig, "recorded group difference (criterion)", "estimated axis", height=460))
sc = rd("score_intercorrelation_primary.csv", "first")
crit = items[[f"s_{k}" for k in SCALES]].corr(method="spearman").values
pairs = [(a, b) for a in range(4) for b in range(a + 1, 4)]
fig = go.Figure([go.Scatter(x=[-0.7, 0.7], y=[-0.7, 0.7], mode="lines", line=dict(dash="dash", color=GREY),
                            hoverinfo="skip", showlegend=False),
                 go.Scatter(x=[crit[a, b] for a, b in pairs], y=[sc.iloc[a, b] for a, b in pairs],
                            mode="markers+text", text=[f"{SCALES[a]}–{SCALES[b]}" for a, b in pairs],
                            textposition="top right", marker=dict(size=12, color=DARK), showlegend=False,
                            hovertemplate="%{text}<br>recorded differences %{x:.2f}<br>projection scores %{y:.2f}<extra></extra>")])
fig.update_xaxes(range=[-0.75, 0.75])
fig.update_yaxes(range=[-0.75, 0.75])
fig_cov = js(layout(fig, "inter-correlation of recorded differences", "inter-correlation of projection scores", height=460))
panel("structure", "Cross-dichotomy structure",
      "Association matrix: Spearman correlations between projections on each axis (rows) and recorded group "
      "differences on each dichotomy (columns). Every diagonal entry exceeds the off-diagonal entries of its "
      "row and column (Williams tests, Holm-corrected). Inter-correlations: the projection scores reproduce "
      "the covariance among the recorded differences, with the JP-related covariance understated.",
      {"heat": fig_heat, "cov": fig_cov}, [dict(id="view", label="View", options=opts(
          [("heat", "Association matrix"), ("cov", "Score vs criterion inter-correlations")]))])

# ------------------------------------------------------------------ 4. ablations and nulls
ABL = [("matched_difference", "matched bipolar difference (primary)", "circle", DARK),
       ("single_pole_axes_positive", "single-pole axes, positive pole", "square", "#0072B2"),
       ("single_pole_axes_negative", "single-pole axes, negative pole", "square-open", "#0072B2"),
       ("single_anchor_on_difference_axes", "single anchor on difference axes", "diamond", "#56B4E9"),
       ("squid_style_centred_single_text", "SQuID-style centred single text", "triangle-up", "#009E73"),
       ("pca_heldout_hungarian", "PCA of held-out contrasts (post hoc labels)", "triangle-down", "#E69F00"),
       ("ica_heldout_hungarian", "ICA of held-out contrasts (post hoc labels)", "cross", "#D55E00"),
       ("pca_defining_hungarian", "PCA of defining contrasts (post hoc labels)", "triangle-down-open", "#E69F00"),
       ("ica_defining_hungarian", "ICA of defining contrasts (post hoc labels)", "x", "#D55E00")]
figs = {}
for m in MODELS:
    ab = rd(f"ablation_{m}.csv", "first")
    nl = rd(f"structured_nulls_{m}.csv")
    fig = go.Figure()
    for j, (key, lab, sym, c) in enumerate(ABL):
        off = -0.34 + j * 0.075
        fig.add_trace(go.Scatter(x=[i + off for i in range(4)], y=ab.loc[key, SCALES].values, mode="markers",
                                 name=lab, marker=dict(symbol=sym, size=13 if j == 0 else 10, color=c,
                                                       line=dict(width=1.5, color=c)),
                                 text=SCALES, hovertemplate=lab + "<br>%{text}: ρ = %{y:.2f}<extra></extra>"))
    for null, lab, dash, c in [("shuffled_polarity", "shuffled polarities, 95th percentile", "dash", "#CC79A7"),
                               ("random_direction", "random directions, 95th percentile", "dot", GREY)]:
        sub = nl[nl["null"] == null].set_index("scale")
        for i, k in enumerate(SCALES):
            fig.add_trace(go.Scatter(x=[i - 0.4, i + 0.3], y=[sub.loc[k, "q95"]] * 2, mode="lines",
                                     line=dict(color=c, dash=dash, width=2), name=lab, legendgroup=null,
                                     showlegend=i == 0, hovertemplate=lab + f" ({k}): %{{y:.2f}}<extra></extra>"))
    sub = nl[nl["null"] == "mismatched_anchors"].set_index("scale")
    for i, k in enumerate(SCALES):
        fig.add_trace(go.Scatter(x=[i + 0.42] * 2, y=[sub.loc[k, "q025"], sub.loc[k, "q975"]], mode="lines",
                                 line=dict(color="#BBBBBB", width=10), name="mismatched anchors, 95% range",
                                 legendgroup="mis", showlegend=i == 0,
                                 hovertemplate=f"mismatched anchors ({k})<br>%{{y:.2f}}<extra></extra>"))
        fig.add_trace(go.Scatter(x=[i + 0.42], y=[sub.loc[k, "mean"]], mode="markers",
                                 marker=dict(symbol="line-ew", size=16, line=dict(width=3, color="#555")),
                                 name="mismatched anchors, mean", legendgroup="mismean", showlegend=i == 0,
                                 hovertemplate=f"mismatched anchors ({k}): mean %{{y:.2f}}, one-sided P = {sub.loc[k, 'p_mc']:.4f}<extra></extra>"))
    fig.update_xaxes(tickmode="array", tickvals=list(range(4)), ticktext=SCALES, range=[-0.6, 3.7])
    fig.update_yaxes(range=[min(-0.05, float(np.nanmin(ab.values)) - 0.05), 0.95])
    figs[m] = js(layout(fig, None, "held-out Spearman ρ with the criterion", height=620,
                        legend=dict(orientation="h", y=-0.08, yanchor="top", x=0)))
panel("ablation", "What carries the signal",
      "Ablations and structured null models. Single-text variants fall below the matched bipolar axes. "
      "Shuffling the key-based polarities destroys the alignment; re-pairing anchors within a dichotomy hurts "
      "SN and FT, modestly IE, and not detectably JP. Data-driven components are labelled after the fact with "
      "the criterion, which favours them; individual components match or exceed the framework axis on one "
      f"dichotomy in {MAC['ddExceedCount']} of {MAC['ddCellsTotal']} model-by-solution-by-dichotomy cells, but "
      "no data-driven solution does so on all four dichotomies.",
      figs, [dict(id="model", label="Embedding model", options=opts(list(MODELS.items())))])

# ------------------------------------------------------------------ 5. averaging over defining items
figs = {}
for m in MODELS:
    cv = rd(f"defining_subset_curve_{m}.csv")
    fig = go.Figure()
    for k in SCALES:
        s = cv[cv["scale"] == k]
        fig.add_trace(go.Scatter(x=list(s["m"]) + list(s["m"])[::-1], y=list(s["q90"]) + list(s["q10"])[::-1],
                                 fill="toself", fillcolor=COL[k], opacity=0.15, line=dict(width=0),
                                 hoverinfo="skip", showlegend=False, legendgroup=k))
        fig.add_trace(go.Scatter(x=s["m"], y=s["median"], mode="lines+markers", name=k, legendgroup=k,
                                 line=dict(color=COL[k], width=2.5), marker=dict(size=8),
                                 customdata=np.c_[s["q10"], s["q90"], s["n_subsets"]],
                                 hovertemplate=k + ", %{x} items: median ρ %{y:.2f}<br>10th–90th percentile "
                                               "%{customdata[0]:.2f}–%{customdata[1]:.2f}<br>subsets: %{customdata[2]}<extra></extra>"))
    figs[m] = js(layout(fig, "defining items averaged per axis", "held-out Spearman ρ", height=460))
panel("subsets", "Averaging over defining items",
      "Axes estimated from subsets of the eight defining items per dichotomy. Lines show the median, bands "
      "the 10th–90th percentiles. Single items give unstable axes; agreement rises steadily as more items are averaged.",
      figs, [dict(id="model", label="Embedding model", options=opts(list(MODELS.items())))])

# ------------------------------------------------------------------ 6. evaluative controls
figs = {}
for m in MODELS:
    ev = rd(f"evaluative_axis_control_{m}.csv", "scale").loc[SCALES]
    figs[m] = grouped_bars([("axes as estimated", DARK, ev["rho_primary"], None),
                            ("evaluative axis projected out", "#0072B2", ev["rho_evaluative_removed"], None),
                            ("partial ρ given the evaluative projection", "#56B4E9", ev["partial_rho_given_evaluative"], None),
                            ("evaluative axis alone", "#D55E00", ev["rho_evaluative_axis_vs_criterion"], None)],
                           "Spearman ρ with the criterion")
val = rd("valence_norm_control_primary.csv", "scale").loc[SCALES]
figs["warriner"] = grouped_bars([("axes as estimated (covered items)", DARK, val["rho_primary_on_covered"], None),
                                 ("partial ρ given the valence difference", "#0072B2", val["partial_rho_given_valence"], None),
                                 ("partial ρ given valence and the evaluative axis", "#56B4E9",
                                  val["partial_rho_given_valence_and_evaluative_axis"], None),
                                 ("valence difference alone", "#D55E00", val["rho_valence_diff_vs_criterion"], None)],
                                "Spearman ρ with the criterion")
panel("evaluative", "A generic evaluative gradient does not explain the alignment",
      f"An Osgood-type evaluative axis, estimated in the same way from {MAC['nEvalPairs']} generic evaluative "
      "adjective pairs, and independent human valence norms (Warriner, Kuperman and Brysbaert, 2013; "
      f"{MAC['valCoverage']} held-out items covered) both pick up evaluative content on IE and FT. Removing or "
      "partialling it leaves the alignment largely intact.",
      figs, [dict(id="model", label="Control", options=opts(
          [(k, f"Evaluative axis – {v}") for k, v in MODELS.items()] + [("warriner", "Valence norms – Gemini Embedding 2")]))])

# ------------------------------------------------------------------ 7. robustness
tpl = rd("template_sensitivity_all_models.csv")
figs = {}
COLT = ["#222222", "#0072B2", "#E69F00", "#009E73"]
for m in MODELS:
    t = tpl[tpl["backend"] == m].reset_index(drop=True)
    figs["tpl_" + m] = grouped_bars(
        [(r["template"].replace("{anchor}", "…") + f" (accuracy {r['accuracy']:.2f})", COLT[i],
          [r[f"rho_{k}"] for k in SCALES], [f"cosine with the primary-template axis {r[f'cos_{k}']:.2f}" for k in SCALES])
         for i, r in t.iterrows()], "held-out Spearman ρ", height=480, legend_below=True)
tau = rd("tau_sensitivity_primary.csv")
fig = go.Figure([go.Scatter(x=tau["tau"], y=tau["accuracy"], mode="lines+markers+text", name="observed accuracy",
                            text=[f"n={n}" for n in tau["n"]], textposition="top center",
                            line=dict(color=DARK, width=2.5), marker=dict(size=9)),
                 go.Scatter(x=tau["tau"], y=tau["null_mean"], mode="lines+markers", name="permutation-null mean",
                            line=dict(color=GREY, dash="dash"), marker=dict(symbol="square", size=8))])
fig.update_yaxes(range=[0, 1])
figs["tau"] = js(layout(fig, "dominance threshold τ", "dominant-dichotomy accuracy", height=440))
cb = rd("cluster_bootstrap_primary.csv")
fig = go.Figure()
for i, r in cb.iterrows():
    for j, k in enumerate(SCALES):
        fig.add_trace(go.Scatter(x=[r[f"{k}_lo"], r[f"{k}_hi"]], y=[j + (i - 0.5) * 0.25] * 2, mode="lines",
                                 line=dict(color=COL[k], width=3 if i else 7), showlegend=False,
                                 hovertemplate=f"{k}, clusters at cosine ≥ {r['similarity_threshold']:.2f} "
                                               f"({int(r['n_clusters'])} clusters): %{{x:.2f}}<extra></extra>"))
fig.add_trace(go.Scatter(x=[primary.loc[k, "spearman_rho"] for k in SCALES], y=list(range(4)), mode="markers",
                         marker=dict(size=12, color=DARK), name="point estimate", text=SCALES,
                         hovertemplate="%{text}: ρ = %{x:.2f}<extra></extra>"))
fig.update_yaxes(tickmode="array", tickvals=list(range(4)), ticktext=SCALES, range=[3.6, -0.6])
figs["cluster"] = js(layout(fig, "95% interval of held-out Spearman ρ (cluster bootstrap)", None, height=400))
panel("robustness", "Robustness: templates, thresholds and related items",
      "Anchor templates change the axes little for the two strongest models (cosines of at least 0.93 with the "
      "primary-template axes). Classification accuracy stays well above the permutation null at every dominance "
      "threshold. Resampling clusters of near-duplicate held-out items rather than single items widens the "
      f"intervals only slightly (thick bar: clusters at cosine ≥ {cb['similarity_threshold'].iloc[0]:.2f}; "
      f"thin bar: ≥ {cb['similarity_threshold'].iloc[1]:.2f}).",
      figs, [dict(id="view", label="View", options=opts(
          [("tpl_" + k, f"Templates – {v}") for k, v in MODELS.items()]
          + [("tau", "Dominance threshold"), ("cluster", "Cluster bootstrap")]))])

# ------------------------------------------------------------------ 8. encoders and synthetic arms
figs = {"enc": grouped_bars([(f"{lab} (accuracy {summary.loc[m, 'accuracy']:.2f})", MCOL[m],
                              [summary.loc[m, f"rho_{k}"] for k in SCALES], None) for m, lab in MODELS.items()],
                            "held-out Spearman ρ")}
xa = rd("cross_encoder_prediction_agreement.csv")
xa["pair"] = [f"{MODELS[a]} – {MODELS[b]}" for a, b in zip(xa["backend_a"], xa["backend_b"])]
piv = xa.pivot_table(index="pair", columns="scale", values="spearman_rho", sort=False)[SCALES]
fig = go.Figure(go.Heatmap(z=piv.values, x=SCALES, y=list(piv.index), zmin=0, zmax=1, colorscale="Blues",
                           text=np.round(piv.values, 2), texttemplate="%{text:.2f}",
                           hovertemplate="%{y}<br>%{x}: ρ = %{z:.2f}<extra></extra>", colorbar=dict(title="ρ")))
fig.update_yaxes(autorange="reversed")
figs["xa"] = js(layout(fig, None, None, height=440))
arms = rd("synthetic_arms_vs_instrument.csv")
for m, lab in MODELS.items():
    s0 = arms[arms["backend"] == m]
    item_rho = s0.drop_duplicates("scale").set_index("scale").loc[SCALES, "item_axis_rho"]
    rows = [("axes from the OEJTS defining items", DARK, item_rho, None)]
    for arm, alab, c in [("gemini-arm", "synthetic pairs: Gemini 3.5 Flash", "#0072B2"),
                         ("open-arm", "synthetic pairs: Mistral Large 3, verified by DeepSeek-V3.2", "#56B4E9")]:
        s = s0[s0["arm"] == arm].set_index("scale")
        if not s.empty:
            s = s.loc[SCALES]
            rows.append((alab, c, s["criterion_rho"],
                         [f"cosine with the instrument axis {a:.2f}<br>agreement of predictions {b:.2f}"
                          for a, b in zip(s["cos_vs_item_axis"], s["prediction_convergence"])]))
    figs["arm_" + m] = grouped_bars(rows, "held-out Spearman ρ", height=460)
panel("models", "Embedding models and synthetic pairs",
      "The open-weight Qwen3-Embedding-8B nearly matches Gemini Embedding 2, and the two make almost the same "
      "item-level predictions; the smaller encoders recover SN, FT and JP much less well. Axes built from "
      "matched pairs that language models wrote from pole descriptions alone, without access to the OEJTS "
      f"items, reach similar alignment ({MAC['nOpenAccepted']} of {MAC['nOpenGenerated']} pairs accepted in the "
      "second arm).",
      figs, [dict(id="view", label="View", options=opts(
          [("enc", "Four embedding models"), ("xa", "Agreement of predictions between models")]
          + [("arm_" + k, f"Synthetic pairs – {v}") for k, v in MODELS.items()]))])

# ------------------------------------------------------------------ 9. item explorer
rows = []
for _, r in items.sort_values("dominance", ascending=False).iterrows():
    emp = r["dom_class"] if r["dom_class"] != "none" else "–"
    cls = "" if emp == "–" else ("match" if emp == r["pred_dominant"] else "miss")
    cells = [html.escape(r["left"]), html.escape(r["right"])]
    cells += [f"{r[f's_{k}']:+.2f}" for k in SCALES] + [f"{r[f'p_{k}']:+.3f}" for k in SCALES]
    cells += [emp, f'<span class="{cls}">{r["pred_dominant"]}</span>']
    rows.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
head = ["Left anchor", "Right anchor"] + [f"Δ {k}" for k in SCALES] + [f"proj. {k}" for k in SCALES] + ["Empirical", "Predicted"]
table_html = ('<input id="itemsearch" type="search" placeholder="Filter items, e.g. organized" '
              'oninput="filterItems()"><div class="tablewrap"><table id="itemtable"><thead><tr>'
              + "".join(f'<th onclick="sortItems({i})">{h}</th>' for i, h in enumerate(head))
              + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>")
panel("items", "Item explorer",
      f"All {MAC['nHeld']} held-out candidate items with their recorded group differences (Δ, in scale points, "
      "positive toward E, N, T and P) and their projections on the four axes. 'Empirical' is the dichotomy with "
      f"the largest recorded difference when it exceeds {TAU}; 'Predicted' is the axis with the largest absolute "
      "projection (green: agreement, red: disagreement). Click a column header to sort.",
      {}, html_block=table_html)

# ------------------------------------------------------------------ page
cards = "".join(
    f'<div class="card" style="border-top:4px solid {COL[k]}"><div class="cardlab">{NAMES[k]}</div>'
    f'<div class="cardval">ρ = {primary.loc[k, "spearman_rho"]:.2f}</div>'
    f'<div class="cardsub">95% CI {primary.loc[k, "rho_ci_lo"]:.2f}–{primary.loc[k, "rho_ci_hi"]:.2f}</div></div>'
    for k in SCALES)
cards += (f'<div class="card" style="border-top:4px solid {DARK}"><div class="cardlab">Dominant dichotomy identified</div>'
          f'<div class="cardval">{float(MAC["clsAcc"]):.0%}</div>'
          f'<div class="cardsub">of clearly dominated items; permutation null {float(MAC["clsNull"]):.0%}</div></div>')
nav = "".join(f'<a href="#{p["id"]}">{p["title"].split(":")[0]}</a>' for p in PANELS)
sections = []
for p in PANELS:
    ctrl = ""
    for c in p["controls"]:
        o = "".join(f'<option value="{x["value"]}">{html.escape(x["label"])}</option>' for x in c["options"])
        ctrl += f'<label>{c["label"]} <select data-panel="{p["id"]}" onchange="show(\'{p["id"]}\')">{o}</select></label>'
    body = p["html"] if p["html"] else f'<div class="plot" id="plot-{p["id"]}"></div>'
    sections.append(f'<section id="{p["id"]}"><h2>{p["title"]}</h2><p>{p["text"]}</p>'
                    f'<div class="controls">{ctrl}</div>{body}</section>')
FIGS = {p["id"]: p["figs"] for p in PANELS if p["figs"]}

page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Bipolar item contrasts in embedding space: results dashboard</title>
<script src="plotly.min.js"></script>
<style>
body {{ font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; color: #222; margin: 0; background: #f6f7f8; }}
header {{ background: #1f2a36; color: #fff; padding: 34px 6vw 28px; }}
header h1 {{ font-size: 1.7em; margin: 0 0 12px; font-weight: 600; max-width: 950px; line-height: 1.25; }}
header p {{ margin: 6px 0; max-width: 950px; line-height: 1.55; color: #dde3ea; }}
.links a {{ display: inline-block; margin: 14px 12px 0 0; padding: 7px 14px; border: 1px solid #9fd3ff;
           border-radius: 4px; color: #9fd3ff; text-decoration: none; }}
.links a:hover {{ background: #2c3b4b; }}
nav {{ position: sticky; top: 0; background: #fff; border-bottom: 1px solid #e3e3e3; padding: 9px 6vw; z-index: 10;
       overflow-x: auto; white-space: nowrap; }}
nav a {{ margin-right: 18px; color: #1f5f8b; text-decoration: none; font-size: 0.9em; }}
main {{ padding: 10px 6vw 30px; max-width: 1200px; }}
.cards {{ display: flex; flex-wrap: wrap; gap: 14px; margin: 24px 0 6px; }}
.card {{ background: #fff; padding: 14px 18px; min-width: 170px; flex: 1; box-shadow: 0 1px 3px rgba(0,0,0,0.08); }}
.cardlab {{ font-size: 0.85em; color: #555; }}
.cardval {{ font-size: 1.7em; font-weight: 600; margin: 4px 0; }}
.cardsub {{ font-size: 0.8em; color: #777; }}
.cardnote {{ font-size: 0.86em; color: #666; }}
section {{ background: #fff; margin: 22px 0; padding: 18px 24px 12px; box-shadow: 0 1px 3px rgba(0,0,0,0.08); scroll-margin-top: 50px; }}
section h2 {{ font-size: 1.22em; margin: 4px 0 8px; font-weight: 600; }}
section p {{ line-height: 1.55; max-width: 950px; color: #333; }}
.controls label {{ margin-right: 18px; font-size: 0.92em; }}
select, input[type=search] {{ font-size: 0.95em; padding: 4px 6px; margin: 4px 0 8px; }}
input[type=search] {{ width: 320px; max-width: 90%; }}
.tablewrap {{ max-height: 560px; overflow-y: auto; border: 1px solid #eee; }}
table {{ border-collapse: collapse; width: 100%; font-size: 0.86em; }}
th {{ position: sticky; top: 0; background: #f1f3f5; cursor: pointer; text-align: left; padding: 6px; }}
td {{ padding: 4px 6px; border-top: 1px solid #f0f0f0; font-variant-numeric: tabular-nums; }}
.match {{ color: #0a7d3b; font-weight: 600; }}
.miss {{ color: #b3261e; }}
footer {{ padding: 10px 6vw 40px; color: #555; font-size: 0.86em; line-height: 1.55; max-width: 1100px; }}
</style></head><body>
<header>
<h1>Language-model embeddings of bipolar questionnaire items anticipate how well new items separate respondents</h1>
<p>János Abonyi, Péter Tombor and Éva Bodnár · University of Pannonia · manuscript under review</p>
<p>Four axes are estimated in sentence-embedding space from the {MAC['nDefining']} bipolar items of the Open Extended
Jungian Type Scales (OEJTS 1.2) and oriented by the published scoring key; no response data enter the estimation.
Projections of {MAC['nHeld']} held-out candidate items onto these axes are compared with the group differences that the
instrument's public development archive records for them ({MAC['sourceSampleN']} respondents in the development sample).</p>
<div class="links"><a href="{REPO}">Code and data on GitHub</a><a href="{COLAB}">Run the notebook in Google Colab</a></div>
</header>
<nav>{nav}</nav>
<main>
<div class="cards">{cards}</div>
<p class="cardnote">Primary model: Gemini Embedding 2. Spearman correlations between axis projections and recorded group
differences over the held-out items, with 95% bootstrap intervals.</p>
{''.join(sections)}
</main>
<footer>The criterion is internal to one development archive, and the results concern item texts rather than persons.
OEJTS items and development data © openpsychometrics.org, redistributed under CC BY-NC-SA 4.0; code under the MIT licence.
Supported by the National Research, Development and Innovation Office of Hungary (NKFIH), grant ADVANCED_26 – 157695.</footer>
<script>
const FIGS = {json.dumps(FIGS, separators=(",", ":"))};
const CFG = {{responsive: true, displaylogo: false}};
function show(pid) {{
  const sel = document.querySelector('select[data-panel="' + pid + '"]');
  const f = FIGS[pid][sel.value];
  Plotly.react('plot-' + pid, f.data, f.layout, CFG);
}}
Object.keys(FIGS).forEach(show);
function filterItems() {{
  const q = document.getElementById('itemsearch').value.toLowerCase();
  document.querySelectorAll('#itemtable tbody tr').forEach(tr => {{
    tr.style.display = tr.textContent.toLowerCase().includes(q) ? '' : 'none';
  }});
}}
const sortState = {{}};
function sortItems(col) {{
  const tb = document.querySelector('#itemtable tbody');
  const rows = Array.from(tb.rows);
  const dir = sortState[col] = -(sortState[col] || -1);
  rows.sort((a, b) => {{
    const x = a.cells[col].textContent, y = b.cells[col].textContent;
    const nx = parseFloat(x), ny = parseFloat(y);
    return (isNaN(nx) || isNaN(ny) ? x.localeCompare(y) : nx - ny) * dir;
  }});
  rows.forEach(r => tb.appendChild(r));
}}
</script>
</body></html>"""

os.makedirs(DOCS, exist_ok=True)
with open(os.path.join(DOCS, "index.html"), "w", encoding="utf-8") as f:
    f.write(page)
with open(os.path.join(DOCS, "plotly.min.js"), "w", encoding="utf-8") as f:
    f.write(get_plotlyjs())
print("wrote docs/index.html:", len(PANELS), "panels,", sum(len(v) for v in FIGS.values()), "figures")
