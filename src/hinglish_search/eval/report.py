"""Turn saved results into ``REPORT.md`` and a headline chart.

Three rules shape this file:

* The gate decides what numbers may be called. Its stamp is printed on the table
  and on the chart, and a result stamped NOT A BENCHMARK RESULT is never called a
  benchmark. Dev numbers are not one either: they steer training.
* Results are compared only on the same queries and the same corpus. A stale file
  stops the report, because it would otherwise slip into the comparison.
* The verdict comes from paired intervals on per-query scores. If the model does
  not beat the best open baseline, the report says that first.

The chart compares each system at a glance: a dot for the mean and a line for the
95% interval, with the model and its baseline in colour and the rest in gray. The
tables in the report are the chart's table view. Colours and sizes come from the
dataviz method: 2px lines, 8px dots with a 2px surface ring, hairline grid.
"""

from __future__ import annotations

import json
import textwrap
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from hinglish_search.metrics import paired_bootstrap
from hinglish_search.paths import RESULTS

REPORT_NAME = "REPORT.md"
CHART_NAME = "headline.png"
NOT_A_BENCHMARK = "NOT A BENCHMARK RESULT"
COMPARED_METRICS = ("mrr", "ndcg", "top1")
CHARTED_METRICS = ("mrr", "top1")
SAME_ACROSS_RESULTS = ("set", "split", "stamp", "corpus_sha256", "k", "depth")

SLICE_TITLES = {
    "tag": "By tag",
    "doc_split": "By document split",
    "writer": "By writer",
    "domain": "By domain of the gold documents (directional only)",
}

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
MODEL_COLOR = "#2a78d6"
BASELINE_COLOR = "#eb6834"
CONTEXT_COLOR = "#898781"
WARNING_INK = "#d03b3b"

CHART_DPI = 200
PX = 0.72  # points in one chart pixel, at 100 pixels per inch
LINE_WIDTH = 2 * PX
HAIRLINE = 1 * PX
DOT_SIZE = 10 * PX  # an 8px dot once the 2px ring, centred on its edge, is drawn
RING_WIDTH = 2 * PX
CHART_WIDTH = 10.0
ROW_HEIGHT = 0.3
LEFT_MARGIN = 3.0
RIGHT_MARGIN = 0.5
PANEL_GAP = 0.5
TEXT_LINE = 0.2
TEXT_LEFT = 0.03  # as a share of the chart's width
WRAP_WIDTH = 140
CHART_STYLE = {"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"]}


@dataclass(frozen=True)
class Paired:
    """A paired comparison of the model and a baseline on one metric."""

    metric: str
    model_mean: float
    baseline_mean: float
    mean_diff: float
    ci_low: float
    ci_high: float
    p_two_sided: float

    @property
    def excludes_zero(self) -> bool:
        return self.ci_low > 0 or self.ci_high < 0


def _metric_label(metric: str, k: int) -> str:
    return {"mrr": f"MRR@{k}", "ndcg": f"nDCG@{k}", "top1": "R@1", "hit": f"Hit@{k}"}[metric]


def _scope(result: dict[str, Any]) -> dict[str, Any]:
    """The block a system is judged on: the pre-registered slice when the set has one."""
    return result["headline"] or result["overall"]


def _scope_ids(result: dict[str, Any]) -> list[str]:
    return result["headline"]["query_ids"] if result["headline"] else sorted(result["per_query"])


def _scope_text(result: dict[str, Any]) -> str:
    n = _scope(result)["n"]
    if result["headline"]:
        return f"test queries with a right answer on a held-out document, all writers (n={n})"
    return f"all queries in this set (n={n}), which has no held-out test slice"


def is_benchmark(result: dict[str, Any]) -> bool:
    """True only if the gate passed and every query sat out training decisions.

    Only the test split qualifies. An unsplit run mixes in dev queries, which steer
    training, so it is no more a benchmark than a dev run.
    """
    return not result["stamp"].startswith(NOT_A_BENCHMARK) and result["split"] == "test"


def _title(result: dict[str, Any]) -> str:
    if is_benchmark(result):
        return f"Benchmark results: {result['set']}"
    return f"Not a benchmark: scores on {result['set']}"


def _notice(result: dict[str, Any]) -> str:
    """The stamp, plus a warning when a frozen set was scored off its test split."""
    if is_benchmark(result) or result["stamp"].startswith(NOT_A_BENCHMARK):
        return result["stamp"]
    scored = f"{result['split']} split" if result["split"] else "all queries"
    return f"{result['stamp']} This run scored {scored}. Only the test split is a benchmark."


def load_results(set_dir: Path) -> list[dict[str, Any]]:
    """Read one set's results and refuse to mix runs that cannot be compared."""
    paths = sorted(Path(set_dir).glob("*.json"))
    if not paths:
        raise FileNotFoundError(f"no results in {set_dir}")
    results = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    for field in SAME_ACROSS_RESULTS:
        values = {str(result[field]) for result in results}
        if len(values) > 1:
            raise ValueError(f"results disagree on {field}, so rerun the stale ones: {values}")
    if len({tuple(sorted(result["per_query"])) for result in results}) > 1:
        raise ValueError("results cover different queries, so rerun the stale ones")
    return results


def best_open_baseline(
    results: Sequence[dict[str, Any]], model: str | None
) -> dict[str, Any] | None:
    """The strongest open-weight baseline, so a win cannot come from an easy opponent.

    API systems are out, and so are our own trained models.
    """
    candidates = [
        result
        for result in results
        if result["open_weight"] and result["baseline"] and result["retriever"] != model
    ]
    return max(
        candidates,
        key=lambda result: (_scope(result)["mrr"]["mean"], result["retriever"]),
        default=None,
    )


def compare(model: dict[str, Any], baseline: dict[str, Any]) -> list[Paired]:
    """Paired bootstrap on per-query scores, query by query, for each headline metric."""
    query_ids = _scope_ids(model)
    comparisons: list[Paired] = []
    for metric in COMPARED_METRICS:
        first = [model["per_query"][query_id][metric] for query_id in query_ids]
        second = [baseline["per_query"][query_id][metric] for query_id in query_ids]
        paired = paired_bootstrap(first, second)
        comparisons.append(
            Paired(
                metric,
                _scope(model)[metric]["mean"],
                _scope(baseline)[metric]["mean"],
                paired["mean_diff"],
                paired["ci_low"],
                paired["ci_high"],
                paired["p_two_sided"],
            )
        )
    return comparisons


def _difference_text(paired: Paired, k: int) -> str:
    label = _metric_label(paired.metric, k)
    numbers = (
        f"{label} {paired.mean_diff:+.3f} "
        f"(95% interval {paired.ci_low:+.3f} to {paired.ci_high:+.3f})"
    )
    if not paired.excludes_zero:
        return f"{numbers}: the interval includes zero, so no gain is shown."
    side = "better" if paired.ci_low > 0 else "worse"
    return f"{numbers}: the interval excludes zero, so the model is {side}."


def verdict_lines(
    model: str | None, baseline: str | None, comparison: Sequence[Paired], k: int
) -> list[str]:
    """Say in plain words whether the model beat the baseline."""
    if model is None:
        return ["No model was named, so nothing was compared."]
    if baseline is None:
        return ["These results hold no open baseline, so nothing was compared."]
    wins = [paired for paired in comparison if paired.ci_low > 0]
    if not wins:
        headline = f"The model {model} does not beat the best open baseline, {baseline}."
    elif len(wins) < len(comparison):
        headline = (
            f"The model {model} beats the best open baseline, {baseline}, "
            "on some headline metrics only."
        )
    else:
        headline = (
            f"The model {model} beats the best open baseline, {baseline}, on every headline metric."
        )
    return [headline, *(_difference_text(paired, k) for paired in comparison)]


def _ranked(results: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(results, key=lambda r: (-_scope(r)["mrr"]["mean"], r["retriever"]))


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(lines)


def _mean(block: dict[str, Any], metric: str) -> str:
    return f"{block[metric]['mean']:.3f}" if metric in block else "-"


def _interval(block: dict[str, Any], metric: str) -> str:
    if metric not in block:
        return "-"
    return f"{block[metric]['ci_low']:.3f} to {block[metric]['ci_high']:.3f}"


def _share(value: float | None) -> str:
    return "-" if value is None else f"{value:.1%}"


def _scores_table(results: Sequence[dict[str, Any]], k: int, block_name: str | None = None) -> str:
    """One row per system, on the judged scope or on a named block."""
    header = ["System", "Weights"]
    for metric in COMPARED_METRICS:
        header += [_metric_label(metric, k), "95% interval"]
    header += [_metric_label("hit", k), f"unjudged@{k}"]

    rows = []
    for result in results:
        block = result[block_name] if block_name else _scope(result)
        row = [result["retriever"], "open" if result["open_weight"] else "API"]
        for metric in COMPARED_METRICS:
            row += [_mean(block, metric), _interval(block, metric)]
        row += [_mean(block, "hit"), _share(block["unjudged_at_k"])]
        rows.append(row)
    return _table(header, rows)


def _comparison_section(comparison: Sequence[Paired], k: int) -> list[str]:
    rows = [
        [
            _metric_label(paired.metric, k),
            f"{paired.model_mean:.3f}",
            f"{paired.baseline_mean:.3f}",
            f"{paired.mean_diff:+.3f}",
            f"{paired.ci_low:+.3f} to {paired.ci_high:+.3f}",
            f"{paired.p_two_sided:.4f}",
            "yes" if paired.excludes_zero else "no",
        ]
        for paired in comparison
    ]
    header = [
        "Metric",
        "Model",
        "Baseline",
        "Difference",
        "95% interval",
        "p",
        "Excludes zero",
    ]
    return [
        "## Model against the best open baseline",
        "",
        (
            f"The baseline is the open-weight system with the highest {_metric_label('mrr', k)} on "
            "these queries. API systems and our own trained models cannot be chosen. Differences "
            "come from a paired bootstrap on per-query scores."
        ),
        "",
        _table(header, rows),
        "",
    ]


def _language_section(results: Sequence[dict[str, Any]], k: int) -> list[str]:
    lines = [
        "## EN-only and HI-only indexes",
        "",
        (
            "Rankings keep only documents in one language, and a query counts only if one of "
            "its gold groups has a document in that language. Answer groups give either "
            "language copy the same credit in the mixed view, so these views are where a "
            "weak language shows."
        ),
        "",
    ]
    header = [
        "System",
        "Queries",
        _metric_label("mrr", k),
        "95% interval",
        _metric_label("ndcg", k),
        _metric_label("top1", k),
        f"unjudged@{k}",
        f"Under {k} results",
    ]
    for lang, title in (("en", "EN-only"), ("hi", "HI-only")):
        rows = [
            [
                result["retriever"],
                str(result["language"][lang]["n"]),
                _mean(result["language"][lang], "mrr"),
                _interval(result["language"][lang], "mrr"),
                _mean(result["language"][lang], "ndcg"),
                _mean(result["language"][lang], "top1"),
                _share(result["language"][lang]["unjudged_at_k"]),
                str(result["language"][lang]["short_rankings"]),
            ]
            for result in results
        ]
        domains = results[0]["language"][lang]["index_domains"]
        spread = ", ".join(f"{name} {count}" for name, count in domains.items()) or "none"
        lines += [f"### {title}", "", _table(header, rows), ""]
        lines += [f"Documents in this index by domain: {spread}."]
        if lang == "hi":
            lines[-1] += " Read every Hindi number with that skew in mind."
        lines.append("")
    return lines


def _slice_section(results: Sequence[dict[str, Any]], k: int) -> list[str]:
    lines = [f"## Slices ({_metric_label('mrr', k)}, all queries in this set)", ""]
    for kind, title in SLICE_TITLES.items():
        labels = sorted({label for result in results for label in result["slices"][kind]})
        if not labels:
            continue
        counts = results[0]["slices"][kind]
        header = ["System", *(f"{label} (n={counts[label]['n']})" for label in labels)]
        rows = [
            [
                result["retriever"],
                *(_mean(result["slices"][kind][label], "mrr") for label in labels),
            ]
            for result in results
        ]
        lines += [f"### {title}", "", _table(header, rows), ""]
    return lines


def _no_answer_section(results: Sequence[dict[str, Any]]) -> list[str]:
    with_queries = [result for result in results if result["no_answer"]]
    if not with_queries:
        return []
    rows = []
    for result in with_queries:
        block = result["no_answer"]
        if block["threshold"] is None:
            rows.append([result["retriever"], "no threshold", "-", "-", "-"])
            continue
        rows.append(
            [
                result["retriever"],
                f"{block['threshold']:.3f}",
                _share(block["false_answer_rate"]),
                f"{block['ci_low']:.1%} to {block['ci_high']:.1%}",
                _share(block["right_answers_kept"]),
            ]
        )
    header = ["System", "Threshold", "False-answer rate", "95% interval", "Right answers kept"]
    return [
        "## No-answer queries",
        "",
        (
            f"{with_queries[0]['no_answer']['n']} queries the corpus cannot answer. A false "
            "answer means the top score reached a threshold fixed on dev queries only. The "
            "threshold keeps 95% of a system's right dev answers. A system with no comparable "
            "score, or with no dev split to fix one on, has no threshold."
        ),
        "",
        _table(header, rows),
        "",
    ]


def _truncation_section(results: Sequence[dict[str, Any]]) -> list[str]:
    cut = [result for result in results if result["truncated_documents"]]
    if not cut:
        return []
    lines = ["## Truncated documents", ""]
    for result in cut:
        limit = result["spec"].get("max_seq_length")
        count = result["truncated_documents"]
        lines.append(f"- {result['retriever']}: {count} documents over its {limit}-token limit.")
    return [*lines, ""]


def render_report(
    results: Sequence[dict[str, Any]],
    model: str | None,
    baseline: str | None,
    comparison: Sequence[Paired],
) -> str:
    """The whole of ``REPORT.md``. ``results`` come ranked, best first."""
    first = results[0]
    k = first["k"]
    stamp_line = f"**{_notice(first)}**"
    verdict = verdict_lines(model, baseline, comparison, k)

    lines = [
        f"# {_title(first)}",
        "",
        stamp_line,
        "",
        f"Corpus sha256: `{first['corpus_sha256']}`",
        "",
        f"![Headline chart]({CHART_NAME})",
        "",
        "## Verdict",
        "",
        f"**{verdict[0]}**",
        "",
    ]
    lines += [f"- {line}" for line in verdict[1:]]
    if not is_benchmark(first):
        lines += ["", "These are not benchmark results, so make no claim from them."]
    lines += ["", "## Scores", "", f"Scored on {_scope_text(first)}.", "", stamp_line, ""]
    lines += [_scores_table(results, k), ""]
    if first["headline"]:
        lines += ["### All queries in this set", "", stamp_line, ""]
        lines += [_scores_table(results, k, "overall"), ""]
    if comparison:
        lines += _comparison_section(comparison, k)
    lines += _language_section(results, k)
    lines += _slice_section(results, k)
    lines += _no_answer_section(results)
    lines += _truncation_section(results)
    return "\n".join(lines).rstrip() + "\n"


def _role(result: dict[str, Any], model: str | None, baseline: str | None) -> str:
    if result["retriever"] == model:
        return "model"
    if result["retriever"] == baseline:
        return "baseline"
    return "other" if result["open_weight"] else "api"


ROLE_COLORS = {
    "model": MODEL_COLOR,
    "baseline": BASELINE_COLOR,
    "other": CONTEXT_COLOR,
    "api": CONTEXT_COLOR,
}
ROLE_NAMES = {
    "model": "Model",
    "baseline": "Best open baseline",
    "other": "Other open systems",
    "api": "API systems",
}


def _draw_system(axes: Axes, row: int, block: dict[str, float], role: str) -> None:
    """One interval and its dot. API systems are hollow, so colour is not the only cue."""
    color = ROLE_COLORS[role]
    axes.plot(
        [block["ci_low"], block["ci_high"]],
        [row, row],
        color=color,
        linewidth=LINE_WIDTH,
        solid_capstyle="round",
        clip_on=False,
        zorder=2,
    )
    axes.plot(
        block["mean"],
        row,
        marker="o",
        markersize=DOT_SIZE,
        markerfacecolor=SURFACE if role == "api" else color,
        markeredgecolor=color if role == "api" else SURFACE,
        markeredgewidth=RING_WIDTH,
        linestyle="none",
        clip_on=False,
        zorder=3,
    )
    if role in ("model", "baseline"):
        # Only these two rows get numbers. The table carries the rest.
        fits_right = block["ci_high"] < 0.9
        axes.annotate(
            f"{block['mean']:.3f}",
            xy=(block["ci_high"] if fits_right else block["ci_low"], row),
            xytext=(7 if fits_right else -7, 0),
            textcoords="offset points",
            ha="left" if fits_right else "right",
            va="center",
            color=INK,
            fontsize=8.5,
            fontweight="bold",
        )


def _draw_panel(
    axes: Axes,
    results: Sequence[dict[str, Any]],
    metric: str,
    roles: Sequence[str],
    show_names: bool,
) -> None:
    for row, (result, role) in enumerate(zip(results, roles, strict=True)):
        _draw_system(axes, row, _scope(result)[metric], role)

    axes.set_title(
        _metric_label(metric, results[0]["k"]), loc="left", color=INK, fontsize=10, weight="bold"
    )
    axes.set_xlim(0, 1)
    axes.set_ylim(len(results) - 0.5, -0.5)
    axes.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0], ["0", "0.2", "0.4", "0.6", "0.8", "1.0"])
    axes.set_facecolor(SURFACE)
    axes.grid(axis="x", color=GRID, linewidth=HAIRLINE)
    axes.set_axisbelow(True)
    axes.tick_params(axis="both", length=0, labelsize=8.5, labelcolor=INK_MUTED)
    for side in ("top", "right", "left"):
        axes.spines[side].set_visible(False)
    axes.spines["bottom"].set_color(AXIS)
    axes.spines["bottom"].set_linewidth(HAIRLINE)

    if not show_names:
        axes.set_yticks([])
        return
    names = [
        result["retriever"] if result["open_weight"] else f"{result['retriever']} (API)"
        for result in results
    ]
    axes.set_yticks(range(len(results)), names)
    for label, role in zip(axes.get_yticklabels(), roles, strict=True):
        emphasised = role in ("model", "baseline")
        label.set_color(INK if emphasised else INK_SECONDARY)
        label.set_fontweight("bold" if emphasised else "normal")


def headline_figure(
    results: Sequence[dict[str, Any]],
    model: str | None,
    baseline: str | None,
    comparison: Sequence[Paired],
) -> Figure:
    """Draw MRR and R@1 per system with 95% intervals, the stamp and the verdict."""
    first = results[0]
    k = first["k"]
    # The first line judges every headline metric, so it always agrees with the report.
    summary = verdict_lines(model, baseline, comparison, k)[0]
    details = [
        _difference_text(paired, k) for paired in comparison if paired.metric in CHARTED_METRICS
    ]
    notice = textwrap.wrap(_notice(first), WRAP_WIDTH)
    finding = [line for text in (summary, *details) for line in textwrap.wrap(text, WRAP_WIDTH)]
    caption = f"Dots show means, lines show 95% intervals. Scored on {_scope_text(first)}."

    legend_top = 0.68 + TEXT_LINE * (len(notice) + len(finding))
    header = legend_top + 0.62
    plot = ROW_HEIGHT * len(results)
    footer = 0.72
    height = header + plot + footer
    figure = Figure(figsize=(CHART_WIDTH, height), facecolor=SURFACE)

    def place(top: float, text: str, **style: Any) -> None:
        figure.text(TEXT_LEFT, 1 - top / height, text, va="top", ha="left", **style)

    place(0.2, _title(first), color=INK, fontsize=14, fontweight="bold")
    cursor = 0.56
    warned = not is_benchmark(first)
    for line in notice:
        place(
            cursor,
            line,
            color=WARNING_INK if warned else INK_SECONDARY,
            fontsize=9,
            fontweight="bold" if warned else "normal",
        )
        cursor += TEXT_LINE
    cursor += 0.06
    for line in finding:
        place(cursor, line, color=INK, fontsize=9)
        cursor += TEXT_LINE

    panel_width = (CHART_WIDTH - LEFT_MARGIN - RIGHT_MARGIN - PANEL_GAP) / 2
    bottom = footer / height
    roles = [_role(result, model, baseline) for result in results]
    for index, metric in enumerate(CHARTED_METRICS):
        left = LEFT_MARGIN + index * (panel_width + PANEL_GAP)
        axes = figure.add_axes(
            (left / CHART_WIDTH, bottom, panel_width / CHART_WIDTH, plot / height)
        )
        _draw_panel(axes, results, metric, roles, show_names=index == 0)

    present = [role for role in ROLE_NAMES if role in roles]
    handles = [
        Line2D(
            [],
            [],
            color=ROLE_COLORS[role],
            linewidth=LINE_WIDTH,
            marker="o",
            markersize=DOT_SIZE,
            markerfacecolor=SURFACE if role == "api" else ROLE_COLORS[role],
            markeredgecolor=ROLE_COLORS[role] if role == "api" else SURFACE,
            markeredgewidth=RING_WIDTH,
            label=ROLE_NAMES[role],
        )
        for role in present
    ]
    figure.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(TEXT_LEFT, 1 - legend_top / height),
        borderaxespad=0,
        borderpad=0,
        ncols=len(handles),
        frameon=False,
        fontsize=8.5,
        labelcolor=INK_SECONDARY,
        handlelength=1.6,
        columnspacing=1.4,
    )
    figure.text(
        TEXT_LEFT, 0.18 / height, caption, va="bottom", ha="left", color=INK_MUTED, fontsize=8.5
    )
    return figure


def write_report(set_name: str, model: str | None = None, results_dir: Path = RESULTS) -> Path:
    """Write ``REPORT.md`` and the chart beside one set's results. Returns the report path.

    ``model`` names the trained system to judge. Without it, the report shows the
    scores and compares nothing.
    """
    set_dir = Path(results_dir) / set_name
    results = _ranked(load_results(set_dir))
    by_name = {result["retriever"]: result for result in results}
    if model is not None and model not in by_name:
        raise ValueError(f"no result for {model}; found {sorted(by_name)}")

    baseline = best_open_baseline(results, model)
    baseline_name = baseline["retriever"] if baseline else None
    comparison = compare(by_name[model], baseline) if model and baseline else []

    with matplotlib.rc_context(CHART_STYLE):
        figure = headline_figure(results, model, baseline_name, comparison)
        figure.savefig(set_dir / CHART_NAME, dpi=CHART_DPI, facecolor=SURFACE)

    path = set_dir / REPORT_NAME
    path.write_text(render_report(results, model, baseline_name, comparison), encoding="utf-8")
    return path
