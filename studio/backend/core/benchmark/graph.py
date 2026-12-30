# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Generate benchmark comparison charts using matplotlib."""

import io
import threading
from typing import Any, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np


_DARK_THEME: dict[str, Any] = {
    "figure.facecolor": "#181818",
    "axes.facecolor": "#212121",
    "axes.edgecolor": "#3a3a3a",
    "axes.labelcolor": "#b0b0b0",
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "text.color": "#e0e0e0",
    "xtick.color": "#888888",
    "ytick.color": "#888888",
    "grid.color": "#2e2e2e",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "axes.prop_cycle": "cycler('color', ['#22c55e', '#3b82f6', '#f59e0b', '#ef4444', '#a855f7', '#06b6d4', '#f97316', '#ec4899', '#14b8a6', '#8b5cf6'])",
}

_LIGHT_THEME: dict[str, Any] = {
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#ccc",
    "axes.labelcolor": "#333",
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "text.color": "#222",
    "xtick.color": "#555",
    "ytick.color": "#555",
    "grid.color": "#eee",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
    "axes.prop_cycle": "cycler('color', ['#16a34a', '#2563eb', '#d97706', '#dc2626', '#9333ea', '#0891b2', '#ea580c', '#db2777', '#0d9488', '#7c3aed'])",
}

_DARK_THEMES = {"dark", "unsloth-dark"}
_LIGHT_THEMES = {"light"}

# Color palettes for bars/lines (used when theme doesn't set prop_cycle)
_DARK_PALETTE = [
    "#22c55e",
    "#3b82f6",
    "#f59e0b",
    "#ef4444",
    "#a855f7",
    "#06b6d4",
    "#f97316",
    "#ec4899",
    "#14b8a6",
    "#8b5cf6",
]
_LIGHT_PALETTE = [
    "#16a34a",
    "#2563eb",
    "#d97706",
    "#dc2626",
    "#9333ea",
    "#0891b2",
    "#ea580c",
    "#db2777",
    "#0d9488",
    "#7c3aed",
]


def _get_palette(theme: str) -> list[str]:
    if theme in _LIGHT_THEMES:
        return _LIGHT_PALETTE
    return _DARK_PALETTE


def _resolve_palette(theme: str, n: int) -> list[str]:
    if theme in _DARK_THEMES or theme in _LIGHT_THEMES:
        palette = _get_palette(theme)
        return [palette[i % len(palette)] for i in range(n)]
    # Other styles (ggplot, bmh, seaborn): read the rcParams color cycle.
    prop_cycle = plt.rcParams.get("axes.prop_cycle")
    if hasattr(prop_cycle, "by_key"):
        colors = prop_cycle.by_key().get("color", _DARK_PALETTE)
    else:
        colors = _DARK_PALETTE
    return [colors[i % len(colors)] for i in range(n)]


def _base_name(model: str) -> str:
    """The last part of a Hub id or a host path, Windows separators included."""
    return model.replace("\\", "/").rstrip("/").split("/")[-1] or model


def _make_label(run: dict[str, Any]) -> str:
    task = run.get("task", "???")
    short_model = _base_name(run.get("model", "???"))
    if len(short_model) > 20:
        short_model = f"{short_model[:18]}…"
    created = run.get("created_at", "")
    date_str = created[:10] if created else ""
    return f"{task}\n{short_model}\n{date_str}"


def _raw_score(run: dict[str, Any], metric_name: str) -> Optional[float]:
    """The run's score as recorded, None without one; ``__accuracy__`` is its headline metric."""
    metrics = run.get("metrics", [])
    headline = metric_name == "__accuracy__"
    wanted = run.get("default_metric", "") if headline else metric_name
    if not wanted:
        return None
    for m in metrics:
        if m.get("name") == wanted:
            return m.get("score", 0.0)
    if headline:
        return None
    for m in metrics:
        # A bare "acc" finds "acc,none". A named filter matches only itself: gsm8k's strict-match
        # and flexible-extract are different scores.
        if wanted.lower() == m.get("name", "").split(",")[0].lower():
            return m.get("score", 0.0)
    return None


def _axis_scores(
    runs: list[dict[str, Any]], metric_name: str
) -> tuple[list[Optional[float]], bool]:
    """Scores to draw, and whether they are percentages: only when every one is a 0 to 1 ratio,
    as the on-screen chart decides it. Others, such as perplexity, keep their own units."""
    raw = [_raw_score(r, metric_name) for r in runs]
    percent = all(0.0 <= s <= 1.0 for s in raw if s is not None)
    return [s * 100.0 if percent and s is not None else s for s in raw], percent


def _score_text(score: float, percent: bool) -> str:
    return f"{score:.1f}%" if percent else f"{score:.4g}"


def _style_score_axis(ax: Any, percent: bool) -> None:
    ax.set_ylabel("Score (%)" if percent else "Score", fontsize = 10)
    if percent:
        ax.yaxis.set_major_formatter(mticker.PercentFormatter())


def _score_limits(scores: list[float], percent: bool) -> tuple[float, float]:
    top = max([*scores, 0.0]) * 1.15
    return min([*scores, 0.0]) * 1.15, max(top, 10) if percent else top or 1


def _metric_title(runs: list[dict[str, Any]], metric_name: str) -> str:
    """``__accuracy__`` is each run's headline metric: name it when the runs share one."""
    if metric_name != "__accuracy__":
        return metric_name
    names = {r.get("default_metric") or "" for r in runs}
    return names.pop() if len(names) == 1 and "" not in names else "Score"


def has_score(run: dict[str, Any], metric_name: str) -> bool:
    return _raw_score(run, metric_name) is not None


def _resolve_theme_context(theme: str):
    if theme in _DARK_THEMES:
        return [_DARK_THEME]
    if theme in _LIGHT_THEMES:
        return [_LIGHT_THEME]
    return [theme]


# pyplot's style is global to the process, so two themes can't be drawn at once.
_PYPLOT_LOCK = threading.Lock()


def _render_chart(
    fn, runs: list[dict[str, Any]], metric_name: str, width: float, height: float, theme: str
) -> bytes:
    ctx = _resolve_theme_context(theme)
    buf = io.BytesIO()
    with _PYPLOT_LOCK:
        with plt.style.context(ctx):
            fig, _ = fn(runs, metric_name, width, height, theme)
        fig.savefig(buf, format = "png", dpi = 150, bbox_inches = "tight")
        plt.close(fig)
    buf.seek(0)
    return buf.read()


def _bar_chart_inner(
    runs: list[dict[str, Any]], metric_name: str, width: float, height: float, theme: str
) -> tuple[Any, Any]:
    fig, ax = plt.subplots(figsize = (width, height))

    labels = [_make_label(r) for r in runs]
    scores, percent = _axis_scores(runs, metric_name)
    colors = _resolve_palette(theme, len(runs))

    x = np.arange(len(labels))
    bars = ax.bar(x, scores, color = colors, width = 0.6, edgecolor = "none", zorder = 3)

    for bar, score in zip(bars, scores):
        ax.annotate(
            _score_text(score, percent),
            (bar.get_x() + bar.get_width() / 2, max(score, 0)),
            textcoords = "offset points",
            xytext = (0, 3),
            ha = "center",
            va = "bottom",
            fontsize = 9,
            fontweight = "bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize = 8, ha = "center")
    _style_score_axis(ax, percent)
    title = _metric_title(runs, metric_name)
    ax.set_title(f"Benchmark Comparison: {title}", fontsize = 12, fontweight = "bold", pad = 12)
    ax.set_ylim(*_score_limits(scores, percent))
    fig.tight_layout()
    return fig, ax


def generate_bar_chart(
    runs: list[dict[str, Any]], metric_name: str, width: float, height: float, theme: str
) -> bytes:
    return _render_chart(_bar_chart_inner, runs, metric_name, width, height, theme)


def _line_chart_inner(
    runs: list[dict[str, Any]], metric_name: str, width: float, height: float, theme: str
) -> tuple[Any, Any]:
    fig, ax = plt.subplots(figsize = (width, height))

    labels = [_make_label(r) for r in runs]
    scores, percent = _axis_scores(runs, metric_name)
    colors = _resolve_palette(theme, len(runs))

    x = np.arange(len(labels))
    ax.plot(x, scores, marker = "o", color = colors[0], linewidth = 2, markersize = 8, zorder = 3)

    for i, score in enumerate(scores):
        ax.annotate(
            _score_text(score, percent),
            (x[i], score),
            textcoords = "offset points",
            xytext = (0, 10),
            ha = "center",
            fontsize = 9,
            fontweight = "bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize = 8, ha = "center")
    _style_score_axis(ax, percent)
    title = _metric_title(runs, metric_name)
    ax.set_title(f"Benchmark Trend: {title}", fontsize = 12, fontweight = "bold", pad = 12)
    ax.set_ylim(*_score_limits(scores, percent))
    fig.tight_layout()
    return fig, ax


def generate_line_chart(
    runs: list[dict[str, Any]], metric_name: str, width: float, height: float, theme: str
) -> bytes:
    return _render_chart(_line_chart_inner, runs, metric_name, width, height, theme)


def _short_model(model: str) -> str:
    short = _base_name(model)
    return short if len(short) <= 25 else f"{short[:23]}…"


def _legend_labels(models: list[str]) -> dict[str, str]:
    """Short legend text per full model string, kept distinct: two quants of one
    model share a truncated prefix, so colliding names show their tail instead."""
    labels = {m: _short_model(m) for m in models}
    taken = [labels[m] for m in models]
    for m in models:
        if taken.count(labels[m]) > 1:
            base = _base_name(m)
            labels[m] = base if len(base) <= 25 else f"…{base[-23:]}"
    return dict(zip(models, _numbered([labels[m] for m in models])))


def _numbered(labels: list[str]) -> list[str]:
    """The labels with a number on each repeat, never one another label already has."""
    out: list[str] = []
    for label in labels:
        name, n = label, 1
        while name in out or (n > 1 and name in labels):
            n += 1
            name = f"{label} ({n})"
        out.append(name)
    return out


def _series(
    runs: list[dict[str, Any]], metric_name: str
) -> tuple[list[str], list[tuple[str, list[float]]], bool]:
    """Tasks, each legend entry with its score per task (NaN without one), and whether they are percent.
    A model run again on the same task gets an entry of its own, so no run is dropped."""
    drawn, percent = _axis_scores(runs, metric_name)
    by_entry: dict[tuple[str, int], dict[str, Optional[float]]] = {}
    tasks: dict[str, None] = {}
    for r, score in zip(runs, drawn):
        task, model = r.get("task", "???"), str(r.get("model", "???"))
        tasks[task] = None
        nth = 1
        while task in by_entry.get((model, nth), {}):
            nth += 1
        by_entry.setdefault((model, nth), {})[task] = score
    legend = _legend_labels(list(dict.fromkeys(model for model, _ in by_entry)))
    names = _numbered(
        [legend[model] + (f" · run {nth}" if nth > 1 else "") for model, nth in by_entry]
    )
    series = [
        (name, [scores.get(task, np.nan) for task in tasks])
        for name, scores in zip(names, by_entry.values())
    ]
    return list(tasks), series, percent


def _grouped_bar_chart_inner(
    runs: list[dict[str, Any]], metric_name: str, width: float, height: float, theme: str
) -> tuple[Any, Any]:
    """Grouped bar: tasks on x-axis, models as grouped bars within each task."""
    fig, ax = plt.subplots(figsize = (width, height))

    tasks, series, percent = _series(runs, metric_name)
    colors = _resolve_palette(theme, len(series))

    n_tasks = len(tasks)
    n_series = len(series)
    bar_width = 0.8 / max(n_series, 1)
    x = np.arange(n_tasks)

    for j, (label, scores) in enumerate(series):
        offset = (j - n_series / 2 + 0.5) * bar_width
        ax.bar(
            x + offset,
            scores,
            width = bar_width,
            color = colors[j],
            label = label,
            edgecolor = "none",
            zorder = 3,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(tasks, fontsize = 8, ha = "center")
    _style_score_axis(ax, percent)
    ax.set_title("Benchmark Comparison: All Metrics", fontsize = 12, fontweight = "bold", pad = 12)
    # Beside the plot: a high score fills the corner a legend would sit in.
    ax.legend(fontsize = 7, loc = "upper left", bbox_to_anchor = (1.01, 1), framealpha = 0.8)
    fig.tight_layout()
    return fig, ax


def generate_grouped_bar_chart(
    runs: list[dict[str, Any]], metric_name: str, width: float, height: float, theme: str
) -> bytes:
    return _render_chart(_grouped_bar_chart_inner, runs, metric_name, width, height, theme)


def _radar_chart_inner(
    runs: list[dict[str, Any]], metric_name: str, width: float, height: float, theme: str
) -> tuple[Any, Any]:
    """Radar: tasks as axes, each model's run as its own ring."""
    tasks, series, percent = _series(runs, metric_name)

    if len(tasks) < 3:
        raise ValueError(
            f"Radar charts need at least 3 different tasks, but only {len(tasks)} found. "
            "Use a bar or grouped_bar chart for fewer tasks."
        )

    fig, ax = plt.subplots(figsize = (width, height), subplot_kw = {"polar": True})

    n = len(tasks)
    angles = np.linspace(0, 2 * np.pi, n, endpoint = False).tolist()
    angles += angles[:1]

    colors = _resolve_palette(theme, len(series))
    for i, (label, scores) in enumerate(series):
        scores = scores + scores[:1]
        color = colors[i % len(colors)]
        ax.plot(angles, scores, marker = "o", linewidth = 2, label = label, color = color)
        ax.fill(angles, scores, alpha = 0.1, color = color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(tasks, fontsize = 7)
    ax.set_title("Benchmark Radar Comparison", fontsize = 12, fontweight = "bold", pad = 20)
    if percent:
        ax.yaxis.set_major_formatter(mticker.PercentFormatter())
    ax.legend(fontsize = 7, loc = "upper right", bbox_to_anchor = (1.3, 1.1), framealpha = 0.8)
    fig.tight_layout()
    return fig, ax


def generate_radar_chart(
    runs: list[dict[str, Any]], metric_name: str, width: float, height: float, theme: str
) -> bytes:
    return _render_chart(_radar_chart_inner, runs, metric_name, width, height, theme)


_CHART_GENERATORS = {
    "bar": generate_bar_chart,
    "line": generate_line_chart,
    "grouped_bar": generate_grouped_bar_chart,
    "radar": generate_radar_chart,
}


def generate_chart(
    runs: list[dict[str, Any]],
    chart_type: str,
    metric: str,
    width: float,
    height: float,
    theme: str,
) -> bytes:
    """Generate a benchmark comparison chart.

    Args:
        runs: List of run summary dicts.
        chart_type: One of 'bar', 'line', 'grouped_bar', 'radar'.
        metric: Metric name to plot, or '__accuracy__' for each run's headline metric.
        width: Chart width in inches.
        height: Chart height in inches.
        theme: Theme name.

    Returns:
        PNG image bytes.
    """
    runs = [r for r in runs if has_score(r, metric)]
    generator = _CHART_GENERATORS.get(chart_type, generate_bar_chart)
    return generator(runs, metric, width, height, theme)
