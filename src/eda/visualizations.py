"""EDA visualization functions using Plotly and Matplotlib/Seaborn.

Plotly is used for interactive charts (suited for dashboards and notebooks).
Matplotlib/Seaborn is used for static publication-quality plots.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import numpy as np

import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ── Color Schemes ────────────────────────────────────────────────────────────

SENTIMENT_COLORS = {
    "positive": "#2ecc71",
    "neutral": "#95a5a6",
    "negative": "#e74c3c",
    0: "#e74c3c",  # negative
    1: "#95a5a6",  # neutral
    2: "#2ecc71",  # positive
}

LANGUAGE_COLORS = {
    "en": "#3498db",
    "hi": "#e67e22",
    "es": "#e74c3c",
    "fr": "#9b59b6",
    "ja": "#1abc9c",
    "hi-en": "#f39c12",
}

EMOTION_COLORS = {
    "anger": "#e74c3c",
    "disgust": "#8e44ad",
    "fear": "#2c3e50",
    "joy": "#f1c40f",
    "sadness": "#3498db",
    "surprise": "#e67e22",
}


# ── Label Distribution Charts ────────────────────────────────────────────────


def plot_label_distribution(
    df: pd.DataFrame,
    label_column: str,
    title: str = "Label Distribution",
    color_map: dict | None = None,
) -> go.Figure:
    """Bar chart of label distribution.

    Args:
        df: DataFrame with label column.
        label_column: Column name for labels.
        title: Chart title.
        color_map: Optional color mapping for labels.

    Returns:
        Plotly Figure.
    """
    counts = df[label_column].value_counts().reset_index()
    counts.columns = ["label", "count"]
    counts["percentage"] = (counts["count"] / counts["count"].sum() * 100).round(1)

    if color_map is None:
        color_map = SENTIMENT_COLORS

    fig = px.bar(
        counts,
        x="label",
        y="count",
        color="label",
        color_discrete_map=color_map,
        text="percentage",
        title=title,
    )
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig.update_layout(showlegend=False, xaxis_title="Label", yaxis_title="Count")
    return fig


def plot_label_distribution_by_language(
    df: pd.DataFrame,
    label_column: str,
    language_column: str = "language",
    title: str = "Label Distribution by Language",
) -> go.Figure:
    """Grouped bar chart of label distribution per language.

    Args:
        df: DataFrame with label and language columns.
        label_column: Column name for labels.
        language_column: Column name for language.
        title: Chart title.

    Returns:
        Plotly Figure.
    """
    cross = pd.crosstab(df[language_column], df[label_column], normalize="index") * 100

    fig = go.Figure()
    for label in cross.columns:
        color = SENTIMENT_COLORS.get(label, None)
        fig.add_trace(
            go.Bar(
                name=str(label),
                x=cross.index,
                y=cross[label],
                marker_color=color,
                text=cross[label].round(1),
                textposition="inside",
            )
        )

    fig.update_layout(
        barmode="stack",
        title=title,
        xaxis_title="Language",
        yaxis_title="Percentage (%)",
        legend_title="Label",
    )
    return fig


# ── Text Length Distributions ────────────────────────────────────────────────


def plot_text_length_distribution(
    df: pd.DataFrame,
    text_column: str,
    language_column: str | None = None,
    length_type: str = "chars",
    title: str | None = None,
) -> go.Figure:
    """Histogram of text lengths, optionally split by language.

    Args:
        df: DataFrame with text column.
        text_column: Column name for text.
        language_column: Optional column to facet by language.
        length_type: "chars" for character count, "words" for word count.
        title: Chart title.

    Returns:
        Plotly Figure.
    """
    df = df.copy()
    if length_type == "chars":
        df["_length"] = df[text_column].astype(str).str.len()
        x_label = "Character Count"
    else:
        df["_length"] = df[text_column].astype(str).str.split().str.len()
        x_label = "Word Count"

    if title is None:
        title = f"Text Length Distribution ({x_label})"

    if language_column:
        fig = px.histogram(
            df,
            x="_length",
            color=language_column,
            color_discrete_map=LANGUAGE_COLORS,
            nbins=50,
            title=title,
            barmode="overlay",
            opacity=0.7,
        )
    else:
        fig = px.histogram(df, x="_length", nbins=50, title=title)

    fig.update_layout(xaxis_title=x_label, yaxis_title="Count")
    return fig


def plot_text_length_boxplot(
    df: pd.DataFrame,
    text_column: str,
    language_column: str = "language",
    title: str = "Text Length by Language",
) -> go.Figure:
    """Box plot of text lengths per language.

    Args:
        df: DataFrame with text and language columns.
        text_column: Column name for text.
        language_column: Column name for language.
        title: Chart title.

    Returns:
        Plotly Figure.
    """
    df = df.copy()
    df["_word_count"] = df[text_column].astype(str).str.split().str.len()

    fig = px.box(
        df,
        x=language_column,
        y="_word_count",
        color=language_column,
        color_discrete_map=LANGUAGE_COLORS,
        title=title,
    )
    fig.update_layout(
        showlegend=False,
        xaxis_title="Language",
        yaxis_title="Word Count",
    )
    return fig


# ── Class Imbalance ──────────────────────────────────────────────────────────


def plot_imbalance_heatmap(
    df: pd.DataFrame,
    label_column: str,
    language_column: str = "language",
    title: str = "Sample Count: Language x Label",
) -> go.Figure:
    """Heatmap of sample counts per language and label.

    Args:
        df: DataFrame with label and language columns.
        label_column: Column name for labels.
        language_column: Column name for language.
        title: Chart title.

    Returns:
        Plotly Figure.
    """
    cross = pd.crosstab(df[language_column], df[label_column])

    fig = px.imshow(
        cross,
        text_auto=True,
        color_continuous_scale="Blues",
        title=title,
        labels={"x": "Label", "y": "Language", "color": "Count"},
    )
    fig.update_layout(xaxis_title="Label", yaxis_title="Language")
    return fig


# ── Dataset Comparison ───────────────────────────────────────────────────────


def plot_dataset_sizes(
    dataset_stats: dict[str, int],
    title: str = "Dataset Sizes (Sample Count)",
) -> go.Figure:
    """Horizontal bar chart comparing dataset sizes.

    Args:
        dataset_stats: Dict mapping dataset name to sample count.
        title: Chart title.

    Returns:
        Plotly Figure.
    """
    df = pd.DataFrame(
        list(dataset_stats.items()), columns=["dataset", "samples"]
    ).sort_values("samples")

    fig = px.bar(
        df,
        y="dataset",
        x="samples",
        orientation="h",
        title=title,
        text="samples",
    )
    fig.update_traces(texttemplate="%{text:,.0f}", textposition="outside")
    fig.update_layout(xaxis_title="Sample Count", yaxis_title="")
    return fig


# ── Quality Scorecard ────────────────────────────────────────────────────────


def plot_quality_scorecard(
    scores: pd.DataFrame,
    title: str = "Dataset Quality Scorecard",
) -> go.Figure:
    """Radar/spider chart of dataset quality dimensions.

    Args:
        scores: DataFrame with columns: name, completeness, label_consistency,
                text_quality, language_purity, duplicate_rate, overall_score.
        title: Chart title.

    Returns:
        Plotly Figure.
    """
    dimensions = ["completeness", "label_consistency", "text_quality", "language_purity"]

    fig = go.Figure()

    for _, row in scores.iterrows():
        values = [row[d] for d in dimensions]
        values.append(values[0])  # Close the polygon

        fig.add_trace(
            go.Scatterpolar(
                r=values,
                theta=dimensions + [dimensions[0]],
                fill="toself",
                name=row["name"],
                opacity=0.6,
            )
        )

    fig.update_layout(
        polar={"radialaxis": {"visible": True, "range": [0, 1]}},
        title=title,
        showlegend=True,
    )
    return fig


# ── Emoji Analysis ───────────────────────────────────────────────────────────


def plot_emoji_frequency(
    emoji_counts: list[tuple[str, int]],
    title: str = "Top Emojis",
) -> go.Figure:
    """Bar chart of most frequent emojis.

    Args:
        emoji_counts: List of (emoji, count) tuples.
        title: Chart title.

    Returns:
        Plotly Figure.
    """
    if not emoji_counts:
        fig = go.Figure()
        fig.update_layout(title=title, annotations=[
            {"text": "No emojis found", "xref": "paper", "yref": "paper",
             "showarrow": False, "font": {"size": 16}}
        ])
        return fig

    emojis, counts = zip(*emoji_counts)
    fig = px.bar(
        x=list(counts),
        y=list(emojis),
        orientation="h",
        title=title,
        labels={"x": "Count", "y": "Emoji"},
    )
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    return fig


# ── Language Purity ──────────────────────────────────────────────────────────


def plot_language_purity(
    purity_summary: pd.DataFrame,
    title: str = "Language Purity (Mismatch Rate %)",
) -> go.Figure:
    """Bar chart of language mismatch rates.

    Args:
        purity_summary: Output from analysis.language_purity_summary().
        title: Chart title.

    Returns:
        Plotly Figure.
    """
    fig = px.bar(
        purity_summary,
        x="expected",
        y="mismatch_rate",
        color="expected",
        color_discrete_map=LANGUAGE_COLORS,
        text="mismatch_rate",
        title=title,
    )
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig.update_layout(
        showlegend=False,
        xaxis_title="Expected Language",
        yaxis_title="Mismatch Rate (%)",
    )
    return fig


# ── Utility: Save All Figures ────────────────────────────────────────────────


def save_figures(
    figures: dict[str, go.Figure],
    output_dir: str | Path,
    formats: list[str] | None = None,
) -> None:
    """Save multiple figures to files.

    Args:
        figures: Dict mapping filename (without extension) to Plotly Figure.
        output_dir: Directory to save figures in.
        formats: List of formats, e.g. ["html", "png"]. Default is ["html"].
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if formats is None:
        formats = ["html"]

    for name, fig in figures.items():
        for fmt in formats:
            path = output_dir / f"{name}.{fmt}"
            if fmt == "html":
                fig.write_html(str(path))
            elif fmt in ("png", "jpg", "svg", "pdf"):
                fig.write_image(str(path))
