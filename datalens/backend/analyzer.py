"""
analyzer.py – Full EDA pipeline for DataLens.

Responsibilities:
  - Column type classification
  - Data cleaning summary
  - Descriptive statistics
  - Outlier detection (IQR)
  - Correlation analysis
  - Plotly chart generation (all returned as JSON-serialisable dicts)
  - AI insight generation via Anthropic Claude API
"""

import json
import os
from typing import Any

import httpx
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import plotly.graph_objects as go
from scipy import stats as scipy_stats


ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
CLAUDE_MODEL = "claude-sonnet-4-20250514"


class EDAAnalyzer:
    def __init__(self, df: pd.DataFrame, dataset_name: str = "Dataset"):
        self.df = df.copy()
        self.dataset_name = dataset_name
        self._col_types: dict[str, str] = {}

    # ------------------------------------------------------------------
    # Column classification
    # ------------------------------------------------------------------

    def classify_columns(self) -> dict[str, str]:
        """
        Classify each column as: numeric | categorical | datetime | text.
        Attempts to coerce object columns to datetime.
        """
        result: dict[str, str] = {}
        for col in self.df.columns:
            series = self.df[col]
            if pd.api.types.is_numeric_dtype(series):
                result[col] = "numeric"
            elif pd.api.types.is_datetime64_any_dtype(series):
                result[col] = "datetime"
            else:
                # Try datetime coercion
                try:
                    converted = pd.to_datetime(series, infer_datetime_format=True, errors="raise")
                    self.df[col] = converted
                    result[col] = "datetime"
                except Exception:
                    n_unique = series.nunique()
                    # Heuristic: if unique ratio < 50% and absolute uniques <= 100 → categorical
                    unique_ratio = n_unique / max(len(series), 1)
                    if n_unique <= 100 or unique_ratio < 0.5:
                        result[col] = "categorical"
                    else:
                        result[col] = "text"
        self._col_types = result
        return result

    # ------------------------------------------------------------------
    # Data cleaning summary
    # ------------------------------------------------------------------

    def cleaning_summary(self) -> dict[str, Any]:
        total_cells = self.df.shape[0] * self.df.shape[1]
        missing_per_col = self.df.isnull().sum()
        missing_pct_per_col = (missing_per_col / len(self.df) * 100).round(2)
        duplicates = int(self.df.duplicated().sum())

        return {
            "shape": {"rows": int(self.df.shape[0]), "columns": int(self.df.shape[1])},
            "total_cells": int(total_cells),
            "missing_cells": int(missing_per_col.sum()),
            "missing_pct": round(missing_per_col.sum() / total_cells * 100, 2),
            "duplicate_rows": duplicates,
            "missing_by_column": {
                col: {"count": int(cnt), "pct": float(missing_pct_per_col[col])}
                for col, cnt in missing_per_col.items()
                if cnt > 0
            },
        }

    # ------------------------------------------------------------------
    # Descriptive statistics
    # ------------------------------------------------------------------

    def descriptive_stats(self) -> dict[str, Any]:
        numeric_cols = [c for c, t in self._col_types.items() if t == "numeric"]
        if not numeric_cols:
            return {}

        result: dict[str, Any] = {}
        for col in numeric_cols:
            s = self.df[col].dropna()
            if s.empty:
                continue
            result[col] = {
                "count": int(s.count()),
                "mean": round(float(s.mean()), 4),
                "std": round(float(s.std()), 4),
                "min": round(float(s.min()), 4),
                "q25": round(float(s.quantile(0.25)), 4),
                "median": round(float(s.median()), 4),
                "q75": round(float(s.quantile(0.75)), 4),
                "max": round(float(s.max()), 4),
                "skewness": round(float(scipy_stats.skew(s)), 4),
                "kurtosis": round(float(scipy_stats.kurtosis(s)), 4),
            }
        return result

    # ------------------------------------------------------------------
    # Correlation analysis
    # ------------------------------------------------------------------

    def top_correlations(self, top_n: int = 5) -> list[dict[str, Any]]:
        numeric_cols = [c for c, t in self._col_types.items() if t == "numeric"]
        if len(numeric_cols) < 2:
            return []

        corr_matrix = self.df[numeric_cols].corr()
        pairs = []
        for i in range(len(numeric_cols)):
            for j in range(i + 1, len(numeric_cols)):
                c1, c2 = numeric_cols[i], numeric_cols[j]
                r = corr_matrix.loc[c1, c2]
                if not np.isnan(r):
                    pairs.append({"col1": c1, "col2": c2, "r": round(float(r), 4)})

        pairs.sort(key=lambda x: abs(x["r"]), reverse=True)
        return pairs[:top_n]

    # ------------------------------------------------------------------
    # Outlier detection
    # ------------------------------------------------------------------

    def detect_outliers(self) -> dict[str, Any]:
        numeric_cols = [c for c, t in self._col_types.items() if t == "numeric"]
        result: dict[str, Any] = {}
        for col in numeric_cols:
            s = self.df[col].dropna()
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            iqr = q3 - q1
            lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            outlier_count = int(((s < lower) | (s > upper)).sum())
            if outlier_count > 0:
                result[col] = {
                    "count": outlier_count,
                    "pct": round(outlier_count / len(s) * 100, 2),
                    "lower_bound": round(float(lower), 4),
                    "upper_bound": round(float(upper), 4),
                }
        return result

    # ------------------------------------------------------------------
    # Chart generation helpers
    # ------------------------------------------------------------------

    def _fig_to_dict(self, fig) -> dict:
        """Convert Plotly figure to JSON-serialisable dict."""
        return json.loads(fig.to_json())

    def _histograms(self) -> list[dict]:
        numeric_cols = [c for c, t in self._col_types.items() if t == "numeric"]
        charts = []
        for col in numeric_cols[:8]:  # cap at 8 to avoid overload
            s = self.df[col].dropna()
            if s.empty:
                continue
            fig = px.histogram(
                self.df, x=col, nbins=40,
                title=f"Distribution of {col}",
                color_discrete_sequence=["#6366f1"],
                marginal="box",
            )
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#e2e8f0",
            )
            charts.append({"type": "histogram", "title": f"Distribution of {col}", "figure": self._fig_to_dict(fig)})
        return charts

    def _bar_charts(self) -> list[dict]:
        cat_cols = [c for c, t in self._col_types.items() if t == "categorical"]
        charts = []
        for col in cat_cols[:5]:
            vc = self.df[col].value_counts().head(10).reset_index()
            vc.columns = [col, "count"]
            fig = px.bar(
                vc, x=col, y="count",
                title=f"Top Values – {col}",
                color_discrete_sequence=["#8b5cf6"],
            )
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#e2e8f0",
            )
            charts.append({"type": "bar", "title": f"Top Values – {col}", "figure": self._fig_to_dict(fig)})
        return charts

    def _pie_charts(self) -> list[dict]:
        """Pie charts for categorical columns with ≤ 10 unique values."""
        cat_cols = [c for c, t in self._col_types.items() if t == "categorical"]
        charts = []
        for col in cat_cols:
            if self.df[col].nunique() <= 10:
                vc = self.df[col].value_counts().reset_index()
                vc.columns = [col, "count"]
                fig = px.pie(
                    vc, names=col, values="count",
                    title=f"Distribution – {col}",
                    color_discrete_sequence=px.colors.sequential.Plasma,
                )
                fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    font_color="#e2e8f0",
                )
                charts.append({"type": "pie", "title": f"Distribution – {col}", "figure": self._fig_to_dict(fig)})
        return charts[:3]  # max 3 pie charts

    def _line_charts(self) -> list[dict]:
        """Line charts for datetime × numeric pairs."""
        dt_cols = [c for c, t in self._col_types.items() if t == "datetime"]
        num_cols = [c for c, t in self._col_types.items() if t == "numeric"]
        charts = []
        for dt_col in dt_cols[:2]:
            for num_col in num_cols[:3]:
                try:
                    agg = (
                        self.df[[dt_col, num_col]]
                        .dropna()
                        .set_index(dt_col)
                        .resample("ME")[num_col]
                        .mean()
                        .reset_index()
                    )
                    if len(agg) < 2:
                        continue
                    fig = px.line(
                        agg, x=dt_col, y=num_col,
                        title=f"{num_col} over Time",
                        color_discrete_sequence=["#06b6d4"],
                    )
                    fig.update_layout(
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)",
                        font_color="#e2e8f0",
                    )
                    charts.append({"type": "line", "title": f"{num_col} over Time", "figure": self._fig_to_dict(fig)})
                except Exception:
                    continue
        return charts

    def _correlation_heatmap(self) -> list[dict]:
        numeric_cols = [c for c, t in self._col_types.items() if t == "numeric"]
        if len(numeric_cols) < 3:
            return []
        corr = self.df[numeric_cols].corr().round(2)
        fig = go.Figure(
            data=go.Heatmap(
                z=corr.values.tolist(),
                x=list(corr.columns),
                y=list(corr.index),
                colorscale="RdBu",
                zmid=0,
                text=corr.values.round(2).tolist(),
                texttemplate="%{text}",
            )
        )
        fig.update_layout(
            title="Correlation Heatmap",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#e2e8f0",
        )
        return [{"type": "heatmap", "title": "Correlation Heatmap", "figure": self._fig_to_dict(fig)}]

    def _scatter_plots(self) -> list[dict]:
        """Scatter + regression for top 2 correlated numeric pairs."""
        top = self.top_correlations(top_n=2)
        charts = []
        for pair in top:
            c1, c2 = pair["col1"], pair["col2"]
            sub = self.df[[c1, c2]].dropna()
            if len(sub) < 5:
                continue
            fig = px.scatter(
                sub, x=c1, y=c2,
                trendline="ols",
                title=f"{c1} vs {c2} (r={pair['r']})",
                color_discrete_sequence=["#f59e0b"],
                opacity=0.6,
            )
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#e2e8f0",
            )
            charts.append({"type": "scatter", "title": f"{c1} vs {c2}", "figure": self._fig_to_dict(fig)})
        return charts

    def _box_plots(self) -> list[dict]:
        """Box plots: top numeric columns, grouped by primary categorical column."""
        num_cols = [c for c, t in self._col_types.items() if t == "numeric"]
        cat_cols = [c for c, t in self._col_types.items() if t == "categorical"]
        charts = []

        if cat_cols:
            # Pick categorical col with fewest unique values for readability
            cat_col = min(cat_cols, key=lambda c: self.df[c].nunique())
            for num_col in num_cols[:3]:
                fig = px.box(
                    self.df, x=cat_col, y=num_col,
                    title=f"{num_col} by {cat_col}",
                    color=cat_col,
                    color_discrete_sequence=px.colors.qualitative.Vivid,
                )
                fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font_color="#e2e8f0",
                    showlegend=False,
                )
                charts.append({"type": "box", "title": f"{num_col} by {cat_col}", "figure": self._fig_to_dict(fig)})
        else:
            for num_col in num_cols[:4]:
                fig = px.box(
                    self.df, y=num_col,
                    title=f"Box Plot – {num_col}",
                    color_discrete_sequence=["#10b981"],
                )
                fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font_color="#e2e8f0",
                )
                charts.append({"type": "box", "title": f"Box Plot – {num_col}", "figure": self._fig_to_dict(fig)})
        return charts

    def generate_charts(self) -> list[dict]:
        charts = []
        charts.extend(self._line_charts())
        charts.extend(self._histograms())
        charts.extend(self._bar_charts())
        charts.extend(self._pie_charts())
        charts.extend(self._correlation_heatmap())
        charts.extend(self._scatter_plots())
        charts.extend(self._box_plots())
        return charts

    # ------------------------------------------------------------------
    # AI Insights via Claude API
    # ------------------------------------------------------------------

    async def generate_insights(
        self,
        cleaning: dict,
        stats: dict,
        correlations: list,
        outliers: dict,
    ) -> dict[str, Any]:
        if not ANTHROPIC_API_KEY:
            return {
                "executive_summary": "AI insights unavailable – ANTHROPIC_API_KEY not set.",
                "insights": [],
                "recommendations": [],
            }

        # Build a concise stats snapshot for the prompt
        stats_snippet = ""
        for col, s in list(stats.items())[:6]:
            stats_snippet += f"  {col}: mean={s['mean']}, std={s['std']}, skew={s['skewness']}\n"

        corr_snippet = ", ".join(
            [f"{p['col1']}↔{p['col2']} (r={p['r']})" for p in correlations]
        ) or "none detected"

        outlier_snippet = ", ".join(
            [f"{c} ({v['count']} outliers, {v['pct']}%)" for c, v in outliers.items()]
        ) or "none detected"

        missing_snippet = (
            ", ".join([f"{c}: {v['pct']}%" for c, v in cleaning["missing_by_column"].items()])
            or "none"
        )

        user_prompt = (
            f"Dataset: {self.dataset_name}. "
            f"Shape: {cleaning['shape']['rows']} rows × {cleaning['shape']['columns']} columns.\n"
            f"Columns: {', '.join(self._col_types.keys())}.\n"
            f"Column types: {json.dumps(self._col_types)}.\n"
            f"Top correlations: {corr_snippet}.\n"
            f"Key statistics:\n{stats_snippet}"
            f"Missing values: {missing_snippet}.\n"
            f"Outliers detected in: {outlier_snippet}.\n"
            f"Duplicate rows: {cleaning['duplicate_rows']}.\n\n"
            "Generate:\n"
            "1. 5-7 specific data insights (with numbers where possible)\n"
            "2. 3 business recommendations based on the data\n"
            "3. A 2-sentence executive summary\n\n"
            "Respond ONLY with valid JSON in this exact shape:\n"
            '{"executive_summary": "...", "insights": ["...", ...], "recommendations": ["...", ...]}'
        )

        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": ANTHROPIC_API_KEY,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json={
                    "model": CLAUDE_MODEL,
                    "max_tokens": 1000,
                    "system": (
                        "You are a senior data analyst. Analyze the dataset summary and generate "
                        "actionable business insights. Return ONLY valid JSON, no markdown fences."
                    ),
                    "messages": [{"role": "user", "content": user_prompt}],
                },
            )

        if resp.status_code != 200:
            return {
                "executive_summary": f"AI API error: {resp.status_code}",
                "insights": [],
                "recommendations": [],
            }

        raw_text = resp.json()["content"][0]["text"]
        try:
            # Strip possible ```json fences
            clean = raw_text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
            return json.loads(clean)
        except json.JSONDecodeError:
            return {
                "executive_summary": raw_text,
                "insights": [],
                "recommendations": [],
            }

    # ------------------------------------------------------------------
    # Orchestrator
    # ------------------------------------------------------------------

    async def run_full_analysis(self) -> dict[str, Any]:
        """Run the complete EDA pipeline and return a single result dict."""
        self.classify_columns()

        cleaning = self.cleaning_summary()
        stats = self.descriptive_stats()
        correlations = self.top_correlations()
        outliers = self.detect_outliers()
        charts = self.generate_charts()
        insights = await self.generate_insights(cleaning, stats, correlations, outliers)

        return {
            "summary": cleaning,
            "column_types": self._col_types,
            "statistics": stats,
            "correlations": correlations,
            "outliers": outliers,
            "charts": charts,
            "insights": insights,
        }
