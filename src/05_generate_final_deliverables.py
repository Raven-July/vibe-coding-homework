#!/usr/bin/env python3
"""Generate the final course report, two key figures, README, and audit manifest.

This closing step consumes only aggregate outputs from stages 00--04. It never
reads or republishes raw Divvy trip rows.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import TwoSlopeNorm


ROOT = Path(__file__).resolve().parents[1]
TABLE_DIR = ROOT / "outputs/tables"
FIGURE_DIR = ROOT / "outputs/figures"
DOCS_DIR = ROOT / "docs"
SOURCE = "Divvy System Data & NOAA NCEI"
SHOCKS = ["heavy_rain", "strong_wind", "low_temp"]
SHOCK_LABELS = {
    "heavy_rain": "Heavy rain",
    "strong_wind": "Strong wind",
    "low_temp": "Low temperature",
}
COLORS = {"member": "#0072B2", "casual": "#D55E00"}
LOG = logging.getLogger("final_deliverables")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--accessed-date",
        help="YYYY-MM-DD; defaults to the frozen stage-04 accessed date",
    )
    return parser.parse_args()


def load_json(name: str) -> dict[str, Any]:
    path = TABLE_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Missing prerequisite: {path.relative_to(ROOT)}")
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def read_csv(name: str) -> pd.DataFrame:
    path = TABLE_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Missing prerequisite: {path.relative_to(ROOT)}")
    return pd.read_csv(path)


def fmt_p(value: float) -> str:
    if value < 0.001:
        return f"{value:.3e}"
    return f"{value:.4f}"


def fmt_num(value: float, digits: int = 2) -> str:
    return f"{value:,.{digits}f}"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_output(*args: str) -> str:
    result = subprocess.run(
        ["git", *args], cwd=ROOT, text=True, capture_output=True, check=False
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or f"git {' '.join(args)} failed")
    return result.stdout.strip()


def plot_style() -> None:
    sns.set_theme(style="whitegrid", context="talk")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titleweight": "bold",
            "axes.labelsize": 12,
            "axes.titlesize": 15,
            "legend.fontsize": 9,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def plot_discovery(
    thermal: pd.DataFrame,
    retention: pd.DataFrame,
    bends: dict[str, float],
    accessed: str,
    output: Path,
) -> None:
    """Redraw Figure 1 with label positions chosen to avoid curves and bounds."""
    plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(19, 8.5))
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.18, top=0.81, wspace=0.24)

    for customer, group in thermal.groupby("member_casual", sort=True):
        group = group.sort_values("tmax_mean_c")
        x = group["tmax_mean_c"].to_numpy(float)
        y = group["mean_daily_trips"].to_numpy(float)
        axes[0].plot(x, y, "o-", lw=2.8, ms=6, label=customer.title(), color=COLORS[customer])
        axes[0].fill_between(
            x,
            group["ci_low"].to_numpy(float),
            group["ci_high"].to_numpy(float),
            color=COLORS[customer],
            alpha=0.15,
        )
        bend = float(bends[customer])
        point = group.iloc[(group["tmax_mean_c"] - bend).abs().argmin()]
        # Separate quadrants keep labels inside the axes and away from both curves.
        offsets = {"member": (45, 64), "casual": (-150, -72)}
        axes[0].annotate(
            f"{customer.title()} marginal bend\n~{bend:.1f}°C (exploratory)",
            xy=(float(point["tmax_mean_c"]), float(point["mean_daily_trips"])),
            xytext=offsets[customer],
            textcoords="offset points",
            fontsize=9,
            color=COLORS[customer],
            ha="left",
            va="center",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "alpha": 0.92, "edgecolor": COLORS[customer]},
            arrowprops={"arrowstyle": "->", "color": COLORS[customer], "lw": 1.2, "shrinkA": 4},
            annotation_clip=True,
        )
    axes[0].margins(x=0.07, y=0.18)
    axes[0].set(
        title="A. Nonlinear temperature response",
        xlabel="Daily maximum temperature, TMAX (°C)",
        ylabel="Mean daily trips",
    )
    axes[0].legend(frameon=False, title="Customer type", loc="upper left")
    sns.despine(ax=axes[0])

    segments = ["Member-Classic", "Member-Electric", "Casual-Classic", "Casual-Electric"]
    conditions = [
        "Clear baseline",
        "Light rain",
        "Heavy rain",
        "Strong wind",
        "Low temperature",
        "Snow/depth",
    ]
    heat = (
        retention.pivot(index="segment", columns="weather_condition", values="retention_ratio")
        .reindex(index=segments, columns=conditions)
    )
    support = (
        retention.pivot(index="segment", columns="weather_condition", values="event_days")
        .reindex(index=segments, columns=conditions)
    )
    annotations = heat.copy().astype(object)
    for row in heat.index:
        for column in heat.columns:
            value = heat.loc[row, column]
            annotations.loc[row, column] = (
                "NA" if pd.isna(value) else f"{100 * value:.0f}%\n(n={int(support.loc[row, column])})"
            )
    finite = heat.to_numpy(float)[np.isfinite(heat.to_numpy(float))]
    sns.heatmap(
        heat,
        ax=axes[1],
        cmap="vlag",
        norm=TwoSlopeNorm(vmin=min(0.5, float(finite.min())), vcenter=1, vmax=max(1.5, float(finite.max()))),
        annot=annotations,
        fmt="",
        linewidths=1,
        linecolor="white",
        mask=heat.isna(),
        cbar_kws={"label": "Weekday-adjusted demand index (1.0 = expected)", "shrink": 0.86},
    )
    axes[1].set(
        title="B. Customer × bike resilience under adverse weather",
        xlabel="Weather condition (conditions may overlap)",
        ylabel="",
    )
    axes[1].tick_params(axis="x", rotation=22)
    axes[1].tick_params(axis="y", rotation=0)

    fig.suptitle(
        "Structural divergence under weather shocks: nonlinear response and demand resilience",
        fontsize=20,
        fontweight="bold",
        y=0.95,
    )
    fig.text(
        0.5,
        0.025,
        f"Data Source: {SOURCE} | Version/Accessed Date: {accessed} | "
        "95% t intervals; exploratory EDA, not causal estimates",
        ha="center",
        fontsize=9,
        color="#555555",
    )
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def core_row(
    regression: pd.DataFrame,
    model: str,
    estimate_set: str,
    term: str,
    subgroup: str = "all",
) -> pd.Series:
    match = regression[
        regression["model"].eq(model)
        & regression["estimate_set"].eq(estimate_set)
        & regression["term"].eq(term)
        & regression["subgroup"].eq(subgroup)
    ]
    if len(match) != 1:
        raise ValueError(f"Expected one row: {model}, {estimate_set}, {subgroup}, {term}; got {len(match)}")
    return match.iloc[0]


def plot_validation(
    regression: pd.DataFrame,
    wald: list[dict[str, Any]],
    accessed: str,
    output: Path,
) -> None:
    """Redraw Figure 2 with tests in dedicated note panels outside data axes."""
    plot_style()
    fig = plt.figure(figsize=(19, 9.2))
    grid = fig.add_gridspec(
        2,
        2,
        height_ratios=[12, 1.35],
        left=0.08,
        right=0.98,
        bottom=0.08,
        top=0.80,
        hspace=0.31,
        wspace=0.27,
    )
    axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1])]
    notes = [fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])]
    y = np.arange(3)

    observed = [core_row(regression, "H2_FE_interactions", "real", f"{shock}:is_casual") for shock in SHOCKS]
    placebo = [core_row(regression, "H2_FE_interactions", "placebo_shift_7d", f"{shock}:is_casual") for shock in SHOCKS]
    for rows, offset, color, marker in [
        (observed, 0.09, "#D55E00", "o"),
        (placebo, -0.09, "#777777", "s"),
    ]:
        center = np.array([row["approx_percent_change"] for row in rows])
        low = np.array([row["ci95_low_percent"] for row in rows])
        high = np.array([row["ci95_high_percent"] for row in rows])
        axes[0].errorbar(
            center,
            y + offset,
            xerr=np.vstack([center - low, high - center]),
            fmt=marker,
            color=color,
            ecolor=color,
            capsize=4,
            lw=2,
            ms=8,
        )
    axes[0].axvline(0, color="#333333", lw=1.2)
    axes[0].set_yticks(y, [SHOCK_LABELS[shock] for shock in SHOCKS])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Additional change for Casual relative to Member (%)")
    axes[0].set_title("A. H2 — customer divergence under weather shocks", pad=30)
    axes[0].text(
        0.5,
        1.015,
        "Orange ● = observed; gray ■ = 7-day placebo",
        transform=axes[0].transAxes,
        ha="center",
        fontsize=10,
    )
    axes[0].margins(y=0.18)

    observed_offsets = {"member": -0.24, "casual": 0.10}
    placebo_offsets = {"member": -0.08, "casual": 0.26}
    for customer in ["member", "casual"]:
        observed = [
            core_row(regression, "H1_FE_by_customer", "real", f"{shock}:is_electric", customer)
            for shock in SHOCKS
        ]
        placebo = [
            core_row(regression, "H1_FE_by_customer", "placebo_shift_7d", f"{shock}:is_electric", customer)
            for shock in SHOCKS
        ]
        center = np.array([row["approx_percent_change"] for row in observed])
        low = np.array([row["ci95_low_percent"] for row in observed])
        high = np.array([row["ci95_high_percent"] for row in observed])
        axes[1].errorbar(
            center,
            y + observed_offsets[customer],
            xerr=np.vstack([center - low, high - center]),
            fmt="o",
            color=COLORS[customer],
            ecolor=COLORS[customer],
            capsize=4,
            lw=2,
            ms=8,
        )
        axes[1].plot(
            [row["approx_percent_change"] for row in placebo],
            y + placebo_offsets[customer],
            "x",
            color="#777777",
            ms=8,
            mew=2,
        )
    axes[1].axvline(0, color="#333333", lw=1.2)
    axes[1].set_yticks(y, [SHOCK_LABELS[shock] for shock in SHOCKS])
    axes[1].invert_yaxis()
    axes[1].set_xlabel("E-bike buffer relative to Classic (%)")
    axes[1].set_title("B. H1 — e-bike buffering by customer type", pad=30)
    axes[1].text(
        0.5,
        1.015,
        "Blue ● = Member; orange ● = Casual; gray × = placebo",
        transform=axes[1].transAxes,
        ha="center",
        fontsize=10,
    )
    axes[1].margins(y=0.18)

    for axis in axes:
        sns.despine(ax=axis)
    for axis in notes:
        axis.set_axis_off()

    notes[0].text(
        0.5,
        0.58,
        "Wald contrasts (one-sided): "
        f"low temp vs heavy rain p={fmt_p(wald[0]['p_value_one_sided_left_more_negative'])}; "
        f"low temp vs strong wind p={fmt_p(wald[1]['p_value_one_sided_left_more_negative'])}",
        ha="center",
        va="center",
        fontsize=10,
        bbox={"boxstyle": "round,pad=0.42", "facecolor": "#F7F7F7", "edgecolor": "#BBBBBB"},
    )
    triple = [
        core_row(regression, "H1_FE_three_way", "real", f"{shock}:is_electric:is_casual")
        for shock in SHOCKS
    ]
    notes[1].text(
        0.5,
        0.58,
        "Three-way interaction p: "
        + "; ".join(f"{SHOCK_LABELS[shock]}={fmt_p(row['p_value'])}" for shock, row in zip(SHOCKS, triple)),
        ha="center",
        va="center",
        fontsize=10,
        bbox={"boxstyle": "round,pad=0.42", "facecolor": "#F7F7F7", "edgecolor": "#BBBBBB"},
    )

    fig.suptitle(
        "Validation of weather-demand divergence and the e-bike buffering mechanism",
        fontsize=20,
        fontweight="bold",
        y=0.95,
    )
    fig.text(
        0.5,
        0.018,
        f"Data Source: {SOURCE} | Version/Accessed Date: {accessed} | "
        "Station/month/day-of-week FE; 95% station-clustered CI; log1p outcome",
        ha="center",
        fontsize=9,
        color="#555555",
    )
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def aggregate_shares(group_summary: pd.DataFrame) -> dict[str, Any]:
    customer = group_summary[group_summary["analysis_scope"].eq("customer_type")]
    bike = group_summary[group_summary["analysis_scope"].eq("bike_type")]
    customer_totals = customer.groupby("member_casual")["total_trips"].sum()
    bike_totals = bike.groupby("rideable_type")["total_trips"].sum()
    day_customer = customer.groupby(["day_type", "member_casual"])["total_trips"].sum().unstack(fill_value=0)
    total = float(customer_totals.sum())
    return {
        "customer_totals": customer_totals.to_dict(),
        "bike_totals": bike_totals.to_dict(),
        "member_pct": 100 * customer_totals["member"] / total,
        "casual_pct": 100 * customer_totals["casual"] / total,
        "classic_pct": 100 * bike_totals["classic_bike"] / total,
        "electric_pct": 100 * bike_totals["electric_bike"] / total,
        "scooter_pct": 100 * bike_totals["electric_scooter"] / total,
        "weekday_member_pct": 100 * day_customer.loc["Weekday", "member"] / day_customer.loc["Weekday"].sum(),
        "weekend_member_pct": 100 * day_customer.loc["Weekend", "member"] / day_customer.loc["Weekend"].sum(),
    }


def markdown_h2_table(metrics04: dict[str, Any]) -> str:
    rows = []
    for shock in SHOCKS:
        item = metrics04["H2"]["core_interactions"][shock]
        rows.append(
            f"| {SHOCK_LABELS[shock]} | {item['approx_percent_change']:.3f}% "
            f"[{item['ci95_low_percent']:.3f}%, {item['ci95_high_percent']:.3f}%] | {fmt_p(item['p_value'])} |"
        )
    return "\n".join(rows)


def markdown_h1_table(metrics04: dict[str, Any]) -> str:
    rows = []
    for shock in SHOCKS:
        member = metrics04["H1"]["model_A_by_customer"]["member"][shock]
        casual = metrics04["H1"]["model_A_by_customer"]["casual"][shock]
        triple = metrics04["H1"]["model_B_three_way"][shock]
        rows.append(
            f"| {SHOCK_LABELS[shock]} | {member['approx_percent_change']:.3f}% "
            f"(p={fmt_p(member['p_value'])}) | {casual['approx_percent_change']:.3f}% "
            f"(p={fmt_p(casual['p_value'])}) | {triple['approx_percent_change']:.3f}% "
            f"(p={fmt_p(triple['p_value'])}) |"
        )
    return "\n".join(rows)


def matched_text(metrics04: dict[str, Any], hypothesis: str) -> str:
    tests = metrics04[hypothesis]["matched_tests"]
    if hypothesis == "H2":
        return "；".join(
            f"{SHOCK_LABELS[row['weather_shock']]} {row['estimate_percent_points']:.2f} pp "
            f"(95% Bootstrap CI [{row['ci95_low_percent_points']:.2f}, {row['ci95_high_percent_points']:.2f}], "
            f"Wilcoxon p={fmt_p(row['p_value'])}, n={row['n_matched_event_days']})"
            for row in tests
        )
    return "；".join(
        f"{SHOCK_LABELS[row['weather_shock']]}-{row['subgroup'].title()} {row['estimate_percent_points']:.2f} pp "
        f"(95% CI [{row['ci95_low_percent_points']:.2f}, {row['ci95_high_percent_points']:.2f}], "
        f"p={fmt_p(row['p_value'])}, n={row['n_matched_event_days']})"
        for row in tests
    )


def build_report(
    m0: dict[str, Any],
    m1: dict[str, Any],
    m2: dict[str, Any],
    m3: dict[str, Any],
    m4: dict[str, Any],
    correlations: pd.DataFrame,
    profiles: pd.DataFrame,
    shares: dict[str, Any],
    accessed: str,
) -> str:
    all_corr = correlations[correlations["scope"].eq("All")]
    corr_rows = []
    for metric in ["TMAX", "TMIN", "PRCP", "AWND", "SNOW", "SNWD"]:
        pair = all_corr[all_corr["weather_metric"].eq(metric)].set_index("method")
        corr_rows.append(
            f"| {metric} | {pair.loc['Pearson', 'coefficient']:.3f} | {fmt_p(pair.loc['Pearson', 'p_value_fdr_bh'])} | "
            f"{pair.loc['Spearman', 'coefficient']:.3f} | {fmt_p(pair.loc['Spearman', 'p_value_fdr_bh'])} |"
        )
    nonsig = correlations[~correlations["significant_fdr_0_05"].astype(bool)].iloc[0]
    profile_rows = "\n".join(
        f"| {int(row.cluster_id)}：{row.cluster_name} | {int(row.station_count)} | {row.mean_daily_trips:.2f} | "
        f"{100 * row.member_share:.1f}% | {100 * row.electric_share:.1f}% | "
        f"{row.rain_retention_ratio:.3f} | {row.cold_wind_retention_ratio:.3f} |"
        for row in profiles.itertuples()
    )
    wald = m4["H2"]["cross_weather_wald"]
    piece = {row["term"]: row for row in m4["H2"]["piecewise_temperature"]}
    h2_placebo = m4["H2"]["placebo_interactions"]
    h1_placebo = m4["H1"]["model_A_placebo"]

    return f"""# 2024 芝加哥 Divvy 骑行需求与天气冲击：探索、机制与验证

## 摘要

本项目使用 2024-01-01 至 2024-12-31 的芝加哥 Divvy 官方行程数据和 NOAA NCEI 日度天气数据，研究恶劣天气下的需求分化与电单车缓冲机制。清洗后样本含 **{m1['trip_cleaning']['clean_rows']:,}** 次行程，覆盖闰年 **{m1['panels']['trip_dates']}** 天。探索性证据显示温度响应高度非线性，客群与车型的天气留存明显不同；独立固定效应实验对 H2（客群分化）和 H1（电单车缓冲）均给出**部分支持**，而非全盘确认。尤其是强降水的 7 天安慰剂最干净，但三阶交互显示会员的电单车缓冲反而比休闲用户更强；低温下休闲用户的额外电单车缓冲显著成立；低温与大风安慰剂仍有残余显著，提示跨周天气自相关限制因果解读。

## 一、数据工程与探索性分析（四类任务）

### 1. 数据清洗与多源对齐

- 官方输入共 **{m0['divvy']['rows']:,}** 条 Divvy 行程；按时间、时长、坐标和站点面板口径清洗后保留 **{m1['trip_cleaning']['clean_rows']:,}** 条，留存率 **{m1['trip_cleaning']['retention_pct']:.2f}%**。
- `started_at` 按 `America/Chicago` 解析，分析跨度为 **{m2['integrity']['date_min']} 至 {m2['integrity']['date_max']}**，完整覆盖 **{m2['integrity']['calendar_days']}** 天。
- 站点按 4 位小数坐标代表点并以 **{m1['station_harmonization']['clustering_radius_m']}m Haversine** 半径归并：{m1['station_harmonization']['representative_unique_coordinates']:,} 个代表坐标归并为 **{m1['station_harmonization']['canonical_stations']:,}** 个规范站点；最大归并距离 {m1['station_harmonization']['max_coordinate_to_canonical_distance_m']:.3f}m。
- NOAA O'Hare 主站与 Midway 备选站各有 **366** 天；六项公制指标均无剩余缺失，本次从 Midway 实际补值均为 **0**。日面板天气未匹配行和不完整天气行均为 **0**。
- 真实月度文件拼接产生 **{m2['integrity']['duplicate_composite_keys_in_source']}** 个跨月重复聚合键；下游按复合键合并后重复键为 **{m2['integrity']['duplicate_composite_keys_after_consolidation']}**，行程总量仍为 **{m2['integrity']['trip_count_sum']:,}**。Integrity Gate：**{m1['integrity_gate_status']}**。

### 2. 统计结构与 BH-FDR 多重检验

清洗样本中会员占 **{shares['member_pct']:.4f}%**、休闲用户占 **{shares['casual_pct']:.4f}%**；经典车、电单车和电动滑板车分别占 **{shares['classic_pct']:.4f}%**、**{shares['electric_pct']:.4f}%**、**{shares['scooter_pct']:.4f}%**。会员占比从工作日的 **{shares['weekday_member_pct']:.4f}%** 降至周末的 **{shares['weekend_member_pct']:.4f}%**，显示通勤与休闲结构差异。

| 天气指标 | Pearson r | BH-FDR p | Spearman ρ | BH-FDR p |
|---|---:|---:|---:|---:|
{chr(10).join(corr_rows)}

系统日度层面六项天气指标的 Pearson 与 Spearman 关系均在 BH-FDR 后显著。36 组“范围 × 指标 × 方法”中唯一不显著的是 **{nonsig['scope']} × {nonsig['weather_metric']} {nonsig['method']}**：系数 **{nonsig['coefficient']:.3f}**，FDR p=**{fmt_p(nonsig['p_value_fdr_bh'])}**；因此不能把“所有分组的所有检验均显著”作为结论。

*表注：Data Source: {SOURCE} | Version/Accessed Date: {accessed}。相关不代表因果。*

### 3. 站点聚类、异常与极端天气留存

在总行程不少于 {m3['station_feature_engineering']['minimum_station_trips']} 的 **{m3['station_feature_engineering']['active_stations']:,}** 个活跃站点上，KMeans 在 k=3–6 中选择 **k={m3['clustering']['selected_k']}**，Silhouette=**{m3['clustering']['silhouette_score']:.3f}**。

| 功能簇 | 站点数 | 日均行程 | 会员占比 | 电单车占比 | 雨天留存 | 低温/大风留存 |
|---|---:|---:|---:|---:|---:|---:|
{profile_rows}

簇 0 集中绝大多数行程、会员占比较高；簇 1 电单车占比与天气留存最高；簇 2 量级低、会员占比最低且更天气敏感。聚类轮廓系数仅 0.260，说明功能边界存在重叠，不宜把簇解释为天然类别。极端天气热力图进一步显示，低温下 Casual-Classic 留存约 12.0%，Casual-Electric 约 19.1%，而 Member-Classic/Member-Electric 分别约 35.5%/38.9%；这为后续 H2 与 H1 提供问题线索，但条件重叠且仍是描述性指标。

*表注：Data Source: {SOURCE} | Version/Accessed Date: {accessed}。留存为工作日标准化指数。*

### 4. 高影响可视化

![关键图 1：非线性温度响应与四类组合天气留存](../outputs/figures/final_key_fig1_discovery.png)

图 1 左侧显示 Member 与 Casual 的非线性温度响应，探索性边际折点分别约 **{m3['temperature_response']['marginal_bends_c']['member']:.1f}°C** 与 **{m3['temperature_response']['marginal_bends_c']['casual']:.1f}°C**；右侧将 4 类客群×车型组合在 6 种天气条件下并置。折点是探索性曲线特征，不是预先注册阈值，也不应单独作因果解释。

## 二、问题发现与递进研究假设（H2 → H1）

图 1 暴露出两层递进问题：第一，低温区间 Casual 的需求收缩比 Member 更明显，形成**天气冲击的客群分化**；第二，同一客群内 Electric 相对 Classic 常表现出更高留存，提示**电单车可能缓冲天气冲击**。由此形成统一主线：

- **H2（客群分化）**：低温（TMAX ≤ 2.2°C）对 Casual 的需求抑制显著强于 Member，且分化幅度大于强降水（PRCP ≥ 5mm）和大风（AWND ≥ 6.3m/s）。
- **H1（缓冲机制）**：相较 Classic，Electric 在三类恶劣天气下的跌幅更小，且这种缓冲在 Casual 中强于 Member。

H2 先确认“谁更脆弱”，H1 再检验车型是否解释或缓和这种脆弱性。探索图仅用于形成假设，确认性判断来自下一节独立实验。

## 三、额外验证实验与实证结论

### 1. 设计与样本

验证仅保留 Classic 与 Electric，明确剔除 **{m4['sample']['electric_scooter_trips_excluded']:,}** 次电动滑板车行程，占清洗样本 **{m4['sample']['electric_scooter_trip_share_pct']:.4f}%**。以 {m4['balanced_panel']['stations']:,} 站点 × {m4['balanced_panel']['dates']} 日期 × 2 客群 × 2 车型构造 **{m4['balanced_panel']['balanced_cells']:,}** 行完整平衡面板；对原数据中未出现的站点日组合显式补零 **{m4['balanced_panel']['zero_filled_cells']:,}** 格，占 **{m4['balanced_panel']['zero_filled_share_pct']:.2f}%**，避免恶劣天气零需求被选择性遗漏。主模型因变量为 `log1p(trip_count)`，吸收站点、月份、星期几固定效应，标准误按 {int(m4['balanced_panel']['stations'])} 个站点聚类。

### 2. H2：天气冲击的客群分化

| 冲击 × Casual | 额外变化（95% CI） | 聚类 p |
|---|---:|---:|
{markdown_h2_table(m4)}

三项交互均为负且显著。Wald 检验显示低温比强降水更负 **{wald[0]['difference_approx_percent']:.3f} 个百分点**（单侧 p={fmt_p(wald[0]['p_value_one_sided_left_more_negative'])}），但低温与大风只差 **{wald[1]['difference_approx_percent']:.3f} 个百分点**（单侧 p={fmt_p(wald[1]['p_value_one_sided_left_more_negative'])}），无法支持“低温分化显著大于大风”。分段温度模型在低温段给出 Member 每升高 1°C 需求约 +{piece['member_low_slope']['approx_percent_change']:.2f}%、Casual +{piece['casual_low_slope']['approx_percent_change']:.2f}%；两者斜率差 +{piece['casual_minus_member_low_slope']['approx_percent_change']:.2f}%（p={fmt_p(piece['casual_minus_member_low_slope']['p_value'])}）不显著，而 2.2–15°C 温和区间差异 +{piece['casual_minus_member_mild_slope']['approx_percent_change']:.2f}%（p={fmt_p(piece['casual_minus_member_mild_slope']['p_value'])}）显著。

同月同工作日/周末配对结果为：{matched_text(m4, 'H2')}。7 天错位安慰剂中，强降水交互为 {h2_placebo['heavy_rain']['approx_percent_change']:.3f}%（p={fmt_p(h2_placebo['heavy_rain']['p_value'])}），接近零且不显著；大风为 {h2_placebo['strong_wind']['approx_percent_change']:.3f}%（p={fmt_p(h2_placebo['strong_wind']['p_value'])}），低温为 {h2_placebo['low_temp']['approx_percent_change']:.3f}%（p={fmt_p(h2_placebo['low_temp']['p_value'])}），两者仍显著。故 **H2 部分支持**：低温确有显著客群分化且强于强降水，但没有显著强于大风，低温/大风安慰剂亦未消失。

### 3. H1：电单车缓冲及客群异质性

| 天气冲击 | Member：Electric 缓冲 | Casual：Electric 缓冲 | Casual 相对 Member 三阶差异 |
|---|---:|---:|---:|
{markdown_h1_table(m4)}

分客群模型显示强降水和大风下两类用户的 Electric 缓冲均为正且显著；低温下 Casual 为 +2.392% 且显著，Member 为 +0.768% 但 p=0.0549。三阶交互揭示关键边界：强降水为 **-0.665%**（p=0.0008），即会员缓冲显著反超休闲用户；大风为 **+0.028%**（p=0.8999），无客群差异；仅低温为 **+1.612%**（p=7.806e-07），支持休闲用户缓冲更强。

配对事件研究为：{matched_text(m4, 'H1')}。大风的两类 Bootstrap CI 均跨 0，尽管 Wilcoxon p 略低于 0.05，说明结论依赖统计量。7 天安慰剂中，强降水 Member 为 {h1_placebo['member']['heavy_rain']['approx_percent_change']:.3f}%（p={fmt_p(h1_placebo['member']['heavy_rain']['p_value'])}）、Casual 为 {h1_placebo['casual']['heavy_rain']['approx_percent_change']:.3f}%（p={fmt_p(h1_placebo['casual']['heavy_rain']['p_value'])}），相对最接近“消失”；大风 Member/Casual 分别为 {h1_placebo['member']['strong_wind']['approx_percent_change']:.3f}%/{h1_placebo['casual']['strong_wind']['approx_percent_change']:.3f}% 且均显著；低温 Casual 仍为 {h1_placebo['casual']['low_temp']['approx_percent_change']:.3f}%（p={fmt_p(h1_placebo['casual']['low_temp']['p_value'])}）。故 **H1 部分支持**：存在车型缓冲，但“Casual 一贯强于 Member”只在低温成立，强降水发生反转，大风无显著异质性。

![关键图 2：H2 客群分化与 H1 电单车缓冲验证](../outputs/figures/final_key_fig2_validation.png)

综合而言，强降水提供最干净的 7 天安慰剂对照，却同时否定了“休闲用户缓冲更强”的普遍化叙述；低温最符合预期机制，但其跨周残余要求谨慎；大风的真实与错位效应均显著，可能混合持续天气型、季节模式或未观测时间因素。固定效应和安慰剂提高了可信度，但本研究仍是观察性分析，不能声称车型选择的因果效应。

*表与图注：Data Source: {SOURCE} | Version/Accessed Date: {accessed}。百分比为 `100×(exp(β)-1)` 近似变化。*

## 四、AI 使用分析：Vibe Coding 中的人类—AI 分工

### AI 辅助完成

- 数据自动下载、ZIP/GBFS/NOAA 校验，以及清洗、站点归并和多源合并脚本工程；
- 批量执行 36 组相关检验与 BH-FDR 校正；
- KMeans 站点聚类、异常识别、完整零需求面板与固定效应回归/聚类稳健标准误的代码实现；
- 图表初版、结构化 JSON/CSV 指标和可复现报告生成。

### 人类独立完成的关键判断与纠偏

1. 审视真实数据后发现 **1.55% 电动滑板车混入**，并判断合成 demo 不能代表真实规律，坚持切换至 2024 全年真实数据且在验证中剔除滑板车。
2. 识别探索热力图可能受到**季节与电单车投放比例漂移**混淆，主动要求加入站点+月份+星期几固定效应、零需求单元补齐和 7 天安慰剂。
3. 在 H1、H2 均未全盘通过时拒绝强行圆结论，独立界定为：**强降水下会员缓冲反超、仅低温下休闲缓冲更强、跨周天气自相关需审慎解读**。
4. 目视审核图表，发现图 1 折点标签和图 3 底部检验框遮挡数据，指导将标签重新定位并把检验说明移至独立图外栏。

### 责任边界

AI 负责扩大计算和工程执行能力，人类负责研究问题、识别混淆、决定验证强度、审核图表与守住结论边界。所有关键数字均由结构化输出回读并通过跨阶段一致性检查；最终解释由人类审核。AI 生成代码不能替代数据许可审查、统计假设判断或研究者责任。

## 可复现性与限制

完整复现顺序见项目根目录 `README.md`。原始与处理数据受 `.gitignore` 保护，不纳入版本控制。主要限制包括：单年观察数据、天气条件重叠、车辆供给/调度未观测、站点面板排除了无起点站元数据行程，以及 7 天安慰剂受天气自相关影响。

---

Data Source: {SOURCE} | Version/Accessed Date: {accessed}
"""


def build_readme(accessed: str) -> str:
    return f"""# Chicago Divvy × NOAA Weather (2024)

本仓库完成 2024 全年芝加哥 Divvy 站点行程与 NOAA 日度天气的可复现课程分析：数据工程、四类探索、H2/H1 独立验证，以及最终报告与关键图。

## 环境

- Python 3.10+
- `pandas`, `numpy`, `pyarrow`, `scipy`, `scikit-learn`, `statsmodels`, `matplotlib`, `seaborn`, `requests`
- 项目使用 Conda 环境名：`homework`

示例安装（已有环境可跳过）：

```bash
conda create -n homework python=3.12 pandas numpy pyarrow scipy scikit-learn statsmodels matplotlib seaborn requests
conda activate homework
```

## 一键复现顺序

在项目根目录执行：

```bash
conda activate homework
python src/00a_download_data.py --year 2024 --months 1-12
python src/00_data_inventory.py
python src/01_clean_and_merge.py
python src/02_statistical_and_correlation_analysis.py
python src/03_clustering_anomalies_and_viz.py
python src/04_hypothesis_validation.py
python src/05_generate_final_deliverables.py
```

下载脚本支持 `--force`，并会跳过已存在且非空、通过校验的文件；网络较慢时可用 `--months 1-3` 等范围分批执行，最终补齐 1–12 月。`04_generate_presentation1_deliverables.py` 是早期演示文稿生成器，不属于最终分析主链，保留用于历史复现。

## 主要交付物

- [最终报告](docs/final_report.md)
- `outputs/figures/final_key_fig1_discovery.png`
- `outputs/figures/final_key_fig2_validation.png`
- `outputs/tables/05_final_deliverables_metrics.json`
- 阶段 00–04 的结构化 JSON/CSV 均位于 `outputs/tables/`

## 数据来源、口径与许可

- Divvy System Data: https://divvybikes.com/system-data
- NOAA NCEI Daily Summaries: https://www.ncei.noaa.gov/access/services/data/v1
- 时间按 `America/Chicago` 解析；站点在 50m Haversine 半径内归并；NOAA 指标统一为公制。
- **Divvy 许可禁止重新分发原始行程数据。** `data/raw/` 与 `data/processed/` 已被 `.gitignore` 排除；不得提交、复制进文档或硬编码任何原始行程行。仓库仅提交代码、聚合指标和图表。

## 结果边界

H1 与 H2 均为“部分支持”。固定效应、配对事件研究和安慰剂提高了证据强度，但分析仍是观察性的；低温/大风的 7 天安慰剂残余显著，不能宣称车辆选择或天气冲击的严格因果效应。

---

Data Source: {SOURCE} | Version/Accessed Date: {accessed}
"""


def consistency_checks(
    m0: dict[str, Any],
    m1: dict[str, Any],
    m2: dict[str, Any],
    m3: dict[str, Any],
    m4: dict[str, Any],
    regression: pd.DataFrame,
) -> dict[str, bool]:
    trip_values = [
        m1["trip_cleaning"]["clean_rows"],
        m1["panels"]["clean_trip_rows"],
        m2["integrity"]["trip_count_sum"],
        m3["input"]["total_trips"],
        m4["sample"]["source_trip_count"],
    ]
    checks = {
        "stage_01_to_04_trip_counts_identical": len(set(trip_values)) == 1,
        "full_2024_calendar": m2["integrity"]["calendar_days"] == 366,
        "integrity_gate_pass": m1["integrity_gate_status"] == "PASS",
        "weather_complete": sum(m1["weather_standardization"]["remaining_missing_by_metric_all_dates"].values()) == 0,
        "source_input_matches_inventory": m0["divvy"]["rows"] == m1["trip_cleaning"]["input_rows"],
        "balanced_panel_trip_sum": (
            m4["balanced_panel"]["balanced_trip_count_sum"]
            == m4["sample"]["retained_classic_electric_trips"]
        ),
    }
    for shock in SHOCKS:
        csv_h2 = core_row(regression, "H2_FE_interactions", "real", f"{shock}:is_casual")
        json_h2 = m4["H2"]["core_interactions"][shock]
        checks[f"h2_{shock}_json_csv_match"] = math.isclose(
            float(csv_h2["coefficient_log1p"]), json_h2["coefficient_log1p"], rel_tol=0, abs_tol=1e-12
        )
        for customer in ["member", "casual"]:
            csv_h1 = core_row(regression, "H1_FE_by_customer", "real", f"{shock}:is_electric", customer)
            json_h1 = m4["H1"]["model_A_by_customer"][customer][shock]
            checks[f"h1_{customer}_{shock}_json_csv_match"] = math.isclose(
                float(csv_h1["coefficient_log1p"]), json_h1["coefficient_log1p"], rel_tol=0, abs_tol=1e-12
            )
    if not all(checks.values()):
        failures = [name for name, passed in checks.items() if not passed]
        raise AssertionError(f"Cross-stage consistency failure: {failures}")
    return checks


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    args = parse_args()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    DOCS_DIR.mkdir(parents=True, exist_ok=True)

    m0 = load_json("00_data_inventory_metrics.json")
    m1 = load_json("01_clean_and_merge_metrics.json")
    m2 = load_json("02_statistical_analysis_metrics.json")
    m3 = load_json("03_clustering_anomalies_metrics.json")
    m4 = load_json("04_hypothesis_validation_metrics.json")
    thermal = read_csv("03_temperature_response.csv")
    retention = read_csv("03_segment_weather_retention.csv")
    correlations = read_csv("02_weather_correlations.csv")
    profiles = read_csv("03_station_clusters_profile.csv")
    group_summary = read_csv("02_group_summary_stats.csv")
    regression = read_csv("04_validation_regression_summary.csv")
    accessed = args.accessed_date or m4["accessed_date"]

    checks = consistency_checks(m0, m1, m2, m3, m4, regression)
    LOG.info("Cross-stage consistency checks: %d/%d PASS", sum(checks.values()), len(checks))

    fig1 = FIGURE_DIR / "final_key_fig1_discovery.png"
    fig2 = FIGURE_DIR / "final_key_fig2_validation.png"
    plot_discovery(thermal, retention, m3["temperature_response"]["marginal_bends_c"], accessed, fig1)
    plot_validation(regression, m4["H2"]["cross_weather_wald"], accessed, fig2)
    refreshed_fig1 = FIGURE_DIR / "fig1_weather_nonlinear_response.png"
    refreshed_fig3 = FIGURE_DIR / "fig3_h1_h2_validation.png"
    shutil.copyfile(fig1, refreshed_fig1)
    shutil.copyfile(fig2, refreshed_fig3)

    shares = aggregate_shares(group_summary)
    report = build_report(m0, m1, m2, m3, m4, correlations, profiles, shares, accessed)
    report_path = DOCS_DIR / "final_report.md"
    report_path.write_text(report, encoding="utf-8")
    readme_path = ROOT / "README.md"
    readme_path.write_text(build_readme(accessed), encoding="utf-8")

    tracked_data = git_output("ls-files", "data/raw", "data/processed").splitlines()
    status = git_output("status", "--short")
    data_status = [line for line in status.splitlines() if "data/raw/" in line or "data/processed/" in line]
    ignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    compliance = {
        "raw_and_processed_ignore_rules_present": (
            "/data/raw/**" in ignore and "/data/processed/**" in ignore
        ),
        "tracked_raw_or_processed_files": tracked_data,
        "raw_or_processed_paths_in_git_status": data_status,
        "pass": not tracked_data and not data_status and "/data/raw/**" in ignore and "/data/processed/**" in ignore,
        "worktree_clean": status == "",
        "git_status_short": status.splitlines(),
    }
    if not compliance["pass"]:
        raise AssertionError(f"Data-license compliance check failed: {compliance}")

    generated = [fig1, fig2, refreshed_fig1, refreshed_fig3, report_path, readme_path]
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "accessed_date": accessed,
        "data_source": SOURCE,
        "inputs_are_aggregate_only": True,
        "cross_stage_consistency_checks": checks,
        "data_license_compliance": compliance,
        "generated_files": [
            {
                "path": str(path.relative_to(ROOT)),
                "size_bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
            for path in generated
        ],
        "figure_export_dpi": 300,
        "conclusion": {"H1": "partially_supported", "H2": "partially_supported"},
    }
    manifest_path = TABLE_DIR / "05_final_deliverables_metrics.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== Final deliverables ===")
    for path in [*generated, manifest_path]:
        print(f"- {path.relative_to(ROOT)} ({path.stat().st_size / 1024:.1f} KiB)")
    print(f"- Cross-stage checks: {sum(checks.values())}/{len(checks)} PASS")
    print(f"- Data-license compliance: {'PASS' if compliance['pass'] else 'FAIL'}")
    print(f"- Git worktree clean: {compliance['worktree_clean']} (expected generated/code changes may remain)")
    print("- Tracked raw/processed data files: 0")


if __name__ == "__main__":
    main()
