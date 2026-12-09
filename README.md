# Chicago Divvy × NOAA Weather (2024)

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

Data Source: Divvy System Data & NOAA NCEI | Version/Accessed Date: 2026-12-09
