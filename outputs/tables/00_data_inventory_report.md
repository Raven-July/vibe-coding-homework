# 数据资产与质量初筛报告

- 生成时间（UTC）：`2026-12-09T09:27:05.812157+00:00`
- 数据访问日期：`2026-12-09`
- 数据版本日期：`2024-12-31`
- Divvy 时间按 `America/Chicago` 解析；仅输出聚合指标。

## 1. 数据资产清单

| asset                                                               | type               |   rows |   size_bytes | modified_utc                     | note   |
|:--------------------------------------------------------------------|:-------------------|-------:|-------------:|:---------------------------------|:-------|
| data/raw/divvy/202401-divvy-tripdata.zip::202401-divvy-tripdata.csv | divvy_trip         | 144873 |      5450495 | 2026-12-09T08:45:25.141790+00:00 |        |
| data/raw/divvy/202402-divvy-tripdata.zip::202402-divvy-tripdata.csv | divvy_trip         | 223164 |      8455339 | 2026-12-09T08:55:28.783159+00:00 |        |
| data/raw/divvy/202403-divvy-tripdata.zip::202403-divvy-tripdata.csv | divvy_trip         | 301687 |     10964676 | 2026-12-09T08:55:47.065420+00:00 |        |
| data/raw/divvy/202404-divvy-tripdata.zip::202404-divvy-tripdata.csv | divvy_trip         | 415025 |     15413128 | 2026-12-09T09:02:04.198669+00:00 |        |
| data/raw/divvy/202405-divvy-tripdata.zip::202405-divvy-tripdata.csv | divvy_trip         | 609493 |     22817320 | 2026-12-09T09:02:31.626676+00:00 |        |
| data/raw/divvy/202406-divvy-tripdata.zip::202406-divvy-tripdata.csv | divvy_trip         | 710721 |     28816235 | 2026-12-09T09:08:31.998955+00:00 |        |
| data/raw/divvy/202407-divvy-tripdata.zip::202407-divvy-tripdata.csv | divvy_trip         | 748962 |     29232600 | 2026-12-09T09:10:13.918904+00:00 |        |
| data/raw/divvy/202408-divvy-tripdata.zip::202408-divvy-tripdata.csv | divvy_trip         | 755639 |     30062136 | 2026-12-09T09:11:20.738795+00:00 |        |
| data/raw/divvy/202409-divvy-tripdata.zip::202409-divvy-tripdata.csv | divvy_trip         | 821276 |     31775154 | 2026-12-09T09:12:47.060988+00:00 |        |
| data/raw/divvy/202410-divvy-tripdata.zip::202410-divvy-tripdata.csv | divvy_trip         | 616281 |     22713795 | 2026-12-09T09:13:51.609712+00:00 |        |
| data/raw/divvy/202411-divvy-tripdata.zip::202411-divvy-tripdata.csv | divvy_trip         | 335075 |     13826814 | 2026-12-09T09:14:22.737111+00:00 |        |
| data/raw/divvy/202412-divvy-tripdata.zip::202412-divvy-tripdata.csv | divvy_trip         | 178372 |      6947835 | 2026-12-09T09:14:58.086180+00:00 |        |
| data/raw/divvy/divvy_station_information_gbfs.json                  | divvy_station_gbfs |   2086 |       683082 | 2026-12-09T09:01:35.844725+00:00 |        |
| data/raw/noaa/noaa_chicago_2024_daily.csv                           | noaa_weather       |    732 |        95265 | 2026-12-09T09:01:42.517740+00:00 |        |

<sub>Data Source: Divvy System Data & NOAA NCEI | Version/Accessed Date: 2026-12-09</sub>

## 2. Divvy 时间跨度与规模

|   total_rows | started_at_min_chicago    | started_at_max_chicago           |   invalid_started_at |
|-------------:|:--------------------------|:---------------------------------|---------------------:|
|      5860568 | 2024-01-01T00:00:39-06:00 | 2024-12-31T23:56:49.854000-06:00 |                  404 |

<sub>Data Source: Divvy System Data & NOAA NCEI | Version/Accessed Date: 2026-12-09</sub>

### 字段缺失率

| field              |   missing_count |   missing_pct |
|:-------------------|----------------:|--------------:|
| ride_id            |               0 |        0      |
| rideable_type      |               0 |        0      |
| started_at         |               0 |        0      |
| ended_at           |               0 |        0      |
| start_station_name |         1073951 |       18.325  |
| start_station_id   |         1073951 |       18.325  |
| end_station_name   |         1104653 |       18.8489 |
| end_station_id     |         1104653 |       18.8489 |
| start_lat          |               0 |        0      |
| start_lng          |               0 |        0      |
| end_lat            |            7232 |        0.1234 |
| end_lng            |            7232 |        0.1234 |
| member_casual      |               0 |        0      |

<sub>Data Source: Divvy System Data & NOAA NCEI | Version/Accessed Date: 2026-12-09</sub>

### `rideable_type` 分布

| rideable_type    |   count |   share_pct |
|:-----------------|--------:|------------:|
| electric_bike    | 2980595 |     50.8585 |
| classic_bike     | 2735636 |     46.6787 |
| electric_scooter |  144337 |      2.4629 |

<sub>Data Source: Divvy System Data & NOAA NCEI | Version/Accessed Date: 2026-12-09</sub>

### `member_casual` 分布

| member_casual   |   count |   share_pct |
|:----------------|--------:|------------:|
| member          | 3708910 |     63.2858 |
| casual          | 2151658 |     36.7142 |

<sub>Data Source: Divvy System Data & NOAA NCEI | Version/Accessed Date: 2026-12-09</sub>

### COVID-19 阶段

| regime       |   count |   share_pct |
|:-------------|--------:|------------:|
| 2023_present | 5860164 |     99.9931 |

<sub>Data Source: Divvy System Data & NOAA NCEI | Version/Accessed Date: 2026-12-09</sub>

2020 数据必须作为结构断点单列。

## 3. 站点 ID 稳定性

坐标按 4 位小数形成 `canonical_station_id` 候选。

| scope   |   station_id_unique |   coordinate_4dp_unique |   id_minus_coordinate |   station_id_missing_with_complete_coordinates |
|:--------|--------------------:|------------------------:|----------------------:|-----------------------------------------------:|
| start   |                1763 |                   37736 |                -35973 |                                        1073951 |
| end     |                1768 |                    3735 |                 -1967 |                                        1097421 |

<sub>Data Source: Divvy System Data & NOAA NCEI | Version/Accessed Date: 2026-12-09</sub>

### GBFS/站点资产

| asset                                              |   rows |   station_id_unique |   coordinate_4dp_unique |
|:---------------------------------------------------|-------:|--------------------:|------------------------:|
| data/raw/divvy/divvy_station_information_gbfs.json |   2086 |                2086 |                    2073 |

<sub>Data Source: Divvy System Data & NOAA NCEI | Version/Accessed Date: 2026-12-09</sub>

## 4. NOAA 主/备站量纲检查

合理性检查不替代 NCEI `units=metric` 元数据核验。

| station     |   rows | date_min   | date_max   |   tmax_lt_tmin_rows |
|:------------|-------:|:-----------|:-----------|--------------------:|
| USW00094846 |    366 | 2024-01-01 | 2024-12-31 |                   0 |
| USW00014819 |    366 | 2024-01-01 | 2024-12-31 |                   0 |

<sub>Data Source: Divvy System Data & NOAA NCEI | Version/Accessed Date: 2026-12-09</sub>

| station     | role             | metric   | expected_unit   |   rows |   missing_count |   missing_pct | observed_min   | observed_max   | unit_plausibility   |
|:------------|:-----------------|:---------|:----------------|-------:|----------------:|--------------:|:---------------|:---------------|:--------------------|
| USW00094846 | O'Hare (primary) | PRCP     | mm              |    366 |               0 |        0      | 0.0            | 41.7           | PASS: SI-plausible  |
| USW00094846 | O'Hare (primary) | SNWD     | mm              |    366 |               0 |        0      | 0.0            | 130.0          | PASS: SI-plausible  |
| USW00094846 | O'Hare (primary) | SNOW     | mm              |    366 |               0 |        0      | 0.0            | 119.0          | PASS: SI-plausible  |
| USW00094846 | O'Hare (primary) | AWND     | m/s             |    366 |               0 |        0      | 1.4            | 9.2            | PASS: SI-plausible  |
| USW00094846 | O'Hare (primary) | TMAX     | °C              |    366 |               0 |        0      | -16.6          | 37.2           | PASS: SI-plausible  |
| USW00094846 | O'Hare (primary) | TMIN     | °C              |    366 |               0 |        0      | -23.2          | 26.1           | PASS: SI-plausible  |
| USW00014819 | Midway (backup)  | PRCP     | mm              |    366 |               0 |        0      | 0.0            | 47.2           | PASS: SI-plausible  |
| USW00014819 | Midway (backup)  | SNWD     | mm              |    366 |             245 |       66.9399 | 0.0            | 80.0           | PASS: SI-plausible  |
| USW00014819 | Midway (backup)  | SNOW     | mm              |    366 |             366 |      100      | NA             | NA             | NO_DATA             |
| USW00014819 | Midway (backup)  | AWND     | m/s             |    366 |               0 |        0      | 1.6            | 9.3            | PASS: SI-plausible  |
| USW00014819 | Midway (backup)  | TMAX     | °C              |    366 |               0 |        0      | -16.6          | 37.2           | PASS: SI-plausible  |
| USW00014819 | Midway (backup)  | TMIN     | °C              |    366 |               0 |        0      | -22.7          | 26.1           | PASS: SI-plausible  |

<sub>Data Source: Divvy System Data & NOAA NCEI | Version/Accessed Date: 2026-12-09</sub>

## 5. 下一步

1. 修复 FAIL 后再合并。
2. 用 4 位坐标或 50 米 Haversine 聚类 harmonize 站点。
3. 记录清洗 shape/drop rate。

<sub>Data Source: Divvy System Data & NOAA NCEI | Version/Accessed Date: 2026-12-09</sub>