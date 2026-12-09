#!/usr/bin/env python3
"""Validate customer divergence and e-bike buffering under adverse weather."""
from __future__ import annotations

import argparse
import json
import logging
import math
from datetime import date, datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from scipy.stats import t as student_t
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PANEL = ROOT / "data/processed/station_daily_weather_panel.parquet"
TABLE_DIR, FIGURE_DIR = ROOT / "outputs/tables", ROOT / "outputs/figures"
SOURCE = "Divvy System Data & NOAA NCEI"
CUSTOMERS = ["member", "casual"]
BIKES = ["classic_bike", "electric_bike"]
SHOCKS = ["heavy_rain", "strong_wind", "low_temp"]
SHOCK_LABELS = {"heavy_rain": "Heavy rain", "strong_wind": "Strong wind", "low_temp": "Low temperature"}
WEATHER_COLUMNS = ["PRCP_mm", "SNOW_mm", "SNWD_mm", "AWND_mps", "TMAX_C", "TMIN_C"]
LOG = logging.getLogger("hypothesis_validation")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, default=DEFAULT_PANEL)
    parser.add_argument("--accessed-date", default=date.today().isoformat())
    parser.add_argument("--bootstrap-repetitions", type=int, default=2000)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()
    try:
        date.fromisoformat(args.accessed_date)
    except ValueError:
        parser.error("--accessed-date must be YYYY-MM-DD")
    if args.bootstrap_repetitions < 100:
        parser.error("--bootstrap-repetitions must be at least 100")
    return args


def json_safe(value):
    if isinstance(value, dict): return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [json_safe(v) for v in value]
    if isinstance(value, np.bool_): return bool(value)
    if isinstance(value, np.integer): return int(value)
    if isinstance(value, (np.floating, float)): return float(value) if np.isfinite(value) else None
    if isinstance(value, (pd.Timestamp, datetime, date)): return value.isoformat()
    return value


def load_source(path):
    if not path.exists(): raise FileNotFoundError(f"Input panel does not exist: {path}")
    columns = ["canonical_station_id", "trip_date", "member_casual", "rideable_type", "trip_count", *WEATHER_COLUMNS]
    source = pd.read_parquet(path, columns=columns)
    source["trip_date"] = pd.to_datetime(source["trip_date"], errors="coerce").dt.normalize()
    source["trip_count"] = pd.to_numeric(source["trip_count"], errors="coerce")
    if source[["trip_date", "trip_count", *WEATHER_COLUMNS]].isna().any().any():
        raise ValueError("Input panel has missing required dates, counts, or weather values")
    if source.trip_count.lt(0).any(): raise ValueError("Input panel contains negative trip counts")
    weather = source[["trip_date", *WEATHER_COLUMNS]].drop_duplicates()
    if weather.duplicated("trip_date").any(): raise ValueError("Weather values differ within a date")
    weather = weather.sort_values("trip_date").reset_index(drop=True)
    calendar = pd.date_range(weather.trip_date.min(), weather.trip_date.max(), freq="D")
    if len(calendar.difference(pd.DatetimeIndex(weather.trip_date))): raise ValueError("Calendar dates are missing")
    total_trips = int(source.trip_count.sum())
    scooter = source.rideable_type.eq("electric_scooter")
    scooter_rows, scooter_trips = int(scooter.sum()), int(source.loc[scooter, "trip_count"].sum())
    retained = source.loc[source.member_casual.isin(CUSTOMERS) & source.rideable_type.isin(BIKES)].copy()
    keys = ["canonical_station_id", "trip_date", "member_casual", "rideable_type"]
    duplicates = int(retained.duplicated(keys).sum())
    retained = retained.groupby(keys, observed=True, as_index=False).trip_count.sum()
    summary = {
        "source_aggregate_rows": len(source), "source_trip_count": total_trips,
        "electric_scooter_aggregate_rows_excluded": scooter_rows,
        "electric_scooter_aggregate_row_share_pct": 100*scooter_rows/len(source),
        "electric_scooter_trips_excluded": scooter_trips,
        "electric_scooter_trip_share_pct": 100*scooter_trips/total_trips,
        "other_non_target_trips_excluded": total_trips-scooter_trips-int(retained.trip_count.sum()),
        "retained_classic_electric_trips": int(retained.trip_count.sum()),
        "duplicate_partial_cells_consolidated": duplicates,
        "date_min": weather.trip_date.min().date().isoformat(), "date_max": weather.trip_date.max().date().isoformat(),
        "calendar_days": len(weather),
    }
    return retained, weather, summary

def build_balanced_panel(retained, weather):
    stations, dates = np.sort(retained.canonical_station_id.unique()), pd.DatetimeIndex(weather.trip_date)
    station_code = retained.canonical_station_id.map({v:i for i,v in enumerate(stations)}).to_numpy(np.int32)
    date_code = dates.get_indexer(retained.trip_date).astype(np.int32)
    customer_code = retained.member_casual.map({"member":0,"casual":1}).to_numpy(np.int8)
    bike_code = retained.rideable_type.map({"classic_bike":0,"electric_bike":1}).to_numpy(np.int8)
    if (date_code < 0).any(): raise ValueError("A retained date is absent from weather")
    s, d = len(stations), len(dates)
    counts = np.zeros(s*d*4, dtype=np.float64)
    index = (((station_code*d+date_code)*2+customer_code)*2+bike_code)
    np.add.at(counts, index, retained.trip_count.to_numpy(float))
    station = np.repeat(np.arange(s,dtype=np.int32), d*4)
    date_index = np.tile(np.repeat(np.arange(d,dtype=np.int32),4),s)
    casual = np.tile(np.array([0.,0.,1.,1.]),s*d)
    electric = np.tile(np.array([0.,1.,0.,1.]),s*d)
    weather = weather.copy()
    weather["heavy_rain"], weather["strong_wind"], weather["low_temp"] = weather.PRCP_mm.ge(5), weather.AWND_mps.ge(6.3), weather.TMAX_C.le(2.2)
    arrays = {"station":station,"date":date_index,"month":(dates.month.to_numpy(np.int8)-1)[date_index],
              "dow":dates.dayofweek.to_numpy(np.int8)[date_index],"is_casual":casual,"is_electric":electric}
    arrays.update({name:weather[name].to_numpy(float)[date_index] for name in SHOCKS})
    cube = counts.reshape(s,d,2,2)
    summary = {"strategy":"fully balanced Cartesian product; absent observed cells are explicit zero-trip cells",
               "stations":s,"dates":d,"customer_types":CUSTOMERS,"bike_types":BIKES,"balanced_cells":len(counts),
               "observed_positive_cells":int(np.count_nonzero(counts)),"zero_filled_cells":int(np.count_nonzero(counts==0)),
               "zero_filled_share_pct":100*float(np.mean(counts==0)),"balanced_trip_count_sum":int(counts.sum()),
               "ordering":"station, date, customer(member/casual), bike(classic/electric)"}
    return arrays,cube,weather,summary


def subtract_group_means(matrix,codes,groups):
    counts=np.bincount(codes,minlength=groups).astype(float); maximum=0.
    for column in range(matrix.shape[1]):
        means=np.bincount(codes,weights=matrix[:,column],minlength=groups)/counts
        maximum=max(maximum,float(np.max(np.abs(means))))
        matrix[:,column]-=means[codes]
    return maximum


def absorb_fixed_effects(matrix,station,month,dow):
    result=matrix.astype(np.float64,copy=True)
    subtract_group_means(result,station,int(station.max())+1)
    adjustment=math.inf
    for iteration in range(1,101):
        adjustment=max(subtract_group_means(result,month,int(month.max())+1),subtract_group_means(result,dow,int(dow.max())+1))
        if adjustment<1e-10: break
    return result,iteration,adjustment


def fit_absorbed_ols(y,design,station,month,dow):
    names=list(design); x=np.column_stack([np.asarray(design[name],dtype=float) for name in names])
    residualized,iterations,adjustment=absorb_fixed_effects(np.column_stack([y.astype(float),x]),station,month,dow)
    yr,xr=residualized[:,0],residualized[:,1:]
    norms=np.sqrt(np.einsum("ij,ij->j",xr,xr))
    if (norms<1e-9).any(): raise ValueError(f"Absorbed regressors: {[names[i] for i in np.flatnonzero(norms<1e-9)]}")
    bread=np.linalg.pinv(xr.T@xr,hermitian=True); beta=bread@(xr.T@yr); residual=yr-xr@beta
    clusters=int(station.max())+1
    scores=np.column_stack([np.bincount(station,weights=xr[:,j]*residual,minlength=clusters) for j in range(xr.shape[1])])
    correction=(clusters/(clusters-1))*((len(yr)-1)/(len(yr)-len(names)))
    covariance=correction*bread@(scores.T@scores)@bread
    se=np.sqrt(np.clip(np.diag(covariance),0,None)); degrees=clusters-1; statistic=beta/se
    p=2*student_t.sf(np.abs(statistic),degrees); critical=student_t.ppf(.975,degrees)
    return {"names":names,"beta":beta,"standard_error":se,"statistic":statistic,"p_value":p,
            "ci_low":beta-critical*se,"ci_high":beta+critical*se,"covariance":covariance,
            "n_observations":len(y),"n_clusters":clusters,"fe_absorption_iterations":iterations,
            "fe_absorption_max_adjustment":adjustment,"r_squared_within":1-float(residual@residual)/float(yr@yr)}

def h2_design(a):
    c,e=a["is_casual"],a["is_electric"]
    x={name:a[name] for name in SHOCKS}; x.update({"is_casual":c,"is_electric":e,"is_casual:is_electric":c*e})
    for shock in SHOCKS: x[f"{shock}:is_casual"],x[f"{shock}:is_electric"]=a[shock]*c,a[shock]*e
    return x


def h1_customer_design(a):
    e=a["is_electric"]; x={name:a[name] for name in SHOCKS}; x["is_electric"]=e
    for shock in SHOCKS: x[f"{shock}:is_electric"]=a[shock]*e
    return x


def h1_full_design(a):
    c,e=a["is_casual"],a["is_electric"]
    x={name:a[name] for name in SHOCKS}; x.update({"is_electric":e,"is_casual":c,"is_electric:is_casual":e*c})
    for shock in SHOCKS:
        x[f"{shock}:is_electric"],x[f"{shock}:is_casual"],x[f"{shock}:is_electric:is_casual"]=a[shock]*e,a[shock]*c,a[shock]*e*c
    return x


def result_rows(fit,model,estimate_set,hypothesis,subgroup="all"):
    rows=[]
    for i,name in enumerate(fit["names"]):
        beta,low,high=(float(fit[k][i]) for k in ["beta","ci_low","ci_high"])
        rows.append({"hypothesis":hypothesis,"model":model,"estimate_set":estimate_set,"subgroup":subgroup,"term":name,
                     "coefficient_log1p":beta,"clustered_se":float(fit["standard_error"][i]),"t_statistic":float(fit["statistic"][i]),
                     "p_value":float(fit["p_value"][i]),"ci95_low_log1p":low,"ci95_high_log1p":high,
                     "approx_percent_change":100*math.expm1(beta),"ci95_low_percent":100*math.expm1(low),"ci95_high_percent":100*math.expm1(high),
                     "n_observations":fit["n_observations"],"n_station_clusters":fit["n_clusters"],
                     "fixed_effects":"station + month + day_of_week","standard_error_type":"station-clustered"})
    return rows


def linear_contrast(fit,left,right,label):
    v=np.zeros(len(fit["names"])); v[fit["names"].index(left)]=1; v[fit["names"].index(right)]=-1
    difference=float(v@fit["beta"]); se=float(np.sqrt(v@fit["covariance"]@v)); statistic=difference/se
    df=fit["n_clusters"]-1; critical=student_t.ppf(.975,df)
    return {"test":label,"left_term":left,"right_term":right,"difference_log1p":difference,
            "difference_approx_percent":100*math.expm1(difference),"clustered_se":se,"t_statistic":statistic,
            "p_value_two_sided":float(2*student_t.sf(abs(statistic),df)),
            "p_value_one_sided_left_more_negative":float(student_t.cdf(statistic,df)),
            "ci95_low":difference-critical*se,"ci95_high":difference+critical*se}


def shifted_arrays(arrays,days=7):
    valid=arrays["date"]>=days; shifted={k:v[valid] for k,v in arrays.items()}; n_dates=int(arrays["date"].max())+1
    for shock in SHOCKS:
        by_date=arrays[shock][::4][:n_dates]
        shifted[shock]=np.r_[np.full(days,np.nan),by_date[:-days]][shifted["date"]]
    return shifted,valid


def subset_arrays(arrays,mask): return {k:v[mask] for k,v in arrays.items()}


def fit_all_regressions(counts,arrays):
    y=np.log1p(counts); shifted,valid=shifted_arrays(arrays); rows=[]; fits={}
    for estimate_set,a,target in [("real",arrays,y),("placebo_shift_7d",shifted,y[valid])]:
        LOG.info("Fitting H2: %s",estimate_set)
        fit=fit_absorbed_ols(target,h2_design(a),a["station"],a["month"],a["dow"])
        fits[("H2",estimate_set,"all")]=fit; rows.extend(result_rows(fit,"H2_FE_interactions",estimate_set,"H2"))
        for customer,value in [("member",0.),("casual",1.)]:
            mask=a["is_casual"]==value; sub=subset_arrays(a,mask); LOG.info("Fitting H1 A: %s / %s",estimate_set,customer)
            fit=fit_absorbed_ols(target[mask],h1_customer_design(sub),sub["station"],sub["month"],sub["dow"])
            fits[("H1_A",estimate_set,customer)]=fit; rows.extend(result_rows(fit,"H1_FE_by_customer",estimate_set,"H1",customer))
        LOG.info("Fitting H1 B: %s",estimate_set)
        fit=fit_absorbed_ols(target,h1_full_design(a),a["station"],a["month"],a["dow"])
        fits[("H1_B",estimate_set,"all")]=fit; rows.extend(result_rows(fit,"H1_FE_three_way",estimate_set,"H1"))
    return pd.DataFrame(rows),fits

def fit_piecewise_temperature(cube,weather):
    system=cube.sum(axis=0).sum(axis=2); rows=[]
    for c,customer in enumerate(CUSTOMERS):
        for d,count in enumerate(system[:,c]): rows.append({"trip_date":weather.trip_date.iloc[d],"member_casual":customer,"trip_count":count,"TMAX_C":weather.TMAX_C.iloc[d]})
    frame=pd.DataFrame(rows); frame["is_casual"]=frame.member_casual.eq("casual").astype(float); frame["temp"]=frame.TMAX_C.astype(float)
    frame["hinge_2_2"]=(frame.temp-2.2).clip(lower=0); frame["hinge_15"]=(frame.temp-15).clip(lower=0)
    for term in ["temp","hinge_2_2","hinge_15"]: frame[f"{term}:is_casual"]=frame[term]*frame.is_casual
    frame["month"],frame["dow"]=frame.trip_date.dt.month,frame.trip_date.dt.dayofweek
    predictors=["is_casual","temp","hinge_2_2","hinge_15","temp:is_casual","hinge_2_2:is_casual","hinge_15:is_casual"]
    fixed=pd.get_dummies(frame[["month","dow"]].astype(str),drop_first=True,dtype=float)
    x=sm.add_constant(pd.concat([frame[predictors],fixed],axis=1),has_constant="add")
    fit=sm.OLS(np.log1p(frame.trip_count),x).fit(cov_type="HC3"); names=list(x.columns)
    contrasts={"member_low_slope":{"temp":1},"casual_low_slope":{"temp":1,"temp:is_casual":1},
               "member_mild_slope":{"temp":1,"hinge_2_2":1},
               "casual_mild_slope":{"temp":1,"hinge_2_2":1,"temp:is_casual":1,"hinge_2_2:is_casual":1},
               "casual_minus_member_low_slope":{"temp:is_casual":1},
               "casual_minus_member_mild_slope":{"temp:is_casual":1,"hinge_2_2:is_casual":1}}
    output=[]
    for label,terms in contrasts.items():
        vector=np.zeros(len(names))
        for term,weight in terms.items(): vector[names.index(term)]=weight
        test=fit.t_test(vector); estimate=float(np.asarray(test.effect).item()); se=float(np.asarray(test.sd).item()); low,high=np.asarray(test.conf_int()).ravel()
        output.append({"hypothesis":"H2","model":"H2_piecewise_temperature","estimate_set":"real","subgroup":"system_daily","term":label,
                       "coefficient_log1p":estimate,"clustered_se":se,"t_statistic":float(np.asarray(test.tvalue).item()),"p_value":float(np.asarray(test.pvalue).item()),
                       "ci95_low_log1p":float(low),"ci95_high_log1p":float(high),"approx_percent_change":100*math.expm1(estimate),
                       "ci95_low_percent":100*math.expm1(float(low)),"ci95_high_percent":100*math.expm1(float(high)),"n_observations":len(frame),
                       "n_station_clusters":np.nan,"fixed_effects":"month + day_of_week","standard_error_type":"HC3"})
    return pd.DataFrame(output),{"knots_c":[2.2,15.0],"rows":len(frame),"covariance":"HC3"}


def bootstrap_interval(values,repetitions,rng):
    draws=rng.choice(np.asarray(values,float),size=(repetitions,len(values)),replace=True).mean(axis=1)
    return np.quantile(draws,[.025,.975])


def matched_event_tests(cube,weather,repetitions,seed):
    daily=cube.sum(axis=0); weather=weather.copy(); weather["month"]=weather.trip_date.dt.month
    weather["day_type"]=np.where(weather.trip_date.dt.dayofweek.ge(5),"Weekend","Weekday")
    clear=weather.PRCP_mm.eq(0)&weather.SNOW_mm.eq(0)&weather.SNWD_mm.eq(0)&weather.AWND_mps.lt(6.3)&weather.TMAX_C.gt(2.2)
    rng=np.random.default_rng(seed); rows=[]
    for shock in SHOCKS:
        metrics={"H2_casual_minus_member":[],"H1_electric_minus_classic_member":[],"H1_electric_minus_classic_casual":[]}; matched=0
        for date_index in np.flatnonzero(weather[shock].to_numpy(bool)):
            mask=clear&weather.month.eq(weather.month.iloc[date_index])&weather.day_type.eq(weather.day_type.iloc[date_index])
            baseline_indexes=np.flatnonzero(mask.to_numpy())
            if not len(baseline_indexes): continue
            baseline=daily[baseline_indexes].mean(axis=0); event=daily[date_index]
            if (baseline<=0).any(): continue
            retention=event/baseline; customer_retention=event.sum(axis=1)/baseline.sum(axis=1)
            metrics["H2_casual_minus_member"].append(customer_retention[1]-customer_retention[0])
            for c,customer in enumerate(CUSTOMERS): metrics[f"H1_electric_minus_classic_{customer}"].append(retention[c,1]-retention[c,0])
            matched+=1
        for metric,values in metrics.items():
            values=np.asarray(values,float)
            if not len(values): continue
            statistic,p=wilcoxon(values,alternative="two-sided",zero_method="wilcox"); low,high=bootstrap_interval(values,repetitions,rng)
            rows.append({"test_type":"matched_event_day","hypothesis":metric.split("_")[0],"weather_shock":shock,
                         "subgroup":metric.replace("H2_casual_minus_member","all").replace("H1_electric_minus_classic_",""),"metric":metric,
                         "estimate":float(values.mean()),"estimate_percent_points":float(100*values.mean()),"median":float(np.median(values)),
                         "ci95_low":float(low),"ci95_high":float(high),"ci95_low_percent_points":float(100*low),"ci95_high_percent_points":float(100*high),
                         "statistic":float(statistic),"p_value":float(p),"n_matched_event_days":matched,
                         "notes":"event versus mean shock-free clear days in same month and weekday/weekend stratum"})
    return pd.DataFrame(rows),{"baseline_definition":"PRCP=SNOW=SNWD=0, AWND<6.3 m/s, TMAX>2.2 C",
                               "matching":"same month and weekday/weekend; baseline is stratum mean","bootstrap_repetitions":repetitions}

def core_row(frame,model,estimate_set,term,subgroup="all"):
    match=frame[frame.model.eq(model)&frame.estimate_set.eq(estimate_set)&frame.term.eq(term)&frame.subgroup.eq(subgroup)]
    if len(match)!=1: raise ValueError(f"Expected one row for {model}/{estimate_set}/{subgroup}/{term}; found {len(match)}")
    return match.iloc[0]


def add_diagnostic_rows(regression,tests,wald):
    rows=[]
    for shock in SHOCKS:
        for hypothesis,model,term,subgroups in [("H2","H2_FE_interactions",f"{shock}:is_casual",["all"]),("H1","H1_FE_by_customer",f"{shock}:is_electric",CUSTOMERS)]:
            for subgroup in subgroups:
                result=core_row(regression,model,"placebo_shift_7d",term,subgroup)
                rows.append({"test_type":"placebo_interaction","hypothesis":hypothesis,"weather_shock":shock,"subgroup":subgroup,"metric":term,
                             "estimate":result.coefficient_log1p,"estimate_percent_points":result.approx_percent_change,"median":np.nan,
                             "ci95_low":result.ci95_low_log1p,"ci95_high":result.ci95_high_log1p,
                             "ci95_low_percent_points":result.ci95_low_percent,"ci95_high_percent_points":result.ci95_high_percent,
                             "statistic":result.t_statistic,"p_value":result.p_value,"n_matched_event_days":np.nan,
                             "notes":"weather indicators shifted forward by 7 days; same FE specification"})
    for result in wald:
        rows.append({"test_type":"cross_weather_wald","hypothesis":"H2","weather_shock":"low_temp","subgroup":"all","metric":result["test"],
                     "estimate":result["difference_log1p"],"estimate_percent_points":result["difference_approx_percent"],"median":np.nan,
                     "ci95_low":result["ci95_low"],"ci95_high":result["ci95_high"],
                     "ci95_low_percent_points":100*math.expm1(result["ci95_low"]),"ci95_high_percent_points":100*math.expm1(result["ci95_high"]),
                     "statistic":result["t_statistic"],"p_value":result["p_value_two_sided"],
                     "p_value_one_sided":result["p_value_one_sided_left_more_negative"],"n_matched_event_days":np.nan,
                     "notes":"station-clustered Wald: low-temperature casual interaction minus comparison"})
    return pd.concat([tests,pd.DataFrame(rows)],ignore_index=True,sort=False)


def plot_validation(regression,wald,accessed,output):
    sns.set_theme(style="whitegrid",context="talk")
    plt.rcParams.update({"font.family":"DejaVu Sans","axes.titleweight":"bold","figure.facecolor":"white","savefig.facecolor":"white"})
    fig,axes=plt.subplots(1,2,figsize=(19,8),constrained_layout=True); fig.get_layout_engine().set(rect=(0,.09,1,.90)); y=np.arange(3)
    real=[core_row(regression,"H2_FE_interactions","real",f"{s}:is_casual") for s in SHOCKS]
    placebo=[core_row(regression,"H2_FE_interactions","placebo_shift_7d",f"{s}:is_casual") for s in SHOCKS]
    for rows,offset,color,marker,label in [(real,.09,"#D55E00","o","Observed weather"),(placebo,-.09,"#777777","s","7-day placebo")]:
        center=np.array([r.approx_percent_change for r in rows]); low=np.array([r.ci95_low_percent for r in rows]); high=np.array([r.ci95_high_percent for r in rows])
        axes[0].errorbar(center,y+offset,xerr=np.vstack([center-low,high-center]),fmt=marker,color=color,ecolor=color,capsize=4,lw=2,ms=8,label=label)
    axes[0].axvline(0,color="#333333",lw=1.2); axes[0].set_yticks(y,[SHOCK_LABELS[s] for s in SHOCKS]); axes[0].invert_yaxis()
    axes[0].set(xlabel="Additional change for Casual relative to Member (%)")
    axes[0].set_title("A. H2 — customer divergence under weather shocks",pad=30)
    axes[0].text(.5,1.01,"Orange ● = observed; gray ■ = 7-day placebo",transform=axes[0].transAxes,ha="center",fontsize=10)
    axes[0].text(.02,.02,f"Low temp vs heavy rain: one-sided p={wald[0]['p_value_one_sided_left_more_negative']:.3g}\nLow temp vs strong wind: one-sided p={wald[1]['p_value_one_sided_left_more_negative']:.3g}",
                 transform=axes[0].transAxes,fontsize=10,va="bottom",bbox={"facecolor":"white","alpha":.85,"edgecolor":"#BBBBBB"})

    offsets={"member":-.13,"casual":.13}; colors={"member":"#0072B2","casual":"#D55E00"}
    for customer in CUSTOMERS:
        real=[core_row(regression,"H1_FE_by_customer","real",f"{s}:is_electric",customer) for s in SHOCKS]
        placebo=[core_row(regression,"H1_FE_by_customer","placebo_shift_7d",f"{s}:is_electric",customer) for s in SHOCKS]
        center=np.array([r.approx_percent_change for r in real]); low=np.array([r.ci95_low_percent for r in real]); high=np.array([r.ci95_high_percent for r in real])
        axes[1].errorbar(center,y+offsets[customer],xerr=np.vstack([center-low,high-center]),fmt="o",color=colors[customer],capsize=4,lw=2,ms=8,label=customer.title())
        axes[1].plot([r.approx_percent_change for r in placebo],y+offsets[customer],"x",color="#777777",ms=8,mew=2)
    axes[1].axvline(0,color="#333333",lw=1.2); axes[1].set_yticks(y,[SHOCK_LABELS[s] for s in SHOCKS]); axes[1].invert_yaxis()
    axes[1].set(xlabel="E-bike buffer relative to Classic (%)")
    axes[1].set_title("B. H1 — e-bike buffering by customer type",pad=30)
    axes[1].text(.5,1.01,"Blue ● = Member; orange ● = Casual; gray × = placebo",transform=axes[1].transAxes,ha="center",fontsize=10)
    triple=[core_row(regression,"H1_FE_three_way","real",f"{s}:is_electric:is_casual") for s in SHOCKS]
    axes[1].text(.02,.02,"Three-way p: "+", ".join(f"{SHOCK_LABELS[s]}={r.p_value:.3g}" for s,r in zip(SHOCKS,triple)),
                 transform=axes[1].transAxes,fontsize=10,va="bottom",bbox={"facecolor":"white","alpha":.85,"edgecolor":"#BBBBBB"})
    for axis in axes: sns.despine(ax=axis)
    fig.suptitle("Validation of weather-demand divergence and the e-bike buffering mechanism",fontsize=20,fontweight="bold")
    fig.text(.5,.012,f"Data Source: {SOURCE} | Version/Accessed Date: {accessed} | Station/month/weekday FE; 95% station-clustered CI; log1p outcome",ha="center",fontsize=9,color="#555555")
    fig.savefig(output,dpi=300,bbox_inches="tight"); plt.close(fig)


def select_core_results(regression):
    h2={shock:core_row(regression,"H2_FE_interactions","real",f"{shock}:is_casual").to_dict() for shock in SHOCKS}
    h2_placebo={shock:core_row(regression,"H2_FE_interactions","placebo_shift_7d",f"{shock}:is_casual").to_dict() for shock in SHOCKS}
    h1={customer:{shock:core_row(regression,"H1_FE_by_customer","real",f"{shock}:is_electric",customer).to_dict() for shock in SHOCKS} for customer in CUSTOMERS}
    h1_placebo={customer:{shock:core_row(regression,"H1_FE_by_customer","placebo_shift_7d",f"{shock}:is_electric",customer).to_dict() for shock in SHOCKS} for customer in CUSTOMERS}
    triple={shock:core_row(regression,"H1_FE_three_way","real",f"{shock}:is_electric:is_casual").to_dict() for shock in SHOCKS}
    return h2,h2_placebo,h1,h1_placebo,triple


def support_assessment(h2,h2_placebo,h1,triple,wald):
    h2_main=h2["low_temp"]["coefficient_log1p"]<0 and h2["low_temp"]["p_value"]<.05
    h2_cross=all(x["difference_log1p"]<0 and x["p_value_one_sided_left_more_negative"]<.05 for x in wald)
    h2_placebo_ok=h2_placebo["low_temp"]["p_value"]>=.05
    h2_status="supported" if h2_main and h2_cross and h2_placebo_ok else "supported_with_placebo_caveat" if h2_main and h2_cross else "partially_supported_or_not_supported"
    h1_positive=sum(r["coefficient_log1p"]>0 and r["p_value"]<.05 for customer in CUSTOMERS for r in h1[customer].values())
    triple_positive=sum(r["coefficient_log1p"]>0 and r["p_value"]<.05 for r in triple.values())
    h1_status="supported" if h1_positive==6 and triple_positive==3 else "partially_supported" if h1_positive else "not_supported"
    return {"H2":{"status":h2_status,"low_temp_negative_significant":h2_main,"cross_weather_tests_support":h2_cross,"low_temp_placebo_nonsignificant":h2_placebo_ok},
            "H1":{"status":h1_status,"significant_positive_model_A_interactions":h1_positive,"total_model_A_interactions":6,
                  "significant_positive_three_way_interactions":triple_positive,"total_three_way_interactions":3}}

def main():
    logging.basicConfig(level=logging.INFO,format="%(levelname)s | %(message)s")
    args=parse_args(); TABLE_DIR.mkdir(parents=True,exist_ok=True); FIGURE_DIR.mkdir(parents=True,exist_ok=True)
    retained,weather,input_summary=load_source(args.panel)
    arrays,cube,weather,panel_summary=build_balanced_panel(retained,weather); counts=cube.reshape(-1)
    if int(counts.sum())!=input_summary["retained_classic_electric_trips"]: raise ValueError("Balanced panel volume mismatch")
    LOG.info("Balanced panel: cells=%s, stations=%s, zero share=%.2f%%",len(counts),panel_summary["stations"],panel_summary["zero_filled_share_pct"])
    regression,fits=fit_all_regressions(counts,arrays)
    piecewise,piecewise_summary=fit_piecewise_temperature(cube,weather)
    regression=pd.concat([regression,piecewise],ignore_index=True,sort=False)
    h2_fit=fits[("H2","real","all")]
    wald=[linear_contrast(h2_fit,"low_temp:is_casual","heavy_rain:is_casual","low_temp_vs_heavy_rain"),
          linear_contrast(h2_fit,"low_temp:is_casual","strong_wind:is_casual","low_temp_vs_strong_wind")]
    matched,matched_summary=matched_event_tests(cube,weather,args.bootstrap_repetitions,args.random_state)
    diagnostics=add_diagnostic_rows(regression,matched,wald)
    for frame in [regression,diagnostics]: frame["data_source"],frame["version_accessed_date"]=SOURCE,args.accessed_date
    h2,h2_placebo,h1,h1_placebo,triple=select_core_results(regression)
    assessment=support_assessment(h2,h2_placebo,h1,triple,wald)
    figure_path=FIGURE_DIR/"fig3_h1_h2_validation.png"; plot_validation(regression,wald,args.accessed_date,figure_path)
    regression_path=TABLE_DIR/"04_validation_regression_summary.csv"; diagnostics_path=TABLE_DIR/"04_validation_matched_placebo.csv"
    metrics_path=TABLE_DIR/"04_hypothesis_validation_metrics.json"
    regression.to_csv(regression_path,index=False); diagnostics.to_csv(diagnostics_path,index=False)
    metrics={
        "generated_at_utc":datetime.now(timezone.utc).isoformat(),"accessed_date":args.accessed_date,"data_source":SOURCE,
        "input_panel":str(args.panel.relative_to(ROOT) if args.panel.is_relative_to(ROOT) else args.panel),
        "sample":input_summary,"balanced_panel":panel_summary,
        "weather_thresholds":{"heavy_rain":"PRCP_mm >= 5.0","strong_wind":"AWND_mps >= 6.3","low_temp":"TMAX_C <= 2.2",
                              "event_day_counts":{shock:int(weather[shock].sum()) for shock in SHOCKS}},
        "fixed_effect_method":{"outcome":"log1p(trip_count)","absorbed_effects":["station","month","day_of_week"],
                               "covariance":"station-clustered sandwich with finite-cluster correction",
                               "model_A":"separate customer samples: shocks * is_electric",
                               "model_B":"full sample: shocks * is_electric * is_casual",
                               "placebo":"binary weather indicators shifted by +7 calendar days; first 7 dates omitted"},
        "H2":{"core_interactions":h2,"placebo_interactions":h2_placebo,"cross_weather_wald":wald,
              "piecewise_temperature":piecewise.to_dict("records"),"piecewise_specification":piecewise_summary,
              "matched_tests":matched[matched.hypothesis.eq("H2")].to_dict("records"),"assessment":assessment["H2"]},
        "H1":{"model_A_by_customer":h1,"model_A_placebo":h1_placebo,"model_B_three_way":triple,
              "matched_tests":matched[matched.hypothesis.eq("H1")].to_dict("records"),"assessment":assessment["H1"]},
        "matched_design":matched_summary,
        "limitations":["log1p fixed-effect estimates are semi-elasticity approximations, not causal treatment effects",
                       "weather shocks may overlap on the same day","the single-year design cannot absorb year-specific shocks",
                       "station clustering addresses within-station dependence but not arbitrary spatial correlation"],
        "outputs":{"regression_summary":"outputs/tables/04_validation_regression_summary.csv",
                   "matched_placebo":"outputs/tables/04_validation_matched_placebo.csv","figure":"outputs/figures/fig3_h1_h2_validation.png"}}
    with metrics_path.open("w",encoding="utf-8") as handle: json.dump(json_safe(metrics),handle,ensure_ascii=False,indent=2,allow_nan=False)
    print("\n=== H1/H2 hypothesis validation ===")
    print(f"Sample: {panel_summary['stations']} stations × {panel_summary['dates']} dates × 2 customers × 2 bikes = {panel_summary['balanced_cells']:,} cells; zeros={panel_summary['zero_filled_share_pct']:.2f}%")
    print(f"Excluded scooters: {input_summary['electric_scooter_trips_excluded']:,} trips ({input_summary['electric_scooter_trip_share_pct']:.4f}%)")
    print(f"H2 assessment: {assessment['H2']['status']}")
    for shock in SHOCKS:
        row,placebo_row=h2[shock],h2_placebo[shock]
        print(f"  {shock}: {row['approx_percent_change']:+.2f}% (p={row['p_value']:.4g}); placebo={placebo_row['approx_percent_change']:+.2f}% (p={placebo_row['p_value']:.4g})")
    for result in wald: print(f"  Wald {result['test']}: diff={result['difference_approx_percent']:+.2f}%, one-sided p={result['p_value_one_sided_left_more_negative']:.4g}")
    print(f"H1 assessment: {assessment['H1']['status']}")
    for customer in CUSTOMERS: print("  "+customer+": "+", ".join(f"{shock}={h1[customer][shock]['approx_percent_change']:+.2f}% (p={h1[customer][shock]['p_value']:.4g})" for shock in SHOCKS))
    print("  three-way: "+", ".join(f"{shock}={triple[shock]['approx_percent_change']:+.2f}% (p={triple[shock]['p_value']:.4g})" for shock in SHOCKS))
    LOG.info("PASS | regression_rows=%s; diagnostic_rows=%s; figure=%s",len(regression),len(diagnostics),figure_path.relative_to(ROOT))


if __name__=="__main__":
    main()
