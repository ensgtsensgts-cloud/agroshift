import os
import json
import sqlite3
import warnings
import urllib.request
import urllib.parse
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score

warnings.filterwarnings("ignore")

CRITERIA = ["water", "income", "soil", "erosion", "vigor"]

PROFILES = {
    "water_saver": {"water": 9, "income": 4, "soil": 6, "erosion": 6, "vigor": 5},
    "profit_first": {"water": 3, "income": 9, "soil": 4, "erosion": 4, "vigor": 6},
    "soil_builder": {"water": 5, "income": 4, "soil": 9, "erosion": 8, "vigor": 6},
    "balanced": {"water": 6, "income": 6, "soil": 6, "erosion": 6, "vigor": 6},
}

CROPS = {
    1: "Corn",
    2: "Cotton",
    4: "Sorghum",
    5: "Soybeans",
    6: "Sunflower",
    21: "Barley",
    22: "Durum wheat",
    23: "Spring wheat",
    24: "Winter wheat",
    36: "Alfalfa",
    37: "Other hay",
    61: "Fallow",
    176: "Grass/Pasture",
}

SCENARIOS = {
    "A_current": ("Wheat – Sorghum – Fallow (Current Baseline)", [24, 4, 61]),
    "B_no_fallow": ("Wheat – Sorghum (No Bare Fallow)", [24, 4, 24]),
    "C_legume": ("Wheat – Sorghum – Soybeans (Legume N-Fixing)", [24, 4, 5]),
    "D_alfalfa": ("Alfalfa (3 yrs) – Winter Wheat (Soil Builder)", [36, 36, 36, 24]),
}


def matrix_from_sliders(sliders):
    vals = [max(1.0, float(sliders.get(c, 5.0))) for c in CRITERIA]
    n = len(vals)
    mat = np.ones((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            mat[i, j] = vals[i] / vals[j]
    return mat


def ahp(mat):
    mat = np.asarray(mat, dtype=float)
    n = mat.shape[0]
    eigvals, eigvecs = np.linalg.eig(mat)
    idx = int(np.argmax(eigvals.real))
    lmax = float(eigvals[idx].real)
    w = eigvecs[:, idx].real
    w = np.abs(w) / np.sum(np.abs(w))
    ri_table = {1: 0.0, 2: 0.0, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24}
    ci = (lmax - n) / (n - 1) if n > 1 else 0.0
    ri = ri_table.get(n, 1.12)
    cr = ci / ri if ri > 0 else 0.0
    return w, round(float(cr), 4)


def economics(db="farm.db"):
    rev = {24: 260.0, 4: 340.0, 1: 680.0, 5: 520.0, 36: 720.0, 61: 0.0}
    try:
        con = sqlite3.connect(db)
        df = pd.read_sql("SELECT * FROM economics", con)
        con.close()
        if "cdl_code" in df.columns and "net_return_usd_ac" in df.columns:
            for _, r in df.iterrows():
                rev[int(r["cdl_code"])] = float(r["net_return_usd_ac"])
    except Exception:
        pass
    return rev


def train(db="farm.db"):
    con = sqlite3.connect(db)
    feat = pd.read_sql("SELECT * FROM features", con)
    cells = pd.read_sql("SELECT cell_id, lat, lon, clay_surf, soil_carbon_surf, slope_deg FROM cells", con)
    con.close()

    df = feat.merge(cells, on="cell_id", how="left").dropna(
        subset=["cdl_code", "crop_prev1", "crop_prev2", "ndvi_gs_max", "et_gs", "bare_months"]
    )
    for col in ["cdl_code", "crop_prev1", "crop_prev2"]:
        df[col] = df[col].astype(int)

    num_cols = ["precip_gs", "t2m_gs", "sm_root_gs", "clay_surf", "soil_carbon_surf", "slope_deg"]
    for c in num_cols:
        if c not in df.columns:
            df[c] = 0.0
        df[c] = df[c].fillna(df[c].median() if df[c].notna().any() else 0.0)

    X_cat = pd.get_dummies(
        df[["cdl_code", "crop_prev1", "crop_prev2"]].astype(str),
        prefix=["crop", "prev1", "prev2"]
    )
    X = pd.concat([df[num_cols].reset_index(drop=True), X_cat.reset_index(drop=True)], axis=1)
    y = df[["ndvi_gs_max", "et_gs", "bare_months"]].values

    groups = (np.round(df["lat"] * 10) * 1000 + np.round(df["lon"] * 10)).astype(int)
    gkf = GroupKFold(n_splits=5)
    oof_pred = np.zeros_like(y)
    for tr, va in gkf.split(X, y, groups):
        m = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        m.fit(X.iloc[tr], y[tr])
        oof_pred[va] = m.predict(X.iloc[va])

    cv = {
        "ndvi_r2": round(float(r2_score(y[:, 0], oof_pred[:, 0])), 3),
        "et_r2": round(float(r2_score(y[:, 1], oof_pred[:, 1])), 3),
        "bare_r2": round(float(r2_score(y[:, 2], oof_pred[:, 2])), 3),
    }

    model = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
    model.fit(X, y)
    joblib.dump({"model": model, "cols": list(X.columns), "cv": cv}, "rf_global_model.pkl")
    return model, list(X.columns), cv


def predict_with_uncertainty(model, cols, env, crop, prev1, prev2):
    row = {c: 0.0 for c in cols}
    for k in ["precip_gs", "t2m_gs", "sm_root_gs", "clay_surf", "soil_carbon_surf", "slope_deg"]:
        if k in row:
            row[k] = float(env.get(k, 0.0))
    for prefix, val in [("crop", crop), ("prev1", prev1), ("prev2", prev2)]:
        key = f"{prefix}_{int(val)}"
        if key in row:
            row[key] = 1.0

    X_in = pd.DataFrame([row])[cols]
    tree_preds = np.array([t.predict(X_in)[0] for t in model.estimators_])
    mean_pred = tree_preds.mean(axis=0)
    std_pred = tree_preds.std(axis=0)
    unc = float(np.clip(std_pred[0] / 0.15, 0.05, 0.95))
    return float(mean_pred[0]), float(mean_pred[1]), float(mean_pred[2]), unc


def simulate_sequence(model, cols, env, seq, rev_map, soil_base=0.65, slope=0.5):
    ndvis, ets, bares, revs, uncs = [], [], [], [], []
    p1, p2 = seq[-1], seq[-2] if len(seq) > 1 else seq[-1]
    for c in seq:
        ndvi, et, bare, unc = predict_with_uncertainty(model, cols, env, c, p1, p2)
        ndvis.append(ndvi)
        ets.append(et)
        bares.append(bare)
        revs.append(rev_map.get(c, 250.0) * (ndvi / 0.55))
        uncs.append(unc)
        p2, p1 = p1, c

    mean_et = float(np.mean(ets))
    mean_rev = float(np.mean(revs))
    mean_bare = float(np.mean(bares))
    mean_ndvi = float(np.mean(ndvis))
    legume_bonus = 0.08 if 5 in seq or 36 in seq else 0.0
    soil_score = float(np.clip(soil_base + legume_bonus - 0.03 * mean_bare, 0.1, 1.0))
    erosion_idx = float(np.clip((mean_bare / 6.0) * (1.0 + slope / 5.0), 0.05, 1.0))
    return [
        round(mean_et, 1),
        round(mean_rev, 2),
        round(soil_score, 3),
        round(erosion_idx, 3),
        round(mean_ndvi, 3),
        round(float(np.mean(uncs)), 3),
    ]


def main(db="farm.db", out="web"):
    os.makedirs(out, exist_ok=True)
    model, cols, cv = train(db)
    rev_map = economics(db)

    con = sqlite3.connect(db)
    cells = pd.read_sql("SELECT * FROM cells", con)
    feats = pd.read_sql(
        "SELECT cell_id, AVG(precip_gs) AS precip_gs, AVG(t2m_gs) AS t2m_gs, AVG(sm_root_gs) AS sm_root_gs FROM features GROUP BY cell_id",
        con
    )
    con.close()

    merged = cells.merge(feats, on="cell_id", how="left")
    out_cells = {}
    for _, r in merged.iterrows():
        env = {
            "precip_gs": float(r.get("precip_gs") or 380.0),
            "t2m_gs": float(r.get("t2m_gs") or 22.0),
            "sm_root_gs": float(r.get("sm_root_gs") or 0.22),
            "clay_surf": float(r.get("clay_surf") or 22.0),
            "soil_carbon_surf": float(r.get("soil_carbon_surf") or 1.4),
            "slope_deg": float(r.get("slope_deg") or 0.5),
        }
        sc_vals = {}
        for sid, (_, seq) in SCENARIOS.items():
            sc_vals[sid] = simulate_sequence(model, cols, env, seq, rev_map, slope=env["slope_deg"])
        out_cells[str(r["cell_id"])] = sc_vals

    payload = {"meta": {"cv": cv, "scenarios": {k: v[0] for k, v in SCENARIOS.items()}}, "cells": out_cells}
    with open(os.path.join(out, "cell_scenarios.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f)
    print("wrote", os.path.join(out, "cell_scenarios.json"))


def predict_from_latlon(lat, lon, has_well=False, available_crops=None, db="farm.db", scenarios_json="web/cell_scenarios.json", profile="water_saver"):
    if not os.path.exists(db):
        return {"status": "outside"}

    con = sqlite3.connect(db)
    cells = pd.read_sql("SELECT * FROM cells", con)
    kx = 111.32 * np.cos(np.radians(lat))
    dist = np.sqrt(((cells["lon"] - lon) * kx) ** 2 + ((cells["lat"] - lat) * 110.57) ** 2)
    idx = dist.idxmin()
    min_dist = float(dist.loc[idx])

    if min_dist > 5.0:
        con.close()
        return {"status": "outside", "distance_km": round(min_dist, 2)}

    cid = str(cells.loc[idx, "cell_id"])
    cell = cells.loc[idx]

    depth_m = float(cell["gw_depth_m"]) if "gw_depth_m" in cell and pd.notna(cell["gw_depth_m"]) else 45.0
    trend_ft = float(cell["gw_trend_ft_yr"]) if "gw_trend_ft_yr" in cell and pd.notna(cell["gw_trend_ft_yr"]) else 1.5
    well_dist = float(cell["nearest_well_km"]) if "nearest_well_km" in cell and pd.notna(cell["nearest_well_km"]) else 2.1
    con.close()

    if not os.path.exists(scenarios_json):
        main(db, os.path.dirname(scenarios_json) or "web")

    with open(scenarios_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    raw_scenarios = data["cells"].get(cid)
    if not raw_scenarios:
        return {"status": "outside", "distance_km": round(min_dist, 2)}

    w, _ = ahp(matrix_from_sliders(PROFILES[profile]))
    base = raw_scenarios["A_current"]
    sign = [-1, 1, 1, -1, 1]

    base_yields = {24: 40.0, 4: 80.0, 1: 150.0, 5: 55.0, 36: 4.5}
    to_qx_ha = {24: 0.6725, 4: 0.6277, 1: 0.6277, 5: 0.6725, 36: 22.417}

    detailed_results = {}
    for sid, vals in raw_scenarios.items():
        tot_score = sum(w[i] * float(np.clip(sign[i] * (vals[i] - base[i]) / (0.30 * abs(base[i]) + 1e-9), -1, 1)) for i in range(5))
        vigor_factor = vals[4] / 0.55
        harvest_breakdown = []
        for code in SCENARIOS[sid][1]:
            if code == 61:
                harvest_breakdown.append({"crop": "Fallow", "expected_yield_metric": "0 qx/ha"})
            else:
                y_qx = round(base_yields[code] * vigor_factor * to_qx_ha[code], 1)
                harvest_breakdown.append({"crop": CROPS[code], "expected_yield_metric": f"{y_qx} qx/ha"})

        detailed_results[sid] = {
            "name": SCENARIOS[sid][0],
            "score": round(tot_score, 3),
            "expected_harvest": harvest_breakdown,
            "criteria": {
                "water_use_mm": vals[0],
                "income_usd_ac": vals[1],
                "soil_score": vals[2],
                "erosion_index": vals[3],
                "vigor_ndvi": vals[4],
                "uncertainty": vals[5],
            },
        }

    if has_well:
        if trend_ft > 2.0:
            well_advice = f"Active well detected, but water table is dropping rapidly ({trend_ft:.2f} ft/yr). Avoid high-water alfalfa; prioritize deficit-irrigated wheat/sorghum."
        else:
            well_advice = f"Active well detected with manageable aquifer trend ({trend_ft:.2f} ft/yr at {depth_m:.1f} m depth). Supplemental irrigation is viable."
    else:
        if depth_m > 75.0 or trend_ft > 2.5:
            well_advice = f"No well on site. Deep aquifer ({depth_m:.1f} m) and rapid decline ({trend_ft:.2f} ft/yr) make drilling high-risk; adopt drought-hardy dryland rotations."
        else:
            well_advice = f"No well on site. Nearest monitored well is {well_dist:.1f} km away at {depth_m:.1f} m depth; hydrogeological conditions permit drilling."

    return {
        "status": "ok",
        "cell_id": cid,
        "distance_km": round(min_dist, 2),
        "groundwater_and_well": {
            "has_well": has_well,
            "estimated_water_depth_m": round(depth_m, 1),
            "water_level_trend_ft_yr": round(trend_ft, 2),
            "nearest_well_distance_km": round(well_dist, 2),
            "advice": well_advice,
        },
        "scenarios": detailed_results,
    }


def fetch_global_climate_soil(lat, lon):
    env = {
        "precip_gs": 320.0,
        "t2m_gs": 21.5,
        "sm_root_gs": 0.21,
        "clay_surf": 24.0,
        "soil_carbon_surf": 1.2,
        "slope_deg": 0.8,
    }
    try:
        url = (
            f"https://archive-api.open-meteo.com/v1/archive?latitude={lat:.4f}&longitude={lon:.4f}"
            "&start_date=2023-03-01&end_date=2023-09-30"
            "&daily=precipitation_sum,temperature_2m_mean&timezone=auto"
        )
        req = urllib.request.urlopen(url, timeout=6)
        js = json.loads(req.read().decode("utf-8"))
        daily = js.get("daily", {})
        pr = [x for x in daily.get("precipitation_sum", []) if x is not None]
        tm = [x for x in daily.get("temperature_2m_mean", []) if x is not None]
        if pr:
            env["precip_gs"] = float(np.sum(pr))
        if tm:
            env["t2m_gs"] = float(np.mean(tm))
        env["sm_root_gs"] = float(np.clip(0.10 + (env["precip_gs"] / 1800.0), 0.08, 0.42))
    except Exception:
        pass
    return env


def predict_anywhere_world(lat, lon, crop_0=24, crop_1=4, crop_2=61, has_well=False, available_crops=None, profile="water_saver"):
    if not os.path.exists("rf_global_model.pkl"):
        if os.path.exists("farm.db"):
            train("farm.db")
        else:
            raise FileNotFoundError("rf_global_model.pkl and farm.db are both missing.")

    bundle = joblib.load("rf_global_model.pkl")
    model, cols = bundle["model"], bundle["cols"]
    rev_ref = economics("farm.db") if os.path.exists("farm.db") else {24: 260.0, 4: 340.0, 1: 680.0, 5: 520.0, 36: 720.0, 61: 0.0}
    env = fetch_global_climate_soil(lat, lon)

    raw_scenarios = {}
    for sid, (_, seq) in SCENARIOS.items():
        custom_seq = [crop_0] + seq[1:] if sid == "A_current" else seq
        raw_scenarios[sid] = simulate_sequence(model, cols, env, custom_seq, rev_ref, slope=env["slope_deg"])

    w, _ = ahp(matrix_from_sliders(PROFILES[profile]))
    base = raw_scenarios["A_current"]
    sign = [-1, 1, 1, -1, 1]

    base_yields = {24: 40.0, 4: 80.0, 1: 150.0, 5: 55.0, 36: 4.5}
    to_qx_ha = {24: 0.6725, 4: 0.6277, 1: 0.6277, 5: 0.6725, 36: 22.417}
    ky_factor = {24: 1.0, 4: 0.9, 1: 1.25, 5: 0.85, 36: 1.1, 61: 0.0}
    water_need = {24: 350.0, 4: 320.0, 1: 500.0, 5: 400.0, 36: 650.0, 61: 0.0}

    detailed_results = {}
    for sid, vals in raw_scenarios.items():
        tot_score = sum(w[i] * float(np.clip(sign[i] * (vals[i] - base[i]) / (0.30 * abs(base[i]) + 1e-9), -1, 1)) for i in range(5))
        vigor_factor = vals[4] / 0.55

        harvest_breakdown = []
        adj_incomes = []
        for code in SCENARIOS[sid][1]:
            if code == 61:
                harvest_breakdown.append({"crop": "Fallow", "expected_yield_metric": "0 qx/ha"})
                adj_incomes.append(0.0)
            else:
                if has_well:
                    water_stress_mult = 1.0
                else:
                    supply_ratio = min(1.0, (env["precip_gs"] + 80.0) / water_need[code])
                    water_stress_mult = max(0.25, 1.0 - ky_factor[code] * (1.0 - supply_ratio))

                final_mult = vigor_factor * water_stress_mult
                y_qx = round(base_yields[code] * final_mult * to_qx_ha[code], 1)
                harvest_breakdown.append({
                    "crop": CROPS[code],
                    "expected_yield_metric": f"{y_qx} qx/ha",
                })
                adj_incomes.append(rev_ref[code] * final_mult)

        vals_adj = list(vals)
        vals_adj[1] = round(float(np.mean(adj_incomes)), 2)

        detailed_results[sid] = {
            "name": SCENARIOS[sid][0],
            "score": round(tot_score, 3),
            "expected_harvest": harvest_breakdown,
            "criteria": {
                "water_use_mm": vals_adj[0],
                "income_usd_ac": vals_adj[1],
                "soil_score": vals_adj[2],
                "erosion_index": vals_adj[3],
                "vigor_ndvi": vals_adj[4],
                "uncertainty": vals_adj[5],
            },
        }

    match_note = f"Global live analysis via Open-Meteo (Season precip: {env['precip_gs']:.0f} mm | Temp: {env['t2m_gs']:.1f}°C)."
    if available_crops and len(available_crops) > 0:
        avail_set = set(available_crops)
        exact_matches = {sid: res for sid, res in detailed_results.items() if avail_set.issubset(set(SCENARIOS[sid][1]))}
        partial_matches = {sid: res for sid, res in detailed_results.items() if len(avail_set.intersection(set(SCENARIOS[sid][1]))) > 0}
        if exact_matches:
            detailed_results = exact_matches
        elif partial_matches:
            detailed_results = partial_matches

    ranked = sorted(detailed_results.items(), key=lambda x: x[1]["score"], reverse=True)
    return {
        "status": "ok",
        "seed_match_note": match_note,
        "best_recommendation": ranked[0][1]["name"],
        "scenarios": dict(ranked),
    }


if __name__ == "__main__":
    main()
