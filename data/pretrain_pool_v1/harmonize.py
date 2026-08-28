#!/usr/bin/env python
"""Harmonize pretrain-pool raw sources -> unified 10-channel daily schema.

Schema (dynamic): do, chla_ugl, temp, tn, tp, discharge_m3s, par, phyco, fdom, chla_rfu
Rule: NO interpolation. Sub-daily -> DAILY MEAN (downsample), missing days stay NaN.
QC: where a source ships flags, mask flagged-bad BEFORE aggregation.
Each source -> harmonized/<site_id>.csv with columns [date] + 10 channels.
Also writes harmonized/_manifest.csv (site_id, body_type, climate, n_days, coverage).

Landed sources handled here: NWIS (warm river), GLOS obs_117 (temperate river),
FCR (reservoir). NERRS added once its raw files land (see harmonize_nerrs()).
Run: codebase/.venv/bin/python harmonize.py
"""
import os, glob
import numpy as np, pandas as pd
from io import StringIO

POOL = os.path.dirname(os.path.abspath(__file__))
RAW  = os.path.join(POOL, "raw")
OUT  = os.path.join(POOL, "harmonized")
os.makedirs(OUT, exist_ok=True)

CHANNELS = ["do","chla_ugl","temp","tn","tp","discharge_m3s","par","phyco","fdom","chla_rfu"]

# Date policy (user 2026-08-28): NATIVE per-site spans (options 1+3). New diverse
# sources naturally fall in 2020-2026; LakeBed keeps its native range as backbone.
# No strict clip -- 14-day windows are era-independent. Optional guard rails only.
DATE_MIN = pd.Timestamp("2000-01-01")  # loose sanity bounds, not an alignment clip
DATE_MAX = pd.Timestamp("2026-12-31")

def _daily(df, tcol, extra_cols=None):
    """df has a datetime col tcol + numeric channel cols -> daily mean, NaN days kept.
    Grid spans each site's OWN min..max date (native span); missing days = NaN,
    no interpolation. DATE_MIN/MAX are loose sanity bounds only.
    extra_cols: optional list of additional numeric columns (e.g. salinity) to
    daily-average and carry through alongside CHANNELS; NOT part of CHANNELS."""
    extra_cols = extra_cols or []
    df = df.copy()
    dt = pd.to_datetime(df[tcol], errors="coerce", utc=True).dt.tz_localize(None)
    df["date"] = dt.dt.date
    df = df.dropna(subset=["date"])
    df = df[(dt>=DATE_MIN)&(dt<=DATE_MAX)]
    # NEGATIVE-MEANS GUARD: every channel here is physically >=0 (concentrations,
    # fluorescence, discharge, PAR). Sensor noise/errors produce impossible negatives
    # (e.g. GLOS phyco -0.12, LakeBed GL4 chla -5579). Mask <0 -> NaN BEFORE aggregation
    # so they neither survive nor bias a daily mean. NOT interpolation -- just dropping
    # physically-invalid readings.
    for c in CHANNELS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").mask(lambda s: s < 0)
    for c in extra_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").mask(lambda s: s < 0)
    agg_cols = [c for c in CHANNELS if c in df.columns] + [c for c in extra_cols if c in df.columns]
    g = df.groupby("date")[agg_cols].mean()
    if len(g)==0:
        g = g.reindex([])
    else:
        idx = pd.date_range(g.index.min(), g.index.max(), freq="D").date  # native span
        g = g.reindex(idx)
    g.index.name = "date"
    for c in CHANNELS:
        if c not in g.columns: g[c] = np.nan
    out_cols = CHANNELS + [c for c in extra_cols if c in g.columns]
    return g[out_cols].reset_index()

def _write(site_id, daily, body_type, climate, rows, reserve=""):
    daily.to_csv(os.path.join(OUT, f"{site_id}.csv"), index=False)
    cov = {c: round(100*daily[c].notna().mean(),1) for c in CHANNELS}
    rows.append(dict(site_id=site_id, body_type=body_type, climate=climate, reserve=reserve,
                     n_days=len(daily),
                     do_cov=cov["do"], chla_cov=cov["chla_ugl"], temp_cov=cov["temp"]))
    print(f"  wrote {site_id:22} days={len(daily):5} do%={cov['do']:5} chla%={cov['chla_ugl']:5} temp%={cov['temp']:5}")

# ---------- NWIS (rdb) ----------
def harmonize_nwis(rows):
    for f in glob.glob(os.path.join(RAW,"nwis","pilot_*.rdb")):
        lines=[l for l in open(f) if not l.startswith("#")]
        df=pd.read_csv(StringIO("".join(lines)),sep="\t",low_memory=False)
        df=df.drop(index=0)  # drop the '5s/15s' format row
        ren={}
        for c in df.columns:
            if c.endswith("_cd"): continue
            if c.endswith("_00010"): ren[c]="temp"
            elif c.endswith("_00060"): ren[c]="discharge_m3s"
            elif c.endswith("_00300"): ren[c]="do"
        df=df.rename(columns=ren)
        for c in ["temp","do","discharge_m3s"]:
            if c in df: df[c]=pd.to_numeric(df[c],errors="coerce")
        if "discharge_m3s" in df: df["discharge_m3s"]=df["discharge_m3s"]*0.0283168  # cfs->m3/s
        site=str(df["site_no"].iloc[0])
        daily=_daily(df,"datetime")
        _write(f"nwis_{site}",daily,"river","warm",rows)

# ---------- GLOS ERDDAP (csv, units row 2) ----------
def harmonize_glos(rows):
    """GLOS ERDDAP schemas vary per dataset -> auto-detect columns by ERDDAP CF names.
    Chl-a may arrive as mass_concentration (kg/m3->ug/L) or chlorophyll_fluorescence (RFU)."""
    def pick(cols, *cands):
        for c in cands:
            if c in cols: return c
        return None
    for f in sorted(glob.glob(os.path.join(RAW,"glos","pilot_*.csv"))):
        df=pd.read_csv(f,skiprows=[1])  # row2 = units
        cols=set(df.columns)
        tc =pick(cols,"sea_surface_temperature","sea_water_temperature_1")
        dc =pick(cols,"mass_concentration_of_oxygen_in_sea_water",
                      "mass_concentration_of_oxygen_in_sea_water_1")
        chu=pick(cols,"mass_concentration_of_chlorophyll_in_sea_water")
        chr=pick(cols,"chlorophyll_fluorescence")
        pc =pick(cols,"phycocyanin_fluorescence")
        if tc:  df["temp"]=pd.to_numeric(df[tc],errors="coerce")-273.15        # K->C
        if dc:  df["do"]=pd.to_numeric(df[dc],errors="coerce")*1000            # kg/m3->mg/L
        if chu: df["chla_ugl"]=pd.to_numeric(df[chu],errors="coerce")*1e6      # kg/m3->ug/L
        if chr: df["chla_rfu"]=pd.to_numeric(df[chr],errors="coerce")          # RFU as-is
        if pc:  df["phyco"]=pd.to_numeric(df[pc],errors="coerce")
        did=os.path.basename(f).replace("pilot_river_","").replace(".csv","")
        daily=_daily(df,"time")
        _write(f"glos_{did}",daily,"river","temperate",rows)

# ---------- FCR (EDI catwalk, EXO + Flag_ QC) ----------
def harmonize_fcr(rows):
    f=os.path.join(POOL,"fcre-waterquality_2018_2025.csv")
    if not os.path.exists(f):
        print("  FCR file not present, skip"); return
    use=["DateTime","EXOTemp_C_1","EXODO_mgL_1","EXOChla_ugL_1","EXOChla_RFU_1",
         "EXOBGAPC_ugL_1","EXOfDOM_QSU_1",
         "Flag_EXODO_mgL_1","Flag_EXOChla_ugL_1","Flag_EXOTemp_C_1",
         "Flag_EXOBGAPC_ugL_1","Flag_EXOfDOM_QSU_1"]
    df=pd.read_csv(f,usecols=lambda c:c in use,low_memory=False)
    def mask(val,flag):
        v=pd.to_numeric(df[val],errors="coerce")
        if flag in df.columns:
            fl=df[flag].astype(str)
            # SWMP/EDI flag convention: negative flag codes = rejected/suspect
            bad=fl.str.contains("-3|-2|-4",regex=True,na=False)
            v=v.mask(bad)
        return v
    df["temp"]=mask("EXOTemp_C_1","Flag_EXOTemp_C_1")
    df["do"]=mask("EXODO_mgL_1","Flag_EXODO_mgL_1")
    df["chla_ugl"]=mask("EXOChla_ugL_1","Flag_EXOChla_ugL_1")
    df["chla_rfu"]=pd.to_numeric(df["EXOChla_RFU_1"],errors="coerce")
    df["phyco"]=mask("EXOBGAPC_ugL_1","Flag_EXOBGAPC_ugL_1")
    df["fdom"]=mask("EXOfDOM_QSU_1","Flag_EXOfDOM_QSU_1")
    daily=_daily(df,"DateTime")
    _write("fcr_site50",daily,"reservoir","temperate",rows)

# ---------- NERRS-SWMP (activates when raw/nerrs/ has WQ files) ----------
# SWMP WQ CSV verified columns: StationCode, DateTimeStamp, Temp, F_Temp, SpCond,
# F_SpCond, Sal, F_Sal, DO_pct, F_DO_pct, DO_mgl, F_DO_mgl, Depth, pH, F_pH, Turb,
# F_Turb, ChlFluor, F_ChlFluor. Flags are angle-bracket codes: <0>/<1..> = accepted,
# negative (<-2> missing, <-3> rejected, <-4> outside range, <-5> ...) = drop.
# Reserve climate: GTM (FL ~30N) & MAR (TX ~28N) = warm/subtropical; HEE (HI 21N) = tropical.
NERRS_CLIMATE={"GTM":"warm","MAR":"warm","HEE":"tropical"}
def _swmp_mask(df, val, flag):
    v=pd.to_numeric(df[val],errors="coerce")
    if flag in df.columns:
        fl=df[flag].astype(str)
        bad=fl.str.contains(r"<-[2-9]",regex=True,na=False)  # negative reject/missing codes
        v=v.mask(bad)
    return v
def harmonize_nerrs(rows):
    allf=glob.glob(os.path.join(RAW,"nerrs","**","*.csv"),recursive=True)
    # keep only continuous WQ files for the 3 target reserves; drop NUT (incl. wqb*nut)
    files=sorted(f for f in allf
                 if os.path.basename(f)[:3].lower() in ("gtm","hee","mar")
                 and "wq" in os.path.basename(f)[3:8].lower()
                 and "nut" not in os.path.basename(f).lower())
    if not files:
        print("  no raw/nerrs WQ files yet, skip (drop GTM/MAR/HEE *WQ*.csv there + rerun)")
        return
    # group multi-year files per station code (first 7 chars, e.g. gtmpcwq)
    from collections import defaultdict
    groups=defaultdict(list)
    for f in files:
        code=os.path.basename(f)[:7].lower()
        groups[code].append(f)
    for code,fs in sorted(groups.items()):
        parts=[]
        for f in sorted(fs):
            try: parts.append(pd.read_csv(f,low_memory=False))
            except Exception as e: print(f"    !! {os.path.basename(f)}: {e}")
        if not parts: continue
        df=pd.concat(parts,ignore_index=True)
        # tolerate case/whitespace in headers
        df.columns=[c.strip() for c in df.columns]
        tcol=next((c for c in df.columns if c.lower()=="datetimestamp"),None)
        if tcol is None: print(f"    !! {code}: no DateTimeStamp"); continue
        df["temp"]=_swmp_mask(df,"Temp","F_Temp")       if "Temp" in df.columns else np.nan
        df["do"]=_swmp_mask(df,"DO_mgl","F_DO_mgl")     if "DO_mgl" in df.columns else np.nan
        df["chla_ugl"]=_swmp_mask(df,"ChlFluor","F_ChlFluor") if "ChlFluor" in df.columns else np.nan
        df["salinity"]=_swmp_mask(df,"Sal","F_Sal")     if "Sal" in df.columns else np.nan
        reserve=code[:3].upper()
        clim=NERRS_CLIMATE.get(reserve,"warm")
        daily=_daily(df,tcol,extra_cols=["salinity"])
        _write(f"nerrs_{code}",daily,"estuary",clim,rows,reserve=reserve)

# ---------- LakeBed HF (subsampled spanning lakes, copied into raw/lakebed) ----------
# Cols: no3, chla, do, fdom, temp, datetime, lake_id, lake_name, ...
# chla assumed ug/L. GL4 (Green Lake 4) chla sensor is BAD (verified range -5579..1365
# on an alpine oligotrophic lake) -> null its chla, keep DO/temp/fdom.
LAKEBED_BAD_CHLA={"GL4"}
def harmonize_lakebed(rows):
    """HF sensor file = dense do/temp/fdom/chla; LF grab file = sparse tn/tp (+chla/do).
    Merge both into one daily frame (concat rows -> daily mean; sparse LF days masked,
    NO interpolation) so TP is present -> trophic can be computed (fixes the bucketing bug)."""
    for f in sorted(glob.glob(os.path.join(RAW,"lakebed","*_HF_*.csv"))):
        code=os.path.basename(f).split("_HF")[0]
        hf=pd.read_csv(f)
        if "datetime" not in hf.columns: continue
        parts=[]
        h=pd.DataFrame({"datetime":hf["datetime"]})
        h["do"]=pd.to_numeric(hf.get("do"),errors="coerce")
        h["temp"]=pd.to_numeric(hf.get("temp"),errors="coerce")
        h["fdom"]=pd.to_numeric(hf.get("fdom"),errors="coerce")
        if "chla" in hf.columns and code not in LAKEBED_BAD_CHLA:
            h["chla_ugl"]=pd.to_numeric(hf["chla"],errors="coerce")
        parts.append(h)
        lf_path=f.replace("_HF_","_LF_")
        if os.path.exists(lf_path):
            lf=pd.read_csv(lf_path)
            if "datetime" in lf.columns:
                l=pd.DataFrame({"datetime":lf["datetime"]})
                for src,dst in [("do","do"),("temp","temp"),("tn","tn"),("tp","tp")]:
                    if src in lf.columns: l[dst]=pd.to_numeric(lf[src],errors="coerce")
                if "chla" in lf.columns and code not in LAKEBED_BAD_CHLA:
                    l["chla_ugl"]=pd.to_numeric(lf["chla"],errors="coerce")
                parts.append(l)
        d=pd.concat(parts,ignore_index=True)
        daily=_daily(d,"datetime")
        # thermal + trophic assigned authoritatively in build_descriptors; placeholder here
        _write(f"lakebed_{code}",daily,"lake","",rows)

# ---------- static descriptors + partition assignment ----------
# THERMAL CLASSIFICATION -- manuscript AI_Engineering_journal_Draft §3.3.1:
# metric = Ts(90), the 90th percentile of observed surface water temperature over the
# record (upper-tail thermal exposure, cited climate-extreme metric [38]). NOT the mean.
# Cuts: Cold Ts90<4 | Cool 4<=Ts90<25 | Warm 25<=Ts90<28 | Hot Ts90>=28. (deg C)
def thermal_class(ts90):
    if pd.isna(ts90): return "unknown"
    if ts90<4:  return "Cold"
    if ts90<25: return "Cool"
    if ts90<28: return "Warm"
    return "Hot"
# TROPHIC -- recovered from codebase-code-only/classify_lake_climate.py (manuscript
# §3.3.2). MEAN TP (ug/L) thresholds, NOT chla: <10 Oligo | <30 Meso | <100 Eu | >=100
# Hyper. Validated 6/6 vs manuscript Table 3. Requires a TP source (lake LF tp; else unknown).
def trophic_class_tp(mean_tp):
    if pd.isna(mean_tp): return "unknown"
    if mean_tp<10:  return "oligo"
    if mean_tp<30:  return "meso"
    if mean_tp<100: return "eu"
    return "hyper"
def build_descriptors():
    rows=[]
    for f in glob.glob(os.path.join(OUT,"*.csv")):
        b=os.path.basename(f)
        if b.startswith("_"): continue
        d=pd.read_csv(f)
        temp=pd.to_numeric(d["temp"],errors="coerce")
        ts90=temp.quantile(0.90)
        chla_med=pd.to_numeric(d["chla_ugl"],errors="coerce").median()
        mean_tp=pd.to_numeric(d["tp"],errors="coerce").mean() if "tp" in d.columns else np.nan
        rows.append(dict(site_id=b[:-4],
                         ts90=round(ts90,2) if pd.notna(ts90) else np.nan,
                         temp_mean=round(temp.mean(),2) if pd.notna(temp.mean()) else np.nan,
                         mean_tp=round(mean_tp,2) if pd.notna(mean_tp) else np.nan,
                         chla_median=round(chla_med,2) if pd.notna(chla_med) else np.nan,
                         climate=thermal_class(ts90),
                         trophic=trophic_class_tp(mean_tp)))
    return pd.DataFrame(rows)

def main():
    rows=[]
    print("NWIS:");  harmonize_nwis(rows)
    print("GLOS:");  harmonize_glos(rows)
    print("FCR:");   harmonize_fcr(rows)
    print("NERRS:"); harmonize_nerrs(rows)
    print("LAKEBED:"); harmonize_lakebed(rows)
    man=pd.DataFrame(rows)
    man.to_csv(os.path.join(OUT,"_manifest.csv"),index=False)
    print("\nmanifest:\n",man.to_string(index=False))
    # descriptors + partition (type x thermal x trophic) for the balanced sampler.
    # THERMAL/TROPHIC come from build_descriptors (Ts90 + provisional trophic), which is
    # the manuscript-aligned authority -- override any placeholder climate in the manifest.
    desc=build_descriptors()
    man2=man.drop(columns=["climate"]).merge(
        desc[["site_id","ts90","temp_mean","mean_tp","chla_median","climate","trophic"]],
        on="site_id",how="left")
    # PARTITION AXES (user decision 2026-08-28): body_type x thermal (Ts90). Trophic is
    # NOT a partition key -- it stays a static/conditioning feature (kept in descriptors),
    # available cross-type where TP exists (lakes, Tolo target). This makes the estuary TP
    # gap irrelevant to grouping: Tolo (estuary|Hot) matches GTM/MAR (estuary|Hot) by
    # type+thermal, the generalizability angle (unseen water body of a seen type/climate).
    man2["partition"]=man2["body_type"]+"|"+man2["climate"]
    man2.to_csv(os.path.join(OUT,"_descriptors.csv"),index=False)
    print("\ndescriptors + partitions:\n",
          man2[["site_id","body_type","climate","trophic","temp_mean","chla_median","partition"]].to_string(index=False))
    print("\npartition counts (imbalance view):")
    print(man2["partition"].value_counts().to_string())

if __name__=="__main__":
    main()
