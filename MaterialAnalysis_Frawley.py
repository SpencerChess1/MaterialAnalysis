# MaterialAnalysis_Frawley.py
# Streamlit app for bit hardfacing comparison using Blade Map
# Δ = Run0 - Run1 (positive = good). Δ < 0 are EXCLUDED from combined averages & overview.
# Views: Blade Map, Individual SN tables, Overview, Sanity Check, Winner

import re
from typing import Dict, Tuple
import numpy as np
import pandas as pd
import streamlit as st

MM_TO_IN = 0.0393700787402

MATERIALS = ["Enduro FS", "ZG Rod", "AM Rod", "NiCar Rod"]
MAP_COL = {
    "Enduro FS": "Enduro Blades",
    "ZG Rod": "ZG Blades",
    "AM Rod": "AM Blades",
    "NiCar Rod": "NiCar Blades",
}

# -------------------------
# Parsing helpers
# -------------------------
_re_pair = re.compile(r"B\s*([1-6])\s*,\s*B\s*([1-6])", re.I)
_re_key  = re.compile(r"(?P<base>B[1-6]_(Front|Top|Back))\s*:", re.I)

def parse_blade_pair(text: str) -> Tuple[int, int] | None:
    if not isinstance(text, str):
        return None
    m = _re_pair.search(text.replace(" ", ""))
    if m:
        return int(m.group(1)), int(m.group(2))
    return None

def parse_sheet_key(s: str) -> tuple[str | None, int | None]:
    """
    Accepts names like:
      A310516_Run 0(Report 2)
      A310516 Run 1
      A310516-Run 0
    Returns (base_sn, run_idx) or (None, None)
    """
    if not isinstance(s, str) or not s.strip():
        return None, None
    name = s.replace("\u00A0", " ").strip()
    m = re.match(r"^\s*(?P<sn>[A-Za-z0-9]+)\s*[_\-\s]?Run\s*(?P<run>[01])\b", name, flags=re.I)
    if not m:
        return None, None
    base = m.group("sn").strip()
    run_idx = int(m.group("run"))
    return base, run_idx

def read_name_dev_sheet(df: pd.DataFrame) -> Dict[str, float]:
    """
    SN data tabs: header is on row 6 (index 5), and column D ('Dev.') is the deviation.
    We read column A ('Name') and column D ('Dev.') starting from row 7.
    If that pattern is not found, we fall back to a tolerant detector.
    Returns: dict 'B#_Pos' -> average deviation (mm).
    """
    if df.empty:
        return {}

    # Preferred fixed layout
    try:
        if df.shape[1] >= 4:
            # If already read with header=5, columns should be named "Name", "...", "...", "Dev." etc.
            cols_lower = [str(c).strip().lower() for c in df.columns]
            if ("name" in cols_lower) and any("dev" in c for c in cols_lower):
                name_col = df.columns[cols_lower.index("name")]
                # find the first column that contains "dev"
                dev_col = None
                for i, c in enumerate(cols_lower):
                    if "dev" in c:
                        dev_col = df.columns[i]
                        break
                if dev_col is not None:
                    sub = df[[name_col, dev_col]].copy()
                    sub.columns = ["name", "dev"]
                    sub["name"] = sub["name"].astype(str).fillna("")
                    sub["dev"]  = pd.to_numeric(sub["dev"], errors="coerce")
                    mask = sub["name"].str.contains("_", case=False) & sub["name"].str.contains(":", case=False)
                    sub = sub[mask].dropna(subset=["dev"])
                    if not sub.empty:
                        basekey = sub["name"].str.extract(_re_key).iloc[:, 0]
                        good = basekey.notna()
                        if good.any():
                            grp = pd.DataFrame({"k": basekey[good].str.strip(), "v": sub.loc[good, "dev"].astype(float)})
                            return grp.groupby("k")["v"].mean().to_dict()
    except Exception:
        pass

    # Fallback tolerant detector
    name_col = None
    for c in df.columns:
        s = df[c].astype(str).fillna("")
        if s.str.contains("_", case=False).any() and s.str.contains(":", case=False).any():
            name_col = c
            break
    num_col = None
    for c in df.columns:
        if pd.to_numeric(df[c], errors="coerce").notna().sum() > 0:
            num_col = c
            break
    if name_col is None or num_col is None:
        return {}
    name = df[name_col].astype(str).fillna("")
    dev  = pd.to_numeric(df[num_col], errors="coerce")
    mask = name.str.contains("_", case=False) & name.str.contains(":", case=False)
    name = name[mask]
    dev  = dev[mask]
    basekey = name.str.extract(_re_key).iloc[:, 0]
    good = basekey.notna() & dev.notna()
    if not good.any():
        return {}
    grp = pd.DataFrame({"k": basekey[good].str.strip(), "v": dev[good].astype(float)})
    return grp.groupby("k")["v"].mean().to_dict()

def build_delta(d0: Dict[str, float], d1: Dict[str, float]) -> Dict[str, float]:
    # Δ = Run0 - Run1, only for keys common to both
    keys = set(d0).intersection(d1)
    return {k: d0[k] - d1[k] for k in keys}

def pair_average(dict_vals: Dict[str, float], b1: int, b2: int, pos: str) -> float:
    v1 = dict_vals.get(f"B{b1}_{pos}")
    v2 = dict_vals.get(f"B{b2}_{pos}")
    vals = [v for v in [v1, v2] if isinstance(v, (int, float))]
    if not vals:
        return 0.0
    return float(np.mean(vals))

def pair_average_nonneg(dict_vals: Dict[str, float], b1: int, b2: int, pos: str) -> float:
    """Average of two blades for a position, excluding negative deltas."""
    v1 = dict_vals.get(f"B{b1}_{pos}")
    v2 = dict_vals.get(f"B{b2}_{pos}")
    vals = []
    for v in (v1, v2):
        if isinstance(v, (int, float)) and v >= 0:
            vals.append(v)
    if not vals:
        return 0.0
    return float(np.mean(vals))

def negative_counts_per_point(df0: pd.DataFrame, df1: pd.DataFrame) -> Dict[str, int]:
    """
    Count rows where Δ < 0 for each position. Uses header=5 assumption when available,
    otherwise falls back to tolerant matching.
    """
    def extract_name_dev(df: pd.DataFrame) -> pd.DataFrame:
        # Prefer by header names if present
        try:
            cols_lower = [str(c).strip().lower() for c in df.columns]
            if ("name" in cols_lower) and any("dev" in c for c in cols_lower):
                name_col = df.columns[cols_lower.index("name")]
                dev_col = None
                for i, c in enumerate(cols_lower):
                    if "dev" in c:
                        dev_col = df.columns[i]
                        break
                if dev_col is not None:
                    sub = df[[name_col, dev_col]].copy()
                    sub.columns = ["name", "dev"]
                    sub["name"] = sub["name"].astype(str).fillna("")
                    sub["dev"]  = pd.to_numeric(sub["dev"], errors="coerce")
                    return sub.dropna(subset=["dev"])
        except Exception:
            pass
        # Fallback
        name_col = None
        for c in df.columns:
            s = df[c].astype(str).fillna("")
            if s.str.contains("_", case=False).any() and s.str.contains(":", case=False).any():
                name_col = c; break
        num_col = None
        for c in df.columns:
            if pd.to_numeric(df[c], errors="coerce").notna().sum() > 0:
                num_col = c; break
        if name_col is None or num_col is None:
            return pd.DataFrame(columns=["name","dev"])
        out = pd.DataFrame({
            "name": df[name_col].astype(str).fillna(""),
            "dev":  pd.to_numeric(df[num_col], errors="coerce")
        }).dropna(subset=["dev"])
        return out

    a = extract_name_dev(df0)
    b = extract_name_dev(df1)
    if a.empty or b.empty:
        return {"Front": 0, "Top": 0, "Back": 0}

    m = pd.merge(a, b, on="name", suffixes=("0","1"))
    m["delta"] = m["dev0"] - m["dev1"]
    m["pos"] = m["name"].str.extract(r"B[1-6]_(Front|Top|Back)", expand=False)
    out = m[m["delta"] < 0].groupby("pos").size().reindex(["Front","Top","Back"]).fillna(0).astype(int).to_dict()
    for k in ["Front", "Top", "Back"]:
        out.setdefault(k, 0)
    return out

# -------------------------
# Blade map
# -------------------------
def read_blade_map(xls: pd.ExcelFile) -> Dict[str, Dict[str, Tuple[int, int]]]:
    """Returns: dict[SN][Material] -> (b1, b2) from 'BladeMap' sheet."""
    try:
        df = xls.parse("BladeMap")
    except Exception:
        return {}
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    if "SN" not in df.columns:
        return {}
    out: Dict[str, Dict[str, Tuple[int, int]]] = {}
    for _, row in df.iterrows():
        sn = str(row["SN"]).strip()
        if not sn:
            continue
        out.setdefault(sn, {})
        for mat in MATERIALS:
            col = MAP_COL[mat]
            if col in df.columns:
                pair = parse_blade_pair(str(row[col]))
                if pair:
                    out[sn][mat] = pair
    return out

def blade_map_raw_table(xls: pd.ExcelFile) -> pd.DataFrame:
    """Return a normalized display of the BladeMap sheet for the Blade Map view."""
    try:
        df = xls.parse("BladeMap")
    except Exception:
        return pd.DataFrame()
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    keep = ["SN"] + [MAP_COL[m] for m in MATERIALS if MAP_COL[m] in df.columns]
    return df[keep] if set(keep).issubset(df.columns) else df

# -------------------------
# Compute per SN
# -------------------------
def compute_for_sn(sn: str, ws0: pd.DataFrame, ws1: pd.DataFrame,
                   blade_map: Dict[str, Dict[str, Tuple[int, int]]]) -> dict:
    before = read_name_dev_sheet(ws0)
    after  = read_name_dev_sheet(ws1)
    delta  = build_delta(before, after)  # Δ = Run0 - Run1
    neg_counts = negative_counts_per_point(ws0, ws1)

    mat_results = {}
    if sn in blade_map:
        for mat, pair in blade_map[sn].items():
            b1, b2 = pair
            front = pair_average_nonneg(delta, b1, b2, "Front")
            top   = pair_average_nonneg(delta, b1, b2, "Top")
            back  = pair_average_nonneg(delta, b1, b2, "Back")
            # percent Δ = (Δ_avg / Run0_avg) * 100, using Run0 plain average
            f0 = pair_average(before, b1, b2, "Front")
            t0 = pair_average(before, b1, b2, "Top")
            b0 = pair_average(before, b1, b2, "Back")
            pctF = (front / f0 * 100.0) if f0 > 0 else 0.0
            pctT = (top   / t0 * 100.0) if t0 > 0 else 0.0
            pctB = (back  / b0 * 100.0) if b0 > 0 else 0.0
            mat_results[mat] = {
                "pair": (b1, b2),
                "mm": {"Front": front, "Top": top, "Back": back},
                "inch": {"Front": front*MM_TO_IN, "Top": top*MM_TO_IN, "Back": back*MM_TO_IN},
                "pct": {"Front": pctF, "Top": pctT, "Back": pctB},
            }
    return dict(before=before, after=after, delta=delta, neg_counts=neg_counts, mapped=mat_results)

def rank_colors(rank: int) -> str:
    if rank == 1:  # best
        return "#CCFFCC"  # light green
    if rank == 2:
        return "#FFF2CC"  # light yellow
    if rank == 3:
        return "#FFCCCC"  # light red
    return "#E6E6E6"      # gray

# -------------------------
# Streamlit UI
# -------------------------
st.set_page_config(page_title="Material Analysis (Frawley)", layout="wide")
st.title("Material Analysis – Hardfacing (Frawley)")

st.markdown(
"""
Upload a **single Excel workbook** that contains:
- One sheet named **`BladeMap`** with columns: `SN`, `Enduro Blades`, `ZG Blades`, `AM Blades`, `NiCar Blades` (values like `B1, B2`)
- Two sheets per serial number (bit) named like `A310516_Run 0(...)` and `A310516_Run 1(...)`.

**Δ = Run0 − Run1** (positive is good).  
Any **Δ < 0** is **excluded** from combined averages and from all overviews.
"""
)

uploaded = st.file_uploader("Upload Excel workbook (.xlsx)", type=["xlsx"])
if not uploaded:
    st.stop()

xls = pd.ExcelFile(uploaded)

# Build blade map + raw map table (for Blade Map view)
blade_map = read_blade_map(xls)
blade_map_raw = blade_map_raw_table(xls)

# Find pairs of Run 0 / Run 1
pairs: dict[str, list[pd.DataFrame | None]] = {}
for sh in xls.sheet_names:
    if sh.strip().lower() == "bladermap":
        continue
    base, runidx = parse_sheet_key(sh)
    if base is None or runidx is None:
        continue
    # SN tabs have header in row 6 (index 5)
    try:
        df = xls.parse(sh, header=5)  # promote row 6 as header (Name | ... | Dev. | ...)
    except Exception:
        df = xls.parse(sh, header=None)
    if base not in pairs:
        pairs[base] = [None, None]
    pairs[base][runidx] = df

# Keep only complete pairs
complete_pairs: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
for sn, duo in pairs.items():
    if duo[0] is not None and duo[1] is not None:
        complete_pairs[sn] = (duo[0], duo[1])

missing = [sn for sn, duo in pairs.items() if sn not in complete_pairs]
if missing:
    st.warning("Ignored SNs without BOTH runs: " + ", ".join(sorted(missing)))

# Compute results per SN
results = {}
for sn, (df0, df1) in complete_pairs.items():
    results[sn] = compute_for_sn(sn, df0, df1, blade_map)

sn_list = sorted(results.keys())

# -------------------------
# Sidebar views (safe)
# -------------------------
view = st.sidebar.radio("View", ["Blade Map", "Individual SN tables", "Overview", "Sanity Check", "Winner"])

if view == "Individual SN tables" and not sn_list:
    st.sidebar.markdown("**Serial Number**")
    st.sidebar.write("_No complete Run 0 / Run 1 pairs found_")
    selected_sn = None
else:
    selected_sn = st.sidebar.selectbox("Serial Number", sn_list) if view == "Individual SN tables" else None

# -------------------------
# Blade Map View
# -------------------------
if view == "Blade Map":
    st.subheader("Blade Map (as uploaded)")
    if blade_map_raw.empty:
        st.error("Could not read BladeMap sheet. Please include a sheet named 'BladeMap' with the required columns.")
    else:
        show_cols = [c for c in blade_map_raw.columns if c in ["SN"] + [MAP_COL[m] for m in MATERIALS]]
        st.dataframe(blade_map_raw[show_cols].reset_index(drop=True), use_container_width=True)

    st.subheader("Coverage Check")
    rows = []
    for sn in sorted(set(list(pairs.keys()) + list((blade_map or {}).keys()))):
        has_r0 = sn in pairs and pairs[sn][0] is not None
        has_r1 = sn in pairs and pairs[sn][1] is not None
        mapped_mats = ", ".join([m for m in MATERIALS if sn in blade_map and m in blade_map[sn]])
        rows.append([sn, "Yes" if has_r0 else "No", "Yes" if has_r1 else "No", mapped_mats or "(none)"])
    cov = pd.DataFrame(rows, columns=["SN", "Run 0 sheet", "Run 1 sheet", "Mapped Materials"])
    st.dataframe(cov.set_index("SN"), use_container_width=True)

# -------------------------
# Individual SN tables
# -------------------------
elif view == "Individual SN tables":
    if not selected_sn:
        st.info("No complete (Run 0 & Run 1) pairs available. Select another view or verify sheet names.")
        st.stop()

    data = results[selected_sn]
    st.subheader(f"Bit {selected_sn}")

    if selected_sn not in blade_map:
        st.info(f"No BladeMap entry for {selected_sn}.")
    else:
        mats_in_sn = [m for m in MATERIALS if m in blade_map[selected_sn]]
        if not mats_in_sn:
            st.info(f"No materials mapped for {selected_sn}.")
        else:
            rows = []
            for m in mats_in_sn:
                b1, b2 = data["mapped"][m]["pair"]
                mm = data["mapped"][m]["mm"]
                overall = np.mean([mm["Front"], mm["Top"], mm["Back"]])
                rows.append([m, f"B{b1}, B{b2}", mm["Front"], mm["Top"], mm["Back"], overall])
            df_mm = pd.DataFrame(rows, columns=["Material","Blades","Front (mm)","Top (mm)","Back (mm)","Overall (mm)"])
            st.markdown("**Δ (Run0−Run1) – mm** — (combined by mapped blade pairs; Δ<0 excluded)")
            st.dataframe(df_mm.style.format({"Front (mm)":"{:.4f}","Top (mm)":"{:.4f}","Back (mm)":"{:.4f}","Overall (mm)":"{:.4f}"}),
                         use_container_width=True)

            rows = []
            for m in mats_in_sn:
                inch = data["mapped"][m]["inch"]
                rows.append([m, inch["Front"], inch["Top"], inch["Back"], np.mean([inch["Front"], inch["Top"], inch["Back"]])])
            df_in = pd.DataFrame(rows, columns=["Material","Front (in)","Top (in)","Back (in)","Overall (in)"])
            st.markdown("**Δ (Run0−Run1) – inches**")
            st.dataframe(df_in.style.format({"Front (in)":"{:.4f}","Top (in)":"{:.4f}","Back (in)":"{:.4f}","Overall (in)":"{:.4f}"}),
                         use_container_width=True)

            rows = []
            for m in mats_in_sn:
                pct = data["mapped"][m]["pct"]
                rows.append([m, pct["Front"]/100.0, pct["Top"]/100.0, pct["Back"]/100.0, np.mean([pct["Front"], pct["Top"], pct["Back"]])/100.0])
            df_pct = pd.DataFrame(rows, columns=["Material","Front %","Top %","Back %","Overall %"])
            st.markdown("**Percent Δ** — (Δ / Run0) × 100")
            st.dataframe(df_pct.style.format({"Front %":"{:.1%}","Top %":"{:.1%}","Back %":"{:.1%}","Overall %":"{:.1%}"}),
                         use_container_width=True)

# -------------------------
# Overview (across all SN)
# -------------------------

elif view == "Overview":
    st.subheader("Overview")

    idx = MATERIALS
    val_in = pd.DataFrame(index=idx)   # inches
    val_pct = pd.DataFrame(index=idx)  # percent (fraction 0..1)

    for sn in sn_list:
        data = results[sn]
        mats = [m for m in MATERIALS if m in data["mapped"]]
        if not mats:
            continue

        F = {m: data["mapped"][m]["inch"]["Front"] for m in mats}
        T = {m: data["mapped"][m]["inch"]["Top"]   for m in mats}
        B = {m: data["mapped"][m]["inch"]["Back"]  for m in mats}

        PF = {m: data["mapped"][m]["pct"]["Front"]/100.0 for m in mats}
        PT = {m: data["mapped"][m]["pct"]["Top"]/100.0   for m in mats}
        PB = {m: data["mapped"][m]["pct"]["Back"]/100.0  for m in mats}

        val_in[f"{sn} Front"] = pd.Series(F)
        val_in[f"{sn} Top"]   = pd.Series(T)
        val_in[f"{sn} Back"]  = pd.Series(B)

        val_pct[f"{sn} Front"] = pd.Series(PF)
        val_pct[f"{sn} Top"]   = pd.Series(PT)
        val_pct[f"{sn} Back"]  = pd.Series(PB)

    def _style_by_rank(df_vals: pd.DataFrame, fmt: str):
        # rank within each column (smaller is better)
        ranks = df_vals.apply(lambda col: col.rank(method="min"))
        def _color_col(colname):
            ranks_col = ranks[colname]
            colors = []
            for r in ranks_col:
                if pd.isna(r):
                    colors.append("")
                elif int(r) == 1:
                    colors.append("background-color: #CCFFCC")  # green
                elif int(r) == 2:
                    colors.append("background-color: #FFF2CC")  # yellow
                elif int(r) == 3:
                    colors.append("background-color: #FFCCCC")  # red
                else:
                    colors.append("")
            return colors
        stl = df_vals.style.format(fmt)
        for c in df_vals.columns:
            stl = stl.apply(lambda s, c=c: _color_col(c), axis=0, subset=[c])
        return stl

    st.markdown("**Values (inches)** — smaller is better (green best, yellow 2nd, red 3rd)")
    st.dataframe(_style_by_rank(val_in, "{:.4f}"), use_container_width=True)

    st.markdown("**Percent Δ = ((Run0 − Run1) / Run0)** — smaller is better (green best, yellow 2nd, red 3rd)")
    st.dataframe(_style_by_rank(val_pct, "{:.1%}"), use_container_width=True)

# -------------------------
# Sanity Check
# -------------------------
elif view == "Sanity Check":
    st.subheader("Sanity Check – Negative Δ counts (excluded)")
    rows = []
    for sn in sn_list:
        neg = results[sn]["neg_counts"]
        rows.append([sn, neg.get("Front",0), neg.get("Top",0), neg.get("Back",0)])
    df = pd.DataFrame(rows, columns=["SN","Front","Top","Back"]).set_index("SN")
    st.dataframe(df, use_container_width=True)

# -------------------------
# Winner table (overall + per position) by percent Δ
# -------------------------
else:
    st.subheader("Winner Table (by percent Δ) — normalized by # runs")
    # Gather percent values (already in % units) per material per SN
    gather = {m: {"Front":[], "Top":[], "Back":[], "runs": set()} for m in MATERIALS}
    for sn in sn_list:
        data = results[sn]
        for m in MATERIALS:
            mm = data["mapped"].get(m)
            if not mm:
                continue
            gather[m]["runs"].add(sn)
            # store percents (numbers like 12.3, not fractions)
            gather[m]["Front"].append(mm["pct"]["Front"])
            gather[m]["Top"].append(mm["pct"]["Top"])
            gather[m]["Back"].append(mm["pct"]["Back"])

    rows = []
    breakdown_rows = []
    for m in MATERIALS:
        runs_m = len(gather[m]["runs"])
        if runs_m == 0:
            rows.append([m, np.nan, np.nan, np.nan, np.nan])
            breakdown_rows.append([m, 0, 0.0, 0.0, 0.0, np.nan, np.nan, np.nan, np.nan])
            continue
        # normalized SUM method
        sumF = float(np.nansum(gather[m]["Front"])) if len(gather[m]["Front"]) else 0.0
        sumT = float(np.nansum(gather[m]["Top"]))   if len(gather[m]["Top"]) else 0.0
        sumB = float(np.nansum(gather[m]["Back"]))  if len(gather[m]["Back"]) else 0.0

        Fnorm = (sumF / runs_m) if runs_m else np.nan
        Tnorm = (sumT / runs_m) if runs_m else np.nan
        Bnorm = (sumB / runs_m) if runs_m else np.nan

        overall = float(np.nansum([Fnorm, Tnorm, Bnorm]))  # sum of normalized faces

        rows.append([m, overall, Fnorm, Bnorm, Tnorm])  # Overall, Front, Back, Top

        # breakdown: include #runs, face sums, normalized faces, and overall
        breakdown_rows.append([m, runs_m, sumF, sumB, sumT, Fnorm, Bnorm, Tnorm, overall])

    df = pd.DataFrame(rows, columns=["Materials","Overall","Front","Back","Top"]).set_index("Materials")

    def winner_colors(col: pd.Series):
        col = col.copy()
        colors = [""] * len(col)
        s = col.dropna().sort_values()
        if len(s) >= 1:
            win_idx = s.index[0]
            colors[list(col.index).index(win_idx)] = "background-color: #CCFFCC"
        if len(s) >= 2:
            runner_idx = s.index[1]
            colors[list(col.index).index(runner_idx)] = "background-color: #FFF2CC"
        return colors

    st.dataframe(
        df.style.format("{:.1f}%").apply(winner_colors, axis=0),
        use_container_width=True
    )

    # ---------- Breakdown table showing how each cell is calculated ----------
    st.markdown("**How it’s calculated (per material):**  \n"
                "`Front = (Σ Front %Δ across runs) / #runs`,  "
                "`Back = (Σ Back %Δ across runs) / #runs`,  "
                "`Top = (Σ Top %Δ across runs) / #runs`,  "
                "`Overall = Front + Back + Top`.")

    df_break = pd.DataFrame(
        breakdown_rows,
        columns=[
            "Materials", "# Runs",
            "Σ Front %", "Σ Back %", "Σ Top %",
            "Front (norm)", "Back (norm)", "Top (norm)",
            "Overall (=F+B+T)"
        ]
    ).set_index("Materials")

    # Nice formatting
    fmt_cols_sum = ["Σ Front %", "Σ Back %", "Σ Top %"]
    fmt_cols_norm = ["Front (norm)", "Back (norm)", "Top (norm)", "Overall (=F+B+T)"]
    st.dataframe(
        df_break.style.format({**{c:"{:.1f}%" for c in fmt_cols_sum}, **{c:"{:.1f}%" for c in fmt_cols_norm}}),
        use_container_width=True
    )
