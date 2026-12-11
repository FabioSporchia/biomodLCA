"""
raw_mapping.py
==============
Upstream layer for the disaggregation step: look at the raw flow table, find where rules are
needed, compare two versions of the raw data, check the result, and keep the rules in
editable tables instead of dictionaries buried in the code.

Standard table used everywhere (same layout as the extract the pipeline works on):
    Sector | Source | Detail | Target | Value (THOUSAND TONNES)
('Detail' is the 'Flow' column of the JRC file.)

Typical use
-----------
    from raw_mapping import *
    # full JRC file + the SAME filter dicts the disaggregation uses (extraction identical to filter_data)
    raw  = load_raw("Dataset_JRC.csv", agriculture_filters, fisheries_filters, forestry_filters)
    explain_filters(jrc, agriculture_filters, fisheries_filters, forestry_filters)   # why a filter returns nothing
    # ...or an already extracted table:  raw = load_raw("RAW.csv")
    nodes = inspect_raw(raw)                         # roles, balances and HUBS per sector
    show_hub(raw, "Roundwood", sector="Forestry")    # what goes in / what comes out
    diff_raw(old_raw, raw)                           # what changed between two extractions
    ...run the disaggregation...
    audit_disaggregation(raw, result, target_alias={"Waste": "Food waste"})
    rules = rules_from_legacy(raw, agriculture_validity_rules, agriculture_import_rules, fisheries_validity_rules)
    rules_matrix(rules, "Agriculture", "Biomass supply")   # the mapping as a readable grid
    validate_rules(raw, rules)                       # stale / missing / infeasible rules
    save_rules(rules, "rules.csv")                   # edit in Excel, load_rules() to use it
"""
from __future__ import annotations

import difflib
import re

import numpy as np
import pandas as pd

VAL = "Value (THOUSAND TONNES)"
STD_COLS = ["Sector", "Source", "Detail", "Target", VAL]

# Hubs the CURRENT hardcoded code resolves (for information only).
LEGACY_HUBS = {
    ("Agriculture", "Biomass supply"): "redistribute_flows_agriculture (agriculture_validity_rules / agriculture_import_rules)",
    ("Fisheries", "Biomass supply"): "redistribute_flows_fisheries (fisheries_validity_rules)",
    ("Forestry", "Roundwood"): "redistribute_roundwood_flows (energy / material split hardcoded)",
}

# Pre-processing rule (hardcoded in the legacy code, made explicit here): a flow from the hub to a node listed
# here is NOT redistributed. Its amount is deducted from the hub inflow of the named origin that carries the
# same flow label, e.g. 'Biomass supply -> Residues - unknown use (Cereals)' reduces 'Residues -> Biomass
# supply (Cereals)'. Format: {(sector, hub): {destination_node: origin_node}}. Edit it if the structure changes.
NETTING = {("Agriculture", "Biomass supply"): {"Residues - unknown use": "Residues"}}

__all__ = ["summarize_settings", "update_rules", "stale_params", "load_raw", "extract_raw", "explain_filters", "inspect_raw", "set_links", "allow", "disallow",
           "save_rules_grid", "load_rules_grid", "to_legacy_params", "show_hub", "diff_raw", "audit_disaggregation",
           "rules_from_legacy", "rules_template", "rules_matrix", "validate_rules",
           "save_rules", "load_rules"]


# ----------------------------------------------------------------------------------------
# loading
# ----------------------------------------------------------------------------------------
def _read_any(path: str) -> pd.DataFrame:
    with open(path, "rb") as fh:
        head = fh.read(4)
    if head[:2] == b"PK":  # an Excel workbook, whatever the extension says
        return pd.read_excel(path)
    last = None
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        for sep in (",", ";", "\t"):
            try:
                d = pd.read_csv(path, encoding=enc, sep=sep, low_memory=False)
                if d.shape[1] >= 5:
                    return d
            except Exception as e:  # noqa: BLE001
                last = e
    raise ValueError(f"Could not read '{path}' as a table ({last}).")


JRC_COLS = ["Year", "Level_Sankey (Id)", "Unit (Id)", "Geopolitical Entity (Id)"]
# Level and unit used when a filter dict does not give them (the same defaults as disaggregation.filter_data)
PIPELINE_LEVEL, PIPELINE_UNIT = "L3", "KT_DRY_NET"


def extract_raw(df: pd.DataFrame, agriculture_filters: dict, fisheries_filters: dict, forestry_filters: dict,
                show: bool = True) -> pd.DataFrame:
    """The extraction of the disaggregation: it CALLS disaggregation.filter_data, so the table checked here (and by
    audit_disaggregation) is exactly the one the disaggregation uses. Returns Sector | Source | Detail | Target | Value.
    """
    # CHANGED: before, this function re-implemented the filtering on its own (with Level/Unit hardcoded and the
    # fisheries rows summed), so the audit compared the result with a separately built table.
    from disaggregation import filter_data
    need = JRC_COLS + ["Sector", "Source", "Target", "Flow", VAL]
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise KeyError(f"The file does not look like the full JRC dataset: missing column(s) {miss}")
    out = filter_data(df, agriculture_filters, fisheries_filters, forestry_filters, show=show)
    out = out[STD_COLS].reset_index(drop=True)
    if show:
        nz = out[out[VAL] != 0].groupby("Sector").size()
        print("extract_raw: " + "; ".join(f"{s} {int((out.Sector == s).sum())} flows ({int(nz.get(s, 0))} non-zero)"
                                         for s in ("Agriculture", "Fisheries", "Forestry")))
        for s in ("Agriculture", "Fisheries", "Forestry"):
            if (out.Sector == s).sum() == 0:
                print(f"  WARNING: no {s} rows match the filters - run explain_filters(...) to see why.")
            elif nz.get(s, 0) == 0:
                print(f"  WARNING: all {s} flows are 0 with these filters - run explain_filters(...) to see why.")
    return out


def explain_filters(df: pd.DataFrame, agriculture_filters: dict, fisheries_filters: dict, forestry_filters: dict) -> pd.DataFrame:
    """Why does a filter return few / no / only zero rows?

    For each sector: how many rows survive each filtering step (with how many non-zero), and, for the
    steps that are chosen by you (Year, Geopolitical Entity), which alternatives exist in the file and how
    much non-zero data each one has. A sector with zero data this year usually has data in another year.
    """
    flt = {"Agriculture": agriculture_filters, "Fisheries": fisheries_filters, "Forestry": forestry_filters}
    rows = []
    for sec, f in flt.items():
        d = df[df["Sector"] == sec]

        def rec(step, x):
            rows.append(dict(Sector=sec, step=step, rows=len(x), non_zero=int((x[VAL] != 0).sum())))
        rec("all rows of the sector", d)
        lev, uni = f.get("Level_Sankey (Id)", PIPELINE_LEVEL), f.get("Unit (Id)", PIPELINE_UNIT)
        d1 = d[d["Level_Sankey (Id)"] == lev]
        rec(f"Level_Sankey (Id) == {lev}", d1)
        d2 = d1[d1["Unit (Id)"] == uni]
        rec(f"Unit (Id) == {uni}", d2)
        d3 = d2[d2["Geopolitical Entity (Id)"] == f["Geopolitical Entity (Id)"]]
        rec(f"Geopolitical Entity (Id) == {f['Geopolitical Entity (Id)']}", d3)
        d4 = d3[d3["Year"] == f["Year"]]
        rec(f"Year == {f['Year']}", d4)
    t = pd.DataFrame(rows)
    print("FUNNEL (rows surviving each step / of which non-zero)")
    for sec in flt:
        print(f"\n{sec}")
        for r in t[t.Sector == sec].itertuples():
            print(f"  {r.step:<46} {r.rows:>8,} rows  {r.non_zero:>8,} non-zero")
        d = df[(df["Sector"] == sec) & (df["Level_Sankey (Id)"] == flt[sec].get("Level_Sankey (Id)", PIPELINE_LEVEL))
               & (df["Unit (Id)"] == flt[sec].get("Unit (Id)", PIPELINE_UNIT)) &
               (df["Geopolitical Entity (Id)"] == flt[sec]["Geopolitical Entity (Id)"])]
        by_year = d.groupby("Year")[VAL].agg(rows="size", non_zero=lambda v: int((v != 0).sum()), total="sum")
        last = t[(t.Sector == sec)].iloc[-1]
        flag = "   <-- selected" 
        print("  years available with these filters:")
        for y, r in by_year.iterrows():
            print(f"    {y}: {int(r.rows):>5} rows, {int(r.non_zero):>5} non-zero, total {r.total:>14,.0f}" + (flag if y == flt[sec]["Year"] else ""))
        if last.non_zero == 0:
            good = by_year[by_year.non_zero > 0]
            print("  -> NO non-zero data with the selected year. " +
                  (f"Years with data: {list(good.index)}" if len(good) else "No year has data under these filters; check Geopolitical Entity (Id)."))
    return t


def load_raw(src, agriculture_filters: dict | None = None, fisheries_filters: dict | None = None,
             forestry_filters: dict | None = None, strip: bool = True, show: bool = True) -> pd.DataFrame:
    """Read the raw data (csv / xlsx path, or DataFrame) into the standard table.

    * Full JRC dataset + the three filter dicts -> extraction identical to the pipeline's filter_data.
    * An already extracted table (Sector, Source, Flow/Detail, Target, Value) -> used as is.
    * 'Flow' is renamed 'Detail'; the value column is found automatically; labels are stripped of leading and
      trailing blanks (an invisible cause of mismatched labels) and the number of changes is reported.
    """
    d = _read_any(src) if isinstance(src, str) else src.copy()
    full = all(c in d.columns for c in JRC_COLS)
    given = [x for x in (agriculture_filters, fisheries_filters, forestry_filters) if x is not None]
    if full and len(given) == 3:
        vcols = [c for c in d.columns if str(c).lower().startswith("value")]
        if VAL not in d.columns and vcols:
            d = d.rename(columns={vcols[0]: VAL})
        d = extract_raw(d, agriculture_filters, fisheries_filters, forestry_filters, show=show)
    elif full and show:
        print("WARNING: this is the full JRC file (it mixes several years/units/levels) but no filter dicts were "
              "given. Pass agriculture_filters, fisheries_filters and forestry_filters.")
    elif given:
        raise ValueError("Filter dicts were given but the file has no Year / Unit / Level / Geopolitical columns: "
                         "it looks like an already extracted table. Call load_raw(path) without filters.")

    if "Detail" not in d.columns and "Flow" in d.columns:
        d = d.rename(columns={"Flow": "Detail"})
    vcols = [c for c in d.columns if str(c).lower().startswith("value")]
    if VAL not in d.columns:
        if not vcols:
            raise ValueError(f"No value column found. Columns: {list(d.columns)}")
        d = d.rename(columns={vcols[0]: VAL})
    missing = [c for c in STD_COLS if c not in d.columns]
    if missing:
        raise ValueError(f"Missing column(s) {missing}. Columns found: {list(d.columns)}")
    d = d[STD_COLS].copy()
    changed = 0
    if strip:
        for c in ("Sector", "Source", "Detail", "Target"):
            s_ = d[c].astype(str)
            changed += int((s_ != s_.str.strip()).sum())
            d[c] = s_.str.strip()
    d[VAL] = pd.to_numeric(d[VAL], errors="coerce")
    n_nan = int(d[VAL].isna().sum())
    d[VAL] = d[VAL].fillna(0.0)
    d = d.reset_index(drop=True)
    if show:
        print(f"load_raw: {len(d)} flows, sectors: {d['Sector'].value_counts().to_dict()}")
        if changed:
            print(f"  NOTE: {changed} label(s) had leading/trailing blanks and were stripped.")
        if n_nan:
            print(f"  WARNING: {n_nan} non-numeric value(s) were set to 0.")
        dup = d[d.duplicated(["Sector", "Source", "Detail", "Target"], keep=False)]
        if len(dup):
            print(f"  WARNING: {len(dup)} rows repeat the same Sector/Source/Flow/Target (they will be summed).")
    return d


# ----------------------------------------------------------------------------------------
# inspection
# ----------------------------------------------------------------------------------------
def _sectors(raw, sector):
    return [sector] if sector else list(raw["Sector"].unique())


def inspect_raw(raw: pd.DataFrame, sector: str | None = None, tol: float = 0.5, show: bool = True) -> pd.DataFrame:
    """Node table per sector: totals in/out, structure, role and HUB flag.

    A HUB is a pass-through node with >= 2 origins AND >= 2 destinations: the Sankey merges flows there,
    so which origin feeds which destination is unknown. Hubs are exactly where disaggregation rules are
    needed. Structure counts every flow present in the table, even with value 0 this year, because a zero
    today can be non-zero in the next extraction.
    """
    rows = []
    for sec in _sectors(raw, sector):
        d = raw[raw["Sector"] == sec]
        for node in sorted(set(d["Source"]) | set(d["Target"])):
            inn, out = d[d["Target"] == node], d[d["Source"] == node]
            n_org, n_dst = inn["Source"].nunique(), out["Target"].nunique()
            role = "origin" if n_org == 0 else "sink" if n_dst == 0 else "pass-through"
            hub = role == "pass-through" and n_org >= 2 and n_dst >= 2
            tin, tout = inn[VAL].sum(), out[VAL].sum()
            rows.append(dict(Sector=sec, node=node, role=role, hub=hub,
                             in_total=tin, out_total=tout, imbalance=tout - tin,
                             n_origins=n_org, n_destinations=n_dst,
                             n_active_in=int((inn[VAL] != 0).sum()), n_active_out=int((out[VAL] != 0).sum()),
                             legacy_rule=LEGACY_HUBS.get((sec, node), "")))
    t = pd.DataFrame(rows).set_index(["Sector", "node"])
    if show:
        for sec in t.index.get_level_values(0).unique():
            s = t.loc[sec]
            d = raw[raw["Sector"] == sec]
            print(f"\n=== {sec}: {len(d)} flows ({int((d[VAL] != 0).sum())} non-zero), {len(s)} nodes ===")
            print(f"  origins (no inflows)  : {', '.join(s.index[s.role == 'origin'])}")
            print(f"  sinks (no outflows)   : {', '.join(s.index[s.role == 'sink'])}")
            hubs = s[s.hub]
            print(f"  HUBS (>=2 origins and >=2 destinations): {len(hubs)}")
            for node, r in hubs.iterrows():
                tag = f"resolved by legacy code: {r.legacy_rule}" if r.legacy_rule else "NOT resolved by the legacy code"
                print(f"    - {node:<28} {r.n_origins} origins -> {r.n_destinations} destinations | "
                      f"in {r.in_total:>12,.1f} out {r.out_total:>12,.1f} | {tag}")
            leaky = s[(s.role == "pass-through") & (s.imbalance.abs() > tol)]
            if len(leaky):
                print("  pass-through nodes whose outflow differs from inflow (mass not conserved in the data):")
                for node, r in leaky.iterrows():
                    print(f"    - {node:<28} in {r.in_total:>12,.1f} out {r.out_total:>12,.1f} diff {r.imbalance:>+12,.1f}")
    return t


def show_hub(raw: pd.DataFrame, node: str, sector: str | None = None) -> dict:
    """What enters and what leaves a node, by (node, flow label), with the balance."""
    d = raw if sector is None else raw[raw["Sector"] == sector]
    inn = d[d["Target"] == node].groupby(["Source", "Detail"])[VAL].sum()
    out = d[d["Source"] == node].groupby(["Target", "Detail"])[VAL].sum()
    if inn.empty and out.empty:
        near = difflib.get_close_matches(node, set(d["Source"]) | set(d["Target"]), n=3, cutoff=0.5)
        raise KeyError(f"Node '{node}' not found{' in ' + sector if sector else ''}. Closest: {near or 'none'}")
    print(f"{node}" + (f"  [{sector}]" if sector else ""))
    print(f"  ORIGINS ({len(inn)} flows, total {inn.sum():,.2f})")
    for (s, f), v in inn.items():
        print(f"    {s:<34} {f:<34} {v:>14,.2f}")
    print(f"  DESTINATIONS ({len(out)} flows, total {out.sum():,.2f})")
    for (t, f), v in out.items():
        print(f"    {t:<34} {f:<34} {v:>14,.2f}")
    print(f"  balance (out - in): {out.sum() - inn.sum():+,.2f}")
    return {"origins": inn, "destinations": out}


# ----------------------------------------------------------------------------------------
# comparing two extractions
# ----------------------------------------------------------------------------------------
def diff_raw(old: pd.DataFrame, new: pd.DataFrame, show: bool = True, tol: float = 1e-9) -> dict:
    """Structural and value differences between two raw extractions.

    Reports nodes / flows that appeared or disappeared (with a likely RENAME when a removed label
    resembles an added one), flows whose label changed on the same Source->Target link, and flows that
    switched between zero and non-zero (the ones hardcoded rules most often fail to cover).
    """
    key = ["Sector", "Source", "Detail", "Target"]
    o = old.groupby(key)[VAL].sum().rename("old")
    n = new.groupby(key)[VAL].sum().rename("new")
    m = pd.concat([o, n], axis=1)
    added = m[m["old"].isna()].reset_index()
    removed = m[m["new"].isna()].reset_index()
    both = m.dropna().reset_index()
    activated = both[(both["old"].abs() <= tol) & (both["new"].abs() > tol)]
    deactivated = both[(both["old"].abs() > tol) & (both["new"].abs() <= tol)]
    changed = both[(both["old"] - both["new"]).abs() > tol]

    def nodes(df):
        return {(r.Sector, x) for r in df.itertuples() for x in (r.Source, r.Target)}
    n_old, n_new = nodes(old.assign()), nodes(new.assign())
    n_added, n_removed = sorted(n_new - n_old), sorted(n_old - n_new)
    renames = []
    for sec, lab in n_removed:
        cands = [l for s, l in n_added if s == sec]
        best = difflib.get_close_matches(lab, cands, n=1, cutoff=0.6)
        if best:
            renames.append((sec, lab, best[0]))
    relabel = []
    for (sec, s, t), g in pd.concat([removed.assign(side="old"), added.assign(side="new")]).groupby(["Sector", "Source", "Target"]):
        if set(g["side"]) == {"old", "new"}:
            relabel.append((sec, s, t, sorted(g[g.side == "old"].Detail), sorted(g[g.side == "new"].Detail)))
    res = dict(nodes_added=n_added, nodes_removed=n_removed, flows_added=added, flows_removed=removed,
               likely_renames=renames, flow_label_changes=relabel, activated=activated,
               deactivated=deactivated, changed=changed, n_common=len(both))
    if show:
        print(f"diff_raw: {len(both)} flows in both, {len(added)} added, {len(removed)} removed, "
              f"{len(changed)} with a different value")
        for title, items in (("NODES ADDED", n_added), ("NODES REMOVED", n_removed)):
            if items:
                print(f"\n{title}: " + "; ".join(f"{a}/{b}" for a, b in items))
        if renames:
            print("\nLIKELY RENAMES (removed label -> similar added label):")
            for sec, a, b in renames:
                print(f"  [{sec}] '{a}' -> '{b}'")
        if relabel:
            print("\nSAME LINK, DIFFERENT FLOW LABEL:")
            for sec, s, t, a, b in relabel:
                print(f"  [{sec}] {s} -> {t}: {a} -> {b}")
        for title, df in (("FLOWS ADDED", added), ("FLOWS REMOVED", removed)):
            if len(df):
                print(f"\n{title}:")
                print(df.drop(columns=["old", "new"]).to_string(index=False))
        if len(activated):
            print(f"\nZERO -> NON-ZERO ({len(activated)}): make sure your rules cover these links")
            print(activated.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
        if len(deactivated):
            print(f"\nNON-ZERO -> ZERO ({len(deactivated)})")
            print(deactivated.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
        if not (n_added or n_removed or len(added) or len(removed)):
            print("\nThe structure (nodes, flows, labels) is identical; only values differ.")
    return res


# ----------------------------------------------------------------------------------------
# auditing a disaggregation result
# ----------------------------------------------------------------------------------------
def audit_disaggregation(raw: pd.DataFrame, result: pd.DataFrame, hubs=None, target_alias: dict | None = None,
                         tol: float | None = None, show: bool = True) -> pd.DataFrame:
    """Does every destination still receive what the raw data says it receives?

    Disaggregation only changes WHO supplies a destination, never HOW MUCH it receives. So for every
    node, the total inflow in the raw table and in the result must agree (hub nodes themselves are
    excluded: they disappear). A mismatch means a rule dropped or mis-allocated mass.

    hubs         nodes that the disaggregation removes (default: the legacy ones found in the data)
    target_alias raw label -> result label for destinations the pipeline renames, e.g. {'Waste': 'Food waste'}
    tol          None (default): 1e-6 kt + 1e-9 x the node's inflow, i.e. only rounding is tolerated (the
                 reconciliation of the hub totals changes a destination by ~1e-11 of its inflow). A number: an
                 absolute tolerance in kt (the old default was 0.5).

    Origins are checked too, when `result` is the table returned by disaggregate() in this session (the fit
    stores what each origin had to supply in result.attrs['origin_check']; a table read back from csv has lost it).
    """
    alias = target_alias or {}
    hubs = set(hubs) if hubs else {h for (_, h) in LEGACY_HUBS}
    r = raw.copy()
    r["Target"] = r["Target"].replace(alias)
    r = r[~r["Target"].isin(hubs)]
    res = result[~result["Target"].isin(hubs)]
    a = r.groupby(["Sector", "Target"])[VAL].sum().rename("raw_inflow")
    b = res.groupby(["Sector", "Target"])[VAL].sum().rename("result_inflow")
    t = pd.concat([a, b], axis=1).fillna(0.0)
    t["diff"] = t["result_inflow"] - t["raw_inflow"]
    # OLD: bad = t[t["diff"].abs() > tol].copy()      (tol = 0.5 kt)
    t["tol"] = (1e-6 + 1e-9 * t["raw_inflow"].abs()) if tol is None else tol
    bad = t[t["diff"].abs() > t["tol"]].copy()
    tol_txt = "1e-6 kt + 1e-9 x inflow" if tol is None else f"{tol} kt"

    oc = result.attrs.get("origin_check") if hasattr(result, "attrs") else None
    oc = pd.DataFrame(oc) if isinstance(oc, list) else oc
    bad_o = None
    if isinstance(oc, pd.DataFrame) and len(oc):
        oc = oc.copy()
        oc["diff"] = oc["fitted"] - oc["required"]
        oc["tol"] = (1e-6 + 1e-9 * oc["required"].abs()) if tol is None else tol
        bad_o = oc[oc["diff"].abs() > oc["tol"]]
    if show:
        if bad.empty:
            print(f"audit_disaggregation: OK - every destination receives what the raw data says "
                  f"({len(t)} nodes checked, tolerance {tol_txt}).")
        else:
            print(f"audit_disaggregation: {len(bad)} destination(s) do NOT receive what the raw data says "
                  f"(tolerance {tol_txt}):")
            print(bad.to_string(float_format=lambda v: f"{v:,.6g}"))
            print("  (a node that gains exactly what another loses usually means a rule lumped one flow into another)")
        if bad_o is None:
            print("audit_disaggregation: origins not checked (pass the table returned by disaggregate() in this "
                  "session; a table read from csv does not carry the information).")
        elif bad_o.empty:
            print(f"audit_disaggregation: OK - every origin supplies what the raw data says "
                  f"({len(oc)} origins checked, tolerance {tol_txt}).")
        else:
            print(f"audit_disaggregation: {len(bad_o)} origin(s) do NOT supply what the raw data says "
                  f"(tolerance {tol_txt}):")
            print(bad_o.to_string(index=False, float_format=lambda v: f"{v:,.6g}"))
    if bad_o is not None and len(bad_o):
        bad.attrs["origins"] = bad_o
    return bad


# ----------------------------------------------------------------------------------------
# rules as tables
# ----------------------------------------------------------------------------------------
RULE_COLS = ["Sector", "Hub", "Origin", "Origin_flow", "Destination", "Dest_flow", "Allowed", "Supply", "Demand", "Note"]


def _hub_axes(raw, sector, hub, exclude_targets=None):
    """Origins (Source, flow) with their supply and destinations (Target, flow label) with their demand.
    Destinations in NETTING are removed and deducted from the matching origin supply."""
    d = raw[raw["Sector"] == sector]
    net = NETTING.get((sector, hub), {})
    inn = d[d["Target"] == hub].groupby(["Source", "Detail"])[VAL].sum()
    for dest, origin in net.items():
        for f, v in d[(d["Source"] == hub) & (d["Target"] == dest)].groupby("Detail")[VAL].sum().items():
            if (origin, f) in inn.index:
                inn[(origin, f)] -= v
    exclude_targets = set(net) | set(exclude_targets or ())
    out = d[(d["Source"] == hub) & ~d["Target"].isin(exclude_targets)]
    multi = out.groupby("Target")["Detail"].nunique()
    out = out.assign(dflow=np.where(out["Target"].map(multi) > 1, out["Detail"], ""))
    outg = out.groupby(["Target", "dflow"])[VAL].sum()
    return inn, outg


def rules_template(raw, sector: str, hub: str, exclude_targets=None, default_allowed: bool = True,
                   prefill: pd.DataFrame | None = None) -> pd.DataFrame:
    """Every origin x destination of a hub as a table row with Allowed = default_allowed.

    Destinations whose flows carry several different labels (e.g. waste streams, bark / primary wood) become
    one row per label (Dest_flow). `prefill` is an earlier rules table: its choices are reused where the same
    origin/destination exists; combinations it does not know are marked 'NEW - decide'.
    """
    inn, outg = _hub_axes(raw, sector, hub, exclude_targets)
    rows = []
    for (s, f), sup in inn.items():
        for (t, df_), dem in outg.items():
            allowed, note = default_allowed, ""
            if prefill is not None:
                p = prefill[(prefill.Sector == sector) & (prefill.Hub == hub) & (prefill.Origin == s) &
                            (prefill.Origin_flow == f) & (prefill.Destination == t) & (prefill.Dest_flow == df_)]
                if len(p):
                    allowed, note = bool(p.iloc[0].Allowed), p.iloc[0].Note
                else:
                    note = "NEW - decide"
            rows.append((sector, hub, s, f, t, df_, allowed, float(sup), float(dem), note))
    return pd.DataFrame(rows, columns=RULE_COLS)


def _legacy_name(sector, source, detail):
    """How the legacy code names a hub origin (used by agriculture_validity_rules / agriculture_import_rules)."""
    if sector == "Agriculture":
        if source == "Crop production":
            return f"{detail} Production"
        if source == "Residues":
            return f"{detail} residues"
    return source


def rules_from_legacy(raw, agriculture_validity_rules, agriculture_import_rules, fisheries_validity_rules,
                      forestry_validity_rules=None) -> pd.DataFrame:
    """The hardcoded dictionaries, expressed as the editable rules table for the data in `raw`."""
    parts = []
    # --- agriculture
    if (raw["Sector"] == "Agriculture").any():
        t = rules_template(raw, "Agriculture", "Biomass supply")
        allowed, notes = [], []
        for r in t.itertuples():
            if r.Origin == "Imports":
                ok = r.Destination in agriculture_import_rules.get(r.Origin_flow, [])
                note = ("legacy: agriculture_import_rules" if r.Origin_flow in agriculture_import_rules
                        else "legacy: no entry for this import")
            else:
                name = _legacy_name("Agriculture", r.Origin, r.Origin_flow)
                known = [m for m in agriculture_validity_rules.values() if name in m["sources"]]
                ok = any(r.Destination in m["targets"] for m in known)
                note = ("legacy: agriculture_validity_rules" if known
                        else "legacy: origin not in any agriculture_validity_rules group")
            allowed.append(ok)
            notes.append(note)
        t["Allowed"], t["Note"] = allowed, notes
        parts.append(t)
    # --- fisheries
    if (raw["Sector"] == "Fisheries").any():
        t = rules_template(raw, "Fisheries", "Biomass supply")
        allowed, notes = [], []
        for r in t.itertuples():
            rule = fisheries_validity_rules.get(r.Origin)
            if rule is None:
                ok, note = False, "legacy: origin not in fisheries_validity_rules"
            else:
                valid = rule.get(r.Origin_flow, []) if isinstance(rule, dict) else rule
                ok, note = r.Destination in valid, "legacy: fisheries_validity_rules"
            allowed.append(ok)
            notes.append(note)
        t["Allowed"], t["Note"] = allowed, notes
        parts.append(t)
    # --- forestry (Roundwood; no restriction unless forestry_validity_rules says otherwise)
    if ((raw["Sector"] == "Forestry") & (raw["Source"] == "Roundwood")).any():
        t = rules_template(raw, "Forestry", "Roundwood")
        rw = (forestry_validity_rules or {}).get("Roundwood")
        if rw is not None:
            t["Allowed"] = [(r.Destination in rw.get(r.Origin, [])) or (f"{r.Destination}|{r.Dest_flow}" in rw.get(r.Origin, []))
                            for r in t.itertuples()]
            t["Note"] = "from forestry_validity_rules"
        else:
            t["Note"] = "default: every origin may feed every destination"
        parts.append(t)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=RULE_COLS)


def update_rules(rules: pd.DataFrame, raw: pd.DataFrame, new_allowed: bool = False, show: bool = True) -> pd.DataFrame:
    """Carry your earlier decisions over to new raw data.

    Every hub in `rules` is rebuilt from `raw`. Links that existed before keep their Allowed value; links that
    did not exist (new nodes / flows / labels) are added with Allowed = new_allowed (default False, so that a
    new destination with no allowed origin is flagged by validate_rules instead of silently receiving mass) and
    marked 'NEW - decide'. Links that disappeared are listed as removed.
    """
    parts, removed = [], []
    for (sec, hub), old in rules.groupby(["Sector", "Hub"], sort=False):
        if not ((raw.Sector == sec) & ((raw.Source == hub) | (raw.Target == hub))).any():
            removed.append(f"hub {sec}/{hub} is no longer in the raw data")
            continue
        new = rules_template(raw, sec, hub, default_allowed=new_allowed, prefill=rules)
        k = ["Origin", "Origin_flow", "Destination", "Dest_flow"]
        gone = old.merge(new[k], on=k, how="left", indicator=True)
        gone = gone[gone._merge == "left_only"]
        removed += [f"{sec}/{hub}: {r.Origin} | {r.Origin_flow} -> {r.Destination} {r.Dest_flow}".rstrip() for r in gone.itertuples()]
        parts.append(new)
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=RULE_COLS)
    if show:
        newr = out[out.Note.astype(str).str.contains("NEW - decide")]
        print(f"update_rules: {len(out)} links, {len(newr)} NEW (set to Allowed={new_allowed}), {len(removed)} no longer exist")
        for (sec, hub, d, df_), g in newr.groupby(["Sector", "Hub", "Destination", "Dest_flow"], sort=False):
            print(f"  NEW  [{sec}/{hub}] destination '{d}' {df_}".rstrip() + f": {len(g)} origin(s) to decide")
        for (sec, hub, o, of_), g in newr.groupby(["Sector", "Hub", "Origin", "Origin_flow"], sort=False):
            if g.Note.eq("NEW - decide").all() and len(g) == out[(out.Sector == sec) & (out.Hub == hub)].Destination.nunique():
                print(f"  NEW  [{sec}/{hub}] origin '{o} | {of_}'")
        for m in removed:
            print(f"  GONE {m}")
    return out


def stale_params(raw, agriculture_validity_rules=None, agriculture_import_rules=None, fisheries_validity_rules=None,
                 forestry_validity_rules=None, show: bool = True, target_mappings=None,
                 import_mappings=None) -> pd.DataFrame:
    """Entries of your dictionaries that point at labels the raw data does not have (or that are not an
    origin / destination of the hub): they do nothing, and a label change shows up here first.
    (target_mappings / import_mappings: the former names of the two agriculture dictionaries, still accepted.)"""
    target_mappings = agriculture_validity_rules if agriculture_validity_rules is not None else target_mappings
    import_mappings = agriculture_import_rules if agriculture_import_rules is not None else import_mappings
    rows = []

    def add(param, msg):
        rows.append((param, msg))
    if target_mappings is not None and (raw.Sector == "Agriculture").any():
        inn, outg = _hub_axes(raw, "Agriculture", "Biomass supply")
        names = {_legacy_name("Agriculture", s, f) for (s, f) in inn.index if s != "Imports"}
        dests = {t for (t, _) in outg.index}
        for grp, m in target_mappings.items():
            for x in m["sources"]:
                if x not in names:
                    add(f"agriculture_validity_rules['{grp}']", f"source '{x}' is not an origin of Biomass supply in the raw data")
            for x in m["targets"]:
                if x not in dests:
                    add(f"agriculture_validity_rules['{grp}']", f"target '{x}' is not a destination of Biomass supply in the raw data")
        if import_mappings is not None:
            flows = {f for (s, f) in inn.index if s == "Imports"}
            for k, lst in import_mappings.items():
                if k not in flows:
                    add("agriculture_import_rules", f"import flow '{k}' is not in the raw data")
                for x in lst:
                    if x not in dests:
                        add(f"agriculture_import_rules['{k}']", f"target '{x}' is not a destination of Biomass supply")
    if fisheries_validity_rules is not None and (raw.Sector == "Fisheries").any():
        inn, outg = _hub_axes(raw, "Fisheries", "Biomass supply")
        origins = {s for (s, _) in inn.index}
        dests = {t for (t, _) in outg.index}
        for o, v in fisheries_validity_rules.items():
            if o not in origins:
                add("fisheries_validity_rules", f"origin '{o}' is not an origin of Biomass supply in the raw data")
                continue
            groups = v.items() if isinstance(v, dict) else [(None, v)]
            for f, lst in groups:
                if f is not None and (o, f) not in inn.index:
                    add(f"fisheries_validity_rules['{o}']", f"flow label '{f}' is not in the raw data")
                for x in lst:
                    if x not in dests:
                        add(f"fisheries_validity_rules['{o}']" + (f"['{f}']" if f else ""),
                            f"target '{x}' is not a destination of Biomass supply")
        for (s, _) in inn.index:
            if s not in fisheries_validity_rules:
                add("fisheries_validity_rules", f"raw origin '{s}' has NO rule: its flow will be dropped")
    if forestry_validity_rules:
        for hub, rr in forestry_validity_rules.items():
            inn, outg = _hub_axes(raw, "Forestry", hub)
            origins = {s for (s, _) in inn.index}
            dests = {t for (t, _) in outg.index} | {f"{t}|{f}" for (t, f) in outg.index}
            for o, lst in rr.items():
                if o not in origins:
                    add(f"forestry_validity_rules['{hub}']", f"origin '{o}' is not an origin in the raw data")
                for x in lst:
                    if x not in dests:
                        add(f"forestry_validity_rules['{hub}']['{o}']", f"destination '{x}' is not in the raw data")
    out = pd.DataFrame(rows, columns=["parameter", "message"])
    if show:
        if out.empty:
            print("stale_params: every label in the dictionaries exists in the raw data.")
        else:
            print(f"stale_params: {len(out)} entr{'y' if len(out) == 1 else 'ies'} that match nothing in the raw data:")
            for _, x in out.iterrows():
                print(f"  - {x.parameter}: {x.message}")
    return out


def _no_rules_error(rules, sector, hub):
    """KeyError for an unknown (sector, hub), pointing at the likely typo."""
    avail = sorted(set(zip(rules.Sector, rules.Hub)))
    sectors = sorted({a for a, _ in avail})
    if sector in sectors:
        hubs = sorted(h for s_, h in avail if s_ == sector)
        close = difflib.get_close_matches(str(hub), hubs, n=1, cutoff=0.6)
        hint = f" The hub(s) of '{sector}': {hubs}" + (f" (did you mean '{close[0]}'?)" if close else ".")
    else:
        close = difflib.get_close_matches(str(sector), sectors, n=1, cutoff=0.5)
        hint = (f" '{sector}' is not a sector (did you mean '{close[0]}'?)." if close
                else f" '{sector}' is not a sector. Sectors: {sectors}.")
    return KeyError(f"No rules for sector '{sector}', hub '{hub}'.{hint}")


def rules_matrix(rules: pd.DataFrame, sector: str, hub: str) -> pd.DataFrame:
    """Readable grid of one hub's rules: origins in rows, destinations in columns, 'x' = allowed."""
    r = rules[(rules.Sector == sector) & (rules.Hub == hub)].copy()
    if r.empty:
        raise _no_rules_error(rules, sector, hub)
    r["orig"] = r.Origin + " | " + r.Origin_flow
    r["dest"] = r.Destination + np.where(r.Dest_flow != "", " [" + r.Dest_flow + "]", "")
    g = r.pivot_table(index="orig", columns="dest", values="Allowed", aggfunc="first", sort=False)
    g = g.map(lambda v: "x" if v else ".") if hasattr(g, "map") else g.applymap(lambda v: "x" if v else ".")
    sup = r.groupby("orig", sort=False)["Supply"].first()
    g.insert(0, "supply", sup.map(lambda v: f"{v:,.1f}"))
    dem = r.groupby("dest", sort=False)["Demand"].first()
    g.loc["DEMAND"] = ["" ] + [f"{dem[c]:,.1f}" for c in g.columns[1:]]
    return g


def validate_rules(raw: pd.DataFrame, rules: pd.DataFrame, show: bool = True, tol: float = 1e-6) -> pd.DataFrame:
    """Check a rules table against the raw data.

    STALE      the rules mention an origin/destination that is no longer in the raw data
    UNCOVERED  the raw data has an origin/destination the rules do not mention (a new node!)
    DEAD-END   an origin with supply but no allowed destination (or a destination with demand but no
               allowed origin)
    INFEASIBLE the supplies cannot satisfy the demands under the allowed links (reports the shortfall)
    UNBALANCED hub inflow and outflow totals differ
    """
    from scipy.optimize import linprog

    issues = []

    def add(level, hub, msg):
        issues.append((level, hub, msg))

    for (sec, hub), r in rules.groupby(["Sector", "Hub"]):
        label = f"{sec}/{hub}"
        inn, outg = _hub_axes(raw, sec, hub)
        o_keys = set(inn.index)
        d_keys = set(outg.index)
        r_o = set(zip(r.Origin, r.Origin_flow))
        r_d = set(zip(r.Destination, r.Dest_flow))
        for x in sorted(r_o - o_keys):
            add("STALE", label, f"origin {x} is in the rules but not in the raw data")
        for x in sorted(r_d - d_keys):
            add("STALE", label, f"destination {x} is in the rules but not in the raw data")
        for x in sorted(o_keys - r_o):
            add("UNCOVERED", label, f"origin {x} (supply {inn[x]:,.1f}) is in the raw data but has no rule")
        for x in sorted(d_keys - r_d):
            add("UNCOVERED", label, f"destination {x} (demand {outg[x]:,.1f}) is in the raw data but has no rule")

        r = r[[(a, b) in o_keys and (c, d) in d_keys for a, b, c, d in zip(r.Origin, r.Origin_flow, r.Destination, r.Dest_flow)]]
        sup = inn.reindex(sorted(o_keys & r_o)).dropna()
        dem = outg.reindex(sorted(d_keys & r_d)).dropna()
        if len(sup) == 0 or len(dem) == 0:
            continue
        if abs(sup.sum() - dem.sum()) > max(tol, 1e-6 * sup.sum()):
            add("UNBALANCED", label, f"supply {sup.sum():,.2f} vs demand {dem.sum():,.2f} (diff {dem.sum() - sup.sum():+,.2f})")
        ok = r[r.Allowed.astype(bool)]
        for x in sup.index:
            if sup[x] > tol and not ((ok.Origin == x[0]) & (ok.Origin_flow == x[1])).any():
                add("DEAD-END", label, f"origin {x} (supply {sup[x]:,.1f}) has no allowed destination")
        for x in dem.index:
            if dem[x] > tol and not ((ok.Destination == x[0]) & (ok.Dest_flow == x[1])).any():
                add("DEAD-END", label, f"destination {x} (demand {dem[x]:,.1f}) has no allowed origin")
        # feasibility: minimise the unmet demand + unused supply (an LP) under the allowed links
        oi, di = {k: i for i, k in enumerate(sup.index)}, {k: j for j, k in enumerate(dem.index)}
        links = [(oi[(a, b)], di[(c, d)]) for a, b, c, d in zip(ok.Origin, ok.Origin_flow, ok.Destination, ok.Dest_flow)
                 if (a, b) in oi and (c, d) in di]
        no, nd, nl = len(oi), len(di), len(links)
        c_vec = np.r_[np.zeros(nl), np.ones(no), np.ones(nd)]          # x, unused supply u_i, unmet demand v_j
        A = np.zeros((no + nd, nl + no + nd))
        for k, (i, j) in enumerate(links):
            A[i, k] = 1
            A[no + j, k] = 1
        for i in range(no):
            A[i, nl + i] = 1
        for j in range(nd):
            A[no + j, nl + no + j] = 1
        b = np.r_[sup.values, dem.values]
        sol = linprog(c_vec, A_eq=A, b_eq=b, bounds=(0, None), method="highs")
        if sol.status == 0 and sol.fun > max(tol, 1e-6 * sup.sum()):
            u = sol.x[nl:nl + no]
            v = sol.x[nl + no:]
            for x, i in oi.items():
                if u[i] > 1e-6 * max(1, sup.sum()):
                    add("INFEASIBLE", label, f"origin {x}: {u[i]:,.2f} of its supply cannot be placed with the allowed links")
            for x, j in di.items():
                if v[j] > 1e-6 * max(1, sup.sum()):
                    add("INFEASIBLE", label, f"destination {x}: {v[j]:,.2f} of its demand cannot be covered by the allowed origins")
    out = pd.DataFrame(issues, columns=["level", "hub", "message"])
    if show:
        if out.empty:
            print("validate_rules: no problems found.")
        else:
            for lvl in ("STALE", "UNCOVERED", "DEAD-END", "INFEASIBLE", "UNBALANCED"):
                s = out[out.level == lvl]
                if len(s):
                    print(f"\n{lvl} ({len(s)})")
                    for _, x in s.iterrows():
                        print(f"  - [{x.hub}] {x.message}")
    return out


def save_rules(rules: pd.DataFrame, path: str) -> None:
    """Write the rules table (csv, or xlsx if the path ends in .xlsx). Edit the 'Allowed' column."""
    out = rules.copy()
    out["Allowed"] = out["Allowed"].astype(int)
    out.to_excel(path, index=False) if path.lower().endswith(".xlsx") else out.to_csv(path, index=False)


def load_rules(path: str) -> pd.DataFrame:
    """Read a rules table written by save_rules (Allowed: 1/0, True/False, yes/no, x/.)."""
    r = pd.read_excel(path) if path.lower().endswith(".xlsx") else pd.read_csv(path, keep_default_na=False)
    for c in RULE_COLS:
        if c not in r.columns:
            raise ValueError(f"Rules file is missing column '{c}'. Columns: {list(r.columns)}")
    truth = {"1", "true", "yes", "y", "x", "t", "1.0"}
    r["Allowed"] = r["Allowed"].map(lambda v: str(v).strip().lower() in truth)
    for c in ("Origin_flow", "Dest_flow", "Note"):
        r[c] = r[c].fillna("").astype(str)
    return r[RULE_COLS]


# ----------------------------------------------------------------------------------------
# editing the rules
# ----------------------------------------------------------------------------------------
def _sel(col: pd.Series, spec) -> pd.Series:
    """Rows of `col` matching spec: None = all; a label or a list of labels; '*' and '?' wildcards allowed
    (case-insensitive), e.g. '*residues', 'Cereals*'."""
    from node_labels import label_matches
    if spec is None:
        return pd.Series(True, index=col.index)
    specs = [spec] if isinstance(spec, str) else list(spec)
    m = pd.Series(False, index=col.index)
    for p in specs:
        m |= col.astype(str).map(lambda v, p=p: label_matches(v, p))
    return m


def set_links(rules: pd.DataFrame, sector: str, hub: str, origin=None, to=None, origin_flow=None, to_flow=None,
              allowed: bool = True, only: bool = False, note: str = "", show: bool = True) -> pd.DataFrame:
    """Allow (or forbid) links in the rules table and return the updated table.

    origin / to          origin node(s) and destination node(s): a label, a list, or a wildcard ('*residues')
    origin_flow/to_flow  restrict to certain flow labels (e.g. a crop, a waste stream)
    only=True            for the selected origins, the destinations in `to` become the ONLY allowed ones
    Unknown labels raise an error that lists close matches, so typos cannot silently do nothing.
    """
    r = rules.copy()
    base = (r.Sector == sector) & (r.Hub == hub)
    if not base.any():
        raise _no_rules_error(r, sector, hub)
    for name, col, spec in (("origin", "Origin", origin), ("to", "Destination", to),
                            ("origin_flow", "Origin_flow", origin_flow), ("to_flow", "Dest_flow", to_flow)):
        if spec is not None and not (_sel(r.loc[base, col], spec)).any():
            known = sorted(set(r.loc[base, col]))
            raise KeyError(f"{name}={spec!r} matches nothing in {sector}/{hub}. Known {col} labels: {known}")
    o = base & _sel(r.Origin, origin) & _sel(r.Origin_flow, origin_flow)
    d = _sel(r.Destination, to) & _sel(r.Dest_flow, to_flow)
    if only:
        r.loc[o & ~d, "Allowed"] = not allowed
    r.loc[o & d, "Allowed"] = allowed
    if note:
        r.loc[o & d, "Note"] = note
    if show:
        n = int((o & d).sum())
        print(f"{'allowed' if allowed else 'forbidden'}: {n} link(s) set" + (" (others of the selected origins reversed)" if only else ""))
        for (org, fl), g in r[o].groupby(["Origin", "Origin_flow"], sort=False):
            ok = sorted(set(g[g.Allowed].Destination))
            print(f"   {org} | {fl}  ->  {', '.join(ok) if ok else 'NOTHING allowed'}")
    return r


def allow(rules, sector, hub, origin=None, to=None, **kw):
    """set_links(..., allowed=True)."""
    return set_links(rules, sector, hub, origin=origin, to=to, allowed=True, **kw)


def disallow(rules, sector, hub, origin=None, to=None, **kw):
    """set_links(..., allowed=False)."""
    return set_links(rules, sector, hub, origin=origin, to=to, allowed=False, **kw)


def _sheet_name(sector, hub):
    return re.sub(r"[\\/*?:\[\]]", "-", f"{sector} - {hub}")[:31]


def save_rules_grid(rules: pd.DataFrame, path: str) -> None:
    """Write one Excel sheet per hub as a GRID: origins in rows, destinations in columns, 'x' = allowed.
    Edit the grid (type x, or clear the cell) and read it back with load_rules_grid. Supply and demand
    (kt) are shown so you can see what each link has to carry."""
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for (sec, hub), r in rules.groupby(["Sector", "Hub"], sort=False):
            dests = list(dict.fromkeys(zip(r.Destination, r.Dest_flow)))
            origs = list(dict.fromkeys(zip(r.Origin, r.Origin_flow)))
            ok = {(a, b, c, d): v for a, b, c, d, v in zip(r.Origin, r.Origin_flow, r.Destination, r.Dest_flow, r.Allowed)}
            sup = r.groupby(["Origin", "Origin_flow"], sort=False)["Supply"].first()
            dem = r.groupby(["Destination", "Dest_flow"], sort=False)["Demand"].first()
            rows = [["SECTOR", sec, ""] + [""] * len(dests), ["HUB", hub, ""] + [""] * len(dests), [""] * (3 + len(dests)),
                    ["Origin", "Origin_flow", "Supply"] + [d[0] for d in dests],
                    ["", "", "Dest_flow ->"] + [d[1] for d in dests]]
            for o in origs:
                rows.append([o[0], o[1], round(float(sup[o]), 3)] + ["x" if ok.get((o[0], o[1], d[0], d[1]), False) else "" for d in dests])
            rows.append(["DEMAND", "", ""] + [round(float(dem[d]), 3) for d in dests])
            pd.DataFrame(rows).to_excel(xw, sheet_name=_sheet_name(sec, hub), header=False, index=False)


def load_rules_grid(path: str, base: pd.DataFrame, show: bool = True, summarize: bool = True, raw=None,
                    allowed_links=None, max_items: int = 4) -> pd.DataFrame:
    """Read the grids written by save_rules_grid and apply them to `base` (the rules table they came from).
    Any non-empty cell other than '.', '0', 'no', 'false' counts as allowed.

    It prints which links changed with respect to `base` and, with summarize=True, a summary of ALL the settings
    the resulting table produces (see summarize_settings): agriculture_validity_rules, agriculture_import_rules,
    fisheries_validity_rules, forestry_validity_rules, and, if you pass it, the allowed_links of build_matrix.
    Pass raw= to also validate the table against the raw data.
    """
    r = base.copy()
    xl = pd.ExcelFile(path)
    changes = []
    for sh in xl.sheet_names:
        g = xl.parse(sh, header=None, dtype=object).fillna("")
        if g.shape[0] < 6 or str(g.iat[0, 0]).strip() != "SECTOR":
            continue
        sec, hub = str(g.iat[0, 1]).strip(), str(g.iat[1, 1]).strip()
        dests = [(str(g.iat[3, j]).strip(), str(g.iat[4, j]).strip()) for j in range(3, g.shape[1])]
        for i in range(5, g.shape[0]):
            if str(g.iat[i, 0]).strip() in ("DEMAND", ""):
                continue
            o, f = str(g.iat[i, 0]).strip(), str(g.iat[i, 1]).strip()
            for k, (t, df_) in enumerate(dests):
                v = str(g.iat[i, 3 + k]).strip().lower()
                val = v not in ("", ".", "0", "no", "false", "nan")
                m = (r.Sector == sec) & (r.Hub == hub) & (r.Origin == o) & (r.Origin_flow == f) & (r.Destination == t) & (r.Dest_flow == df_)
                if not m.any():
                    print(f"  WARNING [{sh}] ignored: {o} | {f} -> {t} {df_} is not in the rules table")
                    continue
                old = bool(r.loc[m, "Allowed"].iloc[0])
                if old != val:
                    changes.append((sec, hub, o, f, t, df_, old, val))
                r.loc[m, "Allowed"] = val
    if show:
        print(f"load_rules_grid: {len(changes)} link(s) changed with respect to the base table")
        for sec, hub, o, f, t, df_, old, val in changes[:30]:
            print(f"   [{sec}/{hub}] {o} | {f} -> {t}{(' [' + df_ + ']') if df_ else ''}: "
                  f"{'allowed' if old else 'forbidden'} -> {'ALLOWED' if val else 'FORBIDDEN'}")
        if len(changes) > 30:
            print(f"   ... and {len(changes) - 30} more")
        if summarize:
            summarize_settings(r, raw=raw, allowed_links=allowed_links, max_items=max_items)
    return r


# ----------------------------------------------------------------------------------------
# from the rules table to the parameters disaggregate() takes
# ----------------------------------------------------------------------------------------
def _build_params(rules: pd.DataFrame):
    """Build agriculture_validity_rules, agriculture_import_rules, fisheries_validity_rules and forestry_validity_rules in exactly
    the format disaggregate() expects, from the rules table.

    Agriculture: origins with the same allowed destinations are put in one group of agriculture_validity_rules
    (origin names follow the legacy naming: '<crop> Production', '<crop> residues'); imports go to
    agriculture_import_rules.
    Fisheries: one list per origin (a dict per flow label when an origin has several, e.g. Imports); a destination
    with several flow labels (the waste streams) is reported as its Target name.
    Forestry: {hub: {origin: [destinations]}}; a destination is 'Target' or 'Target|Flow' when only some of its
    flow labels are allowed.
    """
    # CHANGED: keys named like the arguments of disaggregate (before: "target_mappings", "import_mappings")
    out = {"agriculture_validity_rules": {}, "agriculture_import_rules": {}, "fisheries_validity_rules": {},
           "forestry_validity_rules": {}}
    notes = []

    def dest_list(g):
        res = []
        for d, gg in g.groupby("Destination", sort=False):
            if gg.Allowed.all():
                res.append(d)
            elif gg.Allowed.any():
                notes.append(f"{g.Origin.iloc[0]} | {g.Origin_flow.iloc[0]} -> {d}: only some flow labels allowed "
                             f"({sorted(gg[gg.Allowed].Dest_flow)}); the dictionary format cannot express that")
                res.append(d)
        return res

    # --- agriculture
    r = rules[(rules.Sector == "Agriculture") & (rules.Hub == "Biomass supply")]
    groups = {}
    for (o, f), g in r.groupby(["Origin", "Origin_flow"], sort=False):
        dl = dest_list(g)
        if o == "Imports":
            out["agriculture_import_rules"][f] = dl
        else:
            groups.setdefault(tuple(dl), []).append((_legacy_name("Agriculture", o, f), o))
    used = set()
    for dl, items in groups.items():
        srcs = {o for _, o in items}
        base = (srcs.pop().lower() if len(srcs) == 1 else "group")
        name, k = base, 2
        while name in used:
            name, k = f"{base}_{k}", k + 1
        used.add(name)
        out["agriculture_validity_rules"][name] = {"sources": [n for n, _ in items], "targets": list(dl)}
        if not dl:
            notes.append(f"group '{name}' ({[n for n, _ in items]}) has NO allowed destination: its flows will be dropped")

    # --- fisheries
    r = rules[(rules.Sector == "Fisheries") & (rules.Hub == "Biomass supply")]
    for o, g in r.groupby("Origin", sort=False):
        flows = list(dict.fromkeys(g.Origin_flow))
        if len(flows) > 1:
            out["fisheries_validity_rules"][o] = {f: dest_list(g[g.Origin_flow == f]) for f in flows}
        else:
            out["fisheries_validity_rules"][o] = dest_list(g)

    # --- forestry
    for hub, hr in rules[rules.Sector == "Forestry"].groupby("Hub", sort=False):
        if hub != "Roundwood":
            notes.append(f"Forestry hub '{hub}': disaggregate() only resolves 'Roundwood'; these rules are not used")
            continue
        d = {}
        for o, g in hr.groupby("Origin", sort=False):
            lst = []
            for t, gg in g.groupby("Destination", sort=False):
                if gg.Allowed.all():
                    lst.append(t)
                else:
                    lst += [f"{t}|{fl}" for fl in gg[gg.Allowed].Dest_flow]
            d[o] = lst
        out["forestry_validity_rules"][hub] = d

    return out, notes


def to_legacy_params(rules: pd.DataFrame, show: bool = True) -> dict:
    """Build agriculture_validity_rules, agriculture_import_rules, fisheries_validity_rules and forestry_validity_rules in exactly
    the format disaggregate() expects, from the rules table. See summarize_settings for a full listing."""
    out, notes = _build_params(rules)
    if show:
        print("to_legacy_params:")
        print(f"  agriculture_validity_rules  {len(out['agriculture_validity_rules'])} group(s): "
              + "; ".join(f"{k} ({len(v['sources'])} sources -> {len(v['targets'])} targets)"
                          for k, v in out["agriculture_validity_rules"].items()))
        print(f"  agriculture_import_rules    {len(out['agriculture_import_rules'])} import flow(s)")
        print(f"  fisheries_validity_rules {len(out['fisheries_validity_rules'])} origin(s)")
        print(f"  forestry_validity_rules  {sum(len(v) for v in out['forestry_validity_rules'].values())} origin rule(s)")
        for n in notes:
            print(f"  NOTE: {n}")
    return out


def _items(items, max_items):
    items = [str(x) for x in items]
    if max_items is None or len(items) <= max_items:
        return ", ".join(items)
    return ", ".join(items[:max_items]) + f" (+{len(items) - max_items} more)"


def summarize_settings(rules, raw=None, allowed_links=None, max_items: int = 4,
                       show: bool = True) -> dict:
    """Everything the rules table (plus the other link dictionaries you pass) will feed into the pipeline.

    rules                    the rules table (or a dict already in the disaggregate() format)
    raw                      optional: validates the table against the raw data
    allowed_links            optional: the dictionary you pass to build_matrix (what Feed & food products feeds)
    max_items                names shown per list (None = all)
    Returns {'params': ..., 'notes': [...], 'problems': [...]}.
    """
    if isinstance(rules, dict):
        params, notes = rules, []
        tbl = None
    else:
        params, notes = _build_params(rules)
        tbl = rules
    problems = []
    out = []

    def line(x=""):
        out.append(x)

    line("SETTINGS SUMMARY - what disaggregate() and build_matrix() will receive")

    # ---- target_mappings
    tm = params.get("agriculture_validity_rules", params.get("target_mappings"))
    line(f"\nagriculture_validity_rules (Agriculture, Biomass supply -> targets)  [{len(tm)} group(s)]")
    for name, g in tm.items():
        line(f"  {name:<20} [{len(g['sources'])} origin(s)] {_items(g['sources'], max_items)}")
        line(f"  {'':<20} -> {', '.join(g['targets']) if g['targets'] else 'NOTHING (their flow is dropped)'}")
    # ---- import_mappings
    im = params.get("agriculture_import_rules", params.get("import_mappings"))
    line(f"\nagriculture_import_rules (Agriculture imports -> targets)  [{len(im)} import flow(s)]")
    for k, v in im.items():
        line(f"  {k:<36} -> {', '.join(v) if v else 'NOTHING (only used if the import flow is non-zero)'}")
    # ---- fisheries
    fr = params["fisheries_validity_rules"]
    line(f"\nfisheries_validity_rules (Fisheries, Biomass supply -> targets)  [{len(fr)} origin(s)]")
    for o, v in fr.items():
        if isinstance(v, dict):
            for f, lst in v.items():
                line(f"  {(o + ' | ' + f):<36} -> {', '.join(lst) if lst else 'NOTHING'}")
        else:
            line(f"  {o:<36} -> {', '.join(v) if v else 'NOTHING'}")
    # ---- forestry
    fo = params["forestry_validity_rules"]
    n_fo = sum(len(v) for v in fo.values())
    line(f"\nforestry_validity_rules (Forestry, Roundwood -> targets)  [{n_fo} origin(s)]")
    for hub, rr in fo.items():
        for o, lst in rr.items():
            line(f"  {o:<28} -> {', '.join(lst) if lst else 'NOTHING'}")
    if not fo:
        line("  (none: every origin may feed every destination)")
    # ---- allowed_links of build_matrix
    if allowed_links is not None:
        by_t = {}
        for k, v in allowed_links.items():
            by_t.setdefault(tuple(x.strip() for x in v), []).append(k.strip())
        n = len(allowed_links)
        line(f"\nallowed_links (parameter of build_matrix: what Feed & food products feeds)  [{n} entr{'y' if n == 1 else 'ies'}]")
        for tg, ks in sorted(by_t.items(), key=lambda kv: -len(kv[1])):
            kind = "fixed" if len(tg) == 1 else "shared"
            line(f"  {kind:<7} -> {', '.join(tg):<48} [{len(ks)}] {_items(ks, max(max_items, 6))}")
    # ---- problems (each root cause once)
    if tbl is not None:
        sup = tbl.groupby(["Sector", "Hub", "Origin", "Origin_flow"], sort=False).agg(supply=("Supply", "first"), ok=("Allowed", "any"))
        for (sec, hub, o, f), r in sup[(~sup.ok) & (sup.supply > 1e-9)].iterrows():
            problems.append(f"[{sec}/{hub}] {o} | {f} (supply {r.supply:,.1f}) has NO allowed destination: its flow is dropped")
        dem = tbl.groupby(["Sector", "Hub", "Destination", "Dest_flow"], sort=False).agg(demand=("Demand", "first"), ok=("Allowed", "any"))
        for (sec, hub, d, f), r in dem[(~dem.ok) & (dem.demand > 1e-9)].iterrows():
            problems.append(f"[{sec}/{hub}] destination {d}{(' [' + f + ']') if f else ''} (demand {r.demand:,.1f}) "
                            f"has NO allowed origin: it cannot be filled")
        blocked = len(problems)
        if raw is not None:
            v = validate_rules(raw, tbl, show=False)
            for lvl, hub, msg in v.itertuples(index=False):
                if lvl == "DEAD-END":
                    continue                              # already reported above, from the table
                if lvl == "INFEASIBLE" and blocked:
                    continue                              # knock-on effect of the blocked links
                problems.append(f"{lvl} [{hub}] {msg}")
            knock = int((v.level == "INFEASIBLE").sum()) if blocked else 0
            if knock:
                problems.append(f"{knock} further shortfall(s) elsewhere in the hub follow from the blocked links above")
    for n_ in notes:
        if "NO allowed destination" in n_:
            continue                                      # same problem, reported above
        problems.append(f"NOTE {n_}")
    line("")
    if problems:
        line(f"CHECKS  [{len(problems)}]")
        for p in problems:
            line(f"  - {p}")
    else:
        line("CHECKS: no problems found" + ("" if raw is not None else " (pass raw= for the full validation against the raw data)"))
    if show:
        print("\n".join(out))
    return {"params": params, "notes": notes, "problems": problems}
