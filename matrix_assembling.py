import fnmatch
import difflib

import pandas as pd
import numpy as np

from node_labels import label_matches, norm

# the allocation methods are shared with the disaggregation (allocation.py)
from allocation import ALLOCATION_METHODS, allocation_table, check_spec, _Links, _allocate, _record_allocation

# ======================================================================================================
# Relabeling rules
# ======================================================================================================
# Every renaming that build_matrix performs is a ROW of this table, so it can be seen, edited, saved and
# checked. build_matrix reports how many flows (and how much mass) each rule touched, and warns about a
# required rule that matched nothing: that is what a changed raw label looks like.
#
#   stage     'pre'   before the Detail column becomes the node name (columns Source, Detail, Target)
#             'post'  after it (columns Source, Target, Source1, Target1)   [Target here = the old Detail]
#             'post2' after the process -> product split
#   Source, Detail, Target, Source1, Target1   conditions; blank = any; wildcards (* ?) allowed;
#                                              '@Col' = equal to the value of column Col in the same row
#   action    'set'   col := value        'sub'  regex substitution in col (pattern -> repl)
#             'drop'  delete the matching rows
#   required  False = it is normal for the rule to match nothing with the current data
RULE_COLS = ["stage", "name", "Source", "Detail", "Target", "Source1", "Target1",
             "action", "col", "value", "pattern", "repl", "required", "note"]


def _rule(stage, name, when, action="set", col=None, value=None, pattern=None, repl=None, required=True, note=""):
    r = {c: "" for c in RULE_COLS}
    r.update(stage=stage, name=name, action=action, col=col or "", value=value or "", pattern=pattern or "",
             repl=repl or "", required=required, note=note)
    r.update(when)
    return r


def default_relabel_rules() -> pd.DataFrame:
    """The renamings that used to be hardcoded in build_matrix, in the same order."""
    R = []
    R.append(_rule("pre", "grazing output", {"Source": "Grazing", "Detail": "Agriculture biomass"},
                   col="Detail", value="Grazing products", note="name the grazing product"))
    for prefix, src in (("Plant-based", "Plant-based food supply"), ("Animal-based", "Feed & bedding")):
        for raw_lab, new_lab in (("Carbohydrates", "Carbohydrates"), ("Fats", "Fats"),
                                 ("Others", "Other nutrients"), ("Proteins", "Proteins")):
            R.append(_rule("pre", f"{prefix} {new_lab}", {"Source": src, "Detail": raw_lab}, col="Detail",
                           value=f"{prefix} {new_lab}", note="separate animal- and plant-based nutrient flows"))
    for src, new_lab in (("Material industry", "Material industry products"), ("Solid wood products", "Solid wood-based products"),
                         ("Wood pulp", "Wood pulp products"), ("Solid wood products imports", "Imported solid wood products"),
                         ("Wood pulp imports", "Imported wood pulp")):
        R.append(_rule("pre", f"forestry products: {src}", {"Source": src, "Detail": "Products"}, col="Detail",
                       value=new_lab, note="forestry 'Products' flows need a node name per source"))
    R.append(_rule("post", "drop self-loop fishmeal for feed", {"Source": "Fishmeal & oil for feed", "Target": "Fishmeal & oil for feed"},
                   action="drop", required=False, note="raw data before 2023 only (fishmeal for feed existed in both sectors)"))
    R.append(_rule("post", "fishmeal animal husbandry -> feed", {"Source": "Fishmeal & oil", "Target": "Fishmeal & oil",
                   "Target1": "Fishmeal & oil for animal husbandry"}, col="Target1", value="Feed & bedding", required=False,
                   note="raw data before 2023 only"))
    R.append(_rule("post", "fishmeal non-food uses -> feed", {"Source": "Fishmeal & oil", "Target": "Fishmeal & oil",
                   "Target1": "Non food uses"}, col="Target1", value="Feed & bedding",
                   note="ASSUMPTION: the 'Non food uses' outflow of fishmeal is treated as feed"))
    R.append(_rule("post", "biofuels node", {"Source": "Biofuels", "Target": "Agriculture biomass"}, col="Target",
                   value="Biofuels for bioenergy", note="avoid merging with the generic label"))
    R.append(_rule("post", "biofuels -> bioenergy", {"Source1": "Agriculture biomass", "Target1": "Bioenergy"}, col="Source1",
                   value="Biofuels for bioenergy"))
    R.append(_rule("post", "F&FP supply node", {"Source": "Feed & food products", "Target": "Agriculture biomass"}, col="Target",
                   value="Feed & food products supply"))
    R.append(_rule("post", "F&FP supply -> feed", {"Source1": "Agriculture biomass", "Target1": "Feed & bedding"}, col="Source1",
                   value="Feed & food products supply"))
    R.append(_rule("post", "F&FP supply -> plant food", {"Source1": "Agriculture biomass", "Target1": "Plant-based food supply"},
                   col="Source1", value="Feed & food products supply"))
    R.append(_rule("post", "fishmeal product node", {"Source": "Fishmeal & oil", "Target": "Fishmeal & oil"}, col="Target",
                   value="Fishmeal & oil products", note="avoid merging the process and its product"))
    R.append(_rule("post", "fishmeal product as source", {"Source1": "Fishmeal & oil"}, col="Source1", value="Fishmeal & oil products"))
    R.append(_rule("post2", "residues come from crop production", {"Source": "* residues", "Target": "@Source"}, action="sub",
                   col="Source", pattern=" residues$", repl=" Production",
                   note="the residues node of a crop is produced by that crop's production node"))
    return pd.DataFrame(R, columns=RULE_COLS)


def _cond_mask(df, cond_cols, rule):
    m = pd.Series(True, index=df.index)
    for c in cond_cols:
        v = str(rule[c]).strip()
        if v == "" or v.lower() == "nan":
            continue
        if c not in df.columns:
            return pd.Series(False, index=df.index)
        if v.startswith("@"):
            other = v[1:]
            # CHANGED: compared ignoring case and blanks (node_labels). Before: exact equality / fnmatchcase.
            m &= df[c].astype(str).map(norm) == df[other].astype(str).map(norm)
        else:
            m &= df[c].astype(str).map(lambda x, p=v: label_matches(x, p))
    return m


def apply_relabel_rules(df, rules, stage, value_col="Value (THOUSAND TONNES)"):
    """Apply the rules of one stage, in table order. Returns (df, hits) where hits has one row per rule."""
    cond_cols = ["Source", "Detail", "Target", "Source1", "Target1"]
    hits = []
    r = rules[rules["stage"] == stage]
    for _, rule in r.iterrows():
        m = _cond_mask(df, cond_cols, rule)
        n = int(m.sum())
        mass = float(df.loc[m, value_col].abs().sum()) if (n and value_col in df.columns) else 0.0
        if n:
            if rule["action"] == "drop":
                df = df[~m]
            elif rule["action"] == "sub":
                df.loc[m, rule["col"]] = df.loc[m, rule["col"]].astype(str).str.replace(rule["pattern"], rule["repl"], regex=True)
            else:
                df.loc[m, rule["col"]] = rule["value"]
        hits.append(dict(stage=stage, name=rule["name"], rows=n, mass=mass, required=bool(rule["required"])))
    return df, hits


def save_relabel_rules(rules, path):
    """csv or xlsx (by extension)."""
    rules.to_excel(path, index=False) if str(path).lower().endswith(".xlsx") else rules.to_csv(path, index=False)


def load_relabel_rules(path):
    r = pd.read_excel(path) if str(path).lower().endswith(".xlsx") else pd.read_csv(path, keep_default_na=False)
    missing = [c for c in RULE_COLS if c not in r.columns]
    if missing:
        raise ValueError(f"Relabel rules file is missing column(s) {missing}")
    r = r[RULE_COLS].fillna("")
    r["required"] = r["required"].map(lambda v: str(v).strip().lower() in ("true", "1", "yes", "y", "x"))
    return r



# ======================================================================================================
# Settings
# ======================================================================================================
# Everything build_matrix assumes about the STRUCTURE of the data that is not a plain renaming (those are the
# relabel rules above). The defaults reproduce the behaviour of the previous versions; change only what you need,
# either by passing a partial dict (build_matrix(..., settings={'exports_node': 'Exports'})) or by saving /
# loading a json file (save_settings / load_settings).
#
#   ffp                   the 'Feed & food products' split: the artificial node, its supply node, and the nodes
#                         that replace it (any number >= 1). Flows entering the node are sent to the
#                         destinations allowed by allowed_links; the amount each destination must receive is
#                         fixed by the supply flows of the supply node.
#   circular_input_nodes  nodes whose diagonal is taken from what they produce (the total of their outflows in
#                         the source data) instead of the sum of their inputs; needed when the product of a
#                         process is also listed among its own inputs (Aquaculture).
#   forced_diagonals      [node, input node]: the node's diagonal is set equal to its inflow from the input node
#                         (fixes a process that is unbalanced in the source data). The row sum of the node
#                         becomes positive.
#   process_product       [process, product]: one node is split into the process and the product it makes.
#   bioenergy_patch       [bioenergy node, biofuels node]: the flow into the first is replaced by the sum of the
#                         flows into the second (the size of the correction is reported). null = no patch.
#   imports_node, import_prefixes   the bookkeeping source that is removed, and the prefixes of the imported
#                         product nodes it feeds.
#   generic_waste_node, aggregated_waste_name   the waste pass-through node that is emptied, and the name of the
#                         merged node when aggregate_waste=True.
#   exports_node, export_prefix     the exports node and the prefix of the per-product export nodes it is split into.
#   primary_threshold     columns summing to more than this (kt) are placed first when sorting the matrix.
#   generic_labels        raw labels that must not survive as node names (checked by matrix_preflight).
import copy
import json

_SETTING_KEYS = ("ffp", "circular_input_nodes", "forced_diagonals", "process_product", "bioenergy_patch",
                 "imports_node", "import_prefixes", "generic_waste_node", "aggregated_waste_name",
                 "exports_node", "export_prefix", "primary_threshold", "generic_labels")


def default_settings() -> dict:
    return {
        "ffp": {"node": "Feed & food products", "supply": "Feed & food products supply",
                "destinations": ["Feed & bedding", "Plant-based food supply"]},
        "circular_input_nodes": ["Aquaculture"],
        "forced_diagonals": [["Aquaculture", "Fishmeal & oil products"]],
        "process_product": [["Aquaculture", "Aquaculture products"], ["Capture fisheries", "Capture fisheries products"]],
        "bioenergy_patch": ["Bioenergy", "Biofuels"],
        "imports_node": "Imports",
        "import_prefixes": ["Imported ", "Import of "],
        "generic_waste_node": "Food waste",
        "aggregated_waste_name": "Waste",
        "exports_node": "Exports",
        "export_prefix": "Export of ",
        "primary_threshold": 1.0,
        "generic_labels": ["Agriculture biomass", "Products"],
    }


def resolve_settings(settings=None, balance_bioenergy=True, process_product=None) -> dict:
    """Defaults overlaid with the user's (partial) settings; typos in the keys raise an error.
    balance_bioenergy=False and process_product=[...] (the older parameters) are still honoured."""
    out = default_settings()
    for k, v in (settings or {}).items():
        if k not in _SETTING_KEYS:
            import difflib as _d
            raise KeyError(f"Unknown setting '{k}'. Valid settings: {list(_SETTING_KEYS)}. "
                           f"Closest: {_d.get_close_matches(k, _SETTING_KEYS, n=2) or 'none'}")
        if k == "ffp":
            out["ffp"].update(v)
        else:
            out[k] = copy.deepcopy(v)
    if not balance_bioenergy:
        out["bioenergy_patch"] = None
    if process_product is not None:
        out["process_product"] = [list(p) for p in process_product]
    f = out["ffp"]
    if not f.get("destinations"):
        raise ValueError("settings['ffp']['destinations'] needs at least one node")
    for key in ("node", "supply"):
        if not f.get(key):
            raise ValueError(f"settings['ffp']['{key}'] is empty")
    out["ffp"]["destinations"] = list(f["destinations"])
    out["import_prefixes"] = tuple(out["import_prefixes"])
    return out


def save_settings(settings: dict, path: str) -> None:
    """Write the settings (merged with the defaults) as json, to edit by hand."""
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(resolve_settings(settings), fh, indent=2, ensure_ascii=False, default=list)


def load_settings(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _one(df, source, target, what=""):
    """Value of the single flow source -> target, with a clear error if it is not there."""
    m = (df["Source1"] == source) & (df["Target1"] == target)
    if not m.any():
        near = difflib.get_close_matches(source, df["Source1"].astype(str).unique(), n=3, cutoff=0.5)
        raise ValueError(f"build_matrix needs the flow '{source}' -> '{target}'{(' (' + what + ')') if what else ''} but it "
                         f"is not in the data. Closest source labels: {near or 'none'}. A raw label probably changed: "
                         f"run matrix_preflight(...) to see which relabel rule or node is affected.")
    return df.loc[m, "Value1"].values[0]


# Helper functions
def preprocess_feed_food(df, ffp=None):
    """Size the supply flows of the F&FP supply node (one per destination) so that they carry the whole
    inflow of F&FP, keeping the proportions of the source data."""
    ffp = ffp or default_settings()["ffp"]
    FFP, SUP, dests = ffp["node"], ffp["supply"], ffp["destinations"]
    flow_orig = {d: _one(df, SUP, d, f"supply to '{d}'") for d in dests}
    original_diag_ffps = _one(df, SUP, SUP, "diagonal of the F&FP supply node")
    diag_ffp = _one(df, FFP, FFP, "diagonal of F&FP")

    df.loc[(df['Source1'] == FFP) & (df['Target1'] == SUP), 'Value1'] = -diag_ffp
    updated_flow = _one(df, FFP, SUP, "F&FP to its supply node")
    df.loc[(df['Source1'] == SUP) & (df['Target1'] == SUP), 'Value1'] = -updated_flow

    new_diag_ffps = _one(df, SUP, SUP)
    for d in dests:
        ratio = flow_orig[d] / original_diag_ffps if original_diag_ffps != 0 else 0
        df.loc[(df['Source1'] == SUP) & (df['Target1'] == d), 'Value1'] = ratio * new_diag_ffps
    for d in dests:
        updated = _one(df, SUP, d)
        df.loc[(df['Source1'] == d) & (df['Target1'] == d), 'Value1'] = -updated
    return df


def disag_feedfood(df, ffp=None):
    """Each destination's diagonal := minus the sum of what it receives from other nodes."""
    ffp = ffp or default_settings()["ffp"]
    df['Value1'] = pd.to_numeric(df['Value1'], errors='coerce')
    for d in ffp["destinations"]:
        inflows = df[(df['Target1'] == d) & (df['Source1'] != d)]['Value1'].sum()
        adjustment = -inflows
        self_mask = (df['Source1'] == d) & (df['Target1'] == d)
        if not df[self_mask].empty:
            df.loc[self_mask, 'Value1'] = adjustment
        else:
            df = pd.concat([df, pd.DataFrame([{'Source1': d, 'Target1': d, 'Value1': adjustment}])], ignore_index=True)
    return df


def _ras_fit(supply, demand, allowed, max_iter=20000, tol=1e-9):
    """Matrix X with row sums = supply, column sums = demand, non-zero only where allowed (iterative
    proportional fitting from a start proportional to the demand of the allowed destinations)."""
    n, m = allowed.shape
    X = np.zeros((n, m))
    for i in range(n):
        idx = np.where(allowed[i])[0]
        if len(idx) == 0:
            continue
        w = demand[idx].astype(float)
        w = w / w.sum() if w.sum() > 0 else np.ones(len(idx)) / len(idx)
        X[i, idx] = supply[i] * w
    if demand.sum() <= 0:
        return X, True, 0.0
    err = np.inf
    for _ in range(max_iter):
        cs = X.sum(axis=0)
        for j in range(m):
            if cs[j] > 0:
                X[:, j] *= demand[j] / cs[j]
        rs = X.sum(axis=1)
        for i in range(n):
            if rs[i] > 0:
                X[i, :] *= supply[i] / rs[i]
        err = np.abs(X.sum(axis=0) - demand).max()
        if err < tol:   # absolute, in kt (1e-9 kt = 1 mg)
            return X, True, err
    return X, False, err


def redirect_flows(df, allowed_links, ffp=None, allocation=None, alloc_store=None):
    """Eliminate the artificial F&FP node.

    * what leaves it (its waste) leaves through its destinations in the proportion of the supply split;
    * what enters it is sent to the destinations that allowed_links permits: an origin with ONE allowed
      destination is fixed there; an origin with several shares its flow among them so that every destination
      receives exactly its share of the supply (any number of destinations).
    * allocation: how the origins with several destinations are shared (see allocation.py): None or
      {'method': 'proportional'} (default) keeps the original fit; 'prior', 'coefficients', 'fixed', 'priority',
      'optimization' as in the disaggregation. Origins are the flexible ones (e.g. 'Cereals', 'Oil crops'),
      destinations those of ffp (e.g. 'Feed & bedding', 'Plant-based food supply').
    """
    spec = check_spec(allocation, "build_matrix(allocation=...)")
    ffp = ffp or default_settings()["ffp"]
    FFP, SUP, dests = ffp["node"], ffp["supply"], ffp["destinations"]
    allowed_links_clean = {key.strip(): [t.strip() for t in targets] for key, targets in allowed_links.items()}
    df['Value1'] = pd.to_numeric(df['Value1'], errors='coerce')

    outflow = {}
    for d in dests:
        m = (df['Source1'] == SUP) & (df['Target1'] == d)
        outflow[d] = abs(df.loc[m, 'Value1'].values[0]) if not df[m].empty else 0
    total_outflow = sum(outflow.values())
    share = {d: (outflow[d] / total_outflow if total_outflow else 1.0 / len(dests)) for d in dests}

    # what leaves F&FP (its waste) leaves through the nodes that replace it
    ffp_out_mask = (df['Source1'] == FFP) & (~df['Target1'].isin([FFP, SUP]))
    ffp_out = df[ffp_out_mask]
    df = df[~ffp_out_mask]
    ffp_out_rows = []
    for _, r in ffp_out.iterrows():
        for d in dests:
            ffp_out_rows.append({'Source1': d, 'Target1': r['Target1'], 'Value1': r['Value1'] * share[d]})

    mask_original = df['Target1'] == FFP
    original_rows = df[mask_original].copy()
    df = df[~mask_original]

    fixed_rows, flexible_rows = [], []
    for _, row in original_rows.iterrows():
        source = row['Source1'].strip()
        value = row['Value1']
        targets = allowed_links_clean.get(source, [])
        flex = [t for t in targets if t in dests]
        if len(targets) == 1:
            fixed_rows.append({'Source1': source, 'Target1': targets[0], 'Value1': value})
        elif len(flex) >= 2:
            flexible_rows.append((source, value, flex))
        elif len(flex) == 1:
            fixed_rows.append({'Source1': source, 'Target1': flex[0], 'Value1': value})
        elif source != FFP and abs(value) > 1e-9:
            print(f"WARNING redirect_flows: no allowed link for '{source}' ({value:.2f}) - flow dropped")

    df_fixed = pd.DataFrame(fixed_rows)
    fixed_by = {d: (df_fixed[df_fixed['Target1'] == d]['Value1'].sum() if len(df_fixed) else 0.0) for d in dests}
    total_flexible_value = sum(val for _, val, _ in flexible_rows)
    grand = sum(fixed_by.values()) + total_flexible_value
    remaining = {d: grand * share[d] - fixed_by[d] for d in dests}

    flexible_distribution = []
    if flexible_rows:
        for d in dests:
            if remaining[d] * np.sign(grand if grand else 1) < -1e-6:
                print(f"WARNING redirect_flows: flows fixed to '{d}' exceed its share of the supply by "
                      f"{abs(remaining[d]):,.2f}; the flexible flows cannot compensate and the node will not balance")
        demand = np.array([abs(remaining[d]) for d in dests])
        supply = np.array([abs(v) for _, v, _ in flexible_rows], dtype=float)
        allowed = np.array([[d in flex for d in dests] for _, _, flex in flexible_rows])
        # the links of the split as one origin per flexible source (a source listed twice is merged, and the
        # result shared back in proportion to its rows)
        f_names = list(dict.fromkeys(s for s, _, _ in flexible_rows))
        f_sup = np.array([sum(abs(v) for s, v, _ in flexible_rows if s == n) for n in f_names])
        f_allowed = np.array([allowed[[k for k, (s, _, _) in enumerate(flexible_rows) if s == n][0]] for n in f_names])
        oi, dj = np.nonzero(f_allowed)
        seed = np.zeros(len(oi))                         # the neutral start of _ras_fit
        for k, (i, j) in enumerate(zip(oi, dj)):
            idx = np.where(f_allowed[i])[0]
            w = demand[idx] / demand[idx].sum() if demand[idx].sum() > 0 else np.ones(len(idx)) / len(idx)
            seed[k] = f_sup[i] * w[list(idx).index(j)]
        L = _Links(f"matrix '{FFP}'", f_names, list(dests), oi, dj, f_sup, demand, seed,
                   origin_hint="Only origins that allowed_links sends to more than one destination are shared; "
                               "an origin with a single destination goes there whole")
        if spec['method'] != 'proportional':
            Xf = np.zeros(f_allowed.shape)
            Xf[oi, dj] = _allocate(L, spec)
            X = np.array([Xf[f_names.index(s)] * (abs(v) / f_sup[f_names.index(s)] if f_sup[f_names.index(s)] else 0)
                          for s, v, _ in flexible_rows])
        else:
            X, ok, err = _ras_fit(supply, demand, allowed)
            if not ok:
                print(f"WARNING redirect_flows: the flexible flows could not be fitted to the destinations "
                      f"(max error {err:.3g}); check allowed_links")
            Xf = np.array([X[[k for k, (s, _, _) in enumerate(flexible_rows) if s == n]].sum(axis=0) for n in f_names])
        _record_allocation(alloc_store, FFP, FFP, L, Xf[oi, dj])
        for i, (source, value, flex) in enumerate(flexible_rows):
            sign = np.sign(value)
            for j, d in enumerate(dests):
                if allowed[i, j]:
                    flexible_distribution.append({'Source1': source, 'Target1': d, 'Value1': X[i, j] * sign})

    df_flexible = pd.DataFrame(flexible_distribution)
    return pd.concat([df, df_fixed, df_flexible, pd.DataFrame(ffp_out_rows)], ignore_index=True)

def sort_matrix(df, primary_threshold=1.0):
    # Make the matrix square by taking the union of index and columns
    all_labels = sorted(set(df.index) | set(df.columns))
    df = df.reindex(index=all_labels, columns=all_labels, fill_value=0.0)

    col_sums = df.sum(axis=0)

    high_sum_cols = col_sums[col_sums > primary_threshold].index.tolist()
    low_sum_cols  = col_sums[col_sums <= primary_threshold].index.tolist()

    high_sum_cols = sorted(high_sum_cols)
    low_sum_cols  = sorted(low_sum_cols)

    sorted_cols = high_sum_cols + low_sum_cols

    return df.loc[sorted_cols, sorted_cols]

#Disaggregate exports to ensure non-substitutability among them.
#They are placed at the edges of the matrix to avoid messing with indexes

def disaggregate_export(df: pd.DataFrame, exports_node: str = 'Exports', export_prefix: str = 'Export of ') -> pd.DataFrame:
    df = df.copy().astype(float)

    if exports_node not in df.index or exports_node not in df.columns:
        raise ValueError(f"'{exports_node}' must be both in the index and the columns of the dataframe.")

    # Identify rows with negative values in the exports column
    negative_exports = df.loc[df[exports_node] < 0, exports_node]

    for idx, val in negative_exports.items():
        name = f"{export_prefix}{idx}"
        df.loc[name] = pd.Series(0.0, index=df.columns, dtype='float64')
        df[name] = pd.Series(0.0, index=df.index, dtype='float64')

        # Assign the values as specified
        df.loc[idx, name] = val           # original negative value in the new column
        df.loc[name, name] = -val         # opposite sign on diagonal

    df.loc[exports_node] = pd.Series(0.0, index=df.columns, dtype='float64')
    df[exports_node] = pd.Series(0.0, index=df.index, dtype='float64')

    return df

def _prepare_flows(inputdf, relabel_rules=None, settings=None):
    """Everything build_matrix does to the disaggregated table before the pivots: data patch, relabeling,
    Detail -> node swap, process/product split. Returns (table, report). `settings` must already be resolved."""
    V = 'Value (THOUSAND TONNES)'
    settings = resolve_settings(settings)
    rules = default_relabel_rules() if relabel_rules is None else relabel_rules
    inputdf = inputdf.copy()
    report = {"hits": [], "bioenergy": None, "split": []}

    # Data patch (the source data has a small discrepancy between Biofuels and Bioenergy): the bioenergy flow :=
    # sum of everything that goes to Biofuels. The size of the correction is reported.
    if settings["bioenergy_patch"]:
        bio_node, fuel_node = settings["bioenergy_patch"]
        fuel_sum = inputdf.loc[inputdf['Target'] == fuel_node, V].sum()
        m = inputdf['Target'] == bio_node
        report["bioenergy"] = dict(rows=int(m.sum()), raw=float(inputdf.loc[m, V].sum()), set_to=float(fuel_sum),
                                   nodes=(bio_node, fuel_node))
        # CHANGED: the rows into Bioenergy are scaled so that TOGETHER they equal the Biofuels total (with one row,
        # as in the data, this is the same as before). Before, each row was set to the full total:
        # inputdf.loc[m, V] = fuel_sum
        bio_sum = inputdf.loc[m, V].sum()
        if bio_sum != 0:
            inputdf.loc[m, V] = inputdf.loc[m, V] * (fuel_sum / bio_sum)
        elif m.any():
            inputdf.loc[m, V] = fuel_sum / m.sum()

    inputdf, h = apply_relabel_rules(inputdf, rules, "pre")
    report["hits"] += h

    inputdf["Source1"] = inputdf["Detail"]
    inputdf["Target1"] = inputdf["Target"]
    inputdf["Target"] = inputdf["Detail"]
    inputdf["Value1"] = inputdf[V] * -1
    inputdf = inputdf.drop(columns=["Sector", "Target"])
    inputdf = inputdf.rename(columns={'Detail': 'Target'})

    inputdf, h = apply_relabel_rules(inputdf, rules, "post")
    report["hits"] += h

    # Process -> product split: the self-loop becomes production (process -> product) and every outflow
    # leaves from the product node.
    for process_name, product_name in settings["process_product"]:
        mask_self = (inputdf['Source'] == process_name) & (inputdf['Target'] == process_name)
        mask_out = inputdf['Source1'] == process_name
        report["split"].append(dict(process=process_name, product=product_name, self_loop=int(mask_self.sum()), outflows=int(mask_out.sum())))
        inputdf.loc[mask_self, 'Target'] = product_name
        inputdf.loc[mask_out, 'Source1'] = product_name

    inputdf, h = apply_relabel_rules(inputdf, rules, "post2")
    report["hits"] += h
    return inputdf, report


def _print_prep_report(rep):
    hits = pd.DataFrame(rep["hits"])
    if rep["bioenergy"] is not None:
        b = rep["bioenergy"]
        note = "" if b["rows"] == 1 else f"  (WARNING: {b['rows']} Bioenergy rows, each set to the total)"
        delta = b["set_to"] - b["raw"]
        print(f"Bioenergy patch: '{b['nodes'][0]}' raw {b['raw']:,.2f} -> {b['set_to']:,.2f} (sum of '{b['nodes'][1]}'), correction {delta:+,.2f}{note}")
    if len(hits):
        req0 = hits[(hits.rows == 0) & hits.required]
        opt0 = hits[(hits.rows == 0) & ~hits.required]
        print(f"relabel rules: {int((hits.rows > 0).sum())} of {len(hits)} matched ({int(hits.rows.sum())} rows)")
        for r in req0.itertuples():
            print(f"  WARNING relabel rule '{r.name}' matched nothing: a raw label may have changed")
        for r in opt0.itertuples():
            print(f"  note: optional rule '{r.name}' matched nothing (normal for the current data)")
    for sp in rep["split"]:
        if sp["self_loop"] == 0 and sp["outflows"] == 0:
            print(f"  WARNING process/product split '{sp['process']}' -> '{sp['product']}' matched nothing")




def matrix_preflight(input_csv_path, allowed_links, waste_subcategories=None, nutrient_aggregations=None,
                     relabel_rules=None, balance_bioenergy=True, process_product=None, build=True, show=True,
                     settings=None, allocation=None, aggregate_waste=None):
    """Check the disaggregated data and your settings BEFORE (and by dry-running) build_matrix.

    ERROR  build_matrix would fail or silently drop mass
    WARN   probably a changed raw label or an unintended choice
    INFO   good to know (rule hits, size of the Bioenergy patch, stale entries)
    Returns the issues as a DataFrame.
    aggregate_waste: as in build_matrix, so that the dry build is the matrix you will build (None = aggregate the
    waste when waste_subcategories is given, the old behaviour).
    """
    if isinstance(input_csv_path, str):
        raw = pd.read_csv(input_csv_path)
    else:
        raw = input_csv_path.copy()
        raw.attrs = {}
    issues = []

    def add(level, check, msg):
        issues.append((level, check, msg))

    settings = resolve_settings(settings, balance_bioenergy, process_product)
    ffp = settings["ffp"]
    FFP, SUP, DESTS = ffp["node"], ffp["supply"], ffp["destinations"]
    t, rep = _prepare_flows(raw, relabel_rules, settings)

    # 1. relabeling and data patch
    hits = pd.DataFrame(rep["hits"])
    for r in hits[(hits.rows == 0) & hits.required].itertuples():
        add("WARN", "relabel rule", f"'{r.name}' matched nothing: a raw label it refers to may have changed")
    for r in hits[(hits.rows == 0) & ~hits.required].itertuples():
        add("INFO", "relabel rule", f"optional rule '{r.name}' matched nothing (normal for the current data)")
    for sp in rep["split"]:
        if sp["self_loop"] == 0 and sp["outflows"] == 0:
            add("WARN", "process/product split", f"'{sp['process']}' -> '{sp['product']}' matched nothing")
    b = rep["bioenergy"]
    if b is not None:
        delta = b["set_to"] - b["raw"]
        lvl = "WARN" if abs(delta) > 0.01 * max(abs(b["raw"]), 1e-9) else "INFO"
        add(lvl, "Bioenergy patch", f"Bioenergy flow {b['raw']:,.2f} replaced by the sum of Biofuels {b['set_to']:,.2f} "
                                    f"(correction {delta:+,.2f})" + ("" if b["rows"] == 1 else f"; {b['rows']} Bioenergy rows"))

    # 2. structure the later steps rely on
    nodes_s, nodes_t = set(t["Source1"].astype(str)), set(t["Target1"].astype(str))
    nodes = nodes_s | nodes_t
    needed = [(FFP, "origin of the feed & food products split"), (SUP, "supply node of the F&FP split"),
              (settings["exports_node"], "disaggregate_export needs it")] + [(d, "destination of the F&FP split") for d in DESTS]
    for need, why in needed:
        if need not in nodes:
            add("ERROR", "structure", f"node '{need}' is not in the data ({why}). Closest: {difflib.get_close_matches(need, nodes, n=3) or 'none'}")
    for tgt in DESTS:
        if not ((t["Source1"] == SUP) & (t["Target1"] == tgt)).any():
            add("ERROR", "structure", f"no flow '{SUP}' -> '{tgt}'. The supply node must send a flow to every destination "
                                      f"of the split; it comes from the relabel rules that turn the generic label into '{SUP}'.")
    GW = settings["generic_waste_node"]
    if GW not in nodes:
        add("WARN", "structure", f"no '{GW}' node: the waste pass-through cannot be emptied")
    for node, inp in settings["forced_diagonals"]:
        if node not in nodes or inp not in nodes:
            add("WARN", "settings", f"forced diagonal '{node}' (input '{inp}'): "
                                    f"{[x for x in (node, inp) if x not in nodes]} not in the data, the correction will be skipped")
    for node in settings["circular_input_nodes"]:
        if node not in nodes:
            add("WARN", "settings", f"circular_input_nodes: '{node}' is not in the data")
    all_labels = nodes | set(t["Source"].astype(str)) | set(t["Target"].astype(str))
    if settings["imports_node"] and settings["imports_node"] not in all_labels:
        add("INFO", "settings", f"imports node '{settings['imports_node']}' is not in the data (nothing to remove)")
    for w in (waste_subcategories or []):
        if w not in nodes_s:
            add("ERROR", "waste_subcategories", f"'{w}' is not a node. Closest: {difflib.get_close_matches(w, nodes_s, n=3) or 'none'}")
    for name, subs in (nutrient_aggregations or []):
        for x in subs:
            if x not in nodes_s:
                add("ERROR", "nutrient_aggregations", f"'{x}' (in '{name}') is not a node. Closest: {difflib.get_close_matches(x, nodes_s, n=3) or 'none'}")

    # flows between members of the same aggregation group: they would end up inside the merged node's diagonal
    # and be counted twice (checked on the data, before any aggregation)
    groups = list(nutrient_aggregations or [])
    if aggregate_waste or (aggregate_waste is None and waste_subcategories):
        groups.append((settings["aggregated_waste_name"], list(waste_subcategories or [])))
    for name, subs in groups:
        sub_n = {norm(x) for x in subs}
        inner = t[t["Source1"].astype(str).map(norm).isin(sub_n) & t["Target1"].astype(str).map(norm).isin(sub_n)
                  & (t["Source1"].astype(str).map(norm) != t["Target1"].astype(str).map(norm))
                  & (t["Value1"].abs() > 1e-9)]
        if len(inner):
            add("ERROR", "aggregation", f"{len(inner)} flow(s) between members of '{name}' "
                                        f"({inner[['Source1', 'Target1']].drop_duplicates().values.tolist()[:5]}): "
                                        f"merging them would count these flows twice")

    # 3. allowed_links against what really feeds Feed & food products
    al = {k.strip(): [x.strip() for x in v] for k, v in allowed_links.items()}
    ffp_in = t[(t["Target1"] == FFP) & (t["Source1"] != FFP)].groupby("Source1")["Value1"].sum().abs()
    ffp_in = ffp_in[ffp_in > 1e-9]
    mapped = {o: v for o, v in ffp_in.items() if o in al}
    for o, v in ffp_in.items():
        if o not in al or len(al[o]) < 1:
            sug = difflib.get_close_matches(o, list(al), n=2, cutoff=0.6)
            add("ERROR", "allowed_links", f"'{o}' ({v:,.2f}) feeds Feed & food products but has no usable entry in allowed_links: "
                                          f"its flow will be DROPPED." + (f" Similar keys: {sug}" if sug else ""))
    for k, tg in al.items():
        if k not in set(t.loc[t["Target1"] == FFP, "Source1"].astype(str)):
            add("INFO", "allowed_links", f"key '{k}' matches no origin of Feed & food products in this data (unused)")
        bad = [x for x in tg if x not in DESTS]
        if bad and k in set(t.loc[t["Target1"] == FFP, "Source1"].astype(str)):
            add("WARN", "allowed_links", f"'{k}' lists {bad}: only {DESTS} are destinations of the F&FP split")
    sup = {d: t.loc[(t["Source1"] == SUP) & (t["Target1"] == d), "Value1"].abs().sum() for d in DESTS}
    if sum(sup.values()) > 0 and mapped:
        total = sum(mapped.values())
        for d in DESTS:
            share = sup[d] / sum(sup.values())
            fixed = sum(v for o, v in mapped.items() if al[o] == [d])
            if fixed > total * share + 1e-6:
                add("WARN", "allowed_links", f"flows fixed to '{d}' ({fixed:,.0f}) exceed its share of the supply "
                                             f"({total * share:,.0f}): the flexible flows cannot compensate and the node will not balance")

    # 4. label hygiene
    for g in settings["generic_labels"]:
        if g in nodes or g in set(t["Source"].astype(str)) or g in set(t["Target"].astype(str)):
            add("WARN", "labels", f"the generic raw label '{g}' survived as a node name: it would merge unrelated flows. "
                                  f"A relabel rule is missing or did not match.")
    blanks = [x for x in nodes if x != x.strip()]
    if blanks:
        add("WARN", "labels", f"labels with leading/trailing blanks: {blanks[:5]}")
    imp = settings["imports_node"]
    if imp and imp in set(t["Source"].astype(str)):
        out = t[(t["Source"] == imp)]
        odd = sorted(set(out["Target"].astype(str)) - {x for x in out["Target"].astype(str) if x.startswith(settings["import_prefixes"])})
        if odd:
            add("WARN", "imports", f"'{imp}' feeds nodes that are not imported products: {odd}")

    # 5. dry build and check the invariants the competition model relies on
    out = pd.DataFrame(issues, columns=["level", "check", "message"])
    if build and not (out.level == "ERROR").any():
        try:
            # CHANGED: the dry build uses the same aggregate_waste as the real one (before: always
            # bool(waste_subcategories), i.e. aggregated even when the real build keeps the waste nodes apart)
            agg = bool(waste_subcategories) if aggregate_waste is None else aggregate_waste
            m = build_matrix(input_csv_path, allowed_links, waste_subcategories or [], nutrient_aggregations or [],
                             relabel_rules=relabel_rules, verbose=False, aggregate_waste=agg,
                             settings=settings, allocation=allocation)
            A = m.to_numpy(dtype=float)
            off = A.copy()
            np.fill_diagonal(off, 0.0)
            cs, rs = A.sum(axis=0), A.sum(axis=1)
            tol = max(1e-6, 1e-9 * np.abs(A).max())
            has_inputs = (off < -tol).any(axis=0)
            for j in np.where((np.abs(cs) > tol) & has_inputs)[0]:
                add("WARN", "built matrix", f"column '{m.columns[j]}' has inputs but its column sum is {cs[j]:,.3f}: the node does not balance")
            forced = {str(nd): str(inp) for nd, inp in settings["forced_diagonals"]}
            for i in np.where(rs < -tol)[0]:
                lab = str(m.index[i])
                if lab in forced:
                    add("WARN", "built matrix", f"row '{lab}' has a negative row sum ({rs[i]:,.3f}): its diagonal is "
                                                f"forced to its inflow from '{forced[lab]}' (forced_diagonals), and "
                                                f"with this data it delivers more than that. Check forced_diagonals.")
                else:
                    add("WARN", "built matrix", f"row '{lab}' has a negative row sum ({rs[i]:,.3f})")
            add("INFO", "built matrix", f"dry build OK: {m.shape[0]} x {m.shape[1]}")
        except Exception as e:  # noqa: BLE001
            add("ERROR", "built matrix", f"build_matrix failed: {type(e).__name__}: {e}")
    out = pd.DataFrame(issues, columns=["level", "check", "message"])
    if show:
        if out.empty:
            print("matrix_preflight: no issues.")
        for lvl in ("ERROR", "WARN", "INFO"):
            sub = out[out.level == lvl]
            if len(sub):
                print(f"\n{lvl} ({len(sub)})")
                for r in sub.itertuples():
                    print(f"  - [{r.check}] {r.message}")
    return out


def build_matrix(
    input_csv_path,
    allowed_links,
    waste_subcategories,
    nutrient_aggregations,
    aggregate_waste=True,
    relabel_rules=None,
    balance_bioenergy=True,
    process_product=None,
    verbose=True,
    settings=None,
    allocation=None
):
    """
    This function reads disaggregated data, processes it, and builds the final matrix.
    Key modeling choices are passed as parameters.

    Args:
        input_csv_path (str or pd.DataFrame): The file path to the input CSV data or a pandas DataFrame.
        allowed_links (dict): A dictionary defining valid pathways for redirecting flows,
                              e.g., {'Cereals': ['Feed & bedding', 'Plant-based food supply']}.
        waste_subcategories (list): A list of strings identifying the waste categories to be aggregated.
        nutrient_aggregations (list): A list of tuples defining how to aggregate nutrient categories.
                                      Each tuple should be (new_name, list_of_subcategories).
        relabel_rules (DataFrame): the renaming rules (default: default_relabel_rules()).
        allocation (dict or None): how the crops that may go to several destinations of the 'Feed & food products'
                              node are shared among them: {'method': ..., ...} with the methods of allocation.py
                              (default 'proportional'). allocation_table(matrix, 'Feed & food products') shows
                              the result.
        balance_bioenergy (bool): replace the Bioenergy flow by the sum of the Biofuels flows (data patch; the
                                  size of the correction is reported).
        process_product (list): (process, product) pairs split into two nodes (default: Aquaculture and
                                Capture fisheries).
        verbose (bool): print the relabeling report and the intermediate checks.
        settings (dict): structural assumptions (node names of the F&FP split, Aquaculture corrections, imports,
                         waste and exports nodes, ...). Partial dicts are fine; see default_settings().
        aggregate_waste (bool): True  -> the waste subcategories are merged into a single 'Waste' node.
                                False -> each waste treatment (Anaerobic Digestion, Composting, Disposal,
                                         Other) stays as its own node.
    
    Returns:
        pd.DataFrame: The final, processed matrix.
    """
    if isinstance(input_csv_path, str):
        inputdf = pd.read_csv(input_csv_path)
    elif isinstance(input_csv_path, pd.DataFrame):
        inputdf = input_csv_path.copy()
        inputdf.attrs = {}                  # the run information of disaggregate() is not needed here
    else:
        raise TypeError("Input must be a file path (str) or a pandas DataFrame.")

    settings = resolve_settings(settings, balance_bioenergy, process_product)
    ffp = settings["ffp"]
    inputdf, prep = _prepare_flows(inputdf, relabel_rules, settings)
    if verbose:
        _print_prep_report(prep)

    # Create a pivot table with the sum of 'Value1' grouped by 'Target1'
    pivot_dft = inputdf.pivot_table(values='Value1', index='Target1', aggfunc='sum')
    pivot_dft = pivot_dft.reset_index()
    pivot_dft["Source1"] = pivot_dft["Target1"] 
    pivot_dft["Value1"] = pivot_dft["Value1"] *-1

    # Circular-input correction: the diagonal of these nodes comes from what they produce, not from their inputs
    circ = settings["circular_input_nodes"]
    pivot_dft.loc[pivot_dft['Source1'].isin(circ) & (pivot_dft['Target1'] == pivot_dft['Source1']), 'Value1'] = 0

    # Create a pivot table with the sum of 'Value1' grouped by 'Source1'
    pivot_dfs = inputdf.pivot_table(values='Value1', index='Source1', aggfunc='sum')
    pivot_dfs = pivot_dfs.reset_index()
    pivot_dfs["Target1"] = pivot_dfs["Source1"] 
    pivot_dfs["Value1"] = pivot_dfs["Value1"] *-1

    # Create a pivot table with the sum of 'Value (THOUSAND TONNES)' grouped by 'Source' and 'Target' 
    pivot_df2 = inputdf.pivot_table(
        values='Value (THOUSAND TONNES)', 
        index=['Source', 'Target'], 
        aggfunc='sum'
    )
    pivot_df2 = pivot_df2.reset_index()
    pivot_df2 = pivot_df2.rename(columns={'Source': 'Source1', 'Target': 'Target1', 'Value (THOUSAND TONNES)': 'Value1'})
    pivot_df2["Value1"] = pivot_df2["Value1"] *-1

    # Create a pivot table with the sum of 'Value (THOUSAND TONNES)' grouped by 'Source'
    pivot_df3 = inputdf.pivot_table(
        values='Value (THOUSAND TONNES)', 
        index=['Source'], 
        aggfunc='sum'
    )
    pivot_df3 = pivot_df3.reset_index()
    pivot_df3 = pivot_df3.rename(columns={'Source': 'Source1', 'Value (THOUSAND TONNES)': 'Value1'})
    pivot_df3["Target1"] = pivot_df3["Source1"]

    inputdf = pd.concat([inputdf, pivot_dfs, pivot_dft, pivot_df2], ignore_index=True)

    exception_mask = pivot_df3['Source1'].isin(circ) & (pivot_df3['Target1'] == pivot_df3['Source1'])
    pivot_df3_filtered = pivot_df3[exception_mask | ~pivot_df3.set_index(['Source1', 'Target1']).index.isin(pivot_dft.set_index(['Source1', 'Target1']).index)]
    inputdf = pd.concat([inputdf, pivot_df3_filtered], ignore_index=True)

    inputtodisag = pd.DataFrame()
    inputtodisag["Value1"] = inputdf["Value1"] 
    inputtodisag["Source1"] = inputdf["Source1"] 
    inputtodisag["Target1"] = inputdf["Target1"]

    preprocessed_df = preprocess_feed_food(inputtodisag, ffp)

    processed_df = disag_feedfood(preprocessed_df, ffp)
    check_spec(allocation, "build_matrix(allocation=...)")       # fail early on a wrong spec
    alloc_store = []
    pro_df = redirect_flows(processed_df, allowed_links, ffp, allocation=allocation, alloc_store=alloc_store)

    if verbose:
        for d in ffp["destinations"]:
            print(f"{d} row sum before final matrix:", pro_df.loc[pro_df['Source1'] == d, 'Value1'].sum())
            print(f"{d} column sum:", pro_df.loc[pro_df['Target1'] == d, 'Value1'].sum())

    pro_df = pro_df[~pro_df['Source1'].isin([ffp["node"], ffp["supply"]])]
    matrix = pro_df.pivot_table(values='Value1', index='Source1', columns='Target1', aggfunc='sum').fillna(0)
    if verbose:
        for d in ffp["destinations"]:
            if d in matrix.index and d in matrix.columns:
                print(f"Matrix row sum {d}:", matrix.loc[d].sum())
                print(f"Matrix col sum {d}:", matrix[d].sum())

    only_in_index   = set(matrix.index) - set(matrix.columns)
    only_in_columns = set(matrix.columns) - set(matrix.index)
    if verbose or only_in_index or only_in_columns:
        print("Only in index (rows):", only_in_index)
        print("Only in columns:", only_in_columns)

    sorted_df = sort_matrix(matrix, settings["primary_threshold"])

    df = sorted_df
    df = df.astype(float)

    # 'Imports' is only a bookkeeping source. Remove it so that the imported products become
    # primary-input nodes, like the crop production nodes. Anything still fed by 'Imports' that is
    # NOT an imported product would silently lose its inflow, so warn about it.
    imp = settings["imports_node"]
    if imp and imp in df.index:
        imp_row = df.loc[imp].drop(imp)
        unexpected = imp_row[(imp_row.abs() > 1e-9) & ~imp_row.index.str.startswith(settings["import_prefixes"])]
        if len(unexpected):
            print(f"WARNING: '{imp}' feeds nodes that are not imported products:", unexpected.round(2).to_dict())
        df = df.drop(index=imp, columns=imp)

    # ------------------------------------------------------------------
    # Forced diagonals: node's diagonal = its inflow from the input node (fixes a process that is unbalanced
    # in the source data). The row sum of the node becomes positive.
    # ------------------------------------------------------------------
    for node, input_node in settings["forced_diagonals"]:
        if node in df.index and input_node in df.index:
            inflow = df.loc[input_node, node]
            df.loc[node, node] = -inflow
        else:
            print(f"WARNING: forced diagonal for '{node}' (input '{input_node}') skipped: "
                  f"{[x for x in (node, input_node) if x not in df.index]} not in the matrix")

    WN, GW = settings["aggregated_waste_name"], settings["generic_waste_node"]
    if aggregate_waste:
        miss = [w for w in waste_subcategories if w not in df.index]
        if miss:
            raise ValueError(f"waste_subcategories {miss} are not nodes of the matrix. Closest labels: "
                             f"{[difflib.get_close_matches(m, list(df.index), n=2) for m in miss]}")
        if WN not in df.index: df.loc[WN] = 0.0
        if WN not in df.columns: df[WN] = 0.0
        # Using the parameter for waste subcategories
        diagonal_sum = df.loc[waste_subcategories, waste_subcategories].sum().sum()

        sum_rows = df.loc[waste_subcategories].sum(axis=0)
        for sub in waste_subcategories:
            sum_rows[sub] -= df.loc[sub, sub]
        df.loc[WN] += sum_rows
        df.loc[WN, WN] += diagonal_sum

        sum_cols = df[waste_subcategories].sum(axis=1)
        for sub in waste_subcategories:
            sum_cols[sub] -= df.loc[sub, sub]
        df[WN] += sum_cols

        df = df.drop(index=waste_subcategories).drop(columns=waste_subcategories)

        if GW in df.index:
            food_waste_to_waste = df.loc[GW, WN]

            if food_waste_to_waste < 0:
                df.loc[WN, WN] += abs(food_waste_to_waste)

            df.loc[WN, GW] = 0.0
            df.loc[GW] = 0.0
        else:
            print("WARNING: there is no '"+GW+"' node; the waste subcategories were aggregated but the "
                  "pass-through node could not be emptied.")
    else:
        # Keep every waste treatment as its own node. The generic '{GW}' node is only a
        # pass-through that receives the four streams; as in the aggregated case it is emptied, so
        # each treatment node ends up as a sink (column balanced, no outflow).
        present = [w for w in waste_subcategories if w in df.index]
        if GW in df.index:
            df.loc[present, GW] = 0.0
            df.loc[GW] = 0.0
        else:
            print("WARNING: there is no '"+GW+"' node; nothing to empty.")
        missing = [w for w in waste_subcategories if w not in df.index]
        if missing:
            print(f"WARNING: waste subcategories not found in the matrix: {missing}")

    # Using the parameter for nutrient aggregations
    original_index = df.index.tolist()
    new_index = original_index.copy()

    for new_name, sub_list in nutrient_aggregations:
        miss = [x for x in sub_list if x not in new_index]
        if miss:
            raise ValueError(f"nutrient_aggregations['{new_name}']: {miss} are not nodes of the matrix. "
                             f"Closest labels: {[difflib.get_close_matches(m, list(df.index), n=2) for m in miss]}")
        first_sub = sub_list[0]
        pos = new_index.index(first_sub)
        new_index[pos] = new_name
        for sub in sub_list[1:]:
            if sub in new_index:
                new_index.remove(sub)

    new_columns = new_index.copy()

    for new_name, sub_list in nutrient_aggregations:
        df.loc[new_name] = 0.0
        df[new_name] = 0.0
        diagonal_sum = df.loc[sub_list, sub_list].sum().sum()
        sum_rows = df.loc[sub_list].sum(axis=0)
        for sub in sub_list:
            sum_rows[sub] -= df.loc[sub, sub]
        df.loc[new_name] += sum_rows
        df.loc[new_name, new_name] += diagonal_sum
        sum_cols = df[sub_list].sum(axis=1)
        for sub in sub_list:
            sum_cols[sub] -= df.loc[sub, sub]
        df[new_name] += sum_cols

    subcategories_to_remove = [sub for _, subs in nutrient_aggregations for sub in subs]
    df = df.drop(index=subcategories_to_remove).drop(columns=subcategories_to_remove)
    df = df.reindex(index=new_index, columns=new_columns)

    df = disaggregate_export(df, settings["exports_node"], settings["export_prefix"])
    df.attrs["relabel_report"] = pd.DataFrame(prep["hits"])
    df.attrs["bioenergy_patch"] = prep["bioenergy"]
    df.attrs["settings"] = settings
    df.attrs["allocation"] = list(alloc_store)                # read by allocation_table() (records, see disaggregate)
    return df
