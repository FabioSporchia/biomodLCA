import pandas as pd
import numpy as np
import difflib

# the allocation methods live in allocation.py (shared with matrix_assembling.py); imported here so that
# `from disaggregation import RAS_REL_TOL, allocation_table, ALLOCATION_METHODS` keeps working
from allocation import (RAS_REL_TOL, ALLOCATION_METHODS, allocation_table, check_spec,
                        _alloc_spec, _Links, _allocate, _record_allocation)

def _reconcile(supply_total, demand_total, what):
    """In the raw data the total supply into a hub and the total demand out of it differ slightly (rounding):
    no fit can then match both. Scale the demands so that their total equals the supply, and report the gap.
    Returns the scaling factor for the demands."""
    gap = supply_total - demand_total
    if demand_total <= 0:
        return 1.0
    if abs(gap) > 1e-9:
        print(f"NOTE {what}: total supply and total demand differ by {gap:+.3g} kt in the raw data; "
              f"the demands are scaled by {supply_total / demand_total:.15g} before fitting.")
    return supply_total / demand_total


FILTER_KEYS = ('Year', 'Geopolitical Entity (Id)')            # required in every filter dict
DEFAULT_LEVEL, DEFAULT_UNIT = 'L3', 'KT_DRY_NET'                # used when a filter dict does not say otherwise
LINK_COLS = ['Sector', 'Source', 'Flow', 'Target']             # what identifies a flow once a selection is made


def filter_data(df, agriculture_filters, fisheries_filters, forestry_filters, show=True):
    """
    Extracts the three sectors from the full JRC table: one Year, Geopolitical Entity (Id), Sankey level and unit
    per sector, all read from the filter dicts. 'Year' and 'Geopolitical Entity (Id)' are required;
    'Level_Sankey (Id)' and 'Unit (Id)' default to 'L3' and 'KT_DRY_NET' (the allowed-link rules and the node
    names are written for that level and unit: another choice is possible but is reported).

    Checks on the raw data:
      * labels (Sector, Source, Flow, Target) are stripped of leading/trailing blanks (reported);
      * a row that is identical to another in EVERY column is an error (it cannot be a separate flow);
      * rows of the selection that share Sector/Source/Flow/Target but differ in another column are listed: they
        are kept as separate rows and added up when the matrix is built.
    Returns the table Sector | Source | Detail | Target | Value (THOUSAND TONNES).
    """
    flt = {"Agriculture": agriculture_filters, "Fisheries": fisheries_filters, "Forestry": forestry_filters}
    for sec, f in flt.items():
        missing = [k for k in FILTER_KEYS if k not in f]
        if missing:
            raise KeyError(f"{sec.lower()}_filters must contain {list(FILTER_KEYS)}; missing: {missing}")

    df = df.copy()
    n_blank = 0
    for c in LINK_COLS:
        s = df[c].astype(str)
        n_blank += int((s != s.str.strip()).sum())
        df[c] = s.str.strip()
    if n_blank and show:
        print(f"NOTE filter_data: {n_blank} label(s) had leading/trailing blanks and were stripped.")

    full_dup = df[df.duplicated(keep=False)]
    if len(full_dup):
        raise ValueError(f"The raw data has {len(full_dup)} rows that are identical in every column to another row "
                         f"(a data error: they cannot be separate flows). First ones:\n"
                         f"{full_dup.head(10).to_string()}")

    parts = []
    for sec, f in flt.items():
        level = f.get('Level_Sankey (Id)', DEFAULT_LEVEL)
        unit = f.get('Unit (Id)', DEFAULT_UNIT)
        if (level, unit) != (DEFAULT_LEVEL, DEFAULT_UNIT) and show:
            print(f"WARNING filter_data: {sec} uses Level {level} / Unit {unit}; the allowed-link rules and node "
                  f"names are written for {DEFAULT_LEVEL} / {DEFAULT_UNIT}: check them.")
        parts.append(df[(df['Sector'] == sec) & (df['Level_Sankey (Id)'] == level) & (df['Unit (Id)'] == unit)
                        & (df['Year'] == f['Year'])
                        & (df['Geopolitical Entity (Id)'] == f['Geopolitical Entity (Id)'])])
    sel = pd.concat(parts)

    partial = sel[sel.duplicated(LINK_COLS, keep=False)]
    if len(partial) and show:
        print(f"WARNING filter_data: {len(partial)} selected rows share Sector/Source/Flow/Target with another row "
              f"(they differ in another column); they are kept and added up when the matrix is built:\n"
              f"{partial.sort_values(LINK_COLS).head(20).to_string()}")

    out = sel[['Sector', 'Source', 'Flow', 'Target', 'Value (THOUSAND TONNES)']].rename(columns={'Flow': 'Detail'})
    return out.reset_index(drop=True)

def redistribute_flows_agriculture(df, agriculture_validity_rules, agriculture_import_rules, report=None, allocation=None,
                                   alloc_store=None):
    df = df.copy()
    df['Value (THOUSAND TONNES)'] = pd.to_numeric(df['Value (THOUSAND TONNES)'], errors='coerce')
    
    inflows = df[df['Target'] == 'Biomass supply']
    outflows = df[df['Source'] == 'Biomass supply']
    
    sources = list(inflows['Source'].unique())
    targets = list(outflows['Target'].unique())
    
    non_import_inflows = inflows[inflows['Source'] != 'Imports']
    import_inflows = inflows[inflows['Source'] == 'Imports']
    
    source_values = non_import_inflows.groupby('Source')['Value (THOUSAND TONNES)'].sum()
    
    import_details = {}
    for _, row in import_inflows.iterrows():
        detail = row['Detail']
        value = row['Value (THOUSAND TONNES)']
        if detail not in import_details:
            import_details[detail] = 0
        import_details[detail] += value
    
    target_values = outflows.groupby('Target')['Value (THOUSAND TONNES)'].sum()
    
    n_sources = len(sources)
    n_targets = len(targets)
    
    valid_flows = np.zeros((n_sources, n_targets))
    for i, source in enumerate(sources):
        for j, target in enumerate(targets):
            is_valid = False
            if source != 'Imports':
                for mapping in agriculture_validity_rules.values():
                    if source in mapping['sources'] and target in mapping['targets']:
                        is_valid = True
                        break
            else:
                for detail in import_details.keys():
                    if detail in agriculture_import_rules and target in agriculture_import_rules.get(detail, []):
                        is_valid = True
                        break
            valid_flows[i, j] = 1 if is_valid else 0
    
    total_target_value = target_values.sum()
    new_connections = []
    
    for j, target in enumerate(targets):
        if target_values.get(target, 0) > 0 and not valid_flows[:, j].any():
            print(f"WARNING agriculture: destination '{target}' ({target_values.get(target, 0):,.6g} kt) has no allowed "
                  f"origin - it cannot receive what the raw data says")

    for i, source in enumerate(sources):
        if source != 'Imports':
            source_detail = non_import_inflows[non_import_inflows['Source'] == source]['Detail'].iloc[0]
            source_value = source_values.get(source, 0)
            valid_target_indices = np.where(valid_flows[i, :] == 1)[0]
            
            if len(valid_target_indices) == 0:
                if source_value != 0:
                    print(f"WARNING agriculture: no allowed destination for '{source}' ({source_value:,.6g} kt) "
                          f"- flow dropped")
                continue
            
            target_proportions = np.zeros(len(valid_target_indices))
            for k, j in enumerate(valid_target_indices):
                target = targets[j]
                target_proportions[k] = target_values.get(target, 0) / total_target_value if total_target_value > 0 else 0
            
            if np.sum(target_proportions) > 0:
                target_proportions = target_proportions / np.sum(target_proportions)
            else:
                target_proportions = np.ones(len(valid_target_indices)) / len(valid_target_indices)

            for k, j in enumerate(valid_target_indices):
                target = targets[j]
                flow_value = source_value * target_proportions[k]
                if flow_value < 0.01:
                    flow_value = 0.01
                new_connections.append({
                    'Source': source, 'Target': target, 'Detail': source_detail,
                    'Value (THOUSAND TONNES)': flow_value
                })
        else:
            for detail, detail_value in import_details.items():
                if detail_value <= 0:
                    continue
                
                valid_targets_for_detail = [t for t in agriculture_import_rules.get(detail, []) if t in targets]
                if len(valid_targets_for_detail) == 0:
                    print(f"WARNING agriculture: no allowed destination for imported '{detail}' "
                          f"({detail_value:,.6g} kt)" + ("" if detail in agriculture_import_rules else " (not in agriculture_import_rules)")
                          + " - flow dropped")
                    continue
                
                total_valid_target_value = sum(target_values.get(t, 0) for t in valid_targets_for_detail)
                
                for target in valid_targets_for_detail:
                    proportion = (target_values.get(target, 0) / total_valid_target_value) if total_valid_target_value > 0 else (1.0 / len(valid_targets_for_detail))
                    flow_value = detail_value * proportion
                    if flow_value < 0.01:
                        flow_value = 0.01
                    new_connections.append({
                        'Source': source, 'Target': target, 'Detail': detail,
                        'Value (THOUSAND TONNES)': flow_value
                    })

    new_df = pd.DataFrame(new_connections)
    # Iterative proportional fitting (RAS). Scaling the targets and then the sources only ONCE
    # makes the sources exact but breaks the targets (mass leaks between targets, e.g. out of
    # Feed & food products). Alternate until both margins match.
    V = 'Value (THOUSAND TONNES)'
    target_req = target_values.reindex(targets).fillna(0.0)

    supply_total = (sum(source_values.get(s, 0) for s in sources if s != 'Imports')
                    + sum(v for v in import_details.values() if v > 0))
    target_req = target_req * _reconcile(supply_total, float(target_req.sum()), "agriculture 'Biomass supply'")
    ras_tol = RAS_REL_TOL * max(supply_total, 1.0)

    # the links of the hub, for the allocation method (see "Allocation methods")
    spec = _alloc_spec(allocation, 'Agriculture')
    o_lab = np.where(new_df['Source'] != 'Imports', new_df['Source'], 'Imports | ' + new_df['Detail'].astype(str))
    a_origins = list(dict.fromkeys(o_lab))
    a_supply = [source_values.get(o, 0) if not o.startswith('Imports | ') else import_details.get(o[10:], 0)
                for o in a_origins]
    L = _Links("agriculture 'Biomass supply'", a_origins, list(targets), [a_origins.index(o) for o in o_lab],
               [list(targets).index(d) for d in new_df['Target']], a_supply, target_req.reindex(targets).values,
               new_df[V].values)
    if spec['method'] != 'proportional':
        new_df[V] = _allocate(L, spec)
    else:
        for _ in range(1000):
            # 1. scale to match target totals
            target_sums = new_df.groupby('Target')[V].sum()
            for target in targets:
                current_sum = target_sums.get(target, 0.0)
                if current_sum > 0:
                    new_df.loc[new_df['Target'] == target, V] *= target_req[target] / current_sum

            # 2. scale to match source totals (imports per detail)
            for source in sources:
                if source != 'Imports':
                    current_sum = new_df.loc[new_df['Source'] == source, V].sum()
                    required_sum = source_values.get(source, 0)
                    if current_sum > 0:
                        new_df.loc[new_df['Source'] == source, V] *= required_sum / current_sum
                else:
                    for detail, required_sum in import_details.items():
                        if required_sum <= 0:
                            continue
                        m = (new_df['Source'] == source) & (new_df['Detail'] == detail)
                        current_sum = new_df.loc[m, V].sum()
                        if current_sum > 0:
                            new_df.loc[m, V] *= required_sum / current_sum

            # converged when the targets still match after the source step
            err = (new_df.groupby('Target')[V].sum().reindex(targets).fillna(0.0) - target_req).abs().max()
            # OLD: if err < 1e-4:          # thousand tonnes, i.e. 0.1 t
            if err < ras_tol:
                break
        else:
            print(f"WARNING: agriculture RAS did not converge (max target error {err:.3g})")

    _record_allocation(alloc_store, 'Agriculture', 'Biomass supply', L, new_df[V].values)
    if report is not None:                      # what each origin had to supply and what the fit gave it
        fitted_src = new_df[new_df['Source'] != 'Imports'].groupby('Source')[V].sum()
        fitted_imp = new_df[new_df['Source'] == 'Imports'].groupby('Detail')[V].sum()
        for s in sources:
            if s != 'Imports':
                report.append(dict(Sector='Agriculture', Hub='Biomass supply', Origin=s,
                                   required=float(source_values.get(s, 0)), fitted=float(fitted_src.get(s, 0.0))))
        for d_, v_ in import_details.items():
            report.append(dict(Sector='Agriculture', Hub='Biomass supply', Origin=f'Imports | {d_}',
                               required=float(v_), fitted=float(fitted_imp.get(d_, 0.0))))

    final_df = pd.concat([
        df[~(df['Source'].isin(['Biomass supply']) | df['Target'].isin(['Biomass supply']))],
        new_df
    ])
    final_df['Sector'] = 'Agriculture'
    
    return final_df

# Node names for the products that come out of the disaggregation of 'Imports'.
IMPORT_NODE_NAMES = {
    'Plant products': 'Import of plant products',
    'Plant-based food': 'Imported Plant-based food',
    'Processed products (biomass eq.)': 'Imported Processed products (biomass eq.)',
    'Animal products (feed eq.)': 'Imported Animal products (feed eq.)',
    'Fish & seafood': 'Imported Fish & seafood',
    'Fishmeal & oil': 'Imported Fishmeal & oil',
}

def imported_name(detail):
    return IMPORT_NODE_NAMES.get(detail, f'Imported {detail}')


def redistribute_flows_fisheries(df, validity_rules, report=None, allocation=None, alloc_store=None):
    df = df.copy()
    V = 'Value (THOUSAND TONNES)'

    inflows = df[df['Target'] == 'Biomass supply'].copy()
    outflows = df[df['Source'] == 'Biomass supply']
    independent_flows = df[(df['Source'] != 'Biomass supply') & (df['Target'] != 'Biomass supply')]

    # Every (Source) is one origin, except Imports: each import DETAIL (Fish & seafood, Fishmeal & oil)
    # is its own origin, because the validity rules (and the waste it can generate) differ per detail.
    inflows['key'] = np.where(inflows['Source'] == 'Imports',
                              'Imports::' + inflows['Detail'].astype(str), inflows['Source'])
    keys = list(inflows['key'].unique())
    key_source = inflows.groupby('key')['Source'].first()
    key_detail = inflows.groupby('key')['Detail'].first()
    key_values = inflows.groupby('key')[V].sum()

    targets = list(outflows['Target'].unique())
    target_values = outflows.groupby('Target')[V].sum()

    def valid_targets_for(key):
        src, det = key_source[key], key_detail[key]
        rules = validity_rules.get(src)
        if rules is None:
            return []
        valid = rules.get(det, []) if isinstance(rules, dict) else rules
        return [t for t in targets if t in valid or ('Waste' in valid and t.startswith('Waste'))]

    # destinations that no origin may supply (reported whatever their size)
    reachable = {t for k in keys for t in valid_targets_for(k)}
    for t in targets:
        if target_values.get(t, 0) > 0 and t not in reachable:
            print(f"WARNING fisheries: destination '{t}' ({target_values.get(t, 0):,.6g} kt) has no allowed origin "
                  f"- it cannot receive what the raw data says")

    new_connections = []
    for key in keys:
        valid = valid_targets_for(key)
        if not valid:
            # OLD: if key_values[key] > 0:   (and the value printed with 2 decimals)
            if key_values[key] != 0:
                print(f"WARNING fisheries: no valid target for '{key}' ({key_values[key]:,.6g} kt) - flow dropped")
            continue
        props = np.array([target_values.get(t, 0) for t in valid], dtype=float)
        props = props / props.sum() if props.sum() > 0 else np.ones(len(valid)) / len(valid)
        for t, p in zip(valid, props):
            new_connections.append({'key': key, 'Source': key_source[key], 'Detail': key_detail[key],
                                    'Target': t, V: max(key_values[key] * p, 1e-4)})
    new_df = pd.DataFrame(new_connections)

    target_values = target_values * _reconcile(float(key_values.sum()), float(target_values.sum()),
                                               "fisheries 'Biomass supply'")
    ras_tol = RAS_REL_TOL * max(float(key_values.sum()), 1.0)

    # the links of the hub, for the allocation method (see "Allocation methods")
    spec = _alloc_spec(allocation, 'Fisheries')
    f_keys = list(dict.fromkeys(new_df['key']))
    L = _Links("fisheries 'Biomass supply'", [k.replace('::', ' | ') for k in f_keys], list(targets),
               [f_keys.index(k) for k in new_df['key']], [list(targets).index(d) for d in new_df['Target']],
               [key_values[k] for k in f_keys], target_values.reindex(targets).fillna(0).values, new_df[V].values)
    if spec['method'] != 'proportional':
        new_df[V] = _allocate(L, spec)
    else:
        # RAS (iterative proportional fitting) until both margins match
        for _ in range(1000):
            tsum = new_df.groupby('Target')[V].sum()
            for t in targets:
                if tsum.get(t, 0) > 0:
                    new_df.loc[new_df['Target'] == t, V] *= target_values.get(t, 0) / tsum[t]
            ssum = new_df.groupby('key')[V].sum()
            for k in keys:
                if ssum.get(k, 0) > 0:
                    new_df.loc[new_df['key'] == k, V] *= key_values[k] / ssum[k]
            err = (new_df.groupby('Target')[V].sum().reindex(targets).fillna(0) - target_values.reindex(targets).fillna(0)).abs().max()
            # OLD: if err < 1e-6:
            if err < ras_tol:
                break
        else:
            print(f"WARNING fisheries RAS did not converge (max target error {err:.3g})")
    _record_allocation(alloc_store, 'Fisheries', 'Biomass supply', L, new_df[V].values)
    if report is not None:
        fitted_key = new_df.groupby('key')[V].sum()
        for k in keys:
            report.append(dict(Sector='Fisheries', Hub='Biomass supply', Origin=k.replace('::', ' | '),
                               required=float(key_values[k]), fitted=float(fitted_key.get(k, 0.0))))
    new_df = new_df.drop(columns='key')

    # -----------------------------------------------------------------
    # Waste: keep the originating node (Source) and the waste stream (Detail);
    # the Target becomes the generic "Food waste" node.
    generic_waste_target = 'Food waste'

    # (a) Flows routed through Biomass supply: origin -> 'Waste' after RAS. Split each over the waste
    #     streams with the shares of the original Biomass supply -> Waste flows. Waste is never
    #     "imported": a waste flow that comes from Imports is attached to the imported PRODUCT
    #     (e.g. 'Imported Fish & seafood') that eventually becomes waste.
    bs_waste = outflows[outflows['Target'] == 'Waste'].groupby('Detail')[V].sum()
    if bs_waste.sum() > 0:
        waste_shares = bs_waste / bs_waste.sum()
        print("NOTE fisheries: the waste of each origin is split over the waste streams with the shares of the hub "
              "as a whole (" + ", ".join(f"{k} {v:.1%}" for k, v in waste_shares.items()) + "); "
              "the raw data has no origin-specific mix.")
        is_new_waste = new_df['Target'] == 'Waste'
        split_rows = [
            {'Source': imported_name(r['Detail']) if r['Source'] == 'Imports' else r['Source'],
             'Detail': stream, 'Target': generic_waste_target, V: r[V] * share}
            for _, r in new_df[is_new_waste].iterrows()
            for stream, share in waste_shares.items()
        ]
        new_df = pd.concat([new_df[~is_new_waste], pd.DataFrame(split_rows)], ignore_index=True)

    # (b) Flows that never touched Biomass supply: keep Source and Detail, only rename the Target.
    independent_flows = independent_flows.copy()
    independent_flows.loc[independent_flows['Target'] == 'Waste', 'Target'] = generic_waste_target

    result_df = pd.concat([new_df, independent_flows], ignore_index=True)
    result_df['Sector'] = 'Fisheries'

    return (result_df
            .groupby(['Sector', 'Source', 'Detail', 'Target'])[V]
            .sum()
            .reset_index())

def _hub_ras(supply, demand, allowed, min_flow=1e-4, max_iter=5000, tol=1e-6):
    """Fit a flow matrix X (origins x destinations) with row sums = supply, column sums = demand,
    and X[i, j] > 0 only where allowed[i, j]. Start: each origin split in proportion to the demand of its
    allowed destinations; then iterative proportional fitting (RAS)."""
    n, m = allowed.shape
    X = np.zeros((n, m))
    for i in range(n):
        idx = np.where(allowed[i])[0]
        if len(idx) == 0:
            continue
        w = demand[idx].astype(float)
        w = w / w.sum() if w.sum() > 0 else np.ones(len(idx)) / len(idx)
        X[i, idx] = np.maximum(supply[i] * w, min_flow)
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
        if err < tol:
            return X, True, err
    return X, False, err


def redistribute_roundwood_flows(data, forestry_validity_rules=None, hub='Roundwood', report=None,
                                 allocation=None, alloc_store=None):
    """Replace the 'Roundwood' hub by direct origin -> destination flows.

    Every destination of the hub (Target AND flow label, e.g. Energy/Bark, Energy/Primary wood,
    Material industry, Residual bark ...) receives exactly what the raw data says, supplied by the origins that
    the rules allow. Output rows: Source = origin, Detail = the destination's flow label, Target = destination.

    forestry_validity_rules  {hub: {origin: [destination, ...]}}; a destination is 'Target' (all its flow labels)
                             or 'Target|Flow label'. None = every origin may feed every destination.
    """
    if not isinstance(data, pd.DataFrame):
        raise ValueError("Input data must be a pandas DataFrame.")
    V = 'Value (THOUSAND TONNES)'
    incoming = data[data['Target'] == hub]
    outgoing = data[data['Source'] == hub]
    if incoming.empty and outgoing.empty:
        return data.copy()

    supply = incoming.groupby('Source')[V].sum()
    demand = outgoing.groupby(['Target', 'Detail'])[V].sum()
    origins, dests = list(supply.index), list(demand.index)
    rules = (forestry_validity_rules or {}).get(hub)

    allowed = np.zeros((len(origins), len(dests)), dtype=bool)
    for i, o in enumerate(origins):
        if rules is None or o not in rules:
            if rules is not None and supply[o] != 0:
                print(f"WARNING forestry '{hub}': origin '{o}' ({supply[o]:,.6g} kt) has no rule - its flow is dropped")
            allowed[i, :] = rules is None
            continue
        ok = set(rules[o])
        for j, (t, f) in enumerate(dests):
            allowed[i, j] = (t in ok) or (f"{t}|{f}" in ok)
    for j, (t, f) in enumerate(dests):
        if demand.iloc[j] > 0 and not allowed[:, j].any():
            print(f"WARNING forestry '{hub}': destination '{t}' / '{f}' ({demand.iloc[j]:.2f}) has no allowed origin")

    sup_v = supply.values.astype(float)
    dem_v = demand.values.astype(float) * _reconcile(float(sup_v.sum()), float(demand.sum()), f"forestry '{hub}'")
    spec = _alloc_spec(allocation, 'Forestry')
    oi, dj = np.nonzero(allowed)
    seed = np.zeros(len(oi))                    # the neutral start of _hub_ras
    for k, (i, j) in enumerate(zip(oi, dj)):
        idx = np.where(allowed[i])[0]
        w = dem_v[idx] / dem_v[idx].sum() if dem_v[idx].sum() > 0 else np.ones(len(idx)) / len(idx)
        seed[k] = max(sup_v[i] * w[list(idx).index(j)], 1e-4)
    L = _Links(f"forestry '{hub}'", origins, [f"{t}|{f}" for t, f in dests], oi, dj, sup_v, dem_v, seed)
    if spec['method'] != 'proportional':
        X = np.zeros(allowed.shape)
        X[oi, dj] = _allocate(L, spec)
    else:
        X, ok_, err = _hub_ras(sup_v, dem_v, allowed, tol=RAS_REL_TOL * max(float(sup_v.sum()), 1.0))
        if not ok_:
            print(f"WARNING forestry '{hub}': fitting did not converge (max error {err:.3g}); check the rules.")
    _record_allocation(alloc_store, 'Forestry', hub, L, X[oi, dj])
    if report is not None:
        fitted_o = X.sum(axis=1)
        for i, o in enumerate(origins):
            report.append(dict(Sector='Forestry', Hub=hub, Origin=o, required=float(sup_v[i]), fitted=float(fitted_o[i])))

    new_flows = [{'Source': o, 'Detail': f, 'Target': t, V: X[i, j], 'Sector': 'Forestry'}
                 for i, o in enumerate(origins) for j, (t, f) in enumerate(dests) if allowed[i, j]]
    df_cleaned = data[~((data['Target'] == hub) | (data['Source'] == hub))]
    return pd.concat([df_cleaned, pd.DataFrame(new_flows)], ignore_index=True)

def disaggregate(df, agriculture_filters, fisheries_filters, forestry_filters,
                 agriculture_validity_rules=None, agriculture_import_rules=None, fisheries_validity_rules=None,
                 forestry_validity_rules=None, allocation=None, target_mappings=None, import_mappings=None):
    """
    Extracts the three sectors from the full JRC table (filter_data) and replaces the hub nodes (Biomass supply in
    agriculture and fisheries, Roundwood in forestry) by direct origin -> destination flows, using the allowed links
    of each sector:

    agriculture_validity_rules  groups of agriculture origins with the destinations they may supply:
                                {group: {'sources': [...], 'targets': [...]}}
    agriculture_import_rules    per imported product, the destinations it may supply: {product: [...]}
    fisheries_validity_rules    per fisheries origin (imports per product), the destinations it may supply
    forestry_validity_rules     per roundwood origin, the destinations it may supply (None = all of them)

    allocation  how each hub's flows are split between its origins and destinations, per sector:
                {'Agriculture': {'method': ..., ...}, 'Fisheries': {...}, 'Forestry': {...}}; a sector left out (or
                None) uses 'proportional', the default. Methods and their settings: see "Allocation methods" above.
                After the run, allocation_table(result, sector) shows the shares that came out.
    """
    # the former names of the agriculture rules
    for old, new, val in (("target_mappings", "agriculture_validity_rules", target_mappings),
                          ("import_mappings", "agriculture_import_rules", import_mappings)):
        if val is not None:
            if (agriculture_validity_rules if new == "agriculture_validity_rules" else agriculture_import_rules) is not None:
                raise TypeError(f"disaggregate: give either {new} or its former name {old}, not both")
            print(f"NOTE disaggregate: '{old}' is the former name of '{new}'; please use the new name.")
    if agriculture_validity_rules is None:
        agriculture_validity_rules = target_mappings
    if agriculture_import_rules is None:
        agriculture_import_rules = import_mappings
    missing = [n for n, v in (("agriculture_validity_rules", agriculture_validity_rules),
                              ("agriculture_import_rules", agriculture_import_rules),
                              ("fisheries_validity_rules", fisheries_validity_rules)) if v is None]
    if missing:
        raise TypeError(f"disaggregate: missing {missing}")

    unknown = set(allocation or {}) - {'Agriculture', 'Fisheries', 'Forestry'}
    if unknown:
        raise ValueError(f"allocation: unknown sector(s) {sorted(unknown)}; use 'Agriculture', 'Fisheries', 'Forestry'")
    for sec in ('Agriculture', 'Fisheries', 'Forestry'):
        _alloc_spec(allocation, sec)                    # check the specs before any work is done
    # sectors are concatenated with overlapping row labels; label-based assignments below need unique ones
    filtered_df = filter_data(df, agriculture_filters, fisheries_filters, forestry_filters).reset_index(drop=True)

    for index, row in filtered_df[(filtered_df['Source'] == 'Residues') & (filtered_df['Target'] == 'Biomass supply')].iterrows():
        match = filtered_df[
            (filtered_df['Source'] == 'Biomass supply') &
            (filtered_df['Target'] == 'Residues - unknown use') &
            (filtered_df['Detail'] == row['Detail'])
        ]
        if not match.empty:
            filtered_df.at[index, 'Value (THOUSAND TONNES)'] -= match.iloc[0]['Value (THOUSAND TONNES)']
    
    condition = filtered_df['Target'] == 'Residues - unknown use'
    filtered_df.loc[condition, 'Source'] = filtered_df['Detail'] + ' Production'
    filtered_df.loc[condition, 'Detail'] += ' residues'
    
    filtered_df.loc[filtered_df['Source'] == 'Crop production', 'Source'] = filtered_df['Detail'] + ' Production'
    
    condition_residues = filtered_df['Source'] == 'Residues'
    filtered_df.loc[condition_residues, 'Source'] = filtered_df['Detail'] + ' residues'
    filtered_df.loc[condition_residues, 'Detail'] = filtered_df['Source']

    agriculture_rows = filtered_df[filtered_df['Sector'] == 'Agriculture']
    origin_report, alloc_store = [], []
    agriculture_transformed = redistribute_flows_agriculture(agriculture_rows, agriculture_validity_rules,
                                                             agriculture_import_rules,
                                                             report=origin_report, allocation=allocation,
                                                             alloc_store=alloc_store)

    fisheries_rows = filtered_df[filtered_df['Sector'] == 'Fisheries']
    fisheries_transformed = redistribute_flows_fisheries(fisheries_rows, fisheries_validity_rules,
                                                         report=origin_report, allocation=allocation,
                                                         alloc_store=alloc_store)

    forestry_rows = filtered_df[filtered_df['Sector'] == 'Forestry']
    forestry_transformed = redistribute_roundwood_flows(forestry_rows, forestry_validity_rules,
                                                        report=origin_report, allocation=allocation,
                                                        alloc_store=alloc_store)

    unaffected_rows = filtered_df[~filtered_df['Sector'].isin(['Agriculture', 'Fisheries', 'Forestry'])]
    
    final_df = pd.concat([agriculture_transformed, fisheries_transformed, forestry_transformed, unaffected_rows])

    # Products coming out of the disaggregation of 'Imports' get their own node names
    # (Source stays 'Imports' for them; waste flows already start from the imported product).
    final_df = final_df.reset_index(drop=True)   # concat leaves duplicate index labels
    is_imp = final_df['Source'] == 'Imports'
    final_df.loc[is_imp, 'Detail'] = final_df.loc[is_imp, 'Detail'].map(imported_name)

    # what every origin of a hub had to supply and what the fit gave it (read by raw_mapping.audit_disaggregation;
    # kept in memory only: it is lost when the table is saved to csv)
    # stored as plain records, not DataFrames: pandas compares attrs when frames are concatenated, and a
    # DataFrame there makes that comparison fail
    final_df.attrs['origin_check'] = list(origin_report)
    final_df.attrs['allocation'] = list(alloc_store)                # read by allocation_table()
    return final_df