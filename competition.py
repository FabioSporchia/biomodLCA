import pandas as pd
import numpy as np
import pulp
import logging
import fnmatch
import difflib
import re
import os
import tempfile

from node_labels import find_label, expand_labels, is_pattern
from lp_compat import new_var, make_solver, solve as lp_solve   # PuLP 2.9 / 3.x / 4.x
import io
import contextlib
import importlib.util

# Gurobi is OPTIONAL: it is used only to write the infeasibility report (IIS) of an infeasible scenario. All
# solving is done with PuLP's solver. CHANGED: imported only when the report is written (before: at import, so the
# library could not be imported without gurobipy).
GUROBI_AVAILABLE = importlib.util.find_spec("gurobipy") is not None
if not GUROBI_AVAILABLE:
    print("NOTE competition: gurobipy is not installed. Scenarios solve normally; only the infeasibility report "
          "(infeasibility.ilp, which constraints make a scenario impossible) cannot be written. To get it: "
          "pip install gurobipy (it includes a free size-limited licence, renewed yearly by upgrading the package), "
          "or use a free Gurobi academic licence.")

# Logging. CHANGED: the library sets up only ITS OWN logger ("competition"), so the solver's messages (graph
# traversal, solution found, warnings) show as before, while the logging of the session (other packages, the
# user's own logging.basicConfig) is left untouched. Before:
#     logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
#     logger = logging.getLogger(__name__)
# To hide the INFO lines:  logging.getLogger("competition").setLevel(logging.WARNING)
logger = logging.getLogger("competition")
if not logger.handlers:                                   # set up once, only for this library's messages
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False


# ======================================================================================================
# Labels instead of positions, and targets as a dictionary
# ======================================================================================================
# Everything below only translates what you give (labels, wildcards, '+20%', '+2500', ...) into the integer
# positions and absolute demands the solver has always used. Calls with positions still work unchanged.
_MC_ABS, _MC_REL = 1e-6, 1e-7      # tolerance when freezing deficits/surpluses in the minimal_change stage
_CLASS_ALIASES = {'final product': 'output', 'final_product': 'output'}


def _check_matrix(M_df):
    """The solver works by POSITION: row i and column i must be the same node. Raise if they are not."""
    nr, nc = M_df.shape
    if nr != nc:
        raise ValueError(f"The matrix must be square, got {nr} rows x {nc} columns.")
    rows = [str(x) for x in M_df.index]
    cols = [str(x) for x in M_df.columns]
    dup = sorted({x for x in rows if rows.count(x) > 1} | {x for x in cols if cols.count(x) > 1})
    if dup:
        raise ValueError(f"Duplicated node labels in the matrix: {dup}")
    if rows != cols:
        only_r = sorted(set(rows) - set(cols))
        only_c = sorted(set(cols) - set(rows))
        if only_r or only_c:
            raise ValueError(f"Row and column labels do not match. Only in rows: {only_r}; only in columns: {only_c}.")
        k = next(i for i, (a, b) in enumerate(zip(rows, cols)) if a != b)
        raise ValueError(f"Rows and columns contain the same nodes but in a different order (first difference at "
                         f"position {k}: row '{rows[k]}' vs column '{cols[k]}'). The solver uses positions, so the "
                         f"results would be wrong. Reorder the columns first, e.g. M = M[M.index] "
                         f"(or load the matrix with matrix_inspection.load_matrix).")
    return M_df


def _load_matrix(M_csv_path):
    if isinstance(M_csv_path, str):
        try:
            M_df = pd.read_csv(M_csv_path, header=0, index_col=0).fillna(0).apply(pd.to_numeric)
        except Exception as e:
            raise IOError(f"Could not read matrix CSV: {e}")
    elif isinstance(M_csv_path, pd.DataFrame):
        M_df = M_csv_path.copy()
    else:
        raise TypeError("M_csv_path must be a file path (str) or a pandas DataFrame.")
    return _check_matrix(M_df)


def _pos(M_df, key, what):
    """Position of a row given as an int or as a label."""
    n = len(M_df)
    if isinstance(key, (int, np.integer)) and not isinstance(key, bool):
        if not 0 <= key < n:
            raise IndexError(f"{what}: row {key} out of range [0,{n})")
        return int(key)
    # CHANGED: labels are matched by node_labels.find_label (exact, else ignoring case and blanks). Before: exact only.
    return find_label(key, M_df.index, what)


def _expand(M_df, key, what):
    """Positions for an int, a label, or a wildcard pattern ('Export of *'); the rule of node_labels."""
    if isinstance(key, str):
        return expand_labels(key, M_df.index, what)
    return [_pos(M_df, key, what)]


def _resolve_rows(M_df, rows, what):
    """A list of positions / labels / wildcards -> list of unique positions (None stays None)."""
    if rows is None:
        return None
    if isinstance(rows, (str, int, np.integer)):
        rows = [rows]
    out = []
    for r in rows:
        for p in _expand(M_df, r, what):
            if p not in out:
                out.append(p)
    return out


def _resolve_class(M_df, row_class):
    """row_class keyed by label (build_row_class) or by position -> {position: class}; every node needed."""
    out = {}
    for k, v in row_class.items():
        p = _pos(M_df, k, 'row_class')
        if p in out:
            raise ValueError(f"row_class gives '{M_df.index[p]}' twice")
        out[p] = _CLASS_ALIASES.get(v, v)
    missing = [str(M_df.index[i]) for i in range(len(M_df)) if i not in out]
    if missing:
        raise ValueError(f"row_class has no class for {len(missing)} node(s) of the matrix: {missing[:10]}"
                         + (" ..." if len(missing) > 10 else "") + ". Rebuild it with build_row_class(M, ...) for "
                         "this matrix.")
    return out


def _resolve_ratio_dict(M_df, ratios, what):
    """{node: [members]} with labels or positions -> positions."""
    if not ratios:
        return {}
    out = {}
    for k, members in ratios.items():
        out[_pos(M_df, k, what)] = [_pos(M_df, m, what) for m in members]
    return out


def _parse_target_spec(spec, label):
    """-> (mode, value). mode: 'abs' (target row sum), 'pct' (% change), 'add' (absolute change)."""
    if isinstance(spec, bool):
        raise TypeError(f"target '{label}': {spec!r} is not a valid value")
    if isinstance(spec, (int, float, np.integer, np.floating)):
        return 'abs', float(spec)
    if isinstance(spec, str):
        s = spec.strip().replace('\u2212', '-').replace(' ', '')
        if ',' in s and not re.fullmatch(r"[+-]?\d{1,3}(,\d{3})+(\.\d*)?%?", s):
            # a comma is accepted only as a thousands separator ('+2,500', '15,000'); '+1,5%' would otherwise be
            # read as '+15%'
            raise ValueError(f"target '{label}': cannot read '{spec}'. A comma is only accepted as a thousands "
                             f"separator (e.g. '+2,500'); for decimals use a point, e.g. "
                             f"'{s.replace(',', '.')}'.")
        s = s.replace(',', '')
        pct = s.endswith('%')
        if pct:
            s = s[:-1]
        signed = s[:1] in ('+', '-')
        try:
            v = float(s)
        except ValueError:
            raise ValueError(f"target '{label}': cannot read '{spec}'. Use a number (the target row sum), '+20%' / '-10%' "
                             f"(change relative to the initial value) or '+2500' / '-300' (absolute change).")
        if pct and not signed:
            raise ValueError(f"target '{label}': '{spec}' is ambiguous. Write '+{s}%' for an increase of {s}% or '-{s}%' "
                             f"for a decrease; for the final value itself give a plain number.")
        return ('pct' if pct else 'add' if signed else 'abs'), v
    raise TypeError(f"target '{label}': unsupported value {spec!r}")


# Names accepted for `distribution`. The keys on the left are what you can write; old names still work.
_DISTRIBUTIONS = {
    'edge_proportionality': 'edge_proportionality',   # deficits shared in proportion to the row sums (default)
    'none': 'none',                                   # no proportionality: each deficit is free
    'row_sum': 'edge_proportionality',                # old name of edge_proportionality
    'default': 'none',                                # old name used by find_max_demands_for_targets
}


def _resolve_distribution(distribution):
    key = str(distribution).strip().lower()
    if key not in _DISTRIBUTIONS:
        close = difflib.get_close_matches(key, list(_DISTRIBUTIONS), n=2, cutoff=0.5)
        raise ValueError(f"distribution='{distribution}' is not a valid option. Valid: 'edge_proportionality' "
                         f"(deficits shared in proportion to the row sums) or 'none' (no proportionality). "
                         f"Did you mean: {close or 'no close match'}?")
    return _DISTRIBUTIONS[key]


def resolve_targets(M, targets, show=True):
    """Turn {row label: value} into (target_rows, new_demands, table) for solve_adjustable_model.

    value      meaning
    15000      the target row sum itself (absolute)
    '+20%'     20 % more than the initial row sum        '-10%'   10 % less
    '+2500'    2500 more than the initial row sum        '-300'   300 less
    A label may be a wildcard ('Export of *'): every matching row gets the same value. A key that is an int is a
    position. The initial value is the row sum of the matrix as it is given.
    """
    M_df = _load_matrix(M)
    init = M_df.sum(axis=1)
    rows, demands, recs, seen = [], [], [], set()
    for key, spec in targets.items():
        mode, v = _parse_target_spec(spec, key)
        for p in _expand(M_df, key, 'targets'):
            if p in seen:
                raise ValueError(f"targets: row '{M_df.index[p]}' is given more than once")
            seen.add(p)
            x0 = float(init.iloc[p])
            if mode == 'abs':
                new = v
            elif mode == 'pct':
                if abs(x0) < 1e-12:
                    raise ValueError(f"target '{M_df.index[p]}': its initial row sum is 0, so a percentage change is "
                                     f"undefined. Give an absolute value or an absolute change.")
                new = x0 * (1.0 + v / 100.0)
            else:
                new = x0 + v
            if new < 0:
                raise ValueError(f"target '{M_df.index[p]}': {spec!r} gives a negative row sum ({new:,.2f}). "
                                 f"Initial value {x0:,.2f}.")
            rows.append(p)
            demands.append(float(new))
            recs.append(dict(row=str(M_df.index[p]), position=p, spec=spec, initial=x0, target=new,
                             change=new - x0, change_pct=(100.0 * (new - x0) / x0) if abs(x0) > 1e-12 else np.nan))
    table = pd.DataFrame(recs).set_index('row')
    if show:
        print("Targets:")
        for r in table.itertuples():
            pct = f"{r.change_pct:+.2f}%" if r.change_pct == r.change_pct else "n/a"
            note = "   (unchanged)" if abs(r.change) < 1e-9 else ""
            print(f"  {r.Index}: {r.initial:,.2f} -> {r.target:,.2f}   ({r.change:+,.2f}, {pct})   [{r.spec!r}]{note}")
    return rows, demands, table

# What each solver status means here (PuLP's names).
_STATUS_TEXT = {
    'Infeasible': "INFEASIBLE: no adjustment satisfies the constraints (the solver proved it).",
    'Not Solved': "NOT SOLVED: the solver stopped without a solution and without proving infeasibility "
                  "(usually numerical difficulties). This is NOT a proof that the scenario is impossible.",
    'Undefined': "UNDEFINED: the solver could not establish whether a solution exists (usually numerical "
                 "difficulties). This is NOT a proof that the scenario is impossible.",
    'Unbounded': "UNBOUNDED: the objective can decrease without limit; check the weights and constraints "
                 "(this should not happen with the default settings).",
}


def _report_and_return(adj, M_csv_path, logger, deficits=None, surpluses=None, status=None):
    """
    Helper to report changes and return results.
    M_csv_path can be a file path (str) or a pandas DataFrame.
    """
    if adj is not None:
        print("\n--- Solution Analysis ---")
        try:
            if isinstance(M_csv_path, str):
                original_df = pd.read_csv(
                    M_csv_path,
                    header=0, index_col=0
                ).fillna(0).apply(pd.to_numeric)
            elif isinstance(M_csv_path, pd.DataFrame):
                original_df = M_csv_path.copy()
            else:
                raise TypeError("M_csv_path must be a file path (str) or a pandas DataFrame.")
            original_sums = original_df.sum(axis=1)
            adjusted_sums = adj.sum(axis=1).reindex(original_sums.index, fill_value=0.0)
            
            changes = adjusted_sums - original_sums
            significant_changes = changes[abs(changes) > 0.1]

            print("Row Sum Changes Exceeding 0.1:")
            if not significant_changes.empty:
                for idx, diff in significant_changes.items():
                    orig = original_sums[idx]
                    adj_sum = adjusted_sums[idx]
                    print(f"  Row '{idx}': Δ = {diff:+.2f} (Original: {orig:.2f} → New: {adj_sum:.2f})")
            else:
                print("  No significant row sum changes detected.")

        # Create the detailed DataFrame
            results_df = pd.DataFrame({
                'Row index': original_sums.index.to_series().apply(lambda x: original_df.index.get_loc(x)),
                'Row label': original_sums.index,
                'Original row sum': original_sums,
                'Final row sum': adjusted_sums,
                'Delta': changes
            })

            # Add deficits and surpluses to the results
            results_df['Deficit'] = results_df['Row label'].map(deficits).fillna(0)
            results_df['Surplus'] = results_df['Row label'].map(surpluses).fillna(0)

            # A row with a deficit AND a surplus has (partly) escaped the edge proportionality: the deficit
            # variable takes the common share while the surplus cancels it out.
            both = results_df[(results_df['Deficit'] > 1e-6) & (results_df['Surplus'] > 1e-6)]
            results_df.attrs['deficit_and_surplus'] = list(both.index)
            if len(both):
                print("\nWARNING: row(s) with a deficit AND a surplus at the same time (they escaped the edge "
                      "proportionality; their net change is Delta):")
                for idx, r in both.iterrows():
                    print(f"  '{idx}': deficit {r['Deficit']:,.2f}, surplus {r['Surplus']:,.2f}, net {r['Delta']:+,.2f}")

        except FileNotFoundError:
            logger.error(f"Could not read {M_csv_path} for reporting.")
            results_df = pd.DataFrame()

        except Exception as e:
            logger.error(f"An error occurred during solution analysis: {e}")
            results_df = pd.DataFrame()

    else:
        print("\n--- Solution Analysis ---")
        print(f"Solver status: {status}. " + _STATUS_TEXT.get(status, "No solution was found."))
        results_df = pd.DataFrame()

    results_df.attrs['status'] = status
    return adj, results_df

def solve_adjustable_model(
    M_csv_path, row_class, target_rows=None, new_demands=None,
    row_ratios=None, column_ratios=None, exclude_deficit_rows=None, exclude_surplus_rows=None,
    eps=1e-9,
    deficit_weight_output=0, 
    deficit_weight_primary=1.0,
    deficit_weight_intermediate=1.0,
    surplus_weight_primary=1.0, 
    surplus_weight_intermediate_direct=1.0,
    surplus_weight_intermediate_indirect=1.0,
    surplus_weight_output=1.0,
    slack_weight=1e6,
    tol=1e-8,
    max_deficit_penalty=0,  
    fix_primary_diagonals=True, 
    allow_neg_primary=False,     
    allow_neg_intermediate=False,
    allow_neg_output=False,
    distribution: str = 'edge_proportionality',
    special_rows=None,
    targets=None,
    diagnose_infeasibility=True,
    minimal_change=False,
    prefer=None,
    write_lp=None,
    _lp_out=None
):
    """
    Solves an adjustable model to find an optimal matrix adjustment.
    M_csv_path can be a file path (str) or a pandas DataFrame. Row i and column i must be the same node
    (an error is raised otherwise).

    distribution  'edge_proportionality' (default; old name 'row_sum'): the deficits of the eligible final
                  products are shared in proportion to their row sums, except special_rows.
                  'none' (old name 'default'): no proportionality. Any other value raises an error.
    exclude_deficit_rows  rows that may not lose output: final products, intermediates and primaries alike.
    diagnose_infeasibility  True (default): when the model is proven infeasible and gurobipy is available, write
                    the infeasibility report (Gurobi IIS) to "infeasibility.ilp" in the current folder. A file path:
                    write it there instead. False: no report. A folder that cannot be written gives a warning.
    write_lp        None (default): no file is written. A file path (e.g. "problem.lp"): write the LP model there,
                    for inspection. CHANGED: before, "problem.lp" was written to the current folder on every solve.
    minimal_change  False (default): return the first optimal solution found. True: a second solve keeps every
                    deficit, surplus and target slack at its optimal value and, among the solutions that reach
                    them, picks the one that changes the matrix cells the least (sum of |change| /
                    max(|original cell|, 1)). The results table (row sums, deficits, surpluses) is unchanged; the
                    individual cells become a "least change" adjustment instead of one arbitrary allocation
                    among many equivalent ones.
    fix_primary_diagonals  True (default): the production of every linked primary node keeps its original value.
                    False: the column of a linked primary node gets a floor instead (column sum >= original): its
                    supply can grow without limit, but not shrink. Extra supply costs nothing, and neither do the cuts
                    of final products (deficit weight 0 by default): where an increase could be met either way, the
                    choice between more supply and cuts is then a tie (see optimal_ranges).
    prefer          None (default), or preferences that choose AMONG the equally optimal solutions, applied in
                    order: a list of (origin, destination, 'max' | 'min'), e.g.
                    [("Cereals", "Biofuels", "max")] = as much as possible of Biofuels' input from Cereals.
                    Labels may be wildcards ("*residues", "*"). Each preference keeps the optimal cost (the results
                    table is the same); after them, the rest of the matrix changes as little as possible
                    (minimal_change). results.attrs['preferences'] reports what each preference achieved.

    results.attrs['status'] is the solver status: 'Optimal', 'Infeasible' (proved), 'Not Solved' or 'Undefined'
    (no solution, but NOT a proof of infeasibility: usually numerical difficulties), or 'Unbounded'.

    After solving, warnings are printed (and stored in results.attrs) when
      * a target could not be met as asked (the solver can only exceed a target, so this happens with
        decreases that the system cannot deliver): results.attrs['targets_not_met'];
      * a row carries a deficit and a surplus at the same time, i.e. it escaped the edge proportionality:
        results.attrs['deficit_and_surplus'].

    targets  {row label: value}: what to change and by how much, instead of target_rows + new_demands.
             value = 15000 (the target row sum), '+20%' / '-10%' (relative to the initial row sum),
             '+2500' / '-300' (absolute change). Labels may be wildcards ('Export of *').
    Rows (target_rows, exclude_deficit_rows, exclude_surplus_rows, special_rows), row_class keys and the
    members of row_ratios / column_ratios can be given as labels (or wildcards for the row lists) as well as
    positions. 'final product' is accepted as another name for the class 'output'.
    """
    M_df = _load_matrix(M_csv_path)
    distribution = _resolve_distribution(distribution)

    n = len(M_df)

    # --- labels / dictionary of targets -> the positions and demands used below
    targets_table = None
    if targets is not None:
        if target_rows is not None or new_demands is not None:
            raise ValueError("Give either targets={label: value} or target_rows + new_demands, not both.")
        target_rows, new_demands, targets_table = resolve_targets(M_df, targets)
    else:
        if target_rows is None or new_demands is None:
            raise ValueError("Give targets={label: value}, or both target_rows and new_demands.")
        target_rows = [_pos(M_df, t, 'target_rows') for t in target_rows]
    row_class = _resolve_class(M_df, row_class)
    row_ratios = _resolve_ratio_dict(M_df, row_ratios, 'row_ratios')
    column_ratios = _resolve_ratio_dict(M_df, column_ratios, 'column_ratios')
    exclude_deficit_rows = _resolve_rows(M_df, exclude_deficit_rows, 'exclude_deficit_rows')
    exclude_surplus_rows = _resolve_rows(M_df, exclude_surplus_rows, 'exclude_surplus_rows')
    special_rows = _resolve_rows(M_df, special_rows, 'special_rows')

    if len(row_class) != n:
        raise ValueError(f"row_class length {len(row_class)} != matrix size {n}")

    for tr in target_rows:
        if tr < 0 or tr >= n:
            raise IndexError(f"target row {tr} out of range [0,{n})")

    for i, cls in row_class.items():
        if cls not in ('primary', 'intermediate', 'output'):
            raise ValueError(f"Invalid class '{cls}' for row {i}")

    adj, deficits, surpluses, slacks, status = try_solve_adjustable_model(
        M_df, row_class, target_rows, new_demands, row_ratios,
        column_ratios, exclude_deficit_rows, exclude_surplus_rows, eps,
        deficit_weight_output, 
        deficit_weight_primary,
        deficit_weight_intermediate,
        surplus_weight_primary, 
        surplus_weight_intermediate_direct,
        surplus_weight_intermediate_indirect,
        surplus_weight_output,
        slack_weight, max_deficit_penalty, tol,
        allow_neg_primary,
        allow_neg_intermediate,
        allow_neg_output,
        fix_primary_diagonals,
        distribution,
        special_rows,
        diagnose_infeasibility,
        minimal_change,
        _resolve_prefer(M_df, prefer),
        write_lp,
        _lp_out
    )
    adj_out, results_out = _report_and_return(adj, M_df, logger, deficits=deficits, surpluses=surpluses, status=status)
    if isinstance(results_out, pd.DataFrame) and prefer:
        results_out.attrs['preferences'] = _pref_store.get('last', [])
    if isinstance(results_out, pd.DataFrame):
        if targets_table is not None:
            results_out.attrs['targets'] = targets_table      # how each target was resolved
        if adj is not None:
            _check_targets_met(M_df, adj, target_rows, new_demands, slacks, results_out)
            _check_parked_surplus(M_df, row_class, distribution, results_out)
    return adj_out, results_out


PARKED_TOL = 0.01      # kt: parked surplus below this is rounding
RANGE_TOL = 0.05       # kt: a range narrower than this counts as determined (see optimal_ranges)
_pref_store = {}


def _resolve_prefer(M_df, prefer):
    """prefer -> [(label, [(i, j) cells], 'max'|'min')]; cells are the off-diagonal inflows matching the labels."""
    if not prefer:
        return None
    items = list(prefer.items()) if isinstance(prefer, dict) else list(prefer)
    out = []
    for item in items:
        if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], tuple):   # dict form {(o, d): sense}
            (o, d), sense = item
        else:
            try:
                o, d, sense = item
            except (TypeError, ValueError):
                raise ValueError(f"prefer: each preference is (origin, destination, 'max' or 'min'); got {item!r}")
        if sense not in ('max', 'min'):
            raise ValueError(f"prefer: the third element must be 'max' or 'min'; got {sense!r}")
        rows = expand_labels(o, M_df.index, "prefer (origin)")
        cols = expand_labels(d, M_df.index, "prefer (destination)")
        cells = [(i, j) for i in rows for j in cols if i != j and M_df.iat[i, j] < 0]
        if not cells:
            raise ValueError(f"prefer: no flow from {o!r} to {d!r} in the matrix")
        out.append((f"{sense} {o} -> {d}", cells, sense))
    return out


def _check_parked_surplus(M_df, row_class, distribution, results_out):
    """With edge proportionality, biomass left as surplus on intermediate or primary nodes usually means the rule
    is over-constrained: a final product whose cut is fixed by the ratios imposes its percentage on the others,
    and the biomass they cannot take ends up parked. Report it and point to diagnose_special_rows()."""
    parked = {M_df.index[i]: float(results_out.loc[M_df.index[i], 'Surplus'])
              for i, c in row_class.items() if c != 'output' and results_out.loc[M_df.index[i], 'Surplus'] > 1e-6}
    total = sum(parked.values())
    results_out.attrs['parked_surplus'] = parked
    if distribution == 'edge_proportionality' and total > PARKED_TOL:
        print(f"\nNOTE: {total:,.2f} kt end as surplus on intermediate/primary node(s) {list(parked)}. With "
              f"edge proportionality this usually means that a final product whose cut is fixed by the ratios "
              f"imposes its percentage on the others. diagnose_special_rows(...), with the same arguments as this "
              f"call, shows which special_rows would avoid it.")


def _check_targets_met(M_df, adj, target_rows, new_demands, slacks, results_out):
    """The target constraint is row = demand + s with s >= 0: a target can be exceeded but not undershot.
    Warn when it was exceeded (typically a decrease that the system cannot deliver)."""
    rows = []
    for p, d in zip(target_rows, new_demands):
        lab = M_df.index[p]
        final = float(adj.iloc[p].sum())
        s = float(slacks.get(lab, 0.0))
        if s > max(1e-6, 1e-9 * abs(d)):
            rows.append(dict(row=lab, initial=float(M_df.iloc[p].sum()), target=float(d), final=final, missed_by=s))
    tb = pd.DataFrame(rows, columns=['row', 'initial', 'target', 'final', 'missed_by']).set_index('row')
    results_out.attrs['targets_not_met'] = tb
    if len(tb):
        print("\nWARNING: target(s) NOT met as requested (the solver can only exceed a target):")
        for r in tb.itertuples():
            print(f"  '{r.Index}': asked {r.target:,.2f}, got {r.final:,.2f} (initial {r.initial:,.2f}); "
                  f"{r.missed_by:,.2f} above the target. The system cannot reduce this row that far.")
        logger.warning(f"{len(tb)} target(s) not met as requested: {list(tb.index)}")

def try_solve_adjustable_model(
    M_df, row_class, target_rows, new_demands,
    row_ratios, column_ratios, exclude_deficit_rows, exclude_surplus_rows,
    eps,
    deficit_weight_output, 
    deficit_weight_primary,
    deficit_weight_intermediate,
    surplus_weight_primary, 
    surplus_weight_intermediate_direct,
    surplus_weight_intermediate_indirect, 
    surplus_weight_output,
    slack_weight,
    max_deficit_penalty, tol,
    allow_neg_primary,
    allow_neg_intermediate,
    allow_neg_output,
    fix_primary_diagonals,
    distribution,
    special_rows=None,
    diagnose_infeasibility=True,
    minimal_change=False,
    prefer=None,
    write_lp=None,
    _lp_out=None
):
    n = len(M_df)
    M = M_df.values.tolist()
    orig_row_sum = [sum(row) for row in M]
    orig_col_sum = [sum(M[i][j] for i in range(n)) for j in range(n)]
    
    special_rows = special_rows or []

    primary_rows_indices = {i for i, cls in row_class.items() if cls == 'primary'}
    intermediate_rows_indices = {i for i, cls in row_class.items() if cls == 'intermediate'}
    output_rows_indices = {i for i, cls in row_class.items() if cls == 'output'}

    # Step 1: Find all rows reachable from target_rows via graph traversal
    logger.info("--- Identifying All Linked Rows via Graph Traversal from Target ---")
    adj_list = {i: [] for i in range(n)}
    rev_adj_list = {i: [] for i in range(n)}
    for r_parent in range(n):
        for r_child in range(n):
            if r_parent != r_child and abs(M[r_parent][r_child]) > 1e-9:
                adj_list[r_parent].append(r_child)
                rev_adj_list[r_child].append(r_parent)

    queue = list(target_rows)
    visited = set(target_rows)
    head = 0
    while head < len(queue):
        current_node = queue[head]
        head += 1
        all_neighbors = adj_list.get(current_node, []) + rev_adj_list.get(current_node, [])
        for neighbor in all_neighbors:
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)
    logger.info(f"Traversal identified {len(visited)} linked rows/columns: {sorted(list(visited))}")

    # Step 2: Define variables ONLY for the linked portion of the matrix
    prob = pulp.LpProblem("AdjustableModel", pulp.LpMinimize)
    x_vars = {}
    logger.info("Defining variables for linked cells...")
    for i in range(n):
        for j in range(n):
            if (i in visited or j in visited) and M[i][j] != 0:
                if fix_primary_diagonals and i in primary_rows_indices and i == j:
                    x_vars[(i,j)] = new_var(prob, f"x_{i}_{j}", M[i][j], M[i][j])
                else:
                    allow_neg = (row_class[i] == 'primary' and allow_neg_primary) or \
                                (row_class[i] == 'intermediate' and allow_neg_intermediate) or \
                                (row_class[i] == 'output' and allow_neg_output)
                    if allow_neg:
                        x_vars[(i,j)] = new_var(prob, f"x_{i}_{j}")
                    else:
                        x_vars[(i,j)] = new_var(prob, f"x_{i}_{j}", 0 if M[i][j] > 0 else None, None if M[i][j] > 0 else -eps)

    # Step 3: Define deficit/surplus variables
    final_eligible_rows = {i for i in visited if i in output_rows_indices and i not in target_rows and (exclude_deficit_rows is None or i not in exclude_deficit_rows)}
    logger.info(f"Final set of eligible rows for deficit: {sorted(list(final_eligible_rows))}")

    deficit_output_vars = {i: new_var(prob, f"deficit_out_{i}", 0) for i in final_eligible_rows}
    excl_def = set(exclude_deficit_rows or [])
    deficit_primary_vars = {i: new_var(prob, f"deficit_prim_{i}", 0) for i in primary_rows_indices
                            if i in visited and i not in excl_def}
    deficit_intermediate_vars = {i: new_var(prob, f"deficit_int_{i}", 0) for i in intermediate_rows_indices
                                 if i in visited and i not in excl_def}
    for i in sorted(excl_def):
        if i not in visited:
            logger.warning(f"exclude_deficit_rows: '{M_df.index[i]}' has no effect: it is not linked to the targets.")
        elif i in target_rows:
            logger.warning(f"exclude_deficit_rows: '{M_df.index[i]}' has no effect: it is a target.")
    surplus_vars = {i: new_var(prob, f"surplus_{i}", 0) for i in range(n) if i in visited and row_class[i] in ('primary', 'intermediate', 'output') and i not in target_rows and (exclude_surplus_rows is None or i not in exclude_surplus_rows)}
    s_vars = {i: new_var(prob, f"s_{i}", 0) for i in target_rows}
    max_deficit = new_var(prob, "max_deficit", 0)

    # Step 4: Build model
    prob += (
        deficit_weight_output * pulp.lpSum(deficit_output_vars.values()) +
        deficit_weight_intermediate * pulp.lpSum(deficit_intermediate_vars.values()) +
        deficit_weight_primary * pulp.lpSum(deficit_primary_vars.values()) +
        max_deficit_penalty * max_deficit +
        slack_weight * pulp.lpSum(s_vars.values()) +
        surplus_weight_primary * pulp.lpSum(surplus_vars[i] for i in primary_rows_indices if i in surplus_vars) +
        surplus_weight_intermediate_direct * pulp.lpSum(surplus_vars[i] for i in intermediate_rows_indices if any(M[i][j] != 0 for j in primary_rows_indices) and i in surplus_vars) +
        surplus_weight_intermediate_indirect * pulp.lpSum(surplus_vars[i] for i in intermediate_rows_indices if not any(M[i][j] != 0 for j in primary_rows_indices) and i in surplus_vars) +
        surplus_weight_output * pulp.lpSum(surplus_vars[i] for i in output_rows_indices if i in surplus_vars)
    )

    all_deficit_vars = {**deficit_output_vars, **deficit_intermediate_vars, **deficit_primary_vars}
    for var in all_deficit_vars.values():
        prob += max_deficit >= var

    for i in range(n):
        row_expr = pulp.lpSum(x_vars.get((i, j), M[i][j]) for j in range(n))
        if i in target_rows:
            prob += row_expr == new_demands[target_rows.index(i)] + s_vars.get(i, 0)
        elif i not in visited:
            prob += row_expr == orig_row_sum[i]
        elif row_class[i] in ('primary', 'intermediate', 'output'):
            prob += row_expr == orig_row_sum[i] + surplus_vars.get(i, 0) - all_deficit_vars.get(i, 0)

        if i in visited and not ((row_class[i] == 'primary' and allow_neg_primary) or \
                (row_class[i] == 'intermediate' and allow_neg_intermediate) or \
                (row_class[i] == 'output' and allow_neg_output)):
            prob += row_expr >= min(0.0, orig_row_sum[i])   # a row may keep the (tiny) negative sum it starts with
    
    # Column balance. A column that does not balance in the input matrix is reported (a non-primary node should
    # pass on exactly what it receives); the solver then keeps that imbalance as it is.
    col_tol = 1e-6
    off = [(j, orig_col_sum[j]) for j in sorted(visited)
           if row_class[j] != 'primary' and abs(orig_col_sum[j]) > col_tol]
    if off:
        logger.warning("non-primary column(s) that do not balance in the input matrix (kept as they are; check the "
                       "data or the classification): "
                       + "; ".join(f"'{M_df.index[j]}' {s:+,.6g}" for j, s in off))

    for j in range(n):
        col_expr = pulp.lpSum(x_vars.get((i, j), M[i][j]) for i in range(n))
        # CHANGED: every column now keeps its ORIGINAL column sum. Before, linked non-primary columns had to sum to
        # exactly 0, which turned any tiny residual in a column whose cells are all rigid (tied by ratios to fixed
        # primary production) into infeasibility. With balanced input columns (as build_matrix produces them) the
        # two forms give the same results. The original code was:
        #     if j not in visited:
        #         prob += col_expr == orig_col_sum[j]
        #     elif row_class[j] == 'primary':
        #         prob += col_expr == orig_col_sum[j]
        #     else:
        #         prob += col_expr == 0
        # CHANGED: without fixed primary diagonals, the column of a linked primary node gets a FLOOR instead of the
        # equality: its supply can grow (without limit) but not shrink. Before, primary columns always kept their
        # original sum, so for a primary node without inputs (whose column is its diagonal) the option had no effect.
        if not fix_primary_diagonals and row_class[j] == 'primary' and j in visited:
            prob += col_expr >= orig_col_sum[j]
        else:
            prob += col_expr == orig_col_sum[j]

    for i, cols in row_ratios.items():
        if len(cols) < 2 or M[i][cols[0]] == 0: continue
        for j in cols[1:]:
            if M[i][j] != 0:
                prob += x_vars.get((i,j), M[i][j]) * M[i][cols[0]] == x_vars.get((i,cols[0]), M[i][cols[0]]) * M[i][j]

    for j, rows in column_ratios.items():
        if len(rows) < 2 or M[rows[0]][j] == 0: continue
        for k in rows[1:]:
            if M[k][j] != 0:
                prob += x_vars.get((k,j), M[k][j]) == (M[k][j] / M[rows[0]][j]) * x_vars.get((rows[0],j), M[rows[0]][j])

    if distribution == 'edge_proportionality':
        logger.info("Enforcing edge proportionality (proportional deficits) for eligible output rows...")
        lab = lambda i: str(M_df.index[i])
        # special rows only matter for eligible rows: say so when one cannot have any effect
        for i in special_rows:
            if i in final_eligible_rows:
                continue
            if i in target_rows:
                why = "it is a target"
            elif i not in visited:
                why = "it is not linked to the targets"
            elif i not in output_rows_indices:
                why = f"it is classified '{row_class.get(i)}', and only final products ('output') take part in the proportional deficit"
            else:
                why = "it is in exclude_deficit_rows"
            logger.warning(f"special row '{lab(i)}' has no effect: {why}.")
        # rows tied together: eligible, not special, with a non-zero row sum. The reference is the first of them
        # (before: the first eligible row, even if it was special or had a zero row sum, which left the special row
        # tied to the others or silently switched the whole proportionality off).
        # CHANGED: only rows with a POSITIVE original row sum are tied. Before: abs(row sum) > eps, so a final product
        # with a negative row sum (a manual classification, or a rounding residue such as -1e-6) was tied too, and
        # the constraint below then forced every tied deficit to zero (a positive and a negative share cannot be equal).
        sorted_eligible = sorted(list(final_eligible_rows))
        tied = [i for i in sorted_eligible if i not in special_rows and orig_row_sum[i] > eps]
        zero = [i for i in sorted_eligible if i not in special_rows and abs(orig_row_sum[i]) <= eps]
        negative = [i for i in sorted_eligible if i not in special_rows and orig_row_sum[i] < -eps]
        if zero:
            logger.info(f"rows with a zero row sum are left free: {[lab(i) for i in zero]}")
        if negative:
            logger.warning(f"final products with a negative row sum are left out of the edge proportionality: "
                           f"{[(lab(i), round(orig_row_sum[i], 6)) for i in negative]}")
        if len(tied) > 1:
            ref_i = tied[0]
            ref_sum = orig_row_sum[ref_i]
            for i in tied[1:]:
                row_sum_i = orig_row_sum[i]
                # deficit_i / row_sum_i = deficit_ref / ref_sum  =>  deficit_i * ref_sum = deficit_ref * row_sum_i
                prob += deficit_output_vars[i] * ref_sum == deficit_output_vars[ref_i] * row_sum_i
        logger.info(f"Edge proportionality ties {len(tied)} row(s): {[lab(i) for i in tied]}; "
                    f"free: {[lab(i) for i in sorted_eligible if i in special_rows]}")

    for i in range(n):
        if M[i][i] != 0:
            if (i, i) in x_vars:
                # Only force positivity if the original diagonal was positive
                if M[i][i] > 0:
                                prob += x_vars[(i, i)] >= eps
                # If original was negative, force it to be negative (away from zero)
                elif M[i][i] < 0:
                                prob += x_vars[(i, i)] <= -eps

    # CHANGED: solver, solve and status through lp_compat (PuLP 2.9 / 3.x / 4.x). Before:
    #     solver = pulp.PULP_CBC_CMD(msg=False, options=[f'primalTolerance {tol}']); prob.solve(solver)
    #     ... prob.status == pulp.LpStatusOptimal ... pulp.LpStatus.get(prob.status)
    solver = make_solver(tol)
    status = lp_solve(prob, solver)
    # solve, into the current folder -- a file the caller never asked for, which failed in read-only folders.
    if write_lp:
        prob.writeLP(str(write_lp))

    if _lp_out is not None and status == 'Optimal':      # for optimal_ranges(): the LP at its optimum
        _lp_out.update(prob=prob, x_vars=x_vars, M=M, labels=list(M_df.index), solver=solver,
                       objective=prob.objective, opt=pulp.value(prob.objective))

    # Optional second stage: same optimal cost; preferences in order, then least change of the cells.
    pref_report = []
    if (minimal_change or prefer) and status == 'Optimal':
        stage1 = {v.name: v.varValue for v in prob.variables()}
        frozen = list(all_deficit_vars.values()) + list(surplus_vars.values()) + list(s_vars.values()) + [max_deficit]
        devs = []
        for (i, j), v in x_vars.items():
            d = new_var(prob, f"dev_{i}_{j}", 0)
            prob += d >= v - M[i][j]
            prob += d >= M[i][j] - v
            devs.append((1.0 / max(abs(M[i][j]), 1.0)) * d)    # relative change: large and small cells count alike
        least_change = pulp.lpSum(devs)
        prob.setObjective(least_change)
        # Freeze every deficit, surplus and target slack at its optimal value (so the cost, the row sums and the
        # results table cannot change); only the cells are free to move. The room left for the solver's own
        # tolerance is widened step by step if needed (CHANGED: HiGHS, used with PuLP 4, needs a little more room
        # than CBC; the first step is the one used before).
        status2 = None
        for f in (1, 10, 100):
            for v in frozen:
                val = stage1.get(v.name) or 0.0
                if abs(val) <= 1e-9:
                    v.lowBound, v.upBound = 0.0, 0.0             # zero stays exactly zero
                else:
                    tol_v = max(_MC_ABS * f, _MC_REL * f * abs(val))
                    v.lowBound, v.upBound = max(0.0, val - tol_v), val + tol_v
            status2 = lp_solve(prob, solver)
            if status2 == 'Optimal':
                break
        # preferences, one after the other: each optimum is kept (within a small tolerance) for the next ones
        if status2 == 'Optimal':
            for n_p, (label, cells, sense) in enumerate(prefer or []):
                cells = [c for c in cells if c in x_vars]              # only flows linked to the targets can move
                if not cells:
                    logger.warning(f"prefer {label}: these flows are not linked to the targets; preference skipped.")
                    pref_report.append(dict(preference=label, status='not linked'))
                    continue
                flow = pulp.lpSum(-x_vars[c] for c in cells)          # inputs are negative cells: flow = -x
                before = sum(-(x_vars[c].varValue or 0.0) for c in cells)
                prob.setObjective(-flow if sense == 'max' else flow)
                st = lp_solve(prob, solver)
                if st != 'Optimal':
                    logger.warning(f"prefer {label}: the solve ended '{st}'; preference skipped.")
                    pref_report.append(dict(preference=label, status=st))
                    continue
                got = sum(-(x_vars[c].varValue or 0.0) for c in cells)
                tol_p = 1e-3 + 1e-7 * abs(got)
                prob += (flow >= got - tol_p) if sense == 'max' else (flow <= got + tol_p), f"prefer_{n_p}"
                pref_report.append(dict(preference=label, status=st, achieved=got))
            prob.setObjective(least_change)                            # then: change the rest as little as possible
            status2 = lp_solve(prob, solver)
        if status2 != 'Optimal':
            logger.warning(f"second stage (minimal_change / prefer): the solve ended '{status2}'; "
                           f"the first optimal solution is returned instead.")
            for v in prob.variables():
                if v.name in stage1:
                    v.varValue = stage1[v.name]
            pref_report = [dict(r, status='not applied') for r in pref_report]
        else:
            logger.info("second stage: solution found (preferences, then least change).")
    _pref_store['last'] = pref_report
    if _lp_out is not None:
        _lp_out['preferences'] = pref_report
    
    if status == 'Optimal':
        logger.info("--- Solution found. ---")
        adj = M_df.copy()
        for i in range(n):
            for j in range(n):
                adj.iat[i,j] = x_vars[(i,j)].varValue if (i,j) in x_vars else M[i][j]
        
        deficits = {M_df.index[i]: var.varValue for i, var in all_deficit_vars.items() if var.varValue > eps}
        surpluses = {M_df.index[i]: var.varValue for i, var in surplus_vars.items() if var.varValue > eps}
        slacks = {M_df.index[i]: (var.varValue or 0.0) for i, var in s_vars.items()}
        return adj, deficits, surpluses, slacks, status
    
    if status != 'Infeasible':
        logger.error(f"Solver status '{status}': no solution, but infeasibility was not proved.")
        return None, {}, {}, {}, status
    if not diagnose_infeasibility:
        logger.info("Model is infeasible.")
        return None, {}, {}, {}, status
    logger.error("Model is infeasible.")
    # the report goes where diagnose_infeasibility says (True = "infeasibility.ilp" in the current folder);
    # the intermediate LP file goes to a temporary folder (before: "infeasible_problem.lp" in the current folder);
    # a folder that cannot be written gives a warning instead of an error.
    report = "infeasibility.ilp" if diagnose_infeasibility is True else str(diagnose_infeasibility)
    report_dir = os.path.dirname(os.path.abspath(report))
    if not os.access(report_dir, os.W_OK):
        logger.warning(f"No infeasibility report: the folder {report_dir} cannot be written. Give another path with "
                       f"diagnose_infeasibility='<folder>/infeasibility.ilp'. The scenario is infeasible all the same.")
        return None, {}, {}, {}, status
    # remove the report of an earlier run, so that the file present always belongs to the last infeasible run
    if os.path.exists(report): os.remove(report)
    if not GUROBI_AVAILABLE:
        logger.error("No infeasibility report: gurobipy is not installed (pip install gurobipy, or a Gurobi "
                     "academic licence). The scenario is infeasible all the same.")
        return None, {}, {}, {}, status
    try:
        import gurobipy as gp
        with tempfile.TemporaryDirectory() as tmp:
            lp_file = os.path.join(tmp, "infeasible_problem.lp")
            prob.writeLP(lp_file)
            model = gp.read(lp_file)
        model.computeIIS()
        model.write(report)
        logger.info(f"Infeasibility report written to {report}")
    except Exception as e:
        logger.error(f"Could not run Gurobi for the infeasibility report: {e}. If the message mentions the "
                     f"licence: the free licence bundled with gurobipy expires yearly (pip install --upgrade gurobipy "
                     f"renews it), or use a Gurobi academic licence. The scenario is infeasible all the same.")
    return None, {}, {}, {}, status


def optimal_ranges(M_csv_path, row_class, rows=None, flows=None, show=True, show_all=False, **solve_args):
    """
    For ONE scenario (the same arguments as solve_adjustable_model): among all the solutions with the optimal
    cost, how low and how high can each result go?

    rows   row labels (wildcards allowed) whose row sum to check; default: every row linked to the targets.
    flows  (origin, destination) pairs (wildcards allowed), e.g. [("*", "Biofuels")] = every input of Biofuels;
           the flow is the amount the destination takes from the origin (kt).

    Returns a DataFrame, one line per result: the original value, the value in the solution the solver returns
    with your settings (including prefer / minimal_change), the lowest and highest possible values at the optimal
    cost, and `determined` (True when the range is narrower than RANGE_TOL = 0.05 kt: the optimal cost is kept within
    a small tolerance, which lets results move by a few hundredths of a kt; narrower ranges are that, not a choice). For row sums the values are changes
    from the original (as Delta in the results table). A determined result is the same in every optimal
    solution; an open one depends on how the solver breaks the tie (prefer=... chooses it explicitly).
    """
    M_df = _load_matrix(M_csv_path)
    labels = list(M_df.index)

    def quiet(**kw):
        level = logger.level
        logger.setLevel(logging.ERROR)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                return solve_adjustable_model(M_csv_path=M_df, row_class=row_class, diagnose_infeasibility=False,
                                              **kw)
        finally:
            logger.setLevel(level)

    args = {k: v for k, v in solve_args.items() if k != 'diagnose_infeasibility'}
    adj_c, res_c = quiet(**args)                                   # the solution with your settings
    lp = {}
    adj_0, res_0 = quiet(**{k: v for k, v in args.items() if k not in ('prefer', 'minimal_change')}, _lp_out=lp)
    if adj_c is None or not lp:
        print(f"optimal_ranges: the scenario is {res_c.attrs.get('status')}: no ranges.")
        return pd.DataFrame()
    prob, x_vars, M, solver = lp['prob'], lp['x_vars'], lp['M'], lp['solver']
    opt = lp['opt']
    prob += lp['objective'] <= opt + max(1e-6 * abs(opt), 1e-3), "keep_optimal_cost"

    def lo_hi(expr):
        out = []
        for sign in (1, -1):
            prob.setObjective(sign * expr)
            st = lp_solve(prob, solver)
            out.append(sign * pulp.value(prob.objective) if st == 'Optimal' else np.nan)
        return out

    linked = sorted({i for (i, j) in x_vars})
    if rows is None:
        row_idx = linked
    else:
        row_idx = sorted({i for r in rows for i in expand_labels(r, labels, "optimal_ranges rows")})
    out = []
    for i in row_idx:
        expr = pulp.lpSum(x_vars[(i, j)] if (i, j) in x_vars else M[i][j] for j in range(len(labels)))
        if not isinstance(expr, pulp.LpAffineExpression) or not any((i, j) in x_vars for j in range(len(labels))):
            continue
        base = float(sum(M[i]))
        lo, hi = lo_hi(expr)
        out.append(dict(kind='row sum (change)', label=labels[i], original=base,
                        chosen=float(adj_c.iloc[i].sum()) - base, min=lo - base, max=hi - base))
    for o, d in (flows or []):
        for i in expand_labels(o, labels, "optimal_ranges flows (origin)"):
            for j in expand_labels(d, labels, "optimal_ranges flows (destination)"):
                if i == j or M[i][j] >= 0:
                    continue
                orig = -M[i][j]
                if (i, j) in x_vars:
                    lo, hi = lo_hi(-x_vars[(i, j)])
                else:
                    lo = hi = orig
                out.append(dict(kind='flow', label=f"{labels[i]} -> {labels[j]}", original=orig,
                                chosen=float(-adj_c.iat[i, j]), min=lo, max=hi))
    tb = pd.DataFrame(out, columns=['kind', 'label', 'original', 'chosen', 'min', 'max'])
    tb['determined'] = (tb['max'] - tb['min']).abs() < RANGE_TOL
    tb.attrs['status'] = res_c.attrs.get('status')
    if show:
        shown = tb if show_all else tb[(~tb['determined']) | (tb['chosen'].abs() > 0.01) | (tb['kind'] == 'flow')]
        n_open = int((~tb['determined']).sum())
        print(f"optimal_ranges: {len(tb)} results checked; {n_open} open (they depend on how the tie between "
              f"equally optimal solutions is broken), {len(tb) - n_open} determined.")
        if len(shown):
            print(shown.drop(columns='kind').assign(kind=tb['kind']).to_string(
                index=False, float_format=lambda v: f"{v:,.1f}"))
    return tb


def diagnose_special_rows(M_csv_path, row_class, special_rows=None, show=True, max_combination=3, **solve_args):
    """
    For ONE scenario (the same arguments as solve_adjustable_model), which special_rows would avoid parking
    biomass as surplus on intermediate/primary nodes under edge proportionality (see the note printed by the
    solver).

    Every tied final product with a deficit is tried as an extra special row. For each: the parked surplus left,
    its own cut and the common cut of the others, and whether its own cut is FIXED BY THE RATIOS (unchanged when
    it is exempted). Exempting such a row is the principled fix: its cut stays as the ratios determine it and the
    others share what is actually available. Exempting another row makes it absorb the mismatch instead (a
    modelling choice). If no single row removes the surplus, combinations are searched (greedily, up to
    `max_combination` rows).

    Returns a DataFrame, one row per option, the recommended ones first (also in .attrs['recommended']).
    Nothing is changed: add the chosen rows to special_rows yourself.
    """
    M_df = _load_matrix(M_csv_path)
    special = list(special_rows or [])
    for k in ('diagnose_infeasibility', 'minimal_change'):
        solve_args.pop(k, None)

    def run(sp):
        level = logger.level
        logger.setLevel(logging.ERROR)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                return solve_adjustable_model(M_csv_path=M_df, row_class=row_class, special_rows=sp,
                                              diagnose_infeasibility=False, **solve_args)
        finally:
            logger.setLevel(level)

    def parked(res):
        return sum((res.attrs.get('parked_surplus') or {}).values())

    def cuts(res):
        return {k: 100.0 * res.loc[k, 'Deficit'] / res.loc[k, 'Original row sum'] for k in res.index
                if res.loc[k, 'Deficit'] > 1e-6 and abs(res.loc[k, 'Original row sum']) > 1e-9
                and cls.get(k) == 'output'}

    adj, res = run(special)
    if adj is None:
        print(f"diagnose_special_rows: the scenario is {res.attrs.get('status')}: nothing to diagnose.")
        return pd.DataFrame()
    cls = {M_df.index[p]: c for p, c in _resolve_class(M_df, row_class).items()}
    p0 = parked(res)
    if p0 <= PARKED_TOL:
        if show:
            print(f"diagnose_special_rows: no biomass is parked ({p0:.3g} kt): no special rows needed.")
        return pd.DataFrame()
    exempt = set()
    for s in special:
        exempt |= {M_df.index[i] for i in _expand(M_df, s, 'special_rows')}
    targets_ = set(res.attrs['targets'].index) if 'targets' in res.attrs else set()
    base_cut = cuts(res)
    candidates = [k for k in base_cut if k not in exempt and k not in targets_]

    rows = []
    for c in candidates:
        a2, r2 = run(special + [c])
        if a2 is None:
            continue
        cu = cuts(r2)
        own = cu.get(c, 0.0)
        others = [v for k, v in cu.items() if k != c and k not in exempt and k not in targets_]
        rows.append(dict(exempt=[c], parked_after=parked(r2), own_cut=own,
                         others_cut=float(np.median(others)) if others else np.nan,
                         fixed_by_ratios=abs(own - base_cut[c]) < 1e-4))
    if rows and min(r['parked_after'] for r in rows) > PARKED_TOL:      # no single row: try combinations
        chosen, cur = [], p0
        for _ in range(max_combination):
            best = None
            for c in candidates:
                if c in chosen:
                    continue
                a2, r2 = run(special + chosen + [c])
                if a2 is not None and (best is None or parked(r2) < best[1]):
                    best = (c, parked(r2), r2)
            if best is None or best[1] >= cur - PARKED_TOL:
                break
            chosen, cur = chosen + [best[0]], best[1]
            if cur <= PARKED_TOL:
                cu = cuts(best[2])
                others = [v for k, v in cu.items() if k not in chosen and k not in exempt and k not in targets_]
                rows.append(dict(exempt=list(chosen), parked_after=cur, own_cut=np.nan,
                                 others_cut=float(np.median(others)) if others else np.nan,
                                 fixed_by_ratios=all(abs(cu.get(k, 0) - base_cut[k]) < 1e-4 for k in chosen)))
                break
    tb = pd.DataFrame(rows, columns=['exempt', 'parked_after', 'own_cut', 'others_cut', 'fixed_by_ratios'])
    tb['resolves'] = tb['parked_after'] <= PARKED_TOL
    tb = tb.sort_values(['resolves', 'fixed_by_ratios', 'parked_after'], ascending=[False, False, True]).reset_index(drop=True)
    rec = [r.exempt for r in tb.itertuples() if r.resolves and r.fixed_by_ratios]
    tb.attrs['recommended'] = rec[0] if rec else (tb.loc[0, 'exempt'] if len(tb) and tb.loc[0, 'resolves'] else [])
    if show:
        print(f"diagnose_special_rows: {p0:,.2f} kt parked as surplus; common cut of the final products "
              f"{np.median(list(base_cut.values())):.2f}%. Options (add to special_rows):")
        for r in tb.itertuples():
            what = ("its cut is fixed by the ratios (unchanged); the others share what is available"
                    if r.fixed_by_ratios else "it absorbs the mismatch")
            own = f"own cut {r.own_cut:.2f}%, " if not np.isnan(r.own_cut) else ""
            print(f"  {r.exempt}: parked {r.parked_after:,.2f} kt; {own}others {r.others_cut:.2f}%  -> "
                  f"{'resolves' if r.resolves else 'reduces only'}; {what}")
        if tb.attrs['recommended']:
            print(f"  recommended: special_rows + {tb.attrs['recommended']}")
        else:
            print("  no exemption removes the parked surplus: check the ratios of the rows that hold it.")
    return tb


def _probe(solver_params, target_index, demand):
    """One solve with the searched target set to `demand`, silently. Returns (status, final row sum):
    'ok'       feasible and every target met as asked;
    'not met'  feasible, but a target ended above what was asked (the solver can only exceed a target);
    otherwise the solver status in lower case: 'infeasible' (proved), 'not solved' / 'undefined' (no solution,
    infeasibility NOT proved) or 'unbounded'."""
    params = dict(solver_params)
    params['new_demands'] = list(solver_params['new_demands'])
    params['new_demands'][target_index] = float(demand)
    params['diagnose_infeasibility'] = False
    level = logger.level
    logger.setLevel(logging.ERROR)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            adj, res = solve_adjustable_model(**params)
    finally:
        logger.setLevel(level)
    if adj is None:
        return str(res.attrs.get('status', 'infeasible')).lower(), None
    row = params['target_rows'][target_index]
    final = float(adj.iloc[row].sum())
    if len(res.attrs.get('targets_not_met', [])):
        return 'not met', final
    return 'ok', final


def _search_max(solver_params, target_index, initial, precision, max_iterations, max_doublings, verbose, label):
    """Largest demand of one target that is met exactly, by doubling then bisection. Returns a dict with the
    result and the flags."""
    start = float(solver_params['new_demands'][target_index])
    rec = dict(row=label, initial=initial, start=start, max_demand=None, upper_bound=None, probes=0, flags=[])
    if start < initial - 1e-9:
        rec['flags'].append("starting demand below the initial row sum")
    tol = precision if precision is not None else max(0.01, 1e-4 * max(abs(initial), abs(start)))
    rec['precision'] = tol

    def probe(d, stage):
        st, fin = _probe(solver_params, target_index, d)
        rec['probes'] += 1
        if verbose:
            extra = f" (ended at {fin:,.2f})" if st == 'not met' else ""
            print(f"    {stage:<8} {d:>16,.2f}  {st}{extra}")
        if st not in ('ok', 'not met', 'infeasible'):
            rec['flags'].append(f"the probe at {d:,.2f} ended with solver status '{st}' (no proof of infeasibility); "
                                f"the maximum may be higher")
        return st == 'ok', st

    ok, st = probe(start, 'start')
    if not ok:
        rec['flags'].append("the starting demand cannot be met" + (" (the row cannot be reduced that far)"
                                                                   if st == 'not met' else f" ({st})"))
        return rec

    low = start
    high = start * 2 if start > 0 else max(1.0, abs(initial))
    for _ in range(max_doublings):
        ok, st = probe(high, 'up')
        if not ok:
            break
        low, high = high, high * 2
    else:
        rec['max_demand'] = low
        rec['flags'].append(f"no upper limit found within {max_doublings} doublings: the maximum is at least this")
        return rec

    for _ in range(max_iterations):
        if high - low < tol:
            break
        mid = low + (high - low) / 2
        ok, st = probe(mid, 'bisect')
        if ok:
            low = mid
        else:
            high = mid
    else:
        if high - low >= tol:
            rec['flags'].append(f"precision {tol:,.4g} not reached in {max_iterations} bisection steps")
    rec['max_demand'], rec['upper_bound'] = low, high
    return rec


def find_max_demands_for_targets(
    M_csv_path, row_class, target_rows=None, new_demands=None,
    row_ratios=None, column_ratios=None, exclude_deficit_rows=None, exclude_surplus_rows=None, eps=1e-9,
    deficit_weight_output=0,
    deficit_weight_primary=1.0,
    deficit_weight_intermediate=1.0,
    surplus_weight_primary=1.0,
    surplus_weight_intermediate_direct=1.0,
    surplus_weight_intermediate_indirect=1.0,
    surplus_weight_output=1.0,
    slack_weight=1e6, tol=1e-8,
    max_deficit_penalty=0,
    allow_neg_primary: bool = False,
    allow_neg_intermediate: bool = False,
    allow_neg_output: bool = False,
    fix_primary_diagonals: bool = True,
    search_precision=None,
    max_iterations=50,
    distribution: str = 'edge_proportionality',
    special_rows=None,
    targets=None,
    max_doublings=50,
    verbose=False,
    details=False
):
    """
    For each target, the largest demand that can be MET EXACTLY, holding the other targets at their requested
    values. The model is the one of solve_adjustable_model, with the same defaults: pass the same settings as
    in your normal runs (weights, ratios, special_rows, exclude_deficit_rows, ...).

    What "maximum" means: final products may be cut (if necessary to zero) unless they are protected with
    exclude_deficit_rows, so without protection this is a physical ceiling, not a policy-acceptable level.

    The search starts at the requested demand (targets={label: value} or target_rows + new_demands; '+0' starts
    at the initial value), doubles it until it can no longer be met (at most max_doublings times), then bisects
    (at most max_iterations steps) until the bracket is narrower than search_precision (kt; default 1e-4 of the
    initial row sum, at least 0.01 kt). A probe counts as successful only if the solve is feasible AND every
    target is met as asked (the same check as the 'targets not met' warning of a normal run). A probe that ends
    with a solver status other than 'Optimal' or 'Infeasible' (e.g. 'Not Solved') counts as a failure but is
    noted, because it does not prove that the demand is impossible.

    verbose  False (default): one summary line per target; True: also one line per probe.
    details  True: return (results, table) where table has the bracket, number of probes and flags.
    Returns {target: maximum or None}.
    """
    use_labels = targets is not None
    M_df = _load_matrix(M_csv_path)
    if use_labels:
        if target_rows is not None or new_demands is not None:
            raise ValueError("Give either targets={label: value} or target_rows + new_demands, not both.")
        with contextlib.redirect_stdout(io.StringIO()):
            target_rows, new_demands, _ = resolve_targets(M_df, targets)
    else:
        if target_rows is None or new_demands is None:
            raise ValueError("Give targets={label: value}, or both target_rows and new_demands.")
        target_rows = [_pos(M_df, t, 'target_rows') for t in target_rows]
    if len(target_rows) != len(new_demands):
        raise ValueError("The number of target_rows must equal the number of new_demands.")
    _resolve_distribution(distribution)                   # fail early on a typo
    if max_doublings < 1 or max_iterations < 1:
        raise ValueError("max_doublings and max_iterations must be at least 1.")

    solver_params = dict(
        M_csv_path=M_df, row_class=row_class, target_rows=list(target_rows), new_demands=list(new_demands),
        row_ratios=row_ratios, column_ratios=column_ratios, exclude_deficit_rows=exclude_deficit_rows,
        exclude_surplus_rows=exclude_surplus_rows, eps=eps, deficit_weight_output=deficit_weight_output,
        deficit_weight_primary=deficit_weight_primary, deficit_weight_intermediate=deficit_weight_intermediate,
        surplus_weight_primary=surplus_weight_primary,
        surplus_weight_intermediate_direct=surplus_weight_intermediate_direct,
        surplus_weight_intermediate_indirect=surplus_weight_intermediate_indirect,
        surplus_weight_output=surplus_weight_output, slack_weight=slack_weight, tol=tol,
        max_deficit_penalty=max_deficit_penalty, fix_primary_diagonals=fix_primary_diagonals,
        allow_neg_primary=allow_neg_primary, allow_neg_intermediate=allow_neg_intermediate,
        allow_neg_output=allow_neg_output, distribution=distribution, special_rows=special_rows)

    init = M_df.sum(axis=1)
    results, recs = {}, []
    for i, row in enumerate(target_rows):
        label = str(M_df.index[row])
        if verbose:
            others = {str(M_df.index[r]): d for r, d in zip(target_rows, new_demands) if r != row}
            print(f"Searching '{label}'" + (f" (holding {others})" if others else ""))
        rec = _search_max(solver_params, i, float(init.iloc[row]), search_precision, max_iterations,
                          max_doublings, verbose, label)
        recs.append(rec)
        results[label if use_labels else row] = rec['max_demand']

    # summary: one line per target
    print("Maximum demand that can be met:")
    for r in recs:
        if r['max_demand'] is None:
            line = "none"
        else:
            ch = r['max_demand'] - r['initial']
            pct = f"{100 * ch / r['initial']:+.2f}%" if abs(r['initial']) > 1e-12 else "n/a"
            line = f"{r['max_demand']:,.2f}  (initial {r['initial']:,.2f}; {ch:+,.2f}, {pct})"
            if r['upper_bound'] is not None:
                line += f"  [cannot be met at {r['upper_bound']:,.2f}]"
        print(f"  {r['row']}: {line}  - {r['probes']} probe{'s' if r['probes'] != 1 else ''}")
        for f in r['flags']:
            print(f"    NOTE: {f}")

    if details:
        table = pd.DataFrame([{k: (('; '.join(v)) if k == 'flags' else v) for k, v in r.items()} for r in recs]).set_index('row')
        return results, table
    return results
