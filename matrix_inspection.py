"""
matrix_inspection.py
====================
Tools to *interrogate* the bioeconomy matrix and to set up the classification that
`solve_adjustable_model` needs, using node LABELS instead of integer positions.

Matrix convention (as produced by build_matrix)
-----------------------------------------------
* square matrix, same node order on rows and columns
* column j is the "process" that makes product j: diagonal > 0, inputs are negative entries
* row i shows where product i goes: diagonal + (negative) deliveries to other columns
* column sum  = 0  -> the node is balanced (all it makes is paid for by its inputs)
* column sum  > 0  -> the node creates biomass out of nothing  => PRIMARY
* row sum     > 0, and what it sends on goes only to waste and/or export (or nowhere)
                                                                      => FINAL PRODUCT
* everything else                                                     => INTERMEDIATE
  (a positive row sum with other uses is listed for you to check)

What the solver needs (taken from the constraints in competition.py)
--------------------------------------------------------------------
* every node that is NOT primary must have column sum == 0. If it has a non-zero column sum and is
  linked to a target, the solver does not complain: it forces the column to 0, which wipes out the
  node's production (diagonal -> ~0) and creates huge artificial deficits downstream (tested);
* every linked row must keep row sum >= 0 (unless allow_neg_* is used), so a row can only give
  up ("deficit") what it has: its positive row sum;
* a row class is required for every node (len(row_class) == n).

Typical use
-----------
    from matrix_inspection import *
    M = load_matrix(result_matrix)            # DataFrame or csv path
    nodes = inspect_matrix(M)                 # overview, grouped by role
    find_nodes(M, 'waste')                    # search by text
    describe_node(M, 'Feed & bedding')        # what it consumes / supplies
    row_class = build_row_class(M, final_product=[...], intermediate=[...])   # only what you decide yourself
    check_row_class(M, row_class)             # does the classification fit the solver rules?
    targets = labels_to_idx(M, ['Bioenergy']) # labels -> integer positions for target_rows etc.

Ratios (row_ratios / column_ratios of solve_adjustable_model)
-------------------------------------------------------------
    suggest_special_rows(M, targets=...)      # rows that should change independently (free of the edge proportionality)
    list_uses(M)                              # EVERY row with its uses: copy the ones that are co-products
    list_inputs(M)                            # EVERY column with its inputs: copy the ones that form a recipe
    ratio_candidates(M)                       # where a ratio could make sense, with the evidence
    describe_row(M, 'Cereals Production')     # how a product is split among its users
    describe_column(M, 'Plant-based food')    # the recipe of a process
    row_ratios, column_ratios = build_ratios(M, rows={...}, columns={...})   # decisions by label
    check_ratios(M, row_ratios, column_ratios, row_class=row_class, target_rows=targets)
"""
from __future__ import annotations

import difflib
import re
from typing import Iterable

import numpy as np
import pandas as pd


__all__ = [
    "load_matrix", "node_table", "inspect_matrix", "find_nodes", "describe_node",
    "suggest_row_class", "build_row_class", "show_row_class", "check_row_class",
    "labels_to_idx", "idx_to_labels",
    "linked_rows", "suggest_special_rows", "list_uses", "list_inputs", "ratio_candidates", "describe_row", "describe_column", "build_ratios", "show_ratios", "check_ratios",
]


# ----------------------------------------------------------------------------------------
# loading / labels
# ----------------------------------------------------------------------------------------
def load_matrix(M) -> pd.DataFrame:
    """Read the matrix (csv path or DataFrame), keep the labels and validate its shape.

    The solver works on integer positions, so rows and columns MUST be in the same order.
    If they contain the same labels in a different order the columns are re-ordered to match
    the rows (and a note is printed); anything else raises an error.
    """
    attrs = {}
    if isinstance(M, str):
        M = pd.read_csv(M, header=0, index_col=0)
    elif isinstance(M, pd.DataFrame):
        attrs = dict(M.attrs)          # build_matrix attaches its settings here
        M = M.copy()
    else:
        raise TypeError("M must be a file path (str) or a pandas DataFrame.")
    M = M.fillna(0).apply(pd.to_numeric)
    M.attrs.update(attrs)

    if M.shape[0] != M.shape[1]:
        raise ValueError(f"The matrix must be square, got {M.shape}.")
    if M.index.has_duplicates or M.columns.has_duplicates:
        dup = list(M.index[M.index.duplicated()]) + list(M.columns[M.columns.duplicated()])
        raise ValueError(f"Duplicated labels are not allowed: {sorted(set(dup))}")
    if not M.index.equals(M.columns):
        if set(M.index) == set(M.columns):
            print("NOTE: columns were re-ordered to match the row order (positions are used by the solver).")
            M = M.reindex(columns=M.index)
        else:
            only_r = sorted(set(M.index) - set(M.columns))
            only_c = sorted(set(M.columns) - set(M.index))
            raise ValueError(f"Row and column labels differ. Only in rows: {only_r}; only in columns: {only_c}")
    return M


def _as_df(M) -> pd.DataFrame:
    return M if isinstance(M, pd.DataFrame) and M.index.equals(M.columns) else load_matrix(M)


def _suggest(label, labels, n=3):
    return difflib.get_close_matches(str(label), [str(x) for x in labels], n=n, cutoff=0.5)


def labels_to_idx(M, labels: Iterable[str]) -> list[int]:
    """Labels -> integer positions (what `target_rows`, `special_rows`, ... expect)."""
    M = _as_df(M)
    pos = {lab: i for i, lab in enumerate(M.index)}
    out = []
    for lab in labels:
        if lab not in pos:
            raise KeyError(f"Unknown node '{lab}'. Did you mean: {_suggest(lab, M.index) or 'no close match'}?")
        out.append(pos[lab])
    return out


def idx_to_labels(M, idx: Iterable[int]) -> list[str]:
    """Integer positions -> labels."""
    M = _as_df(M)
    return [M.index[i] for i in idx]


def find_nodes(M, pattern: str, regex: bool = False, show: bool = True) -> list[str]:
    """Case-insensitive search of node labels (substring, or regex if regex=True)."""
    M = _as_df(M)
    if regex:
        rx = re.compile(pattern, re.I)
        hits = [lab for lab in M.index if rx.search(lab)]
    else:
        hits = [lab for lab in M.index if pattern.lower() in lab.lower()]
    if show:
        for lab in hits:
            i = M.index.get_loc(lab)
            print(f"  [{i:>3}] {lab:<45} row sum {M.iloc[i].sum():>14,.2f}   col sum {M.iloc[:, i].sum():>14,.2f}")
        if not hits:
            print(f"  no node matches '{pattern}'. Closest: {_suggest(pattern, M.index) or 'none'}")
    return hits


# ----------------------------------------------------------------------------------------
# node table
# ----------------------------------------------------------------------------------------
def _tols(A, tol, near_tol):
    """Resolve tolerances. None -> scale with the largest flow (float noise grows with magnitude):
    tol      = 1e-9 * max|A|   (floor 1e-9)      sums below this are 'zero'
    near_tol = 1e-6 * max|A|   (floor 1e-2)      sums between tol and this are flagged 'small(+/-)'"""
    scale = float(np.nanmax(np.abs(A))) if np.size(A) else 0.0
    if tol is None:
        tol = max(1e-9, 1e-9 * scale)
    if near_tol is None:
        near_tol = max(1e-2, 1e-6 * scale)
    return float(tol), max(float(near_tol), float(tol))


def _state(s: float, tol: float, near_tol: float) -> str:
    a = abs(s)
    if a <= tol:
        return "zero"
    if a <= near_tol:
        return "small(+)" if s > 0 else "small(-)"
    return "positive" if s > 0 else "negative"


CLASS_NAMES = ("primary", "intermediate", "final product")     # what you see and type
SOLVER_NAME = {"primary": "primary", "intermediate": "intermediate", "final product": "output", "output": "output"}
USER_NAME = {"primary": "primary", "intermediate": "intermediate", "output": "final product", "final product": "final product"}


def _patterns(M, waste_nodes, export_nodes):
    """Label patterns of the waste and export nodes. Default: the names build_matrix used (read from M.attrs) and
    the usual ones ('Waste', 'Waste *', 'Food waste', 'Exports', 'Export of *')."""
    st = getattr(M, "attrs", {}).get("settings") or {}
    w = waste_nodes if waste_nodes is not None else list(dict.fromkeys(
        [st.get("aggregated_waste_name", "Waste"), st.get("generic_waste_node", "Food waste"), "Waste", "Waste *"]))
    e = export_nodes if export_nodes is not None else list(dict.fromkeys(
        [st.get("exports_node", "Exports"), str(st.get("export_prefix", "Export of ")) + "*", "Exports", "Export of *"]))
    return list(w), list(e)


def _matches(label, patterns):
    from node_labels import label_matches
    return any(label_matches(label, p) for p in patterns)


def node_table(M, tol: float | None = None, near_tol: float | None = None,
               waste_nodes=None, export_nodes=None) -> pd.DataFrame:
    """One row per node with everything needed to decide its class, and the automatic first attempt.

    Automatic classification (a first attempt for you to check):
      primary        column sum > 0 (the node creates biomass: it produces more than its inputs account for)
      final product  row sum > 0 AND every flow it sends to other nodes goes to waste and/or export nodes
                     (it may also send nothing at all)
      intermediate   everything else
    'check' marks the nodes whose class deserves a look, with the reason in 'why'.

    waste_nodes / export_nodes  label patterns ('*' allowed). Default: the names build_matrix used (read from
                                M.attrs['settings'] when the matrix comes from build_matrix) and the usual ones.
    tol / near_tol  sums with |value| <= tol are zero; between tol and near_tol they are flagged 'small(+/-)'.
                    None = scale-aware (see _tols). The values used are stored in the result's .attrs.
    """
    M = _as_df(M)
    A = M.to_numpy(dtype=float)
    tol, near_tol = _tols(A, tol, near_tol)
    wpat, epat = _patterns(M, waste_nodes, export_nodes)
    n = len(A)
    L = list(M.index)
    diag = np.diag(A)
    row_sum = A.sum(axis=1)
    col_sum = A.sum(axis=0)
    off = A.copy()
    np.fill_diagonal(off, 0.0)
    nz = np.abs(off) > tol
    n_in, n_out = nz.sum(axis=0), nz.sum(axis=1)
    is_waste = np.array([_matches(x, wpat) for x in L])
    is_export = np.array([_matches(x, epat) for x in L])

    rows = []
    for i in range(n):
        rs, cs = _state(row_sum[i], tol, near_tol), _state(col_sum[i], tol, near_tol)
        dest = [L[j] for j in np.where(nz[i])[0]]
        other = [L[j] for j in np.where(nz[i])[0] if not (is_waste[j] or is_export[j])]
        to_waste = [L[j] for j in np.where(nz[i])[0] if is_waste[j]]
        to_export = [L[j] for j in np.where(nz[i])[0] if is_export[j]]
        empty = abs(diag[i]) <= tol and n_in[i] == 0 and n_out[i] == 0
        suspicious = lambda st_: st_ in ("negative", "small(-)", "small(+)")
        why, check = "", False
        if empty:
            kind, cls = "empty", "intermediate"
            why = "no flows at all: the class is irrelevant"
        elif cs == "positive":
            kind, cls = "primary", "primary"
            why = f"column sum {col_sum[i]:,.2f} > 0: creates biomass"
            if n_in[i] > 0:
                check, why = True, why + f"; BUT it also takes inputs from {n_in[i]} node(s)"
            if suspicious(rs) and rs != "small(+)":
                check, why = True, why + f"; its row sum is {rs} ({row_sum[i]:,.4g})"
        elif suspicious(cs) or suspicious(rs):
            kind = "anomaly"
            bits = []
            if suspicious(cs):
                bits.append(f"column sum is {cs} ({col_sum[i]:.4g})")
            if suspicious(rs):
                bits.append(f"row sum is {rs} ({row_sum[i]:.4g})")
            cls = "final product" if (rs == "positive" and not other) else "intermediate"
            check, why = True, "; ".join(bits) + ": check the data"
        elif abs(diag[i]) <= tol:
            kind, cls, check = "anomaly", "intermediate", True
            why = "zero diagonal but it has links"
        elif rs == "positive" and not other:
            kind, cls = "final product", "final product"
            parts = []
            if to_waste:
                parts.append("waste: " + ", ".join(to_waste))
            if to_export:
                parts.append("export: " + ", ".join(to_export))
            why = f"row sum {row_sum[i]:,.2f} > 0; " + ("sends only to " + "; ".join(parts) if parts else "sends nothing to other nodes")
        elif rs == "positive":
            kind, cls, check = "intermediate (row sum > 0)", "intermediate", True
            why = (f"row sum {row_sum[i]:,.2f} > 0 but it also supplies: {', '.join(other)}. "
                   f"Final product only if those are not real uses.")
        else:
            kind, cls = "intermediate", "intermediate"
            why = "row and column sums are zero: everything is passed on"
        rows.append((i, L[i], diag[i], row_sum[i], col_sum[i], int(n_in[i]), int(n_out[i]),
                     rs, cs, kind, cls, check, why, dest, other))
    t = pd.DataFrame(rows, columns=["idx", "label", "diag", "row_sum", "col_sum", "n_inputs", "n_outputs",
                                    "row_state", "col_state", "kind", "suggested_class", "check", "why",
                                    "destinations", "other_destinations"]).set_index("label")
    # hint for near misses: a positive-row-sum intermediate that feeds ONLY final products
    fp = set(t.index[t.suggested_class == "final product"])
    for lab, r in t[(t.kind == "intermediate (row sum > 0)")].iterrows():
        if r.other_destinations and all(d in fp for d in r.other_destinations):
            t.at[lab, "why"] += " (all of them are themselves final products)"
    zeroed = np.concatenate([np.abs(row_sum)[np.abs(row_sum) <= tol], np.abs(col_sum)[np.abs(col_sum) <= tol]])
    t.attrs.update(tol=tol, near_tol=near_tol, noise=float(zeroed.max()) if zeroed.size else 0.0,
                   waste_patterns=wpat, export_patterns=epat)
    return t


# ----------------------------------------------------------------------------------------
# overview
# ----------------------------------------------------------------------------------------
def _fmt(df: pd.DataFrame, cols: list[str]) -> str:
    return df[cols].to_string(float_format=lambda v: f"{v:,.2f}")


def inspect_matrix(M, tol: float | None = None, near_tol: float | None = None, show_conserving: bool = False,
                   show: bool = True, waste_nodes=None, export_nodes=None) -> pd.DataFrame:
    """Print the automatic classification grouped by class, and return the node table.

    primary        column sum > 0
    final product  row sum > 0 and everything it sends on goes to waste and/or export nodes
    intermediate   the rest; those with a positive row sum are listed separately because they are the ones
                   most likely to need a second look
    """
    M = _as_df(M)
    t = node_table(M, tol, near_tol, waste_nodes, export_nodes)
    if not show:
        return t
    n = len(t)
    tl, nt, noise = t.attrs["tol"], t.attrs["near_tol"], t.attrs["noise"]
    print(f"Matrix: {n} nodes x {n} nodes")
    print(f"  sums with |value| <= {tl:.3g} are treated as zero (largest one actually found: {noise:.3g}); "
          f"between {tl:.3g} and {nt:.3g} they are flagged 'small'")
    print(f"  waste nodes: {t.attrs['waste_patterns']}   export nodes: {t.attrs['export_patterns']}")
    cnt = t.suggested_class.value_counts()
    print("  automatic classification: " + ", ".join(f"{c} = {int(cnt.get(c, 0))}" for c in CLASS_NAMES)
          + f"  |  to check: {int(t.check.sum())}")

    cols = ["idx", "diag", "row_sum", "col_sum", "n_inputs", "n_outputs"]

    def block(title, sub, note="", sort="row_sum"):
        print(f"\n{title}  [{len(sub)}]" + (f"  - {note}" if note else ""))
        if len(sub):
            print(_fmt(sub.sort_values(sort, ascending=False), cols))

    block("PRIMARY  (column sum > 0)", t[t.kind == "primary"], "the solver keeps their column sum fixed", sort="col_sum")
    fp = t[t.kind == "final product"]
    print(f"\nFINAL PRODUCT  [{len(fp)}]  - row sum > 0, sends only to waste and/or export (or nowhere)")
    if len(fp):
        print(_fmt(fp.sort_values("row_sum", ascending=False), cols))
        for lab, r in fp.iterrows():
            if r.n_outputs:
                print(f"    {lab}: -> {', '.join(r.destinations)}")
    chk = t[t.kind == "intermediate (row sum > 0)"]
    print(f"\nINTERMEDIATE WITH A POSITIVE ROW SUM  [{len(chk)}]  - classified intermediate because they supply other nodes: CHECK")
    if len(chk):
        print(_fmt(chk.sort_values("row_sum", ascending=False), cols))
        for lab, r in chk.iterrows():
            print(f"    {lab}: also supplies {', '.join(r.other_destinations)}")
    cons = t[t.kind == "intermediate"]
    if show_conserving:
        block("INTERMEDIATE  (row and column sums are zero)", cons, "everything produced is passed on")
    else:
        print(f"\nINTERMEDIATE  (row and column sums are zero)  [{len(cons)}]  - everything produced is passed on "
              f"(list them with show_conserving=True)")
    emp = t[t.kind == "empty"]
    print(f"\nEMPTY  [{len(emp)}]  - no flows at all, class irrelevant: " + (", ".join(emp.index) if len(emp) else "none"))
    an = t[t.kind == "anomaly"]
    print(f"\nANOMALIES  [{len(an)}]  - negative or near-zero sums, or a zero diagonal with links: CHECK THE DATA")
    for lab, r in an.iterrows():
        print(f"    {lab}: {r['why']}")
    prim_chk = t[(t.kind == "primary") & t.check]
    if len(prim_chk):
        print(f"\nPRIMARY NODES TO CHECK  [{len(prim_chk)}]")
        for lab, r in prim_chk.iterrows():
            print(f"    {lab}: {r['why']}")
    return t


def describe_node(M, label: str, top: int | None = None, tol: float | None = None) -> dict:
    """Show what a node consumes (its column) and what it supplies (its row)."""
    M = _as_df(M)
    if label not in M.index:
        raise KeyError(f"Unknown node '{label}'. Did you mean: {_suggest(label, M.index) or 'no close match'}?")
    tol, _ = _tols(M.to_numpy(dtype=float), tol, None)
    i = M.index.get_loc(label)
    col, row = M.iloc[:, i].copy(), M.iloc[i, :].copy()
    d = M.iat[i, i]
    ins = (-col.drop(label)).loc[lambda s: s.abs() > tol].sort_values(ascending=False)
    outs = (-row.drop(label)).loc[lambda s: s.abs() > tol].sort_values(ascending=False)
    print(f"[{i}] {label}")
    print(f"  diagonal (produced) : {d:>16,.2f}")
    print(f"  column sum          : {col.sum():>16,.2f}   ({'primary-like' if col.sum() > tol else 'balanced' if abs(col.sum()) <= tol else 'NEGATIVE'})")
    print(f"  row sum             : {row.sum():>16,.2f}   ({'left over / leaves the system' if row.sum() > tol else 'fully passed on' if abs(row.sum()) <= tol else 'NEGATIVE'})")
    print(f"  CONSUMES from {len(ins)} node(s):")
    for lab, v in (ins.head(top) if top else ins).items():
        print(f"      {lab:<45} {v:>16,.2f}")
    print(f"  SUPPLIES to {len(outs)} node(s):")
    for lab, v in (outs.head(top) if top else outs).items():
        print(f"      {lab:<45} {v:>16,.2f}")
    return {"consumes": ins, "supplies": outs}


# ----------------------------------------------------------------------------------------
# classification
# ----------------------------------------------------------------------------------------
def suggest_row_class(M, tol: float | None = None, near_tol: float | None = None,
                      waste_nodes=None, export_nodes=None) -> pd.DataFrame:
    """The automatic classification: idx, kind, suggested_class, check (look at it), why, destinations."""
    t = node_table(M, tol, near_tol, waste_nodes, export_nodes)
    return t[["idx", "kind", "suggested_class", "check", "why", "destinations"]]


def _clean(M, labels, name):
    """The node labels as they are in the matrix (matched exactly, else ignoring case and blanks; wildcards
    allowed), following node_labels."""
    from node_labels import expand_labels
    out = []
    for lab in list(labels or []):
        for i in expand_labels(lab, M.index, f"[{name}]"):
            if M.index[i] not in out:
                out.append(M.index[i])
    return out


def build_row_class(M, primary=None, intermediate=None, final_product=None, output=None,
                    tol: float | None = None, near_tol: float | None = None,
                    waste_nodes=None, export_nodes=None, solver_names: bool = True,
                    verbose: bool = True, by: str = "label") -> dict:
    """Build the `row_class` dictionary for solve_adjustable_model: {label: class} (by="label", default) or
    {position: class} (by="position", the old format). Keyed by label it stays valid if the matrix is rebuilt
    with the nodes in another order; a node added later must be added to it (the solver says which are missing).

    The first attempt is automatic (see node_table): primary = column sum > 0; final product = row sum > 0 and it
    sends only to waste and/or export; everything else intermediate. List here only the nodes whose class you want
    to set yourself, by LABEL: primary=[...], intermediate=[...], final_product=[...]  ('output' is accepted as an
    old name of final_product).

    solver_names=True returns 'output' for the final products, which is the word solve_adjustable_model validates
    against; show_row_class always shows 'final product'.
    """
    M = _as_df(M)
    fpl = list(final_product or []) + list(output or [])
    given = {"primary": _clean(M, primary, "primary"),
             "intermediate": _clean(M, intermediate, "intermediate"),
             "final product": _clean(M, fpl, "final_product")}
    seen = {}
    for c, labs in given.items():
        for lab in labs:
            if lab in seen and seen[lab] != c:
                raise ValueError(f"'{lab}' is listed as both '{seen[lab]}' and '{c}'.")
            seen[lab] = c

    t = node_table(M, tol, near_tol, waste_nodes, export_nodes)
    labels = {lab: seen.get(lab, r["suggested_class"]) for lab, r in t.iterrows()}
    # CHANGED: keyed by label by default (before: by position, which breaks when the matrix order changes)
    if by not in ("label", "position"):
        raise ValueError("by must be 'label' or 'position'")
    row_class = {(lab if by == "label" else int(t.at[lab, "idx"])): (SOLVER_NAME[c] if solver_names else c)
                 for lab, c in labels.items()}
    if verbose:
        counts = pd.Series(labels).value_counts()
        print("row_class built: " + ", ".join(f"{k}={int(counts.get(k, 0))}" for k in CLASS_NAMES)
              + f"  (total {len(row_class)} = number of nodes)")
        if seen:
            print(f"  set by you: {len(seen)} node(s)")
        todo = [lab for lab in t.index[t["check"]] if lab not in seen]
        if todo:
            print(f"  Classified automatically but worth a look ({len(todo)}):")
            for lab in todo:
                print(f"    - {lab} -> {labels[lab]}: {t.at[lab, 'why']}")
        issues = check_row_class(M, row_class, tol=tol, near_tol=near_tol, show=False,
                                 waste_nodes=waste_nodes, export_nodes=export_nodes)
        errs = issues[issues.level == "ERROR"]
        if len(errs):
            print(f"  WARNING: {len(errs)} problem(s) that distort the solver. Run check_row_class(M, row_class).")
    return row_class


def show_row_class(M, row_class: dict) -> pd.Series:
    """row_class (keyed by label or by position) as a label -> class Series in matrix order, with the
    user-facing names (final product)."""
    M = _as_df(M)
    by_lab = {}
    for k, c in row_class.items():
        lab = M.index[int(k)] if isinstance(k, (int, np.integer)) else M.index[M.index.get_loc(k)]
        by_lab[lab] = USER_NAME.get(c, c)
    return pd.Series({lab: by_lab[lab] for lab in M.index if lab in by_lab}, name="class")


def check_row_class(M, row_class: dict, tol: float | None = None, near_tol: float | None = None,
                    show: bool = True, waste_nodes=None, export_nodes=None) -> pd.DataFrame:
    """Check a classification against the rules the solver enforces.

    ERROR   -> the solver will distort the result (or be infeasible) when the node is linked to a target
    WARN    -> legal, but probably not what you intend
    INFO    -> legal, good to know
    `row_class` may be keyed by integer position (solver format) or by label, and use 'output' or 'final product'.
    """
    M = _as_df(M)
    n = len(M)
    rc = {}
    for k, v in row_class.items():
        i = M.index.get_loc(k) if isinstance(k, str) else int(k)
        rc[i] = SOLVER_NAME.get(v, v)
    rows = []

    def add(level, i, msg):
        rows.append((level, M.index[i] if i is not None else "-", msg))

    if len(rc) != n:
        missing = sorted(set(range(n)) - set(rc))
        add("ERROR", None, f"row_class has {len(rc)} entries but the matrix has {n} nodes "
                           f"(missing: {[M.index[i] for i in missing][:8]}...)")
    for i, c in rc.items():
        if c not in ("primary", "intermediate", "output"):
            add("ERROR", i, f"invalid class '{c}'")

    t = node_table(M, tol, near_tol, waste_nodes, export_nodes)
    for i, c in rc.items():
        if c not in ("primary", "intermediate", "output") or i >= n:
            continue
        r = t.iloc[i]
        name = USER_NAME[c]
        if r.kind == "empty":
            continue
        if c != "primary" and r.col_state != "zero":
            # CHANGED: the solver keeps every column at its original sum (before: linked non-primary columns were
            # forced to 0, and this was an ERROR)
            add("WARN", i, f"classified '{name}' but its column sum is {r.col_sum:,.4g}: the solver keeps this "
                           f"imbalance as it is (and reports it), i.e. the node keeps creating that much biomass. "
                           f"If it really is a source, classify it as 'primary'; otherwise check the data.")
        if c == "primary" and r.col_state == "zero" and r.n_inputs > 0:
            add("INFO", i, "classified 'primary' but it is balanced and has inputs; its column will simply stay as is "
                           "and its diagonal is held fixed when fix_primary_diagonals=True")
        if r.row_state in ("negative", "small(-)"):
            # CHANGED: the row floor is min(0, original row sum), so a negative row sum is kept, not rejected (before:
            # an ERROR saying that row sums must be >= 0)
            add("WARN", i, f"negative row sum ({r.row_sum:,.4g}): the solver lets the row keep it but not fall "
                           f"further (row floor min(0, row sum), unless allow_neg_{c}=True)"
                           + ("; as a final product it is left out of the edge proportionality" if c == "output" else ""))
        if c == "output" and r.row_state == "zero":
            add("INFO", i, "'final product' with zero row sum: nothing to give up, it can never absorb a deficit")
        if c == "output" and len(r.other_destinations):
            add("INFO", i, f"'final product' that also supplies {', '.join(r.other_destinations)}: it is not only a "
                           f"waste/export node, so these flows move with its production")
        if c == "intermediate" and r.row_state in ("positive", "small(+)"):
            add("INFO", i, f"'intermediate' with positive row sum ({r.row_sum:,.4g}): it can give up that amount as a "
                           f"deficit with the intermediate penalty weights, and it is NOT eligible for the edge "
                           f"proportionality (only final products are)")
        if c == "primary" and r.col_state == "zero" and r.n_inputs == 0 and r.row_state == "zero":
            add("WARN", i, "'primary' but its column sum is zero: it creates nothing (is it really a primary node?)")
    out = pd.DataFrame(rows, columns=["level", "node", "message"])
    if show:
        if out.empty:
            print("check_row_class: no issues found.")
        else:
            for lvl in ("ERROR", "WARN", "INFO"):
                sub = out[out.level == lvl]
                if len(sub):
                    print(f"\n{lvl} ({len(sub)})")
                    for _, r in sub.iterrows():
                        print(f"  - {r['node']}: {r['message']}")
    return out


# ----------------------------------------------------------------------------------------
# ratios
# ----------------------------------------------------------------------------------------
# What the solver does with them (competition.py):
#   row_ratios[i]    = [c0, c1, ...]  the entries M[i, c0], M[i, c1], ... keep the proportions they have in the
#                      matrix: row i (a product) splits among those columns (its own column = its production) in a
#                      FIXED proportion, e.g. the residues that come with a crop, or the share of a food that is wasted.
#   column_ratios[j] = [r0, r1, ...]  the inputs M[r0, j], M[r1, j], ... of process j keep their proportions:
#                      a fixed recipe. Leave inputs OUT of it to let them substitute for each other (competition).
# An entry that is zero is silently skipped, and if the FIRST one is zero the whole constraint is skipped.
# Anything not listed is free: that is where the products compete.
def _struct(M, tol):
    A = M.to_numpy(dtype=float)
    n = len(A)
    off = A.copy()
    np.fill_diagonal(off, 0.0)
    nz = np.abs(off) > tol
    out_idx = [np.where(nz[i])[0] for i in range(n)]        # columns that row i supplies
    in_idx = [np.where(nz[:, j])[0] for j in range(n)]      # rows that column j consumes
    n_in = np.array([len(x) for x in in_idx])
    n_out = np.array([len(x) for x in out_idx])
    return A, n, out_idx, in_idx, n_in, n_out


def _common_prefix(labels):
    labels = [str(x) for x in labels]
    p = labels[0]
    for x in labels[1:]:
        while not x.startswith(p) and p:
            p = p[:-1]
    return p.strip()


def _target_positions(M, targets):
    """Positions of the targets given as a dict {label: value}, a list of labels / wildcards, or positions."""
    import fnmatch
    keys = list(targets.keys()) if isinstance(targets, dict) else ([targets] if isinstance(targets, (str, int)) else list(targets))
    out = []
    for k in keys:
        if isinstance(k, str):
            if any(ch in k for ch in "*?[") and k not in M.index:
                from node_labels import expand_labels
                out += expand_labels(k, M.index, "target")
            else:
                out += labels_to_idx(M, [k])
        else:
            out.append(int(k))
    return list(dict.fromkeys(out))


def linked_rows(M, targets, tol: float | None = None) -> set:
    """Positions of the rows the solver links to the targets (graph traversal in both directions, as in
    solve_adjustable_model). Only these rows take part in the scenario; the rest keep their row sums."""
    M = _as_df(M)
    tol = _tols(M.to_numpy(dtype=float), tol, None)[0]
    A, n, out_idx, in_idx, n_in, n_out = _struct(M, tol)
    start = _target_positions(M, targets)
    seen, queue = set(start), list(start)
    while queue:
        c = queue.pop(0)
        for nb in list(out_idx[c]) + list(in_idx[c]):
            if nb not in seen:
                seen.add(int(nb))
                queue.append(int(nb))
    return seen


def suggest_special_rows(M, row_class: dict | None = None, row_ratios: dict | None = None,
                         column_ratios: dict | None = None, targets=None, min_inputs: int = 3,
                         ratio_share: float = 0.5, waste_nodes=None, export_nodes=None, loss_nodes=None,
                         tol: float | None = None, show: bool = True) -> dict:
    """First proposal of `special_rows`: the final products whose row sum should change independently.

    Background: with distribution='row_sum' every ELIGIBLE row (a final product linked to the targets, not a target
    itself) must take the same relative deficit. special_rows frees rows from that. It only matters for final
    products; intermediates take deficits freely anyway (they are not tied to anything).

    Two tiers, because freeing a row only removes a constraint: what the freed row does is decided by the flows
    around it (ratios, mass balance). A row with no such anchor can absorb the WHOLE deficit arbitrarily (tested).
      PROPOSED   rows with a reason that anchors them
                 - waste node, loss node ('*loss*') or export node (label patterns): the documented cases
                   (waste and losses; exports, to protect domestic sectors)
                 - DERIVED by ratios: at least `ratio_share` of what the row receives is tied to other flows by
                   row/column ratios (needs row_ratios / column_ratios)
                 - also supplies other nodes (only if you made it a final product by hand): its size follows
                   their demand
      CONSIDER   rows that only COLLECT from at least `min_inputs` different nodes (a mix of upstream flows):
                 plausible, but freed on their own they tend to dump the deficit on one row
    Final products fed by a single chain stay under the proportionality.

    targets      the scenario ({label: value}, labels or wildcards): marks which rows are eligible in it
    Returns {'special_rows': [labels], 'consider': [labels], 'proportional': [labels], 'unaffected': [labels],
             'warnings': [...], 'table': DataFrame}.
    """
    import json
    M = _as_df(M)
    A0 = M.to_numpy(dtype=float)
    tol = _tols(A0, tol, None)[0]
    A, n, out_idx, in_idx, n_in, n_out = _struct(M, tol)
    L = list(M.index)
    t = node_table(M, tol, None, waste_nodes, export_nodes)
    wpat, epat = t.attrs["waste_patterns"], t.attrs["export_patterns"]
    lpat = list(loss_nodes) if loss_nodes is not None else ["*loss*"]
    if row_class is None:
        cls = dict(zip(L, t.suggested_class))
    else:
        cls = {}
        for k, v in row_class.items():
            cls[k if isinstance(k, str) else L[int(k)]] = USER_NAME.get(v, v)

    row_ratios, column_ratios = _ratio_positions(M, row_ratios, "row_ratios"), _ratio_positions(M, column_ratios, "column_ratios")
    tied = set()
    for i, cols in row_ratios.items():
        if len(cols) >= 2 and abs(A[i, cols[0]]) > tol:
            tied |= {(i, c) for c in cols if abs(A[i, c]) > tol}
    for j, rws in column_ratios.items():
        if len(rws) >= 2 and abs(A[rws[0], j]) > tol:
            tied |= {(r, j) for r in rws if abs(A[r, j]) > tol}

    tgt = _target_positions(M, targets) if targets is not None else []
    linked = linked_rows(M, targets, tol) if targets is not None else None

    rows = []
    for i in range(n):
        if cls.get(L[i]) != "final product":
            continue
        strong, weak = [], []
        if _matches(L[i], wpat):
            strong.append("waste node")
        if _matches(L[i], lpat):
            strong.append("loss node")
        if _matches(L[i], epat):
            strong.append("export node (protects domestic sectors)")
        tot_in = float(sum(abs(A[k, i]) for k in in_idx[i]))
        if tied and tot_in > 0:
            share = sum(abs(A[k, i]) for k in in_idx[i] if (k, i) in tied) / tot_in
            if share >= ratio_share:
                strong.append(f"derived by ratios: {share:.0%} of its inputs are tied to other flows")
        other = [L[j] for j in out_idx[i] if not (_matches(L[j], wpat) or _matches(L[j], epat))]
        if other:
            strong.append(f"also supplies {', '.join(other[:3])}: its size follows their demand")
        if n_in[i] >= min_inputs:
            srcs = [L[k] for k in sorted(in_idx[i], key=lambda k: -abs(A[k, i]))]
            (strong if strong else weak).append(
                f"{'receives from' if not strong else 'collector of'} {n_in[i]} different nodes "
                f"({', '.join(srcs[:3])}{' ...' if len(srcs) > 3 else ''})")
        tier = "proposed" if strong else "consider" if weak else "proportional"
        eligible = None if linked is None else (i in linked and i not in tgt)
        rows.append(dict(node=L[i], row_sum=A0[i].sum(), n_inputs=int(n_in[i]), tier=tier, eligible=eligible,
                         why="; ".join(strong + weak)))
    tb = pd.DataFrame(rows).set_index("node") if rows else pd.DataFrame(columns=["row_sum", "n_inputs", "tier", "eligible", "why"])
    special = [x for x in tb.index if tb.at[x, "tier"] == "proposed"]
    consider = [x for x in tb.index if tb.at[x, "tier"] == "consider"]
    prop = [x for x in tb.index if tb.at[x, "tier"] == "proportional"]
    unaffected = [L[i] for i in range(n) if cls.get(L[i]) == "intermediate" and A0[i].sum() > tol and n_out[i] > 0]

    warn = []
    if linked is not None:
        elig = sorted(i for i in range(n) if cls.get(L[i]) == "final product" and i in linked and i not in tgt)
        if len(elig) > 1 and abs(A0[elig[0]].sum()) <= 1e-9:
            warn.append(f"the reference row of the proportionality ('{L[elig[0]]}', the first eligible row) has a zero row sum: "
                        f"the solver SKIPS the whole edge proportionality")
    res = {"special_rows": special, "consider": consider, "proportional": prop, "table": tb,
           "unaffected": unaffected, "warnings": warn}
    if show:
        q = lambda lst: ", ".join(json.dumps(x, ensure_ascii=False) for x in lst)
        if linked is not None:
            el = tb[tb.eligible == True]
            print(f"Scenario: targets {[L[i] for i in tgt]} -> {len(linked)} of {n} rows are linked; "
                  f"{len(el)} final product(s) are eligible for the proportional deficit.")
        else:
            print("No targets given: every final product is shown; pass targets= to see which ones the scenario reaches.")

        def line(x, r):
            ev = "" if r.eligible is None else ("" if r.eligible else
                                                 ("   [the target itself]" if x in [L[i] for i in tgt] else "   [not linked to the targets]"))
            return f"  {x:<36} row sum {r.row_sum:>12,.1f}   {r.why or 'fed by a single chain'}{ev}"
        print(f"\nPROPOSED special rows [{len(special)}]  - free to change independently; something anchors what they do")
        for x in special:
            print(line(x, tb.loc[x]))
        print(f"\nCONSIDER [{len(consider)}]  - they only collect from several nodes. Freed on their own they can absorb the whole "
              f"deficit arbitrarily:\n  add them one at a time and look at the result")
        for x in consider:
            print(line(x, tb.loc[x]))
        print(f"\nSTAY under the edge proportionality [{len(prop)}]  - they share the common relative deficit")
        for x in prop:
            print(line(x, tb.loc[x]))
        if unaffected:
            print(f"\nINTERMEDIATES with a positive row sum [{len(unaffected)}]  - NOT tied by the proportionality (only final products "
                  f"are), so special_rows does nothing for them:")
            for x in unaffected:
                i = L.index(x)
                print(f"  {x:<36} row sum {A0[i].sum():>12,.1f}   supplies {', '.join(L[j] for j in out_idx[i])}")
            print("  If you make one of them a final product, add it to special_rows: its size follows the demand of the nodes it supplies.")
        for w in warn:
            print(f"\nWARNING: {w}")
        print(f"\nspecial_rows = [{q(special)}]")
        if consider:
            print(f"# to try, one at a time: [{q(consider)}]")
    return res


def list_uses(M, row_class: dict | None = None, only=None, classes=None, include_self: bool = False,
              shares: bool = False, style: str = "sentence", min_uses: int = 1,
              tol: float | None = None, show: bool = True) -> dict:
    """List, for ALL rows, the nodes each one supplies: its potential co-products.

    Printed like     Plant-based food: potential co-products include "Waste Anaerobic Digestion", "Waste Composting"
    The quoted names are valid Python: copy the ones that ARE co-products, put them in brackets and paste them into
        build_ratios(M, rows={"Plant-based food": ["Waste Anaerobic Digestion", "Waste Composting"]})
    A ratio needs at least two members. Add the node's own name to a list to tie the flows to its production
    (e.g. a waste share that grows and shrinks with the production), or call with include_self=True.

    row_class     optional (int- or label-keyed, e.g. from build_row_class): the class is shown next to each row,
                  and rows are grouped by class
    only          labels / wildcards to restrict the rows ('*Production', ['Cereals*', 'Waste'])
    classes       restrict to some classes: ('primary', 'intermediate', 'final product')
    shares        also show each use as a share of the node's production
    style         'sentence' (default), 'dict' (a ready-to-edit `rows = {...}` block) or 'both'
    min_uses      hide rows with fewer uses (default 1: rows with no use are summed up in one line)
    Returns {node: [uses]} (largest first), which build_ratios(M, rows=...) accepts as it is.
    The ones a crop shares with its dedicated products are marked: build_ratios(auto=('co-production',)) locks them.
    """
    import json
    M = _as_df(M)
    tol = _tols(M.to_numpy(dtype=float), tol, None)[0]
    A, n, out_idx, in_idx, n_in, n_out = _struct(M, tol)
    L = list(M.index)
    rc = {}
    if row_class is None:
        t = node_table(M, tol)
        rc = {L[i]: USER_NAME.get(c, c) for i, c in zip(t.idx, t.suggested_class)}
    else:
        for k, v in row_class.items():
            lab = k if isinstance(k, str) else L[int(k)]
            rc[lab] = USER_NAME.get(v, v)
    keep = set(L)
    if only is not None:
        pats = [only] if isinstance(only, str) else list(only)
        keep = {x for x in L if _matches(x, pats)}
    if classes is not None:
        cl = {USER_NAME.get(c, c) for c in ([classes] if isinstance(classes, str) else classes)}
        keep &= {x for x in L if rc.get(x) in cl}

    uses, dedicated = {}, {}
    for i in range(n):
        if L[i] not in keep:
            continue
        outs = sorted(out_idx[i], key=lambda j: -abs(A[i, j]))
        if len(outs) < min_uses:
            continue
        uses[L[i]] = ([L[i]] if include_self else []) + [L[j] for j in outs]
        ded = [L[j] for j in outs if n_in[j] == 1 and n_out[j] >= 1]
        if len(ded) >= 2:
            dedicated[L[i]] = ded
    none_ = [L[i] for i in range(n) if L[i] in keep and n_out[i] == 0 and (abs(A[i, i]) > tol or n_in[i] > 0)]

    if show:
        q = lambda lst: ", ".join(json.dumps(x, ensure_ascii=False) for x in lst)
        order = ["primary", "intermediate", "final product"]
        n_rows = len(uses)
        print(f"{n_rows} rows have uses (potential co-products). Copy the ones that are co-products into "
              f"build_ratios(M, rows={{...}}); a ratio needs at least 2.")
        print("TIP: a list WITHOUT the node's own name fixes only how the uses split among themselves; their TOTAL stays "
              "free\n     (the solver can reduce it to zero). Add the node's own name to keep the uses a fixed share of its "
              "production\n     (e.g. waste = fixed % of the food supplied), or call list_uses(M, include_self=True).")
        for cls in order:
            nodes = [x for x in uses if rc.get(x) == cls]
            if not nodes:
                continue
            if style in ("sentence", "both"):
                print(f"\n=== {cls.upper()} rows [{len(nodes)}] " + "=" * 30)
                for x in nodes:
                    i = L.index(x)
                    names = [u for u in uses[x] if not (include_self and u == x)]
                    line = f"{x}: potential co-products include {q(uses[x])}"
                    print(line)
                    if shares:
                        sh = ", ".join(f"{L[j]} {abs(A[i, j] / A[i, i]):.1%}" for j in out_idx[i] if A[i, i])
                        print(f"    share of its production: {sh}")
                    if x in dedicated:
                        print(f"    (structural co-products, locked by auto=('co-production',): {q(dedicated[x])})")
                    elif len(names) == 1:
                        print(f"    (one use only: add the node's own name, {json.dumps(x)}, to tie it to the production)")
        if none_:
            print(f"\n=== NO USES [{len(none_)}] (nothing to lock) " + "=" * 20)
            print(", ".join(none_))
        if style in ("dict", "both"):
            print("\n# ---- paste-ready: delete what is NOT a co-product, delete rows you do not want to lock ----")
            print("rows = {")
            for cls in order:
                nodes = [x for x in uses if rc.get(x) == cls]
                if not nodes:
                    continue
                print(f"    # --- {cls}")
                for x in nodes:
                    print(f"    {json.dumps(x, ensure_ascii=False)}: [{q(uses[x])}],")
            print("}")
    return uses


def list_inputs(M, row_class: dict | None = None, only=None, classes=None, include_self: bool = False,
                shares: bool = False, style: str = "sentence", min_inputs: int = 1,
                tol: float | None = None, show: bool = True) -> dict:
    """List, for ALL columns, the nodes each process takes its inputs from: the potential RECIPE.

    Printed like     Biofuels: potential recipe inputs include "Cereals", "Fodder crops", "Grazing products", ...
    Copy the inputs that must stay in a fixed proportion, put them in brackets and paste them into
        build_ratios(M, columns={"Biofuels": ["Cereals", "Fodder crops", "Grazing products"]})
    Inputs you do NOT list stay free: they can replace each other, WITHOUT LIMIT. A ratio needs at least two.
    Unlike the rows, the node's own name is not needed: the column balance already ties its production to the sum
    of its inputs (tested: the recipe and the objective are the same with or without it).

    row_class  optional (int- or label-keyed): the class of each node is shown and nodes are grouped by class
    only       labels / wildcards to restrict the nodes;   classes   restrict by class
    shares     also show each input per unit produced and as a share of the inputs
    style      'sentence' (default), 'dict' (a ready-to-edit `columns = {...}` block) or 'both'
    Returns {node: [inputs]} (largest first), which build_ratios(M, columns=...) accepts as it is.
    """
    import json
    M = _as_df(M)
    tol = _tols(M.to_numpy(dtype=float), tol, None)[0]
    A, n, out_idx, in_idx, n_in, n_out = _struct(M, tol)
    L = list(M.index)
    rc = {}
    if row_class is None:
        t = node_table(M, tol)
        rc = {L[i]: USER_NAME.get(c, c) for i, c in zip(t.idx, t.suggested_class)}
    else:
        for k, v in row_class.items():
            lab = k if isinstance(k, str) else L[int(k)]
            rc[lab] = USER_NAME.get(v, v)
    keep = set(L)
    if only is not None:
        pats = [only] if isinstance(only, str) else list(only)
        keep = {x for x in L if _matches(x, pats)}
    if classes is not None:
        cl = {USER_NAME.get(c, c) for c in ([classes] if isinstance(classes, str) else classes)}
        keep &= {x for x in L if rc.get(x) in cl}

    inputs = {}
    for j in range(n):
        if L[j] not in keep:
            continue
        ins = sorted(in_idx[j], key=lambda k: -abs(A[k, j]))
        if len(ins) < min_inputs:
            continue
        inputs[L[j]] = ([L[j]] if include_self else []) + [L[k] for k in ins]
    none_ = [L[j] for j in range(n) if L[j] in keep and n_in[j] == 0 and (abs(A[j, j]) > tol or n_out[j] > 0)]

    if show:
        q = lambda lst: ", ".join(json.dumps(x, ensure_ascii=False) for x in lst)
        order = ["primary", "intermediate", "final product"]
        print(f"{len(inputs)} nodes have inputs (potential recipes). Copy the inputs that must keep their proportions "
              f"into build_ratios(M, columns={{...}}); a ratio needs at least 2.")
        print("TIP: inputs you do NOT list can replace each other without limit: the solver may rebuild a whole mix from the "
              "cheapest\n     input (e.g. a product made 76% from one crop instead of 2%). List the inputs that must stay together; "
              "leave out\n     the ones that are real alternatives (that is the competition). The node's own name is not needed.")
        for cls in order:
            nodes = [x for x in inputs if rc.get(x) == cls]
            if not nodes:
                continue
            if style in ("sentence", "both"):
                print(f"\n=== {cls.upper()} nodes [{len(nodes)}] " + "=" * 30)
                for x in nodes:
                    j = L.index(x)
                    names = [u for u in inputs[x] if not (include_self and u == x)]
                    print(f"{x}: potential recipe inputs include {q(inputs[x])}")
                    if shares:
                        tot = float(np.abs(A[in_idx[j], j]).sum())
                        sh = ", ".join(f"{L[k]} {abs(A[k, j]) / tot:.1%} ({abs(A[k, j]) / A[j, j]:.4g}/unit)"
                                       for k in sorted(in_idx[j], key=lambda k: -abs(A[k, j])))
                        print(f"    share of the inputs (per unit produced): {sh}")
                    if len(names) == 1:
                        print("    (one input only: nothing to lock)")
                    else:
                        pref = _common_prefix(names)
                        if len(pref) >= 4:
                            print(f"    (inputs share the prefix '{pref}': possibly the components of one composition)")
        if none_:
            print(f"\n=== NO INPUTS [{len(none_)}] (primary nodes and sources: nothing to lock) " + "=" * 10)
            print(", ".join(none_))
        if style in ("dict", "both"):
            print("\n# ---- paste-ready: delete the inputs that are NOT part of the recipe, delete nodes you do not want to lock ----")
            print("columns = {")
            for cls in order:
                nodes = [x for x in inputs if rc.get(x) == cls]
                if not nodes:
                    continue
                print(f"    # --- {cls}")
                for x in nodes:
                    print(f"    {json.dumps(x, ensure_ascii=False)}: [{q(inputs[x])}],")
            print("}")
    return inputs


def ratio_candidates(M, tol: float | None = None, show: bool = True) -> dict:
    """Where row / column ratios could make sense, with the evidence to decide.

    ROW kinds (a node that supplies at least one other node)
      co-production  >= 2 of its outputs are DEDICATED products (their only input is this node) that continue
                     downstream, e.g. a crop and its residues: structural, locked by build_ratios(auto=...)
      allocation     >= 2 SHARED outputs (nodes that also take inputs from others): this split is what the
                     simulation is for, leave it free unless a share is technically fixed
      single         one output
    COLUMN: every process with >= 2 inputs, its input shares and, per unit produced, what each input contributes.
            Lock inputs that are COMPONENTS of one composition; leave SUBSTITUTES free.
    """
    M = _as_df(M)
    tol = _tols(M.to_numpy(dtype=float), tol, None)[0]
    A, n, out_idx, in_idx, n_in, n_out = _struct(M, tol)
    L = list(M.index)
    rows, cols = [], []
    for i in range(n):
        if n_out[i] == 0:
            continue
        outs = out_idx[i]
        ded = [j for j in outs if n_in[j] == 1 and n_out[j] >= 1]
        shared = [j for j in outs if n_in[j] > 1 and n_out[j] >= 1]
        sinks = [j for j in outs if n_out[j] == 0]
        kind = "co-production" if len(ded) >= 2 else "allocation" if len(shared) + len(sinks) >= 2 else "single"
        rows.append(dict(node=L[i], diag=A[i, i], n_outputs=len(outs), kind=kind,
                         dedicated=[L[j] for j in ded], shared=[L[j] for j in shared], sinks=[L[j] for j in sinks]))
    for j in range(n):
        if n_in[j] < 2:
            continue
        ins = in_idx[j]
        tot = float(np.abs(A[ins, j]).sum())
        pref = _common_prefix([L[k] for k in ins])
        hint = (f"inputs share the prefix '{pref}': possibly the components of one composition" if len(pref) >= 4 else "")
        cols.append(dict(node=L[j], diag=A[j, j], n_inputs=len(ins), inputs=[L[k] for k in ins],
                         shares=[round(abs(A[k, j]) / tot, 4) for k in ins], hint=hint))
    out = {"rows": pd.DataFrame(rows).set_index("node") if rows else pd.DataFrame(),
           "columns": pd.DataFrame(cols).set_index("node") if cols else pd.DataFrame()}
    if show:
        r = out["rows"]
        print(f"ROW candidates: {len(r)} node(s) supply others")
        for kind, expl in (("co-production", "structural: lock these (build_ratios(auto=('co-production',)))"),
                           ("allocation", "the split among users is what the simulation decides: free by default"),
                           ("single", "one output: nothing to lock")):
            sub = r[r.kind == kind]
            print(f"\n  {kind.upper()} [{len(sub)}] - {expl}")
            if kind == "co-production":
                for node, x in sub.iterrows():
                    print(f"    {node:<36} dedicated outputs: {', '.join(x.dedicated)}")
            elif kind == "allocation":
                for node, x in sub.iterrows():
                    parts = []
                    if x.shared:
                        parts.append(f"shared: {', '.join(x.shared)}")
                    if x.sinks:
                        parts.append(f"final: {', '.join(x.sinks)}")
                    print(f"    {node:<36} " + " | ".join(parts))
        c = out["columns"]
        print(f"\nCOLUMN candidates: {len(c)} process(es) with >= 2 inputs (recipes)")
        for node, x in c.iterrows():
            top = ", ".join(f"{k} {s:.0%}" for k, s in sorted(zip(x.inputs, x.shares), key=lambda t: -t[1])[:4])
            print(f"    {node:<36} {x.n_inputs:>2} inputs: {top}" + (" ..." if x.n_inputs > 4 else ""))
            if x.hint:
                print(f"    {'':<36} -> {x.hint}")
    return out


def describe_row(M, node: str, tol: float | None = None) -> pd.DataFrame:
    """The row of a product: its production and how it is split among its users, with the role of each user."""
    M = _as_df(M)
    tol = _tols(M.to_numpy(dtype=float), tol, None)[0]
    if node not in M.index:
        raise KeyError(f"Unknown node '{node}'. Did you mean: {_suggest(node, M.index) or 'no close match'}?")
    A, n, out_idx, in_idx, n_in, n_out = _struct(M, tol)
    i = M.index.get_loc(node)
    rows = [dict(column=node, role="diagonal (production)", amount=A[i, i], share_of_production=1.0, inputs_of_that_column=int(n_in[i]))]
    for j in out_idx[i]:
        role = ("dedicated product" if n_in[j] == 1 and n_out[j] >= 1 else "final use (sink)" if n_out[j] == 0
                else "shared (also fed by others)")
        rows.append(dict(column=M.columns[j], role=role, amount=-A[i, j], share_of_production=-A[i, j] / A[i, i] if A[i, i] else np.nan,
                         inputs_of_that_column=int(n_in[j])))
    t = pd.DataFrame(rows).set_index("column")
    print(f"[{i}] {node}   row sum {A[i].sum():,.2f}")
    print(t.to_string(float_format=lambda v: f"{v:,.4f}" if abs(v) < 10 else f"{v:,.2f}"))
    print("  Locking columns in row_ratios keeps these amounts in the SAME PROPORTION to each other.")
    return t


def describe_column(M, node: str, tol: float | None = None) -> pd.DataFrame:
    """The recipe of a process: what it consumes, per unit produced."""
    M = _as_df(M)
    tol = _tols(M.to_numpy(dtype=float), tol, None)[0]
    if node not in M.index:
        raise KeyError(f"Unknown node '{node}'. Did you mean: {_suggest(node, M.index) or 'no close match'}?")
    A, n, out_idx, in_idx, n_in, n_out = _struct(M, tol)
    j = M.index.get_loc(node)
    prod = A[j, j]
    rows = [dict(input=node, role="diagonal (production)", amount=prod, per_unit_produced=1.0, share_of_inputs=np.nan)]
    tot = float(np.abs(A[in_idx[j], j]).sum())
    for k in in_idx[j]:
        rows.append(dict(input=M.index[k], role="input", amount=-A[k, j], per_unit_produced=-A[k, j] / prod if prod else np.nan,
                         share_of_inputs=abs(A[k, j]) / tot if tot else np.nan))
    t = pd.DataFrame(rows).set_index("input")
    print(f"[{j}] {node}   column sum {A[:, j].sum():,.2f}")
    print(t.to_string(float_format=lambda v: f"{v:,.4f}" if abs(v) < 10 else f"{v:,.2f}"))
    print("  Locking inputs in column_ratios keeps their proportions (a fixed recipe); inputs left out can substitute.")
    return t


def _resolve_members(M, st, node, spec, kind):
    A, n, out_idx, in_idx, n_in, n_out = st
    i = M.index.get_loc(node)
    if kind == "row":
        outs = list(out_idx[i])
        if isinstance(spec, str):
            if spec == "all":
                return [i] + outs
            if spec == "outputs":
                return outs
            if spec == "dedicated":
                return [j for j in outs if n_in[j] == 1 and n_out[j] >= 1]
            raise ValueError(f"row spec '{spec}' for '{node}': use a list of labels, 'all', 'outputs' or 'dedicated'")
        return labels_to_idx(M, spec)
    ins = list(in_idx[i])
    if isinstance(spec, str):
        if spec == "inputs":
            return ins
        if spec == "recipe":
            return [i] + ins
        raise ValueError(f"column spec '{spec}' for '{node}': use a list of labels, 'inputs' or 'recipe'")
    return labels_to_idx(M, spec)


def build_ratios(M, rows: dict | None = None, columns: dict | None = None, auto=("co-production",),
                 tol: float | None = None, verbose: bool = True):
    """Build row_ratios and column_ratios (int-keyed, the format solve_adjustable_model expects) from labels.

    rows     {node: members}  members = list of column labels, or 'all' (its own column + every output),
                              'outputs', or 'dedicated' (the dedicated products). Include the node's own label to tie
                              the split to its production (e.g. a waste share: [node, 'Waste']).
    columns  {node: members}  members = list of input labels, or 'inputs', or 'recipe' (its own production + inputs).
    auto     structural suggestions applied first: ('co-production',) locks the dedicated products of every node
             that has at least two (a crop and its residues). Use auto=() to decide everything yourself.
    Explicit entries override the automatic ones for the same node. Zero entries are dropped (the solver would skip
    them silently) and the first member is always a non-zero entry.
    """
    M = _as_df(M)
    tol = _tols(M.to_numpy(dtype=float), tol, None)[0]
    st = _struct(M, tol)
    A, n, out_idx, in_idx, n_in, n_out = st
    row_ratios, col_ratios, notes = {}, {}, []
    if "co-production" in (auto or ()):
        for i in range(n):
            ded = [j for j in out_idx[i] if n_in[j] == 1 and n_out[j] >= 1]
            if len(ded) >= 2:
                row_ratios[int(i)] = [int(j) for j in ded]

    def clean(i, members, kind, label):
        seen, out = set(), []
        for m in members:
            if m in seen:
                continue
            seen.add(m)
            val = A[i, m] if kind == "row" else A[m, i]
            if abs(val) <= tol:
                notes.append(f"{kind} ratio of '{label}': '{M.index[m] if kind == 'column' else M.columns[m]}' has a zero entry and was dropped")
                continue
            out.append(int(m))
        return out

    for node, spec in (rows or {}).items():
        if node not in M.index:
            raise KeyError(f"[rows] unknown node '{node}'. Did you mean: {_suggest(node, M.index) or 'no close match'}?")
        mem = clean(M.index.get_loc(node), _resolve_members(M, st, node, spec, "row"), "row", node)
        if len(mem) < 2:
            notes.append(f"row ratio of '{node}' has fewer than 2 usable entries: nothing to lock")
            row_ratios.pop(M.index.get_loc(node), None)
        else:
            row_ratios[int(M.index.get_loc(node))] = [int(x) for x in mem]
    for node, spec in (columns or {}).items():
        if node not in M.index:
            raise KeyError(f"[columns] unknown node '{node}'. Did you mean: {_suggest(node, M.index) or 'no close match'}?")
        mem = clean(M.index.get_loc(node), _resolve_members(M, st, node, spec, "column"), "column", node)
        if len(mem) < 2:
            notes.append(f"column ratio of '{node}' has fewer than 2 usable entries: nothing to lock")
            col_ratios.pop(M.index.get_loc(node), None)
        else:
            col_ratios[int(M.index.get_loc(node))] = [int(x) for x in mem]
    if verbose:
        print(f"build_ratios: {len(row_ratios)} row ratio(s), {len(col_ratios)} column ratio(s)")
        show_ratios(M, row_ratios, col_ratios)
        for x in notes:
            print(f"  NOTE: {x}")
    return row_ratios, col_ratios


def _ratio_pos(M, x, what):
    """Position of a node given as a label or as a position (unknown labels raise a KeyError with suggestions)."""
    if isinstance(x, str):
        if x in M.index:
            return int(M.index.get_loc(x))
        raise KeyError(f"[{what}] unknown node '{x}'. Did you mean: {_suggest(x, M.index) or 'no close match'}?")
    return int(x)


def _ratio_positions(M, ratios, what):
    """{node: [members]} written with labels, positions or a mix -> positions (the format of build_ratios)."""
    return {_ratio_pos(M, k, what): [_ratio_pos(M, m, what) for m in members] for k, members in (ratios or {}).items()}


def show_ratios(M, row_ratios: dict, column_ratios: dict, show: bool = True) -> pd.DataFrame:
    """The int-keyed ratio dictionaries as a readable table: members and their proportions relative to the first
    one (absolute values; the sign in the matrix only says whether the flow is an input or an output)."""
    M = _as_df(M)
    A = M.to_numpy(dtype=float)
    row_ratios, column_ratios = _ratio_positions(M, row_ratios, "row_ratios"), _ratio_positions(M, column_ratios, "column_ratios")
    rows = []
    for i, cols in row_ratios.items():
        if len(cols) < 1:
            continue
        ref = A[i, cols[0]]
        rows.append(dict(kind="row", node=M.index[i], members=[M.columns[c] for c in cols],
                         proportions=[round(abs(A[i, c] / ref), 4) if ref else np.nan for c in cols]))
    for j, rws in column_ratios.items():
        if len(rws) < 1:
            continue
        ref = A[rws[0], j]
        rows.append(dict(kind="column", node=M.index[j], members=[M.index[r] for r in rws],
                         proportions=[round(abs(A[r, j] / ref), 4) if ref else np.nan for r in rws]))
    t = pd.DataFrame(rows)
    if show and len(t):
        for r in t.itertuples():
            print(f"  {r.kind:<6} {r.node}: " + ", ".join(f"{m} ({p:g})" for m, p in zip(r.members, r.proportions)))
    return t


def check_ratios(M, row_ratios: dict, column_ratios: dict, row_class: dict | None = None,
                 fix_primary_diagonals: bool = True, target_rows=None, tol: float | None = None,
                 show: bool = True) -> pd.DataFrame:
    """Will the solver do what you think with these ratios?

    WARN  silently ignored, or it makes cells rigid
    INFO  worth knowing
    Rigidity: cells tied by a ratio scale together; if one of them is fixed (a primary diagonal while
    fix_primary_diagonals=True) all of them are fixed. target_rows (labels or positions) that end up with only
    fixed cells cannot change: the demand can then only be 'met' through the slack.
    """
    M = _as_df(M)
    tol = _tols(M.to_numpy(dtype=float), tol, None)[0]
    A = M.to_numpy(dtype=float)
    n = len(A)
    row_ratios, column_ratios = _ratio_positions(M, row_ratios, "row_ratios"), _ratio_positions(M, column_ratios, "column_ratios")
    issues = []

    def add(level, who, msg):
        issues.append((level, who, msg))

    groups = []   # each a list of cells (i, j)
    for i, cols in row_ratios.items():
        who = f"row ratio '{M.index[i]}'" if 0 <= i < n else f"row ratio {i}"
        if not (0 <= i < n) or any(not (0 <= c < n) for c in cols):
            add("WARN", who, "index outside the matrix")
            continue
        if len(cols) < 2:
            continue
        if abs(A[i, cols[0]]) <= tol:
            add("WARN", who, f"the first member ('{M.columns[cols[0]]}') has a zero entry: the solver SKIPS the whole constraint")
            continue
        usable = [c for c in cols if abs(A[i, c]) > tol]
        for c in set(cols) - set(usable):
            add("WARN", who, f"'{M.columns[c]}' has a zero entry: silently ignored")
        if len(set(cols)) != len(cols):
            add("INFO", who, "duplicated members")
        if len(usable) >= 2:
            groups.append([(i, c) for c in usable])
    for j, rws in column_ratios.items():
        who = f"column ratio '{M.index[j]}'" if 0 <= j < n else f"column ratio {j}"
        if not (0 <= j < n) or any(not (0 <= r < n) for r in rws):
            add("WARN", who, "index outside the matrix")
            continue
        if len(rws) < 2:
            continue
        if abs(A[rws[0], j]) <= tol:
            add("WARN", who, f"the first member ('{M.index[rws[0]]}') has a zero entry: the solver SKIPS the whole constraint")
            continue
        usable = [r for r in rws if abs(A[r, j]) > tol]
        for r in set(rws) - set(usable):
            add("WARN", who, f"'{M.index[r]}' has a zero entry: silently ignored")
        if len(usable) >= 2:
            groups.append([(r, j) for r in usable])

    # rigidity: union cells that share a group, then see which groups contain a fixed cell
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for g in groups:
        for c in g[1:]:
            parent[find(c)] = find(g[0])
    rc = {}
    if row_class:
        for k, v in row_class.items():
            rc[M.index.get_loc(k) if isinstance(k, str) else int(k)] = v
    fixed = set()
    if fix_primary_diagonals:
        fixed = {(i, i) for i, c in rc.items() if c == "primary" and abs(A[i, i]) > tol}
    rigid_roots = {find(c) for c in fixed if c in parent}
    rigid_cells = {c for c in parent if find(c) in rigid_roots}
    if fix_primary_diagonals and rigid_cells:
        by_node = {}
        for (i, j) in rigid_cells:
            if i != j:
                by_node.setdefault(M.index[i], []).append(M.columns[j])
        for node in sorted({M.index[i] for (i, _) in rigid_cells if (i, i) in fixed}):
            add("WARN", f"ratio with primary diagonal '{node}'",
                f"this ratio includes the production of a primary node, which is fixed (fix_primary_diagonals=True): "
                f"every cell tied to it is fixed too ({', '.join(by_node.get(node, [])) or 'none besides the diagonal'})")
    tr = []
    for t in (target_rows or []):
        tr.append(M.index.get_loc(t) if isinstance(t, str) else int(t))
    for i in tr:
        cells = [(i, j) for j in range(n) if abs(A[i, j]) > tol]
        free = [c for c in cells if c not in rigid_cells and c not in fixed]
        if cells and not free:
            add("WARN", f"target '{M.index[i]}'", "every non-zero cell of this row is rigid (tied to a fixed primary production): "
                                                   "its demand cannot change; the model can only use the slack")
    cnt = {}
    for g in groups:
        for c in g:
            cnt[c] = cnt.get(c, 0) + 1
    shared = [c for c, k in cnt.items() if k > 1]
    if shared:
        add("INFO", "ratios", f"{len(shared)} cell(s) belong to more than one ratio (row and column): the groups are coupled")
    out = pd.DataFrame(issues, columns=["level", "who", "message"])
    if show:
        if out.empty:
            print("check_ratios: no issues found.")
        for lvl in ("WARN", "INFO"):
            sub = out[out.level == lvl]
            if len(sub):
                print(f"\n{lvl} ({len(sub)})")
                for r in sub.itertuples():
                    print(f"  - {r.who}: {r.message}")
    return out
