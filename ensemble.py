"""
Running several scenarios across several data variants and modelling choices, and summarising what changes.

Three sources of variation:

* data variants      how the raw data is turned into a matrix: the allocation of the disaggregation hubs
                     (disaggregate(allocation=...)) and of the Feed & food products split (build_matrix(allocation=...)).
                     build_matrix_variants() builds one matrix per combination, from the inputs saved by notebooks
                     1 and 2 (save_inputs).
* modelling factors  any number of named factors, each with named options; an option is a set of solver
                     settings overriding the base ones (row_class, row_ratios, special_rows, exclude_deficit_rows,
                     distribution, prefer ...). Every combination of options is run. An option can also change
                     only part of a setting: <setting>_update merges a dict into it (row_class_update,
                     row_ratios_update, column_ratios_update), <setting>_add appends to a list (special_rows_add,
                     exclude_deficit_rows_add, exclude_surplus_rows_add, prefer_add).
* scenarios          named targets, e.g. {"Bioenergy +65%": {"Bioenergy": "+65%"}}.

run_ensemble() solves every combination (optionally with optimal_ranges) and returns an Ensemble: one long table
of results, plus summary() (min / median / max of each result across the runs) and factor_effects() (how much
each source of variation moves each result, the others held fixed).
"""
import itertools
import contextlib
import io
import itertools
import json
import logging
import time

import numpy as np
import pandas as pd

import competition as C
from disaggregation import disaggregate
from matrix_assembling import build_matrix, default_relabel_rules
from node_labels import expand_labels


# ---------------------------------------------------------------------------------------------------------------------
# Saving and loading the inputs of notebooks 1 and 2
# ---------------------------------------------------------------------------------------------------------------------
def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, pd.DataFrame):
        return {"__dataframe__": x.to_dict(orient="records")}
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    return x


def _from_json(x):
    if isinstance(x, dict):
        if set(x) == {"__dataframe__"}:
            return pd.DataFrame(x["__dataframe__"])
        return {k: _from_json(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_from_json(v) for v in x]
    return x


def save_inputs(path, **inputs):
    """Save the inputs of a notebook (dicts, lists, numbers, strings, DataFrames) to a JSON file, e.g.
    save_inputs("disaggregation_inputs.json", file_path=file_path, agriculture_filters=..., ...)."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(_jsonable(inputs), f, indent=1, ensure_ascii=False)
    print(f"saved: {path} ({', '.join(inputs)})")


def load_inputs(path):
    """The inputs saved with save_inputs, as a dict."""
    with open(path, encoding="utf-8") as f:
        return _from_json(json.load(f))


# ---------------------------------------------------------------------------------------------------------------------
# Data variants: one matrix per (disaggregation allocation, Feed & food products split)
# ---------------------------------------------------------------------------------------------------------------------
def build_matrix_variants(disaggregation_inputs, matrix_inputs, disaggregation_variants=None, split_variants=None,
                          show=True):
    """
    One matrix per combination of a disaggregation allocation and a Feed & food products split.

    disaggregation_inputs  a dict with the raw data ("raw": DataFrame, or "file_path"), the three filter dicts
                           ("agriculture_filters", "fisheries_filters", "forestry_filters") and the four rule dicts
                           ("params": agriculture_validity_rules, agriculture_import_rules, fisheries_validity_rules,
                           forestry_validity_rules); or the dict saved by notebook 1.
    matrix_inputs          a dict with allowed_links, waste_subcategories, nutrient_aggregations, aggregate_waste,
                           matrix_settings, relabel_rules; or the dict saved by notebook 2.
    disaggregation_variants {name: allocation} for disaggregate(allocation=...); default {"proportional": None}.
    split_variants         {name: allocation} for build_matrix(allocation=...); default {"proportional": None}.

    Returns {(disaggregation name, split name): matrix}. Each disaggregation is run once and reused for its splits.
    """
    di, mi = disaggregation_inputs, matrix_inputs
    disaggregation_variants = disaggregation_variants or {"proportional": None}
    split_variants = split_variants or {"proportional": None}
    raw = di["raw"] if isinstance(di.get("raw"), pd.DataFrame) else pd.read_csv(di["file_path"])
    params = di["params"]
    relabel = mi.get("relabel_rules")
    relabel = default_relabel_rules() if relabel is None else relabel
    out = {}
    t0 = time.time()
    for dname, alloc in disaggregation_variants.items():
        with contextlib.redirect_stdout(io.StringIO()):
            d = disaggregate(raw, di["agriculture_filters"], di["fisheries_filters"], di["forestry_filters"],
                             agriculture_validity_rules=params.get("agriculture_validity_rules", params.get("target_mappings")),
                             agriculture_import_rules=params.get("agriculture_import_rules", params.get("import_mappings")),
                             fisheries_validity_rules=params["fisheries_validity_rules"],
                             forestry_validity_rules=params["forestry_validity_rules"], allocation=alloc)
        for sname, split in split_variants.items():
            with contextlib.redirect_stdout(io.StringIO()):
                out[(dname, sname)] = build_matrix(
                    d, mi["allowed_links"], mi["waste_subcategories"], mi["nutrient_aggregations"],
                    aggregate_waste=mi.get("aggregate_waste", False), relabel_rules=relabel,
                    settings=mi.get("matrix_settings"), allocation=split, verbose=False)
    if show:
        print(f"build_matrix_variants: {len(out)} matrices ({len(disaggregation_variants)} disaggregation x "
              f"{len(split_variants)} split) in {time.time() - t0:.1f}s")
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Running the ensemble
# ---------------------------------------------------------------------------------------------------------------------
class Ensemble:
    """The results of run_ensemble: .runs (one line per run) and .results (one line per run and result).
    .factors lists the columns that identify a run (data variants first, then the modelling factors)."""

    def __init__(self, runs, results, factors):
        self.runs, self.results, self.factors = runs, results, list(factors)

    def __repr__(self):
        n_ok = int((self.runs["status"] == "Optimal").sum())
        return (f"Ensemble: {len(self.runs)} runs ({n_ok} optimal) over {self.runs['scenario'].nunique()} "
                f"scenario(s); factors: {self.factors}. Use .summary(), .factor_effects(), .table(label), .status()")

    def _run_label(self, df):
        return df[self.factors].astype(str).agg(" | ".join, axis=1)

    def status(self):
        """The solver status of every run (rows: the factor options, columns: the scenarios)."""
        r = self.runs.assign(run=self._run_label(self.runs))
        return r.pivot_table(index="run", columns="scenario", values="status", aggfunc="first")

    def table(self, label, scenario=None):
        """One result across all runs."""
        t = self.results[self.results["label"] == label]
        if scenario is not None:
            t = t[t["scenario"] == scenario]
        cols = ["scenario"] + self.factors + [c for c in ["original", "value", "change", "min", "max", "determined"]
                                              if c in t.columns]
        return t[cols].dropna(axis=1, how="all").reset_index(drop=True)

    def summary(self, kind=None, changed_only=True):
        """Per scenario and result: the lowest, median and highest value across the optimal runs, and the spread.
        With ranges, also the lowest min and highest max (what is possible at all) and whether the result was
        determined in every run."""
        t = self.results if kind is None else self.results[self.results["kind"] == kind]
        agg = dict(n_runs=("value", "size"), lowest=("change", "min"), median=("change", "median"),
                   highest=("change", "max"))
        if "min" in t.columns:
            agg.update(possible_min=("min", "min"), possible_max=("max", "max"), always_determined=("determined", "all"))
        s = t.groupby(["scenario", "kind", "label"], sort=False).agg(**agg)
        s.insert(4, "spread", s["highest"] - s["lowest"])
        if changed_only:
            keep = (s["lowest"].abs() > 0.05) | (s["highest"].abs() > 0.05) | (s["spread"] > 0.05)
            s = s[keep]
        return s

    def factor_effects(self, kind=None, threshold=0.05):
        """How much each source of variation moves each result: for every factor, the largest spread of the CHANGE
        (Delta for row sums, value - original for flows) across that factor's options while all the other factors
        are held fixed. 0 = the factor does not matter for that result. Factors with a single option are left out."""
        t = self.results if kind is None else self.results[self.results["kind"] == kind]
        factors = [f for f in self.factors if t[f].nunique() > 1]
        out = {}
        for f in factors:
            others = ["scenario"] + [g for g in self.factors if g != f]
            sp = t.groupby(others + ["kind", "label"])["change"].agg(lambda s: s.max() - s.min())
            out[f] = sp.groupby(["scenario", "kind", "label"]).max()
        if not out:
            return pd.DataFrame()
        e = pd.DataFrame(out)
        e = e[(e > threshold).any(axis=1)]
        return e.round(2)


def make_runs(factors):
    """{factor: {option: overrides}} -> [({factor: option}, merged overrides)] for every combination."""
    if not factors:
        return [({}, {})]
    names = list(factors)
    out = []
    for combo in itertools.product(*[list(factors[n].items()) for n in names]):
        levels = {n: opt for n, (opt, _) in zip(names, combo)}
        merged = {}
        for _, over in combo:
            for k, v in (over or {}).items():
                if k.endswith("_update") and k in merged:
                    merged[k] = {**merged[k], **v}
                elif k.endswith("_add") and k in merged:
                    merged[k] = list(merged[k]) + list(v)
                else:
                    merged[k] = v
        out.append((levels, merged))
    return out


def _apply(args, M):
    """Resolve functions of the matrix, then the _update / _add overrides."""
    args = {k: (v(M) if callable(v) else v) for k, v in args.items()}
    out = {k: v for k, v in args.items() if not (k.endswith("_update") or k.endswith("_add"))}
    for k, v in args.items():
        if k.endswith("_update"):
            target = k[:-len("_update")]
            out[target] = {**(out.get(target) or {}), **v}
        elif k.endswith("_add"):
            target = k[:-len("_add")]
            out[target] = list(out.get(target) or []) + list(v)
    return out


def run_ensemble(scenarios, matrices, base_args, factors=None, rows=None, flows=None, ranges=False, show=True,
                 variants=None):
    """
    Solve every scenario x matrix x modelling variant.

    scenarios  {name: targets}, e.g. {"Bioenergy +65%": {"Bioenergy": "+65%"}}, or {name: {"targets": {...},
               argument: value, ...}} when a scenario needs its own settings (e.g. its own row_ratios); these
               override base_args, and the modelling variants override both.
    matrices   {(disaggregation name, split name): matrix} from build_matrix_variants, or {name: matrix or csv path}.
    base_args  the arguments of solve_adjustable_model shared by every run (row_class, row_ratios, column_ratios,
               special_rows, weights, distribution, prefer, minimal_change ...), without M_csv_path and targets.
               A value may be a function of the matrix, e.g. row_class=lambda M: build_row_class(M, ...).
    factors    {factor name: {option name: {argument: value, ...}}}: the modelling factors. Every combination of
               options is run; each factor becomes a column of the results. An option overrides base_args and the
               scenario's settings; <setting>_update / <setting>_add change only part of a dict / list setting
               (e.g. row_class_update={"Some node": "intermediate"}, special_rows_add=["Some node"],
               row_ratios_update={"Bark": []}). Values may be functions of the matrix. Default: no factors.
    variants   (older form) {option name: overrides}: the same as factors={"variant": variants}.
    rows       which row sums to collect (labels / wildcards); default: every row whose sum changes in some run.
    flows      (origin, destination) pairs to collect as flows, e.g. [("*", "Biofuels")].
    ranges     True: also optimal_ranges for every run (min, max, determined). Slower (one LP pair per result).

    Returns an Ensemble.
    """
    if variants is not None:
        factors = {**(factors or {}), "variant": variants}
    combos = make_runs(factors)
    fnames = list(factors or {})
    norm = {}
    for k, M in matrices.items():
        key = k if isinstance(k, tuple) and len(k) == 2 else (str(k), "-")
        norm[key] = C._load_matrix(M) if not isinstance(M, pd.DataFrame) else M
    runs, res = [], []
    t0 = time.time()
    level = C.logger.level
    C.logger.setLevel(logging.ERROR)
    try:
        for (dname, sname), M in norm.items():
            labels = list(M.index)
            for levels, over in combos:
                for scen, spec in scenarios.items():
                    t1 = time.time()
                    if isinstance(spec, dict) and "targets" in spec:
                        targets = spec["targets"]
                        args = _apply({**base_args, **{k: v for k, v in spec.items() if k != "targets"}, **over}, M)
                    else:
                        targets = spec
                        args = _apply({**base_args, **over}, M)
                    with contextlib.redirect_stdout(io.StringIO()):
                        adj, r = C.solve_adjustable_model(M_csv_path=M, targets=targets,
                                                          diagnose_infeasibility=False, **args)
                    status = r.attrs.get("status")
                    rng = None
                    if ranges and adj is not None:
                        with contextlib.redirect_stdout(io.StringIO()):
                            rng = C.optimal_ranges(M, rows=rows, flows=flows, show=False, targets=targets, **args)
                    runs.append(dict(scenario=scen, disaggregation=dname, split=sname, **levels, status=status,
                                     parked_surplus=sum((r.attrs.get("parked_surplus") or {}).values()),
                                     seconds=round(time.time() - t1, 2)))
                    if adj is None:
                        continue
                    base = dict(scenario=scen, disaggregation=dname, split=sname, **levels)
                    start = len(res)
                    if rows is None:
                        sel = r.index[r["Delta"].abs() > 1e-6]
                    else:
                        sel = [labels[i] for p in rows for i in expand_labels(p, labels, "rows")]
                    for lab in sel:
                        res.append(dict(base, kind="row sum (change)", label=lab, value=float(r.loc[lab, "Delta"])))
                    for o, d in (flows or []):
                        for i in expand_labels(o, labels, "flows"):
                            for j in expand_labels(d, labels, "flows"):
                                if i != j and M.iat[i, j] < 0:
                                    res.append(dict(base, kind="flow", label=f"{labels[i]} -> {labels[j]}",
                                                    value=float(-adj.iat[i, j]), original=float(-M.iat[i, j])))
                    if rng is not None and len(rng):          # the ranges of this run's results
                        rr = rng.set_index(["kind", "label"])
                        for line in res[start:]:
                            key = (line["kind"], line["label"])
                            if key in rr.index:
                                line.update(min=float(rr.loc[key, "min"]), max=float(rr.loc[key, "max"]),
                                            determined=bool(rr.loc[key, "determined"]))
    finally:
        C.logger.setLevel(level)
    runs = pd.DataFrame(runs)
    results = pd.DataFrame(res)
    if len(results):
        # the change each run makes: row sums are already changes (Delta); flows: value - original. Comparing
        # changes keeps "a different starting matrix" apart from "a different response to the scenario".
        if "original" not in results.columns:
            results["original"] = np.nan
        results["change"] = np.where(results["kind"] == "flow", results["value"] - results["original"], results["value"])
    if rows is None and len(results):
        # every row whose sum changes in SOME run is reported in every optimal run (0 where it did not change)
        keys = results[results["kind"] != "flow"][["kind", "label"]].drop_duplicates()
        filled = []
        idcols = ["scenario", "disaggregation", "split"] + fnames
        for _, run in runs[runs["status"] == "Optimal"].iterrows():
            m = np.ones(len(results), bool)
            for c in idcols:
                m &= (results[c] == run[c]).values
            have = set(zip(results.loc[m, "kind"], results.loc[m, "label"]))
            for _, kl in keys.iterrows():
                if (kl["kind"], kl["label"]) not in have:
                    filled.append(dict(**{c: run[c] for c in idcols}, kind=kl["kind"], label=kl["label"],
                                       value=0.0, change=0.0))
        if filled:
            results = pd.concat([results, pd.DataFrame(filled)], ignore_index=True)
    ens = Ensemble(runs, results, ["disaggregation", "split"] + fnames)
    if show:
        n_ok = int((runs["status"] == "Optimal").sum())
        print(f"run_ensemble: {len(runs)} runs ({len(scenarios)} scenario(s) x {len(norm)} matrix(es) x "
              f"{len(combos)} combination(s) of {len(fnames)} factor(s)), {n_ok} optimal, {len(runs) - n_ok} not; "
              f"{time.time() - t0:.1f}s" + (" (with ranges)" if ranges else ""))
        bad = runs[runs["status"] != "Optimal"]
        if len(bad):
            lab = bad[["disaggregation", "split"] + fnames].astype(str).agg(" | ".join, axis=1)
            print("  not optimal:", "; ".join(f"{s} [{l}]: {st}" for s, l, st in zip(bad["scenario"], lab, bad["status"])))
        if (runs["parked_surplus"] > C.PARKED_TOL).any():
            print("  note: some runs park biomass as surplus (see .runs['parked_surplus'] and diagnose_special_rows)")
    return ens
