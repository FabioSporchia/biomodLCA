# Changelog

All notable changes are listed here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project uses [semantic versioning](https://semver.org/).

Entries marked **breaking** require changes in code written for the previous version.

## [0.2.0] – Published

First packaged release. Compared with the previous version of the code and notebooks:

### Added

**Disaggregation**

* Allocation methods for the hubs, chosen per sector with `disaggregate(allocation=...)`: `proportional`
(default, as before), `prior`, `coefficients`, `fixed`, `priority` and `optimization` (new module `allocation`).
The same methods apply to the *Feed & food products* split in `build_matrix(allocation=...)`.
* `allocation_table`: the shares (or amounts) of an allocation, origin × destination.
* Reconciliation of the hub totals: where total supply and total demand differ by rounding in the raw data, the
demands are scaled to the supply total and the gap is reported.
* Optional rules table (`rules.csv`) and Excel grid (`rules_grid.xlsx`) for the allowed links, built from the
dictionaries on a first run; existing files are never overwritten unless asked.
* Checks on the raw data: identical rows stop the run; repeated links are listed; labels are stripped of stray
blanks.
* Warnings for every flow that cannot be placed (an origin without allowed destination, a destination without
allowed origin), whatever its size.
* `audit_disaggregation` also checks every origin, not only every destination.

**Matrix construction**

* `matrix_preflight(aggregate_waste=...)`: the dry build now uses the same choice as the real build.
* A check for flows between members of an aggregated group (they would be counted twice).

**Scenario model**

* `optimal_ranges`: the lowest and highest value of each result among all equally optimal solutions, and whether
it is determined.
* `prefer=`: preferences that choose among equally optimal solutions, in order.
* `minimal_change=True`: among equally optimal solutions, the one that changes the matrix least.
* `diagnose_special_rows`, and a note after each solve when biomass is parked as surplus on intermediate or
primary nodes.
* `targets` accepts relative (`"+65%"`) and absolute (`"+500"`) changes as well as values; targets that end
above the requested value are reported in `results.attrs["targets_not_met"]`.
* Solver statuses are reported as such (optimal, infeasible, not solved, undefined, unbounded).
* Warnings for rows with a deficit and a surplus at once.
* Checks on the matrix: square, labels unique, rows and columns in the same order, decimal commas.

**Data**

* A snippet of the JRC dataset, `data/JRC_biomass_flows_snippet.csv`: exactly the rows that the filters of
  notebook 1 extract (EU27, level L3; agriculture and fisheries 2023, forestry 2021), with the columns of the JRC
  export unchanged. The notebooks read it by default, so that the examples can be reproduced exactly whatever later
  releases of the dataset change. Provenance in `data/README.md`.

**Analysis and infrastructure**

* Module `ensemble`: `build_matrix_variants` and `run_ensemble`, to run scenarios across allocation variants and
any number of modelling factors, with summaries and factor effects.
* Module `node_labels`: one matching rule for labels everywhere (case- and blank-insensitive; wildcards).
* Module `lp_compat`: support for PuLP 2.9 to 4.x (CBC or HiGHS).
* Test suite with analytically solvable cases (`tests/test_analytic.py`).

### Changed

* **Breaking:** the agriculture rules of `disaggregate` are now called `agriculture_validity_rules` and
`agriculture_import_rules` (formerly `target_mappings`, `import_mappings`, still accepted with a note);
`to_legacy_params` returns these new keys.
* **Breaking:** `build_row_class` returns a classification keyed by label (formerly by position;
`by="position"` gives the old form). The solver and inspection tools accept both.
* The distribution `row_sum` is now called `edge_proportionality`, and `default` is now `none` (the old names are
still accepted); an unknown name raises an error.
* Column balance: every column keeps its original sum (formerly linked non-primary columns were forced to zero,
which made small rounding residues infeasible).
* Row floor: a linked row may not fall below `min(0, original row sum)` (formerly zero, which made rows with a
tiny negative rounding residue infeasible).
* With `fix_primary_diagonals=False`, the column of a linked primary node gets a floor (supply may grow, not
shrink); formerly the option had no effect on primary nodes without inputs.
* The common share of the cut ties only final products with a positive original row sum; zero or negative ones
are left free (formerly a negative rounding residue made the scenario infeasible).
* `exclude_deficit_rows` applies to primary and intermediate nodes as well.
* The disaggregation fits to a tolerance relative to the size of each hub.
* The Sankey level and unit of the extraction are read from the filter dictionaries (default `L3`,
`KT_DRY_NET`); the fisheries data is no longer summed over geopolitical entities.
* The bioenergy correction scales the rows into *Bioenergy* instead of overwriting each of them.
* `find_max_demands_for_targets` rewritten: the same settings as a normal solve, silent probes, doubling then
bisection with a relative precision, one summary line per target (`details=True` for a table).
* Logging: the library configures only its own logger (`logging.getLogger("competition")`), no longer the root
logger of the session.
* Gurobi is optional and imported only for the infeasibility report.
* Messages of `check_row_class` brought in line with the current model.
* solve_adjustable_model no longer writes problem.lp to the current folder on every solve (this failed in read-only folders with "Permission denied"); write_lp="<path>" writes it on request. The infeasibility report can be written to any path (diagnose_infeasibility="<path>"), its intermediate LP file goes to a temporary folder, and a folder that cannot be written gives a warning instead of an error.


### Fixed

* Fisheries flows were counted twice when the raw file contained several geopolitical entities.
* Infeasibility caused by rounding residues (fisheries hub, negative row sums, non-zero columns).
* Import rows lost their own ratio in the default ratios (notebooks).
* The run information stored by `disaggregate` broke later concatenations of its result.
* A stale `infeasibility.ilp` from an earlier run could remain after a later infeasible run.
* Notebook issues: unassigned classification, ratios aliased instead of copied, results depending on the
execution order.

### Deprecated

* `target_mappings`, `import_mappings` (use `agriculture_validity_rules`, `agriculture_import_rules`).
* The distribution names `row_sum` and `default` (use `edge_proportionality` and `none`).

### Known issues

* `disaggregate` fails with an unclear error when a sector has no data for the selected filters.
* Nodes are identified by label: two JRC nodes sharing a label within a sector (e.g. *Unreported uses*, F23 and
F25 in forestry) are merged.
* Repeated raw rows that differ only in their value are summed (they are listed in a warning).

