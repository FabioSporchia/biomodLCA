# Reference and troubleshooting

The notebooks walk through the workflow step by step. This guide collects what they do not: the concepts behind the
model, how to read its results, what to do when something goes wrong, and the reference tables.

| For… | See notebook |
| :--- | :--- |
| extracting and disaggregating the data | `1-Raw_to_disaggregated` |
| building the matrix | `2-Disaggregated_to_matrix` |
| setting up and solving scenarios (examples: bioenergy, food first, aquatic food, a new product, ranges, preferences) | `3-Demand_competition_examples` |
| testing how robust a scenario is | `4-Scenario_ensemble` |

All amounts are in **kt of dry matter**.

---

## 1. Concepts

### Hubs and their disaggregation
In the raw data, each sector passes through a **hub** (*Biomass supply* in agriculture and fisheries, *Roundwood* in
forestry): a node that collects what its **origins** supply and passes it on to its **destinations**, without saying
who supplies whom. The disaggregation replaces each hub by direct flows that match the data's totals exactly, use
only the **allowed links** you define, and are allocated by an **allocation method** (proportional by default; see
notebook 1 for the others). The allowed links are the strongest assumption: the method only chooses within them.

### The matrix
The matrix **M** is square: rows and columns are the same **nodes** (products, industries, final uses, supply
entering the system). The diagonal is each node's total output; an off-diagonal element is the flow from the row node
to the column node, recorded negatively.

* **Row sum** = net output: what the node does not pass on.
* **Column sum** = the node's balance: zero when it only passes biomass on; the supply entering, for a primary node.

### How a scenario is resolved
`solve_adjustable_model` changes the net output of **target** nodes and finds how the rest of the system must adjust.
Only nodes connected to the targets can change. The priorities are built in like this:

| What | How it is enforced |
| :--- | :--- |
| meeting the demand | constraint: an increase that cannot be supplied makes the scenario infeasible |
| column balances, ratios, fixed primary supply, protected nodes | constraints |
| where the cut falls | the weights: final products (weight 0) before intermediates (100 in the notebooks); biomass left unused is heavily penalised |
| how final products share the cut | `edge_proportionality`: the same share of their original output |
| which route the biomass takes, when several are equally good | the tie-break: `minimal_change` or `prefer` (section 2) |

The main output is the **deficit** of each affected product: what it loses because of the new demand.

### Modelling choices that matter
* **Classification.** A node such as *Feed & bedding* is a choice: as an intermediate, it keeps its output and the
  cut falls on exports; as a final product, it shares the common cut. In the Bioenergy +65 % case this is the only
  choice that moves the results tables.
* **Ratios.** With the node itself among the members, the listed outputs are fixed **shares of its production**;
  without it, only the **split** among them is fixed. Releasing a ratio allows substitution (e.g. crops moving
  between feed, food and biofuels).
* **Special rows** are final products exempt from the common share: typically losses, waste treatments, exports
  and residues left in the field.
* **Protected nodes** (`exclude_deficit_rows`) cannot lose output at all (e.g. food under a food-first policy).
* **Flexible primary supply** (`fix_primary_diagonals=False`) lets primary supply grow without limit, never shrink.
  Extra supply has no cost, so it can tie with cuts: check with `optimal_ranges`.

---

## 2. Reading the results

`results` has one row per node: `Original row sum`, `Final row sum`, `Delta` (the net change: **the result to
read**), and `Deficit` / `Surplus` (the decrease and increase variables of the model).

Further information in `results.attrs`:

| Attribute | Content | When it matters |
| :--- | :--- | :--- |
| `status` | `Optimal`, `Infeasible`, … | always |
| `targets` | how each target specification was resolved | always |
| `targets_not_met` | targets that ended above their requested value | decreases that could not be delivered |
| `deficit_and_surplus` | rows with a deficit and a surplus at once | read their `Delta`, not `Deficit` |
| `parked_surplus` | biomass left as surplus on intermediate or primary nodes | the proportional rule is over-constrained (section 3) |
| `preferences` | what each preference achieved | with `prefer` |

### Equally optimal solutions
The cost only scores row sums, so often **several adjusted matrices are equally optimal**: the results table is
usually the same in all of them, but the route behind it (which crop feeds the extra bioenergy) is not.

* `optimal_ranges(...)` gives each result its lowest and highest possible value and whether it is **determined**
  (range below 0.05 kt). Report determined results freely; do not read an open one as a finding.
* When the route matters, choose it explicitly and state the choice as an assumption:
  `minimal_change=True` (the smallest change to the matrix) or `prefer=[("Cereals", "Biofuels", "max")]`
  (preferences, in order, then the smallest change). The results table stays the same.

### Ensembles
`factor_effects` shows how much each factor moves each result (0 = no effect). A large effect of a **modelling**
factor means the result follows from that choice: report it with the choice. A large effect of a **data** variant
means it depends on how the raw data is allocated: information the data does not contain. Every option should fix
the tie-break (`minimal_change` or `prefer`); otherwise the comparison measures the solver's arbitrary choices.

---

## 3. Troubleshooting

### Messages of the disaggregation and the matrix

| Message | Meaning | What to do |
| :--- | :--- | :--- |
| NOTE … total supply and total demand differ | rounding in the raw data; the demands were scaled | nothing (gaps of 10⁻⁵ kt are normal) |
| NOTE fisheries: the waste of each origin is split … | every origin gets the hub's overall waste mix | nothing; an assumption forced by the data |
| WARNING … no allowed destination for … | an origin with supply has no allowed link: its flow is dropped | add a link for it |
| WARNING … destination … has no allowed origin | a destination with demand cannot be supplied | add a link to it |
| `audit_disaggregation`: … do NOT receive / supply | a total does not match the data | check the rules and the warnings above |
| `stale_params` lists an entry | a rule points at a label the data does not have; it does nothing | fix the label (often a renaming in a new data release) |
| preflight: negative row sum for *Aquaculture* | the forced diagonal does not fit this year's data | set `forced_diagonals` to `[]` in the matrix settings |

### The scenario is infeasible
1. Is the demand beyond what the system can supply? Run `find_max_demands_for_targets`. Without protected nodes the
   maximum is a physical ceiling; protect what should not be cut to get a meaningful limit.
2. Are the outputs that should give way locked? With every crop locked to its uses (`original_row_ratios`), a
   bioenergy increase has nowhere to come from: release ratios (the food/feed unlocking of notebook 3).
3. Are too many nodes protected? Food first can leave no headroom (the case with the 2023 data).
4. Run `check_ratios`: a target whose elements are all rigid cannot change.
5. With Gurobi installed, infeasibility.ilp (in the current folder, or where diagnose_infeasibility points) lists the conflicting constraints. If that folder cannot be written, a warning says so. Without Gurobi, the steps above usually find the cause.

### A note says biomass is parked as surplus
The proportional rule asks for more cuts than needed, usually because a final product's cut is fixed by the ratios
and imposes its share on the others. `diagnose_special_rows(...)` lists the options; its `attrs["recommended"]`
is the product fixed by the ratios (the principled fix). The other options make a product absorb the mismatch, which
is a modelling choice. Example: the adipic-acid scenario in notebook 3.

### A row has a deficit and a surplus at once
It escaped the common cut: its net change is zero. Read its `Delta`. If that is not intended, release the ratio that
pins it or make it a special row.

### A target ended above its value
Only for decreases: nothing could absorb the reduction (by default, unused primary supply absorbs it first, at a
cost). See `targets_not_met`.

### Common mistakes in the settings
* `[]` removes a ratio. Write `[]`, not `"[]"`, and not `[],` (a trailing comma makes a tuple).
* Copy dictionaries with `copy.deepcopy`: `a = b` makes both names point to the same dictionary, so changing one
  changes the original.
* A node added to the matrix must also be added to `row_class`.
* A new node needs a (tiny) link to its feedstock: only non-zero elements can change.
* Use the same `aggregate_waste` in `matrix_preflight` and `build_matrix`.

---

## 4. Reference

### Parameters of `solve_adjustable_model`

| Parameter | Default | Meaning |
| :--- | :--- | :--- |
| `M_csv_path` | — | the matrix: CSV path or DataFrame |
| `row_class` | — | class of every node (labels or positions) |
| `targets` | `None` | `{node: "+x%" \| "+x" \| value}` |
| `target_rows`, `new_demands` | `None` | the older form of `targets` (positions and values) |
| `row_ratios`, `column_ratios` | `None` | fixed proportions (labels or positions) |
| `special_rows` | `None` | final products exempt from the common share (wildcards allowed) |
| `exclude_deficit_rows` | `None` | nodes that cannot lose output |
| `exclude_surplus_rows` | `None` | nodes that cannot gain output |
| `distribution` | `"edge_proportionality"` | `"none"`: no proportional sharing (`"row_sum"`, `"default"` still accepted) |
| `fix_primary_diagonals` | `True` | `False`: primary supply can grow without limit, never shrink |
| `allow_neg_primary`, `allow_neg_intermediate`, `allow_neg_output` | `False` | elements of that class may change sign; their row floor is dropped |
| `minimal_change` | `False` | second stage: the smallest change to the matrix |
| `prefer` | `None` | second stage: preferences, in order |
| `eps` | `1e-9` | smallest magnitude of an element that keeps its sign (kt) |
| `tol` | `1e-8` | feasibility tolerance of the solver |
| `diagnose_infeasibility` | `True` | infeasible scenarios: write the Gurobi report to `infeasibility.ilp` in the current folder (needs Gurobi); a file path writes it there; `False`: no report |
| `write_lp` | `None` | a file path: write the LP model there, for inspection; `None`: no file |

### Weights (only their ratios matter)

| Weight | Default | Notebooks |
| :--- | :--- | :--- |
| `deficit_weight_output`: deficits of final products | 0 | 0 |
| `deficit_weight_primary`: deficits of primary nodes | 1 | 1 |
| `deficit_weight_intermediate`: deficits of intermediate nodes | 1 | 100 |
| `surplus_weight_primary`: surpluses of primary nodes | 1 | 10 000 |
| `surplus_weight_intermediate_direct` | 1 | 1 |
| `surplus_weight_intermediate_indirect` | 1 | 1 |
| `surplus_weight_output`: surpluses of final products | 1 | 1 |
| `slack_weight`: target slack | 10⁶ | 10⁵ |
| `max_deficit_penalty`: largest deficit (minimax) | 0 (inactive) | 0 |

### Allocation methods (disaggregation and the feed/food split)

| Method | Settings | Use it when you know… |
| :--- | :--- | :--- |
| `proportional` (default) | — | nothing beyond the totals |
| `prior` | `prior` | the rough pattern (relative weights, any unit) |
| `coefficients` | `shares`, `max_deviation` | the use shares of some origins |
| `fixed` | `fixed`, optional `prior` | some flows exactly (kt) |
| `priority` | `order` | which destinations should be served first |
| `optimization` | `bounds`, optional `prior` | ranges for some shares, e.g. losses between 8 % and 15 % |

### Other tools

| Function | Purpose |
| :--- | :--- |
| `optimal_ranges` | lowest and highest value of each result among all optimal solutions |
| `find_max_demands_for_targets` | the largest demand a target can reach (doubling, then bisection) |
| `diagnose_special_rows` | which special rows avoid parked surplus |
| `run_ensemble`, `build_matrix_variants` | ensembles |
| `allocation_table` | shares of an allocation (disaggregation or feed/food split) |
| `audit_disaggregation`, `stale_params` | checks of the disaggregation and of the rules |
| `matrix_preflight` | checks before building the matrix |
| `check_row_class`, `check_ratios`, `suggest_special_rows` | checks of the scenario settings |
| `linked_rows` | the nodes a scenario can change |

### Tolerances

| Tolerance | Value |
| :--- | :--- |
| solver feasibility (`tol`) | 10⁻⁸ |
| smallest element magnitude (`eps`) | 10⁻⁹ kt |
| disaggregation fit | 10⁻¹⁴ × the hub's total flow |
| audit | 10⁻⁶ kt + 10⁻⁹ × the amount |
| "determined" in `optimal_ranges` | range below 0.05 kt |
| parked surplus reported | above 0.01 kt |

These values assume kt. With data in another unit, rescale them.
