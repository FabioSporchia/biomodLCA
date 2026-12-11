"""
Small test cases whose solution is known analytically (derived by hand in the comment of each test).

They check the model against the mathematics, not one version of the code against another. Run them from the
library folder (the one with competition.py, disaggregation.py, ...):

    pytest tests/test_analytic.py -v

Cases 1-11: the matrix solver (solve_adjustable_model, optimal_ranges).
Cases 12-17: the disaggregation (disaggregate and its allocation methods).
Amounts are in kt; results are compared within TOL.
"""
import contextlib
import io
import logging
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import competition as C                       # noqa: E402
import disaggregation as D                    # noqa: E402

logging.getLogger("competition").setLevel(logging.CRITICAL)
TOL = 1e-6


# =====================================================================================================================
# Helpers
# =====================================================================================================================
def matrix(nodes, output, flows):
    """A matrix in the convention of the library: output (total output of each node) on the diagonal, flows from
    node i to node j as negative off-diagonal elements."""
    M = pd.DataFrame(0.0, index=nodes, columns=nodes)
    for n, v in output.items():
        M.loc[n, n] = v
    for (i, j), v in flows.items():
        M.loc[i, j] = -v
    return M


def solve(M, row_class, targets, **kw):
    """solve_adjustable_model quietly, with the settings of the examples unless overridden."""
    args = dict(row_ratios={}, column_ratios={}, special_rows=[], distribution="edge_proportionality",
                fix_primary_diagonals=True, diagnose_infeasibility=False)
    args.update(kw)
    with contextlib.redirect_stdout(io.StringIO()):
        return C.solve_adjustable_model(M, row_class, targets=targets, **args)


def delta(res, node):
    return float(res.loc[node, "Delta"])


# The base case of tests 1-4, 8-10: a primary node P (100 kt plus a tiny flow) supplies two final products A (60) and
# B (40) and a target T, which starts with a tiny flow so that it is linked to P.
def base_case():
    nodes = ["P", "A", "B", "T"]
    M = matrix(nodes, {"P": 100.001, "A": 60, "B": 40, "T": 0.001},
               {("P", "A"): 60, ("P", "B"): 40, ("P", "T"): 0.001})
    rc = {"P": "primary", "A": "output", "B": "output", "T": "output"}
    return M, rc


# =====================================================================================================================
# Matrix solver
# =====================================================================================================================
def test_01_edge_proportionality():
    """T +10. P is fixed, so A and B must lose 10 together; both lose the same share of their row sums:
    A = -10 * 60/100 = -6, B = -10 * 40/100 = -4."""
    M, rc = base_case()
    adj, res = solve(M, rc, {"T": "+10"})
    assert res.attrs["status"] == "Optimal"
    assert delta(res, "T") == pytest.approx(10, abs=TOL)
    assert delta(res, "A") == pytest.approx(-6, abs=TOL)
    assert delta(res, "B") == pytest.approx(-4, abs=TOL)


def test_02_protected_node():
    """As test 1 with B protected (exclude_deficit_rows): B cannot lose output, so A loses all 10."""
    M, rc = base_case()
    adj, res = solve(M, rc, {"T": "+10"}, exclude_deficit_rows=["B"])
    assert delta(res, "A") == pytest.approx(-10, abs=TOL)
    assert delta(res, "B") == pytest.approx(0, abs=TOL)


def test_03_special_row_leaves_the_split_open():
    """As test 1 with B special: only A remains tied, so nothing fixes how the 10 are split between A and B (their
    deficits cost nothing). The total is determined (-10); the split is open: B can lose anything in [0, 10], and
    optimal_ranges must report it as not determined. (optimal_ranges keeps the optimal cost within 0.001 cost units,
    which here allows 0.001 kt of surplus: the range is checked within 0.002.)"""
    M, rc = base_case()
    adj, res = solve(M, rc, {"T": "+10"}, special_rows=["B"])
    assert delta(res, "A") + delta(res, "B") == pytest.approx(-10, abs=TOL)
    with contextlib.redirect_stdout(io.StringIO()):
        rng = C.optimal_ranges(M, rc, rows=["B"], show=False, targets={"T": "+10"}, row_ratios={},
                               column_ratios={}, special_rows=["B"], distribution="edge_proportionality")
    b = rng.set_index("label").loc["B"]
    assert not b["determined"]
    assert b["min"] == pytest.approx(-10, abs=2e-3)
    assert b["max"] == pytest.approx(0, abs=2e-3)


def test_04_infeasible_target():
    """T +101 needs 101.001 kt, but P supplies only 100.001 in total (and is fixed): infeasible."""
    M, rc = base_case()
    adj, res = solve(M, rc, {"T": "+101"})
    assert adj is None
    assert res.attrs["status"] == "Infeasible"


def test_05_row_ratio_co_production():
    """P (100) sends 40 to C1, 20 to C2 and 40 to X; its row ratio fixes C1:C2 = 2:1. C1 +10 needs 10 more from P,
    so C2 receives 5 more (the ratio), and X, the only other user of the fixed P, loses 15.
    C2 is special, so that its gain is not tied to X's cut."""
    nodes = ["P", "C1", "C2", "X"]
    M = matrix(nodes, {"P": 100, "C1": 40, "C2": 20, "X": 40}, {("P", "C1"): 40, ("P", "C2"): 20, ("P", "X"): 40})
    rc = {"P": "primary", "C1": "output", "C2": "output", "X": "output"}
    adj, res = solve(M, rc, {"C1": "+10"}, row_ratios={"P": ["C1", "C2"]}, special_rows=["C2"])
    assert delta(res, "C1") == pytest.approx(10, abs=TOL)
    assert delta(res, "C2") == pytest.approx(5, abs=TOL)
    assert delta(res, "X") == pytest.approx(-15, abs=TOL)
    assert -adj.loc["P", "C1"] == pytest.approx(2 * -adj.loc["P", "C2"], abs=TOL)


def test_06_column_ratio_recipe():
    """J takes 20 from S1 and 20 from S2; its column ratio fixes S1:S2 = 1:1. J +10 needs 10 more input, 5 from each
    source, so Y1 and Y2 (the other users of the fixed sources) lose 5 each. Y1 and Y2 are special, so that the
    recipe, not the common share, decides their cuts (Y1 loses 6.25%, Y2 12.5%)."""
    nodes = ["S1", "S2", "J", "Y1", "Y2"]
    M = matrix(nodes, {"S1": 100, "S2": 60, "J": 40, "Y1": 80, "Y2": 40},
               {("S1", "J"): 20, ("S1", "Y1"): 80, ("S2", "J"): 20, ("S2", "Y2"): 40})
    rc = {"S1": "primary", "S2": "primary", "J": "output", "Y1": "output", "Y2": "output"}
    adj, res = solve(M, rc, {"J": "+10"}, column_ratios={"J": ["S1", "S2"]}, special_rows=["Y1", "Y2"])
    assert -adj.loc["S1", "J"] == pytest.approx(25, abs=TOL)
    assert -adj.loc["S2", "J"] == pytest.approx(25, abs=TOL)
    assert delta(res, "Y1") == pytest.approx(-5, abs=TOL)
    assert delta(res, "Y2") == pytest.approx(-5, abs=TOL)


def test_07_primary_supply_fixed_or_free():
    """Chain P (50) -> I -> F; F +10.
    (a) fixed primary supply (default): P cannot give more and has nothing else to give: infeasible.
    (b) fix_primary_diagonals=False: P's column gets a floor (supply >= 50) instead of the equality, so P supplies
        10 more: P, I and F all carry 60, and nothing else changes."""
    nodes = ["P", "I", "F"]
    M = matrix(nodes, {"P": 50, "I": 50, "F": 50}, {("P", "I"): 50, ("I", "F"): 50})
    rc = {"P": "primary", "I": "intermediate", "F": "output"}
    adj, res = solve(M, rc, {"F": "+10"})
    assert res.attrs["status"] == "Infeasible"

    adj, res = solve(M, rc, {"F": "+10"}, fix_primary_diagonals=False)
    assert res.attrs["status"] == "Optimal"
    assert adj.loc["P", "P"] == pytest.approx(60, abs=TOL)
    assert -adj.loc["P", "I"] == pytest.approx(60, abs=TOL)
    assert -adj.loc["I", "F"] == pytest.approx(60, abs=TOL)
    assert delta(res, "F") == pytest.approx(10, abs=TOL)


def test_07b_free_supply_is_a_tie_with_cuts():
    """As test 1 (P = 100.001 feeds A 60, B 40 and T), T +10, with free primary supply. The 10 kt can come from more
    supply at P or from cuts of A and B (shared 60:40), and both cost nothing (extra supply has no cost, final
    products have deficit weight 0): a tie. If P supplies s more, A loses 0.6 (10 - s), so A's change can be
    anything in [-6, 0]; optimal_ranges must report it as not determined, and P's supply can never fall."""
    M, rc = base_case()
    adj, res = solve(M, rc, {"T": "+10"}, fix_primary_diagonals=False)
    assert res.attrs["status"] == "Optimal"
    assert adj.loc["P", "P"] >= M.loc["P", "P"] - TOL                            # supply cannot shrink
    s = adj.loc["P", "P"] - M.loc["P", "P"]                                        # what the solver chose
    assert delta(res, "A") == pytest.approx(-0.6 * (10 - s), abs=TOL)
    with contextlib.redirect_stdout(io.StringIO()):
        rng = C.optimal_ranges(M, rc, rows=["A"], show=False, targets={"T": "+10"}, row_ratios={},
                               column_ratios={}, fix_primary_diagonals=False, distribution="edge_proportionality")
    a = rng.set_index("label").loc["A"]
    assert not a["determined"]
    assert a["min"] == pytest.approx(-6, abs=2e-3)
    assert a["max"] == pytest.approx(0, abs=2e-3)


def test_08_negative_baseline_left_out_of_the_sharing():
    """As test 1, plus a final product N with a row sum of -1e-6 (a rounding residue): it receives 5 from P and
    passes 5.000001 on to Z. N is left out of the common share; the cut of 10 is shared by A, B and Z in proportion
    to their row sums (60 : 40 : 5.000001). Before the fix, N was tied and the scenario infeasible."""
    nodes = ["P", "A", "B", "T", "N", "Z"]
    z = 5 + 1e-6
    M = matrix(nodes, {"P": 105.001, "A": 60, "B": 40, "T": 0.001, "N": 5, "Z": z},
               {("P", "A"): 60, ("P", "B"): 40, ("P", "T"): 0.001, ("P", "N"): 5, ("N", "Z"): z})
    assert M.loc["N"].sum() == pytest.approx(-1e-6, abs=1e-12)          # the negative residue
    assert np.allclose(M.sum(axis=0).drop("P"), 0)                     # every other column balances
    rc = {"P": "primary", "A": "output", "B": "output", "T": "output", "N": "output", "Z": "output"}
    adj, res = solve(M, rc, {"T": "+10"})
    assert res.attrs["status"] == "Optimal"
    total = 60 + 40 + z
    assert delta(res, "A") == pytest.approx(-10 * 60 / total, abs=TOL)
    assert delta(res, "B") == pytest.approx(-10 * 40 / total, abs=TOL)
    assert delta(res, "Z") == pytest.approx(-10 * z / total, abs=TOL)


def test_09_decrease_absorbed_or_slack():
    """F is the only outlet of P (50, fixed). F asked to go from 50 to 40:
    (a) by default the decrease IS delivered: P keeps its supply but sends only 40, and the other 10 stay with P as a
        surplus (unused supply, cost w^{S,P} per kt, far below the target slack);
    (b) with P excluded from surpluses nothing can absorb the 10: F stays at 50, the target is exceeded by 10 (the
        slack is one-sided) and reported in targets_not_met.
    (A target asking for a negative row sum is rejected outright, with an error.)"""
    M = matrix(["P", "F"], {"P": 50, "F": 50}, {("P", "F"): 50})
    rc = {"P": "primary", "F": "output"}
    adj, res = solve(M, rc, {"F": 40.0})
    assert float(adj.loc["F"].sum()) == pytest.approx(40, abs=TOL)
    assert float(res.loc["P", "Surplus"]) == pytest.approx(10, abs=TOL)
    assert len(res.attrs["targets_not_met"]) == 0

    adj, res = solve(M, rc, {"F": 40.0}, exclude_surplus_rows=["P"])
    assert res.attrs["status"] == "Optimal"
    assert float(adj.loc["F"].sum()) == pytest.approx(50, abs=TOL)
    tb = res.attrs["targets_not_met"]
    assert "F" in tb.index
    assert tb.loc["F", "missed_by"] == pytest.approx(10, abs=TOL)


@pytest.mark.parametrize("factor", [1000.0, 0.001])
def test_10a_unit_invariance(factor):
    """The matrix in t (x1000) or Mt (x0.001): the same results, in the new unit."""
    M, rc = base_case()
    adj, res = solve(M * factor, rc, {"T": f"+{10 * factor}"})
    assert delta(res, "A") / factor == pytest.approx(-6, abs=1e-5)
    assert delta(res, "B") / factor == pytest.approx(-4, abs=1e-5)


def test_10b_order_invariance():
    """The nodes in reverse order, with the classification keyed by label: the same results."""
    M, rc = base_case()
    rev = list(M.index[::-1])
    adj, res = solve(M.loc[rev, rev], rc, {"T": "+10"})
    assert delta(res, "A") == pytest.approx(-6, abs=TOL)
    assert delta(res, "B") == pytest.approx(-4, abs=TOL)


def test_11_preference_breaks_a_tie():
    """S1 and S2 (100 each) both send 90 to a pool D (which passes 180 on to X) and 10 to T. T +10: X, the only
    other final product, loses 10 (determined), but which source sends the extra 10 to T is open. With
    prefer max S1 -> T, S1 supplies all of T (30, minus the 1e-9 that S2 must keep sending); the results table is
    unchanged. (Each preference is kept within 0.001 + 1e-7 x its value, which the least-change step after it may
    use: checked within 0.002.)"""
    nodes = ["S1", "S2", "D", "X", "T"]
    M = matrix(nodes, {"S1": 100, "S2": 100, "D": 180, "X": 180, "T": 20},
               {("S1", "D"): 90, ("S1", "T"): 10, ("S2", "D"): 90, ("S2", "T"): 10, ("D", "X"): 180})
    rc = {"S1": "primary", "S2": "primary", "D": "intermediate", "X": "output", "T": "output"}
    adj, res = solve(M, rc, {"T": "+10"}, prefer=[("S1", "T", "max")])
    assert delta(res, "T") == pytest.approx(10, abs=TOL)
    assert delta(res, "X") == pytest.approx(-10, abs=TOL)
    assert -adj.loc["S1", "T"] == pytest.approx(30, abs=2e-3)
    assert res.attrs["preferences"][0]["status"] == "Optimal"


# =====================================================================================================================
# Disaggregation
# =====================================================================================================================
RAW_COLS = ['Sector', 'Level_Sankey (Id)', 'Unit (Id)', 'Year', 'Geopolitical Entity (Id)', 'Geopolitical Entity',
            'Level_Sankey', 'Lifecycle Step', 'Lifecycle Step (Id)', 'Source', 'Source (Id)', 'Target', 'Target (Id)',
            'Flow', 'Flow (Id)', 'Unit', 'Value (THOUSAND TONNES)']
FILTERS = {'Year': 2023, 'Geopolitical Entity (Id)': 'XX'}
# every synthetic dataset also has a minimal fisheries and forestry hub (disaggregate needs all three sectors)
OTHER_SECTORS = [('Fisheries', 'Capture fisheries', 'Fish & seafood', 'Biomass supply', 10.0),
                 ('Fisheries', 'Biomass supply', 'Fish & seafood', 'Aquatic-based food', 10.0),
                 ('Forestry', 'Domestic roundwood', 'Roundwood', 'Roundwood', 30.0),
                 ('Forestry', 'Roundwood', 'Sawnwood', 'Material industry', 30.0)]
FISH_RULES = {'Capture fisheries': ['Aquatic-based food']}


def raw_table(agri_rows):
    out = []
    for sector, src, flow, tgt, v in agri_rows + OTHER_SECTORS:
        out.append({'Sector': sector, 'Level_Sankey (Id)': 'L3', 'Unit (Id)': 'KT_DRY_NET', 'Year': 2023,
                    'Geopolitical Entity (Id)': 'XX', 'Geopolitical Entity': 'Test', 'Level_Sankey': 'L3',
                    'Lifecycle Step': 's', 'Lifecycle Step (Id)': 's', 'Source': src, 'Source (Id)': src,
                    'Target': tgt, 'Target (Id)': tgt, 'Flow': flow, 'Flow (Id)': flow, 'Unit': 'kt',
                    'Value (THOUSAND TONNES)': v})
    return pd.DataFrame(out, columns=RAW_COLS)


def agri(supply, demand):
    """Agriculture hub rows: crop productions into Biomass supply, and Biomass supply to its destinations."""
    rows = [('Agriculture', 'Crop production', crop, 'Biomass supply', v) for crop, v in supply.items()]
    rows += [('Agriculture', 'Biomass supply', 'Agriculture biomass', d, v) for d, v in demand.items()]
    return rows


def disagg(supply, demand, rules, allocation=None):
    df = raw_table(agri(supply, demand))
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        out = D.disaggregate(df, FILTERS, FILTERS, FILTERS, agriculture_validity_rules=rules, agriculture_import_rules={},
                             fisheries_validity_rules=FISH_RULES, forestry_validity_rules=None,
                             allocation=allocation)
    return D.allocation_table(out, 'Agriculture', 'value').fillna(0.0), buf.getvalue()


BOTH = ['Biofuels', 'Feed & food products']
CO, OI = 'Cereals Production', 'Oil crops Production'


def test_12_proportional_is_independence():
    """All links allowed, proportional method: y_ij = g_i * b_j / G. Supplies (40, 20), demands (15, 45), G = 60:
    Cereals 10 and 30, Oil crops 5 and 15."""
    y, _ = disagg({'Cereals': 40, 'Oil crops': 20}, {'Biofuels': 15, 'Feed & food products': 45},
                  {'all': {'sources': [CO, OI], 'targets': BOTH}})
    assert y.loc[CO, 'Biofuels'] == pytest.approx(10, abs=TOL)
    assert y.loc[CO, 'Feed & food products'] == pytest.approx(30, abs=TOL)
    assert y.loc[OI, 'Biofuels'] == pytest.approx(5, abs=TOL)
    assert y.loc[OI, 'Feed & food products'] == pytest.approx(15, abs=TOL)


def test_13_forbidden_link_makes_the_totals_decide():
    """Oil crops may only go to feed & food: with three links, the totals fix everything. Oil crops -> feed & food
    = 20; Cereals -> feed & food = 45 - 20 = 25; Cereals -> biofuels = 15."""
    y, _ = disagg({'Cereals': 40, 'Oil crops': 20}, {'Biofuels': 15, 'Feed & food products': 45},
                  {'cereals': {'sources': [CO], 'targets': BOTH},
                   'oil': {'sources': [OI], 'targets': ['Feed & food products']}})
    assert y.loc[OI, 'Feed & food products'] == pytest.approx(20, abs=TOL)
    assert y.loc[CO, 'Feed & food products'] == pytest.approx(25, abs=TOL)
    assert y.loc[CO, 'Biofuels'] == pytest.approx(15, abs=TOL)
    assert y.loc[OI, 'Biofuels'] == pytest.approx(0, abs=TOL)


def test_14_prior_keeps_its_cross_ratio():
    """The minimum-entropy fit keeps the cross-ratio of the prior: with weights Cereals (1, 1) and Oil crops (3, 1),
    y11 * y22 / (y12 * y21) = (1 * 1) / (1 * 3) = 1/3, while the totals are matched exactly."""
    prior = {'method': 'prior', 'prior': {CO: {'Biofuels': 1, 'Feed & food products': 1},
                                          OI: {'Biofuels': 3, 'Feed & food products': 1}}}
    y, _ = disagg({'Cereals': 40, 'Oil crops': 20}, {'Biofuels': 15, 'Feed & food products': 45},
                  {'all': {'sources': [CO, OI], 'targets': BOTH}}, allocation={'Agriculture': prior})
    cross = (y.loc[CO, 'Biofuels'] * y.loc[OI, 'Feed & food products']) / \
            (y.loc[CO, 'Feed & food products'] * y.loc[OI, 'Biofuels'])
    assert cross == pytest.approx(1 / 3, rel=1e-6)
    assert y.loc[CO].sum() == pytest.approx(40, abs=TOL)
    assert y['Biofuels'].sum() == pytest.approx(15, abs=TOL)


def test_15_reconciliation_scales_the_demands():
    """Supplies total 60, demands 60.06: the demands are scaled by 60 / 60.06, then split proportionally.
    Biofuels receives 15 * 60/60.06; the gap is reported in a NOTE."""
    y, out = disagg({'Cereals': 40, 'Oil crops': 20}, {'Biofuels': 15, 'Feed & food products': 45.06},
                    {'all': {'sources': [CO, OI], 'targets': BOTH}})
    f = 60 / 60.06
    assert y['Biofuels'].sum() == pytest.approx(15 * f, abs=TOL)
    assert y['Feed & food products'].sum() == pytest.approx(45.06 * f, abs=TOL)
    assert y.loc[CO].sum() == pytest.approx(40, abs=TOL)
    assert y.loc[CO, 'Biofuels'] == pytest.approx(40 * 15 * f / 60, abs=TOL)
    assert "NOTE" in out and "differ" in out


def test_16_fixed_flow():
    """Cereals -> biofuels fixed at 12: the other three flows follow from the totals.
    Cereals -> feed & food 28; Oil crops -> biofuels 3; Oil crops -> feed & food 17."""
    fixed = {'method': 'fixed', 'fixed': {CO: {'Biofuels': 12}}}
    y, _ = disagg({'Cereals': 40, 'Oil crops': 20}, {'Biofuels': 15, 'Feed & food products': 45},
                  {'all': {'sources': [CO, OI], 'targets': BOTH}}, allocation={'Agriculture': fixed})
    assert y.loc[CO, 'Biofuels'] == pytest.approx(12, abs=TOL)
    assert y.loc[CO, 'Feed & food products'] == pytest.approx(28, abs=TOL)
    assert y.loc[OI, 'Biofuels'] == pytest.approx(3, abs=TOL)
    assert y.loc[OI, 'Feed & food products'] == pytest.approx(17, abs=TOL)


def test_17_priority_keeps_later_destinations_fillable():
    """Supplies Cereals 60, Oil crops 40, Root crops 20; Biofuels needs 50 (all may supply it), feed & food 70 (only
    cereals and oil crops). Order: Biofuels first. In proportion to supply it would take (25, 16.67, 8.33), but then
    feed & food could get at most 58.33 < 70. So root crops must give all 20 to biofuels, and cereals and oil crops
    together only 30; the smallest relative deviation from (25, 16.67) is to cut cereals (cheaper per unit:
    1/25 < 1/16.67): cereals 13.33, oil crops 16.67. Feed & food then gets cereals 46.67 and oil crops 23.33."""
    RO = 'Root crops Production'
    rules = {'two': {'sources': [CO, OI], 'targets': BOTH},
             'root': {'sources': [RO], 'targets': ['Biofuels']}}
    y, _ = disagg({'Cereals': 60, 'Oil crops': 40, 'Root crops': 20}, {'Biofuels': 50, 'Feed & food products': 70},
                  rules, allocation={'Agriculture': {'method': 'priority', 'order': ['Biofuels']}})
    assert y.loc[RO, 'Biofuels'] == pytest.approx(20, abs=1e-4)
    assert y.loc[CO, 'Biofuels'] == pytest.approx(40 / 3, abs=1e-4)
    assert y.loc[OI, 'Biofuels'] == pytest.approx(50 / 3, abs=1e-4)
    assert y.loc[CO, 'Feed & food products'] == pytest.approx(140 / 3, abs=1e-4)
    assert y.loc[OI, 'Feed & food products'] == pytest.approx(70 / 3, abs=1e-4)


def test_18_former_argument_names_still_work():
    """target_mappings / import_mappings are the former names of agriculture_validity_rules /
    agriculture_import_rules: still accepted (with a note), with the same result; both at once is an error."""
    rules = {'all': {'sources': [CO, OI], 'targets': BOTH}}
    df = raw_table(agri({'Cereals': 40, 'Oil crops': 20}, {'Biofuels': 15, 'Feed & food products': 45}))
    with contextlib.redirect_stdout(io.StringIO()) as buf:
        old = D.disaggregate(df, FILTERS, FILTERS, FILTERS, target_mappings=rules, import_mappings={},
                             fisheries_validity_rules=FISH_RULES)
    assert "former name" in buf.getvalue()
    y_old = D.allocation_table(old, 'Agriculture', 'value').fillna(0.0)
    y_new, _ = disagg({'Cereals': 40, 'Oil crops': 20}, {'Biofuels': 15, 'Feed & food products': 45}, rules)
    assert np.allclose(y_old.values, y_new.values)
    with pytest.raises(TypeError):
        with contextlib.redirect_stdout(io.StringIO()):
            D.disaggregate(df, FILTERS, FILTERS, FILTERS, agriculture_validity_rules=rules, target_mappings=rules,
                           agriculture_import_rules={}, fisheries_validity_rules=FISH_RULES)
