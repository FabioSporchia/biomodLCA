"""
Allocation methods shared by the disaggregation (the hubs of the raw data) and the matrix construction (the
artificial 'Feed & food products' node): how a node's flows are split between its origins and its destinations
when the data gives only the totals of each.
"""
import difflib

import numpy as np
import pandas as pd

from lp_compat import new_var, make_solver, solve as lp_solve   # PuLP 2.9 / 3.x / 4.x

# Fitting tolerance of the hub disaggregations, RELATIVE to the hub's total flow (agriculture ~650,000 kt,
# fisheries ~3,400 kt, forestry ~300,000 kt): 1e-14 of the total is a few 1e-9 kt for agriculture and a few
# 1e-11 kt for fisheries, close to what double precision allows.
RAS_REL_TOL = 1e-14


# =====================================================================================================================
# Allocation methods: how the flows of a hub are split between its origins and destinations
# =====================================================================================================================
# The raw data gives, for every hub, only what each origin supplies and what each destination receives. Which origin
# supplies which destination is estimated. Five ways to do it, chosen per sector with disaggregate(allocation=...):
#
#   'proportional'  (default) RAS from a neutral start: every origin is split in the same proportions over the
#                   destinations it shares with the others. Needs no extra data.
#   'prior'         RAS from your own start: relative weights per origin and destination (any unit; only the
#                   proportions inside each origin matter). The totals are matched exactly, the pattern of the prior is
#                   kept as far as the totals allow.
#   'coefficients'  per-origin use shares (e.g. from commodity balances: food, feed, processing, losses ...). Used as
#                   the start of the fit; the report shows how far the totals forced each share to move.
#   'fixed'         known flows in kt, frozen; the rest of the hub is fitted around them (from a 'prior' if given).
#   'priority'      destinations served one after the other in a given order: each takes from its allowed origins
#                   in proportion to what they still have, as far as that leaves the later destinations fillable;
#                   the destinations not in the order are fitted proportionally to what is left.
#   'optimization'  the allocation closest to a reference (a 'prior', or the proportional result) that matches the
#                   totals and respects bounds on the shares of each origin, e.g. losses between 8% and 15%.
#
# Labels. Origins: agriculture 'Cereals Production', 'Cereals residues', 'Grazing', 'Imports | Plant products' ...;
# fisheries 'Aquaculture', 'Imports | Fish & seafood' ...; forestry 'Domestic roundwood' .... Destinations: the
# hub's destinations ('Biofuels', 'Feed & food products', 'Unknown/Losses' ...; fisheries 'Waste' for all its
# streams; forestry 'Target|Flow', or 'Target' for all the flows of that target). A wrong label stops the run and
# lists the valid ones. After a run, allocation_table(result, sector) shows the shares that came out.

ALLOCATION_METHODS = ('proportional', 'prior', 'coefficients', 'fixed', 'priority', 'optimization')
_SPEC_KEYS = {'proportional': set(), 'prior': {'prior'}, 'coefficients': {'shares', 'max_deviation'},
              'fixed': {'fixed', 'prior'}, 'priority': {'order'}, 'optimization': {'bounds', 'prior'}}
_REQUIRED = {'prior': 'prior', 'coefficients': 'shares', 'fixed': 'fixed', 'priority': 'order'}


def check_spec(spec, where):
    """One allocation spec ({'method': ..., ...} or None), validated; `where` names it in the messages."""
    return _check(dict(spec or {}), where)


def _alloc_spec(allocation, sector):
    """The allocation spec of one sector, validated. allocation: None or {sector: {'method': ..., ...}}."""
    return _check(dict((allocation or {}).get(sector) or {}), f"allocation['{sector}']")


def _check(spec, where):
    method = spec.pop('method', 'proportional')
    if method not in ALLOCATION_METHODS:
        close = difflib.get_close_matches(str(method), ALLOCATION_METHODS, n=1)
        raise ValueError(f"{where}['method'] = '{method}' is not valid; choose one of "
                         f"{list(ALLOCATION_METHODS)}" + (f" (did you mean '{close[0]}'?)" if close else ""))
    unknown = set(spec) - _SPEC_KEYS[method]
    if unknown:
        raise ValueError(f"{where} with method '{method}' does not use {sorted(unknown)}; "
                         f"it accepts {sorted(_SPEC_KEYS[method]) or 'nothing else'}")
    if method in _REQUIRED and _REQUIRED[method] not in spec:
        raise ValueError(f"{where} with method '{method}' needs '{_REQUIRED[method]}'")
    spec['method'] = method
    return spec


def _ras_links(o_idx, d_idx, x, supply, demand, tol, max_iter=5000):
    """RAS on a list of links: destinations then origins, until the destinations match too."""
    x = x.astype(float).copy()
    no, nd = len(supply), len(demand)
    err = np.inf
    for _ in range(max_iter):
        cs = np.bincount(d_idx, weights=x, minlength=nd)
        f = np.divide(demand, cs, out=np.ones(nd), where=cs > 0)
        x *= f[d_idx]
        rs = np.bincount(o_idx, weights=x, minlength=no)
        f = np.divide(supply, rs, out=np.ones(no), where=rs > 0)
        x *= f[o_idx]
        err = np.abs(np.bincount(d_idx, weights=x, minlength=nd) - demand).max() if nd else 0.0
        if err < tol:
            return x, True, err
    return x, False, err


class _Links:
    """The allowed links of one hub, with label lookup for the allocation specs."""

    def __init__(self, what, origins, dests, o_idx, d_idx, supply, demand, seed, origin_hint=""):
        self.what, self.origins, self.dests = what, list(origins), list(dests)
        self.origin_hint = origin_hint
        self.o_idx, self.d_idx = np.asarray(o_idx, int), np.asarray(d_idx, int)
        self.supply, self.demand = np.asarray(supply, float), np.asarray(demand, float)
        self.seed = np.asarray(seed, float)
        self.pos = {(o, d): k for k, (o, d) in enumerate(zip(self.o_idx, self.d_idx))}
        self.tol = RAS_REL_TOL * max(float(self.supply.sum()), 1.0)

    def origin(self, label):
        if label not in self.origins:
            close = difflib.get_close_matches(str(label), self.origins, n=1)
            raise ValueError(f"{self.what}: '{label}' is not an origin here" +
                             (f" (did you mean '{close[0]}'?)" if close else "") + f". Origins: {self.origins}"
                             + (f". {self.origin_hint}" if self.origin_hint else ""))
        return self.origins.index(label)

    def dest(self, label):
        if label in self.dests:
            return [self.dests.index(label)]
        group = [j for j, d in enumerate(self.dests) if d.split('|')[0] == label]
        if group:
            return group
        close = difflib.get_close_matches(str(label), self.dests, n=1)
        raise ValueError(f"{self.what}: '{label}' is not a destination here" +
                         (f" (did you mean '{close[0]}'?)" if close else "") + f". Destinations: {self.dests}")

    def table(self, mapping, name, strict=False):
        """{origin: {destination: value}} -> list of (link index, value, origin, destination label). A link that
        the rules do not allow is an error if strict, otherwise reported and ignored."""
        out = []
        for o_lab, row in (mapping or {}).items():
            i = self.origin(o_lab)
            for d_lab, v in row.items():
                js = self.dest(d_lab)
                for j in js:
                    k = self.pos.get((i, j))
                    if k is None:
                        msg = f"{self.what}: {name} gives '{o_lab}' -> '{self.dests[j]}', which the rules do not allow"
                        if strict:
                            raise ValueError(msg)
                        print(f"WARNING {msg}; ignored.")
                        continue
                    out.append((k, v, i, self.dests[j], len(js)))
        return out

    def ras(self, x, supply=None, demand=None, mask=None, quiet=False):
        """RAS of the links in `mask` (all by default) to the given totals."""
        supply = self.supply if supply is None else supply
        demand = self.demand if demand is None else demand
        mask = np.ones(len(x), bool) if mask is None else mask
        y = np.zeros(len(x))
        if mask.any():
            y[mask], ok, err = _ras_links(self.o_idx[mask], self.d_idx[mask], x[mask], supply, demand, self.tol)
            if not ok and not quiet:
                print(f"WARNING {self.what}: the fit did not converge (max destination error {err:.3g} kt); the "
                      f"allocation spec may be incompatible with the totals or the rules.")
        return y


def _start_from_prior(L, prior, name='prior'):
    """Starting values: the prior where given (missing allowed links of a given origin get a negligible weight,
    so they can still be used if the totals require it); the neutral start elsewhere."""
    x = L.seed.copy()
    given = L.table(prior, name)
    rows = {}
    for k, v, i, _, _ in given:
        if v < 0:
            raise ValueError(f"{L.what}: {name} weights must be >= 0")
        rows.setdefault(i, {})[k] = float(v)
    for i, vals in rows.items():
        links = np.where(L.o_idx == i)[0]
        top = max(vals.values()) if vals else 1.0
        for k in links:
            x[k] = vals.get(k, 1e-9 * top)
        if all(v == 0 for v in vals.values()):
            raise ValueError(f"{L.what}: {name} for '{L.origins[i]}' is zero everywhere")
    return x, sorted(rows)


def _allocate(L, spec):
    """Values of the links of one hub for the chosen allocation method (the totals are already reconciled)."""
    m = spec['method']
    if m == 'prior':
        x0, rows = _start_from_prior(L, spec['prior'])
        x = L.ras(x0)
        print(f"NOTE {L.what}: allocation 'prior' ({len(rows)} origin(s) with a prior; the others start neutral).")
        return x

    if m == 'coefficients':
        x0 = L.seed.copy()
        given = L.table(spec['shares'], 'shares')
        rows = {}
        for k, v, i, _, n in given:
            rows.setdefault(i, {})[k] = float(v) / n
        target = {}
        for i, vals in rows.items():
            tot = sum(vals.values())
            if tot <= 0:
                raise ValueError(f"{L.what}: the shares of '{L.origins[i]}' sum to {tot}")
            if abs(tot - 1) > 1e-6:
                print(f"NOTE {L.what}: the shares of '{L.origins[i]}' sum to {tot:.4g}; they are rescaled to 1.")
            for k in np.where(L.o_idx == i)[0]:
                share = vals.get(k, 0.0) / tot
                target[k] = share
                x0[k] = L.supply[i] * share if share > 0 else 1e-9 * L.supply[i]
        x = L.ras(x0)
        # how far the totals forced the given shares to move
        dev = []
        for k, share in target.items():
            i = L.o_idx[k]
            got = x[k] / L.supply[i] if L.supply[i] > 0 else 0.0
            dev.append((L.origins[i], L.dests[L.d_idx[k]], share, got, got - share))
        dev = pd.DataFrame(dev, columns=['origin', 'destination', 'given share', 'fitted share', 'change'])
        lim = float(spec.get('max_deviation', 0.05))
        big = dev[dev['change'].abs() > lim]
        print(f"NOTE {L.what}: allocation 'coefficients' ({len(rows)} origin(s) with shares); largest change of a "
              f"share: {dev['change'].abs().max():.2%}" if len(dev) else f"NOTE {L.what}: no shares given.")
        if len(big):
            print(f"WARNING {L.what}: {len(big)} share(s) moved by more than {lim:.0%} to match the totals:\n"
                  + big.sort_values('change', key=abs, ascending=False).to_string(
                      index=False, float_format=lambda v: f"{v:.2%}"))
        return x

    if m == 'fixed':
        fixed = np.zeros(len(L.seed))
        is_fixed = np.zeros(len(L.seed), bool)
        for k, v, i, d, n in L.table(spec['fixed'], 'fixed', strict=True):
            if n > 1:
                raise ValueError(f"{L.what}: a fixed amount needs one destination; '{d.split('|')[0]}' has {n} "
                                 f"(give 'Target|Flow')")
            if v < 0:
                raise ValueError(f"{L.what}: fixed flows must be >= 0")
            fixed[k], is_fixed[k] = float(v), True
        rs = L.supply - np.bincount(L.o_idx, weights=fixed, minlength=len(L.supply))
        rd = L.demand - np.bincount(L.d_idx, weights=fixed, minlength=len(L.demand))
        over_o = [(L.origins[i], -rs[i]) for i in range(len(rs)) if rs[i] < -L.tol]
        over_d = [(L.dests[j], -rd[j]) for j in range(len(rd)) if rd[j] < -L.tol]
        if over_o or over_d:
            raise ValueError(f"{L.what}: the fixed flows exceed the totals of the data: "
                             + "; ".join(f"origin '{a}' by {b:,.6g} kt" for a, b in over_o)
                             + ("; " if over_o and over_d else "")
                             + "; ".join(f"destination '{a}' by {b:,.6g} kt" for a, b in over_d))
        rs, rd = np.clip(rs, 0, None), np.clip(rd, 0, None)
        free = ~is_fixed
        x0 = _start_from_prior(L, spec['prior'])[0] if 'prior' in spec else L.seed.copy()
        stuck_o = [L.origins[i] for i in range(len(rs)) if rs[i] > L.tol and not (free & (L.o_idx == i)).any()]
        stuck_d = [L.dests[j] for j in range(len(rd)) if rd[j] > L.tol and not (free & (L.d_idx == j)).any()]
        if stuck_o or stuck_d:
            raise ValueError(f"{L.what}: after the fixed flows, nothing can carry the rest of "
                             + ", ".join(f"'{s}'" for s in stuck_o + stuck_d)
                             + " (all their links are fixed): fix all of it, or leave one link free.")
        x = fixed + L.ras(x0, rs, rd, mask=free)
        print(f"NOTE {L.what}: allocation 'fixed' ({int(is_fixed.sum())} flow(s) fixed, "
              f"{fixed.sum():,.6g} kt; the rest fitted).")
        return x

    if m == 'priority':
        import pulp
        order = []
        for lab in spec['order']:
            order += [j for j in L.dest(lab) if j not in order]
        x = np.zeros(len(L.seed))
        rs, rd = L.supply.copy(), L.demand.copy()
        done = np.zeros(len(L.demand), bool)
        moved_from_prop = 0.0
        slack = 1e-6 + 1e-8 * float(L.supply.sum())    # relative to the hub; removed by the final exact fit
        for j in order:
            # the destination takes from its allowed origins in proportion to what they still have, as far as
            # possible WITHOUT making the destinations that come later impossible to fill (checked by an LP over
            # all the links still open)
            open_k = np.where(~done[L.d_idx])[0]
            mine = open_k[L.d_idx[open_k] == j]
            if len(mine) == 0 or rd[j] <= L.tol:
                done[j] = True
                continue
            avail = rs[L.o_idx[mine]]
            prop = rd[j] * avail / avail.sum() if avail.sum() > 0 else np.zeros(len(mine))
            prob = pulp.LpProblem("priority", pulp.LpMinimize)
            yv = {k: new_var(prob, f"y{k}", 0) for k in open_k}
            uv = {k: new_var(prob, f"u{k}", 0) for k in mine}
            prob += pulp.lpSum((1.0 / max(p, 1e-3)) * uv[k] for k, p in zip(mine, prop))
            for k, p in zip(mine, prop):
                prob += uv[k] >= yv[k] - p
                prob += uv[k] >= p - yv[k]
            # origins give at most what they still have, destinations get exactly what they need (the totals are
            # equal, so the origins end up used in full; "at most" avoids contradictions from rounding)
            # (the slack covers the limited precision of the solver's output, ~9 significant digits)
            for i in set(L.o_idx[open_k]):
                prob += pulp.lpSum(yv[k] for k in open_k if L.o_idx[k] == i) <= rs[i] + slack
            for jj in set(L.d_idx[open_k]):
                prob += pulp.lpSum(yv[k] for k in open_k if L.d_idx[k] == jj) == rd[jj]
            st = lp_solve(prob, make_solver(1e-9))
            if st != 'Optimal':
                raise ValueError(f"{L.what}: allocation 'priority' cannot continue at '{L.dests[j]}' "
                                 f"({st}): the rules cannot fill all destinations.")
            got = np.array([max(yv[k].varValue or 0.0, 0.0) for k in mine])
            got *= rd[j] / got.sum() if got.sum() > 0 else 1.0
            moved_from_prop += np.abs(got - prop).sum()
            x[mine] = got
            rs = np.clip(rs - np.bincount(L.o_idx[mine], weights=got, minlength=len(rs)), 0, None)
            rd[j] = 0.0
            done[j] = True
        rest = ~done[L.d_idx]
        rd_rest = np.where(done, 0.0, rd)
        if rd_rest.sum() > 0:                           # the LP steps leave a rounding-size mismatch; absorb it
            rd_rest = rd_rest * (rs.sum() / rd_rest.sum())
        x = x + L.ras(L.seed.copy(), rs, rd_rest, mask=rest, quiet=True)   # the final fit below checks
        x = L.ras(x, mask=x > 0)        # polish: exact totals (the LP steps are exact only to the solver's precision)
        print(f"NOTE {L.what}: allocation 'priority' (order: {[L.dests[j] for j in order]}; the other destinations "
              f"fitted proportionally" + (f"; {moved_from_prop:,.6g} kt could not follow the proportional rule "
              f"without leaving later destinations short" if moved_from_prop > 1e-6 + 1e-9 * L.supply.sum()
              else "") + ").")
        return x

    if m == 'optimization':
        import pulp
        ref = L.ras(_start_from_prior(L, spec['prior'])[0] if 'prior' in spec else L.seed.copy())
        lo = np.zeros(len(ref))
        hi = np.full(len(ref), np.inf)
        for k, v, i, d, n in L.table(spec.get('bounds'), 'bounds'):
            a, b = v
            lo[k] = max(lo[k], (a / n) * L.supply[i] if a is not None else 0.0)
            hi[k] = min(hi[k], (b / n) * L.supply[i] if b is not None else np.inf)
        if (lo > hi + 1e-9).any():
            raise ValueError(f"{L.what}: some bounds have lower > upper")
        prob = pulp.LpProblem("allocation", pulp.LpMinimize)
        xv = [new_var(prob, f"x{k}", lo[k], None if np.isinf(hi[k]) else hi[k])
              for k in range(len(ref))]
        # penalty on each link's change relative to the reference, growing with its size (convex, piecewise
        # linear: 1x up to 10% of the reference, 4x from 10% to 50%, 16x beyond). A flat penalty would put the
        # whole adjustment on a few links; this one spreads it, close to a least-squares fit.
        segs = [(0.10, 1.0), (0.40, 4.0), (None, 16.0)]
        terms = []
        for k in range(len(ref)):
            scale = max(ref[k], 1e-3)
            parts = []
            for n, (width, cost) in enumerate(segs):
                up = new_var(prob, f"p{k}_{n}", 0, None if width is None else width * scale)
                dn = new_var(prob, f"m{k}_{n}", 0, None if width is None else width * scale)
                parts.append((up, dn))
                terms += [(cost / scale) * up, (cost / scale) * dn]
            prob += xv[k] - ref[k] == pulp.lpSum(up - dn for up, dn in parts)
        prob += pulp.lpSum(terms)
        for i in range(len(L.supply)):
            ks = np.where(L.o_idx == i)[0]
            if len(ks):
                prob += pulp.lpSum(xv[k] for k in ks) == L.supply[i]
        # total supply = total demand, so one destination constraint is redundant; with floating-point totals it
        # can contradict the others by ~1e-10 and make the problem "infeasible". Leave out the largest one.
        d_with = [j for j in range(len(L.demand)) if (L.d_idx == j).any()]
        skip = max(d_with, key=lambda j: L.demand[j]) if d_with else None
        for j in d_with:
            if j != skip:
                ks = np.where(L.d_idx == j)[0]
                prob += pulp.lpSum(xv[k] for k in ks) == L.demand[j]
        status = lp_solve(prob, make_solver(1e-9))
        if status != 'Optimal':
            raise ValueError(f"{L.what}: allocation 'optimization' ended '{status}': the bounds cannot be met "
                             f"together with the totals of the data (check them).")
        x = np.array([max(v.varValue or 0.0, 0.0) for v in xv])
        x = L.ras(np.maximum(x, 1e-12))                     # polish: exact totals after the solver's tolerance
        bind = sum(1 for k in range(len(x)) if (lo[k] > 0 and x[k] <= lo[k] * (1 + 1e-6) + 1e-9)
                   or (np.isfinite(hi[k]) and x[k] >= hi[k] * (1 - 1e-6) - 1e-9))
        moved = np.abs(x - ref).sum()
        print(f"NOTE {L.what}: allocation 'optimization' ({int(np.isfinite(hi).sum() + (lo > 0).sum())} bound(s), "
              f"{bind} binding; {moved:,.6g} kt moved from the reference).")
        return x

    raise ValueError(m)


def _record_allocation(store, sector, hub, L, x):
    """Keep the result of one hub as a table (shown by allocation_table)."""
    if store is None:
        return
    for k in range(len(x)):
        i = L.o_idx[k]
        store.append(dict(Sector=sector, Hub=hub, Origin=L.origins[i], Destination=L.dests[L.d_idx[k]],
                          value=float(x[k]), share=float(x[k] / L.supply[i]) if L.supply[i] > 0 else 0.0))


def allocation_table(result, sector, values='share'):
    """An allocation as an origin x destination table: 'share' (of each origin's supply) or 'value' (kt).
    `result` is the table returned by disaggregate() (sector 'Agriculture', 'Fisheries', 'Forestry') or the matrix
    returned by build_matrix() (sector 'Feed & food products') in this session."""
    a = result.attrs.get('allocation') if hasattr(result, 'attrs') else None
    a = pd.DataFrame(a) if isinstance(a, list) else a
    if not isinstance(a, pd.DataFrame) or a.empty:
        raise ValueError("No allocation stored: pass the table returned by disaggregate() or build_matrix() in "
                         "this session.")
    a = a[a['Sector'] == sector]
    if a.empty:
        raise ValueError(f"No allocation for '{sector}'.")
    return a.pivot_table(index='Origin', columns='Destination', values=values, aggfunc='sum')
