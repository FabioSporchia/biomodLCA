"""
The few places where PuLP's API differs between versions, in one module, so that the library runs on PuLP 2.9 /
3.x (CBC bundled) and on PuLP 4.x (no solver bundled: HiGHS via `pip install "pulp[highs]"`, or CBC via
`pip install "pulp[cbc]"`). Everything else the library uses (LpProblem, lpSum, constraints, objectives,
varValue, writeLP, value) is the same in every version.

    new_var(prob, name, low, up)   a continuous variable of `prob`
    make_solver(tol)               CBC if available (bundled up to 3.x), otherwise HiGHS
    solve(prob, solver)            solves and returns the status as text: 'Optimal', 'Infeasible', 'Not Solved',
                                   'Undefined', 'Unbounded' (the names of PuLP 3)
"""
import pulp

# the numeric codes are the same in every version (PuLP 4 adds further codes, e.g. time limit, with their own names)
_STATUS = {1: 'Optimal', 0: 'Not Solved', -1: 'Infeasible', -2: 'Unbounded', -3: 'Undefined'}


def new_var(prob, name, low=None, up=None):
    """A continuous variable of `prob` with bounds (None = unbounded on that side)."""
    low = None if low is None else float(low)
    up = None if up is None else float(up)
    if hasattr(prob, 'add_variable'):              # PuLP >= 3.3.2 (required in 4.x)
        return prob.add_variable(name, low, up)
    return pulp.LpVariable(name, lowBound=low, upBound=up)


def make_solver(tol=1e-8, msg=False):
    """CBC with primal tolerance `tol` if it is available, otherwise HiGHS with the same tolerance."""
    candidates = []
    if hasattr(pulp, 'PULP_CBC_CMD'):              # bundled with PuLP up to 3.x
        candidates.append(lambda: pulp.PULP_CBC_CMD(msg=msg, options=[f'primalTolerance {tol}']))
    if hasattr(pulp, 'COIN_CMD'):                  # CBC installed separately (PuLP 4: pulp[cbc])
        candidates.append(lambda: pulp.COIN_CMD(msg=msg, options=[f'primalTolerance {tol}']))
    if hasattr(pulp, 'HiGHS'):                     # PuLP 4: pulp[highs]
        candidates.append(lambda: pulp.HiGHS(msg=msg, primal_feasibility_tolerance=tol))
    for make in candidates:
        try:
            s = make()
            if s.available():
                return s
        except Exception:
            continue
    raise RuntimeError(f"No LP solver available for PuLP {pulp.__version__}. With PuLP 4 install one: "
                       f'pip install "pulp[highs]"  (or "pulp[cbc]").')


def solve(prob, solver):
    """Solve `prob`; the status as text, the same in every PuLP version."""
    ret = prob.solve(solver)
    code = getattr(ret, 'status', None)            # PuLP 4: solve() returns an object with .status
    if code is None:
        code = getattr(prob, 'status', ret)        # PuLP 2.9 / 3.x: prob.status (also returned)
    try:
        code = int(code)
    except (TypeError, ValueError):
        return str(code)
    if code in _STATUS:
        return _STATUS[code]
    try:
        return pulp.LpSolveStatus(code).name       # PuLP 4's further codes
    except Exception:
        return str(code)


def solver_name(solver):
    return type(solver).__name__
