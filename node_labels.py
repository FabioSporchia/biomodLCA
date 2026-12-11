"""
One rule for matching node labels, used by every module of the library (relabel rules, rules table, solver,
inspection tools):

* matching ignores case and extra blanks ('feed & BEDDING ' finds 'Feed & bedding');
* '*', '?' and '[...]' are wildcards everywhere ('Export of *', '*residues');
* an exact label always wins over a pattern or a case-insensitive match;
* a label that matches nothing stops with a message that suggests the closest labels.
"""
import difflib
import fnmatch

WILDCARDS = "*?["


def norm(label) -> str:
    """The form used for comparisons: blanks collapsed and trimmed, case folded."""
    return " ".join(str(label).split()).casefold()


def is_pattern(label) -> bool:
    return isinstance(label, str) and any(c in label for c in WILDCARDS)


def label_matches(label, pattern) -> bool:
    """True if `label` matches `pattern` (a label or a wildcard pattern), ignoring case and extra blanks."""
    return fnmatch.fnmatchcase(norm(label), norm(pattern))


def find_label(key, labels, what="label") -> int:
    """Position of `key` in `labels`: the exact label, else the only label equal to it ignoring case and blanks."""
    labels = [str(x) for x in labels]
    if key in labels:
        return labels.index(key)
    hits = [i for i, x in enumerate(labels) if norm(x) == norm(key)]
    if len(hits) == 1:
        return hits[0]
    if len(hits) > 1:
        raise KeyError(f"{what}: '{key}' matches several labels ignoring case/blanks: {[labels[i] for i in hits]}")
    raise KeyError(f"{what}: unknown '{key}'. Did you mean: "
                   f"{difflib.get_close_matches(str(key), labels, n=3) or 'no close match'}?")


def expand_labels(key, labels, what="label") -> list:
    """Positions matching `key`: the exact label if there is one, otherwise all the labels matching it as a
    pattern (or the one equal to it ignoring case and blanks)."""
    labels = [str(x) for x in labels]
    if key in labels:
        return [labels.index(key)]
    if is_pattern(key):
        hits = [i for i, x in enumerate(labels) if label_matches(x, key)]
        if not hits:
            raise KeyError(f"{what}: the pattern '{key}' matches nothing")
        return hits
    return [find_label(key, labels, what)]
