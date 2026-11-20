"""Contact-key helpers for the per-frame contact dictionaries stored in the rollouts.

Keys of `frame_contacts` are 'a|b' body pairs; '_env' is the table, 'prop:...' a static prop. Only object-object
contacts count for the metadata contact pairs.
"""
from __future__ import annotations


def _pair(k):
    """Contact keys are `X|Y` in either order (`_env|chain0` as well as `A|_env`), so both sides are checked."""
    a, _, b = k.partition("|")
    return a, b


def _is_env(k):
    a, b = _pair(k)
    return a == "_env" or b == "_env"


def _is_prop(k):
    a, b = _pair(k)
    return a.startswith("prop") or b.startswith("prop")


def _is_obj_contact(k):
    return not _is_env(k) and not _is_prop(k)
