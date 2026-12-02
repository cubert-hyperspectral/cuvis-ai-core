"""A type that exists only for the unresolvable-annotation test fixture.

This module is never imported at runtime by the test; a fixture class in
test_hparam_specs.py annotates one parameter with ``GhostType`` only under
``TYPE_CHECKING``, so the string annotation cannot be resolved at runtime.
"""

from __future__ import annotations


class GhostType:
    """Stands in for a type a class only imports for static checking."""
