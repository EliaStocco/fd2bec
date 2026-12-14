"""Producer: phase fractions from clustering per-snapshot collective variables.

The fitted model and per-snapshot assignments are method-internal files; the
only output consumers read is the phase-diagram dataset written by
:mod:`.to_dataset`. HDBSCAN, scikit-learn and joblib (``fd2bec[thermophase]``)
are imported only inside the functions that need them.
"""
