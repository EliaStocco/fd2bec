"""Producer: molecular-dynamics snapshot tables.

Turns per-snapshot tables (temperature, field, dipoles, cell parameters) into
features for clustering and condition-level observables. Output datasets
follow :mod:`fd2bec.thermophase.dataset`; nothing here may import
``fd2bec.thermophase.plotting`` (except ``plotting.style``).
"""
