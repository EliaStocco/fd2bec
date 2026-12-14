"""Method-agnostic analysis of phase-diagram datasets.

Modules here read only :class:`fd2bec.thermophase.dataset.PhaseDiagramData`
(and boundary datasets). They must never import a producer package such as
``md`` or ``clustering``; ``tests/thermophase`` enforces this.
"""
