"""Producer: self-consistent-phonon (SCP) free energies.

Reads the per-(condition, starting phase) results of SCP calculations (see
``fd2bec/thermophase/SCP.md`` for the table format) and writes the common
phase-diagram dataset with ``free_energy_<phase>`` columns and the
observables of the equilibrium phase. Must not import
``fd2bec.thermophase.plotting`` (except ``plotting.style``).
"""
