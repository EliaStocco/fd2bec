# ToDo list

Preprocess/fold dipoles in `fd2bec/cli/dPdR/build_dataset4dPdR.py`

## Interactive Born-effective-charge viewer

Create an optional PyVista-based viewer for an ASE `Atoms` structure and its
per-atom Born effective charge tensors. ASE remains responsible for reading
`extxyz` files and atomic/cell data; PyVista/VTK provides the 3D scene,
lighting, materials, and interactive widgets. Do not add a mandatory GUI
dependency to the core package: document the optional installation separately.

1. Add reusable, display-independent helpers in `fd2bec/bec_viewer.py`.
   - Read/validate BEC data using the existing `born_charges_from_atoms()`
     machinery.
   - Convert the existing directional BEC surface calculation into a
     triangulated mesh: vertices, faces, and a scalar value at each vertex.
   - Build atom-sphere, bond-cylinder, and unit-cell-edge geometry from an
     ASE structure. Use ASE covalent radii and neighbour-list utilities for a
     conservative default bond heuristic.
   - Keep colours, atomic radii, BEC radial scale, opacity, component
     (`longitudinal`, `magnitude`, or `transverse`), and repeated cells in a
     small Python configuration object. Keep this module importable without
     PyVista so its numerical parts can be unit-tested everywhere.

2. Add the PyVista scene layer as an optional import.
   - Create separate actor groups for atoms, bonds, cell edges, and one BEC
     surface per atom; retain an explicit actor registry so objects can be
     shown/hidden independently.
   - Render atoms as smooth PBR spheres and bonds as tubes. Use a neutral
     background, anti-aliasing, a key/fill/rim light setup, and optional
     shadows. Render BEC lobes as semi-transparent, smooth-shaded meshes with
     the same `coolwarm`/`viridis` conventions used by the static plots.
   - Support a user-provided colour map or element-colour dictionary, without
     baking visual choices into the input structure.

3. Provide a thin CLI entry point, for example `view_bec`, that only parses
   arguments and starts the viewer. It should accept input path, BEC keyword,
   selected atoms, response component, surface resolution, radial scale,
   opacity, cell repetitions, atom/bond colours, and a screenshot path. Put
   the rendering and data transformation code in the reusable module, not the
   CLI script.

4. Implement a deliberately small in-window control set.
   - Native mouse controls rotate, pan, and zoom the scene.
   - Checkboxes/keyboard shortcuts toggle atoms, bonds, unit-cell edges, and
     the complete BEC-surface group; provide per-atom visibility toggles or a
     compact atom selector.
   - Sliders adjust BEC radial scale, lobe opacity, atom radius, and bond
     radius. Buttons switch response component and colour preset.
   - Include reset-camera, axis triad, scalar bar toggle, and screenshot
     actions. Keep advanced editing (new tensors, arbitrary shaders, movie
     production) out of the first version.

5. Make all non-interactive work reproducible through Python.
   - A short script should construct the same scene from command-line options
     and save a deterministic PNG without opening an interactive window.
   - Support exporting the BEC meshes to VTK/GLB if practical; retain the
     existing EXTXYZ exporter for OVITO interoperability.

6. Test and document the viewer.
   - Unit-test mesh topology, radial/scalar values, actor-group construction,
     and invalid BEC inputs without requiring a display server.
   - Add a headless smoke test only when PyVista is installed in the test
     environment.
   - Document optional installation, a minimal command using the BaTiO3
     examples, mouse/keyboard controls, screenshot export, and the meaning of
     the BEC surfaces. Add a polished generated screenshot to the README only
     after the interactive rendering is stable.

Audit and repair the historical finite-displacement preparation archives in
`/home/stoccoel/Documents/PET-MAD-1`. The new rank audit has already found
underdetermined symmetry-reduced BEC fits in test archives `structure-72`,
`114`, `163`, and `179`, and in validation archives `structure-45`, `55`,
`90`, `123`, `128`, `138`, `148`, `186`, `195`, `235`, and `355`; training
archives are also affected. Complete a `--rank --deep` scan of every archive,
record all affected structures, and correct their generated displacement sets,
geometry files, and any corresponding calculations/results before using the
data. Do not silently post-process a rank-deficient archive.

Fix large-supercell position symmetry analysis. Running
`tensor_symmetries -i phonons/rhombohedral/supercell.in -n positions -k positions --basis fractional`
on the 320-atom rhombohedral supercell attempts to construct dense symmetry
operators and fails because they require 2.6 GiB. The current matrix-free
dispatch only checks whether the tensor dimension exceeds 1024; the 960
displacement components fall below that threshold even though the storage also
scales with the number of symmetry operations. Select the matrix-free path
from an estimate of `n_operations * dimension**2 * itemsize`, shared by
`get_symmetry_projection()` and `get_symmetry_modes()`. For the positions CLI,
also calculate the symmetry-breaking residual from the displacement relative to
the reference structure and its matrix-free projection, rather than forming a
dense affine position projection. Add a regression test for a dimension below
1024 whose dense operation storage still exceeds the memory limit.
