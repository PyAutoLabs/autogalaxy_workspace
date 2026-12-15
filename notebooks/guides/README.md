The `guides` folder contains guides explaining how specific aspects of **PyAutoGalaxy** work.

These scripts are intended to help users understand how **PyAutoGalaxy** works.

# Files

The following files in the `guide` folder are important, providing a full overview of the core API fundamental to
most calculations.

- `data_structures`: How the NumPy arrays containing results are structured and the API for using them.
- `using_jax`: How JAX acceleration works — auto-enabled modeling, disabling it, and writing `@jax.jit` yourself.
- `galaxies` Creating and using galaxies and their mass and light profiles.

# Folders

- `results`: How to use the results of a **PyAutoLens** model-fit (includes the `database`).
- `units`: Unit conversions (e.g. angles in arcseconds, flux units to ab magnitude, Cosmology) and sky orientation (north-up loading, WCS, position angles).
- `modeling`: How to customize model-fitting (e.g. non-linear search settings).
- `plot`: How to plot lensing quantities and results.
- `hpc`: How to run model-fits on high-performance computing clusters.
- `advanced`: Advanced guides for a variety of features.
