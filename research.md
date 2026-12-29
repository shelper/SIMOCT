# SimOCT — Forward Simulation Improvement

### 1. Physical Fidelity vs. Computational Complexity

Review previously suggested physics improvements and identify remaining limitations.

Using representative biological OCT conditions and a 100 kHz A-line rate, perform quantitative order-of-magnitude estimations to determine which improvements materially affect simulated data quality.

Prioritize significant effects and discard negligible ones. Explicitly assess whether intra-A-line motion simulation is necessary.

### 2. External 3D Phantom Support

Extend the existing phantom infrastructure to support complex sample geometries created using Blender or similar modeling tools.

Investigate practical ways to associate geometric regions with OCT-specific material properties and intrinsic dynamics, including scattering properties, refractive indices, and flow fields.

Leverage existing geometry import and particle-generation capabilities wherever possible.

### 3. Generalized 6-DOF Motion

Extend the existing motion infrastructure to support arbitrary six-degree-of-freedom rigid-body trajectories through mathematical functions, timestamped arrays, or Blender animation.

Maintain two independent inputs:

- **Phantom:** Geometry, material properties, and intrinsic dynamics.
- **Motion:** Global position and orientation over time.

At each A-line timestamp, compose global motion with intrinsic particle movement before optical signal simulation, preserving physical consistency, phase accuracy, and speckle continuity.

Investigate efficient implementations that minimize computational overhead.

### Deliverables

- Gap analysis against the existing implementation.
- Quantitative justification for proposed physics improvements.
- Recommended architecture and necessary interface changes.
- Physical validation strategy.
- Prioritized, phased implementation roadmap.

**Keep the proposal concise and incremental. Avoid unnecessary refactoring, overengineering, and duplication of existing functionality.**

Scope is strictly OCT forward simulation and synthetic data generation. Exclude reconstruction and downstream algorithm development.

**Planning only. Do not implement changes yet.**
