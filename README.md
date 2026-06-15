# NonEqContrastiveLearning

Code for training various non-equilibrium dynamical systems using local contrastive update rules.

## Overview

This project explores control of non-equilibrium systems through local learning algorithms. The codebase includes implementations for training dynamics in systems such as:
- Active nematics (Beris-Edwards dynamics)
- Trapped particle systems (overdamped, underdamped, Langevin)
- Reaction-advection-diffusion systems

## Structure

- `src/` - Key modules
  - `Training.jl` - Main training algorithms and local update rules for nematics
  - `SimulationInputs/` - Input files for running various simulations
- `Notebooks/` - Jupyter notebooks for analysis and visualization

## Usage

To run simulations, use the input files in `src/SimulationInputs/`:
- `NematicTraining.jl` - Train active nematic systems
- `OverdampedTrap.jl` - Non-equilibrium overdamped trapped particle
- `LangevinTrap.jl` - Langevin dynamics with traps
- And others...

Analysis notebooks are in the `Notebooks/` directory for exploring results.