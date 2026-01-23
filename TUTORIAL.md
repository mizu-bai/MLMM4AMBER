# ML/MM Usage Tutorial

This tutorial covers how to use the ML/MM features in Amber SANDER for hybrid machine learning / molecular mechanics simulations.

## Table of Contents

1. [Basic Concepts](#basic-concepts)
2. [Input File Configuration](#input-file-configuration)
3. [Model Selection](#model-selection)
4. [Link Atom Scheme](#link-atom-scheme)
5. [Example Workflows](#example-workflows)
6. [Advanced Options](#advanced-options)
7. [Tips and Best Practices](#tips-and-best-practices)

---

## Basic Concepts

### What is ML/MM?

ML/MM (Machine Learning / Molecular Mechanics) is a hybrid simulation approach that:

- Treats a region of interest (e.g., ligand, active site) with a machine learning potential (MLP)
- Treats the surrounding environment (e.g., solvent, protein) with classical molecular mechanics (MM)
- Combines both regions through appropriate boundary handling

### Advantages

- **Accuracy**: MLP provides near-quantum accuracy for the QM region
- **Efficiency**: MM handles the bulk environment efficiently
- **Scalability**: Can simulate large systems with thousands of atoms
- **Free Energy**: Compatible with thermodynamic integration (TI) and MM-PBSA

---

## Input File Configuration

### Enabling ML/MM

In the `&cntrl` namelist, set `ifmlp = 1`:

```fortran
&cntrl
  imin = 0,               ! Molecular dynamics
  nstlim = 10000,         ! Number of MD steps
  dt = 0.002,             ! Time step (ps)
  ifmlp = 1,              ! Enable ML/MM
  ...
/
```

### The `&mlp` Namelist

All ML/MM parameters are configured in the `&mlp` namelist:

```fortran
&mlp
  ! === Required Parameters ===
  animask = '@1-50',      ! Atom selection for ML region
  mlp_model = 0,          ! Model type (0=ANI-2x, 1=MACE-S, etc.)

  ! === Optional Parameters ===
  gpu_id = 0,             ! GPU device ID (-1 for CPU)

  ! === Link Atom Configuration ===
  lnk_atomic_no = 1,      ! Link atom element (1=H)
  lnk_dis = 1.09,         ! Link atom distance (Angstrom)

  ! === SHAKE Configuration ===
  mlp_shake = 0,          ! 0=none, 1=QM-H only, 2=all QM bonds

  ! === Charge/Spin (for AIMNet2-NSE) ===
  mlp_charge = 0,         ! Total charge of ML region
  mlp_multi = 1,          ! Spin multiplicity (1=singlet, 2=doublet)

  ! === QM Region Confinement ===
  mlp_confine = 0,        ! 0=off, 1=enable spherical confinement
  confine1 = 0.0,         ! Inner sphere radius (Angstrom)
  confine2 = 10.0,        ! Outer sphere radius (Angstrom)
  confinek = 1.0,         ! Force constant (kcal/mol/A^2)

  ! === Charge Adjustment ===
  adjust_q = 2,           ! 0=none, 2=redistribute charge
/
```

---

## Model Selection

### Available Models

| mlp_model | Model | Elements | Speed | Accuracy | Best For |
|-----------|-------|----------|-------|----------|----------|
| 0 | ANI-2x | H,C,N,O,S,F,Cl | Fast | High | Drug-like molecules |
| 1 | MACE-OFF23-S | 10+ elements | Medium | Very High | Small molecules |
| 2 | ANI-1xnr | H,C,N,O | Very Fast | Medium | Quick screening |
| 3 | MACE-OFF23-M | 10+ elements | Slow | Very High | General purpose |
| 4 | MACE-OFF23-L | 10+ elements | Very Slow | Highest | Production runs |
| 5 | AIMNet2-NSE | H,C,N,O,S,F,Cl,Br | Medium | High | Radicals, spin states |
| 8 | SpookyNet | Multiple | Medium | High | Long-range effects |
| 9 | EANN | Custom | Variable | Variable | Custom models |
| 10 | Egret-1S | Multiple | Fast | High | MACE variant |

### Choosing a Model

**For Drug Discovery / Ligand Simulations:**
```fortran
&mlp
  mlp_model = 0,          ! ANI-2x - good balance
/
```

**For High Accuracy Requirements:**
```fortran
&mlp
  mlp_model = 3,          ! MACE-OFF23-M - production quality
/
```

**For Open-Shell Systems (Radicals):**
```fortran
&mlp
  mlp_model = 5,          ! AIMNet2-NSE
  mlp_charge = 0,
  mlp_multi = 2,          ! Doublet for radical
/
```

---

## Link Atom Scheme

### What are Link Atoms?

When the ML region shares a covalent bond with the MM region, a "link atom" (usually hydrogen) is placed to cap the dangling bond:

```
MM region  |  ML region
  ...--C      H--C--C--...
       |      |
    MM atom   Link atom (virtual)
```

### Configuration

```fortran
&mlp
  lnk_atomic_no = 1,      ! 1=H (most common), 6=C
  lnk_dis = 1.09,         ! Typical C-H bond length
/
```

### Guidelines

1. **Place boundaries at single bonds** (not double/triple bonds)
2. **Avoid cutting polar bonds** (N-H, O-H, etc.)
3. **Standard distance**: 1.09 Å for C-H link atoms
4. **The link atom is virtual**: it doesn't appear in the actual system

### Example: Cutting a C-C Bond

```
Original:   MM-CH2--CH2-ML
After:      MM-CH2   H-CH2-ML
                     ^
                   Link atom
```

---

## Example Workflows

### Example 1: Small Molecule in Water

**Scenario**: Simulate a drug molecule in explicit water

**Input file (mlmm.in):**
```fortran
MD simulation of drug molecule
 &cntrl
   imin = 0, nstlim = 50000, dt = 0.002,
   ntx = 5, irest = 1,
   ntpr = 500, ntwx = 500,
   ntb = 1, ntp = 0,
   ntt = 3, temp0 = 300.0, gamma_ln = 5.0,
   ntc = 2, ntf = 2,
   cut = 9.0,
   ifmlp = 1,
 /
 &mlp
   animask = ':LIG',           ! Residue named LIG
   mlp_model = 0,              ! ANI-2x
   gpu_id = 0,
   mlp_shake = 1,              ! Constrain H-bonds in ML region
   adjust_q = 2,
 /
```

**Run:**
```bash
sander -O -i mlmm.in -p system.prmtop -c system.rst7 -o mlmm.out -x mlmm.nc -r mlmm.rst
```

### Example 2: Protein-Ligand Complex

**Scenario**: Treat ligand with MLP, protein and water with MM

**Input file (protlig.in):**
```fortran
ML/MM simulation of protein-ligand complex
 &cntrl
   imin = 0, nstlim = 100000, dt = 0.002,
   ntx = 5, irest = 1,
   ntpr = 1000, ntwx = 1000,
   ntb = 2, ntp = 1, pres0 = 1.0, taup = 2.0,
   ntt = 3, temp0 = 300.0, gamma_ln = 5.0,
   ntc = 2, ntf = 2,
   cut = 9.0,
   ifmlp = 1,
 /
 &mlp
   animask = ':MOL',           ! Ligand residue
   mlp_model = 3,              ! MACE-OFF23-M for accuracy
   gpu_id = 0,
   lnk_atomic_no = 1,
   lnk_dis = 1.09,
   mlp_shake = 1,
   adjust_q = 2,
 /
```

### Example 3: Active Site with Link Atoms

**Scenario**: Treat enzyme active site (part of protein) with MLP

**Input file (activesite.in):**
```fortran
ML/MM active site simulation
 &cntrl
   imin = 0, nstlim = 50000, dt = 0.001,
   ntx = 5, irest = 1,
   ntpr = 500, ntwx = 500,
   ntb = 1, ntp = 0,
   ntt = 3, temp0 = 300.0, gamma_ln = 5.0,
   ntc = 2, ntf = 2,
   cut = 9.0,
   ifmlp = 1,
 /
 &mlp
   animask = '@1-84',          ! Atom indices of active site
   mlp_model = 1,              ! MACE-OFF23-S
   gpu_id = 0,
   lnk_atomic_no = 1,          ! H link atoms
   lnk_dis = 1.09,             ! Standard C-H distance
   lnk_method = 1,
   mlp_shake = 1,
   adjust_q = 2,
 /
```

### Example 4: AIMNet2-NSE with Charge/Spin

**Scenario**: Simulate a radical anion

**Input file (radical.in):**
```fortran
Radical anion simulation with AIMNet2-NSE
 &cntrl
   imin = 0, nstlim = 10000, dt = 0.001,
   ntx = 1, irest = 0,
   ntpr = 100, ntwx = 100,
   ntb = 0,                    ! No periodic boundary
   ntt = 3, temp0 = 300.0, gamma_ln = 5.0,
   cut = 999.0,
   ifmlp = 1,
 /
 &mlp
   animask = '@1-20',
   mlp_model = 5,              ! AIMNet2-NSE
   gpu_id = 0,
   mlp_charge = -1,            ! Anion charge
   mlp_multi = 2,              ! Doublet (one unpaired electron)
 /
```

---

## Advanced Options

### GPU Selection

```fortran
&mlp
  gpu_id = 0,             ! Use GPU 0
  ! gpu_id = 1,           ! Use GPU 1
  ! gpu_id = -1,          ! Use CPU (fallback)
/
```

### SHAKE Options

```fortran
&mlp
  mlp_shake = 0,          ! No SHAKE in ML region
  ! mlp_shake = 1,        ! Constrain ML region H-bonds only
  ! mlp_shake = 2,        ! Constrain all ML region bonds
/
```

### Confinement Potential

Prevents ML region atoms from drifting too far:

```fortran
&mlp
  mlp_confine = 1,        ! Enable confinement
  confine1 = 5.0,         ! Inner boundary (no force)
  confine2 = 15.0,        ! Outer boundary (force applied)
  confinek = 10.0,        ! Force constant
/
```

### Charge Redistribution

```fortran
&mlp
  adjust_q = 0,           ! No charge adjustment
  ! adjust_q = 2,         ! Redistribute zeroed charges to MM
/
```

---

## Tips and Best Practices

### 1. QM Region Size

- **Optimal**: 20-200 atoms
- **Too small** (<20): MLP overhead becomes significant
- **Too large** (>200): MLP computation becomes bottleneck

### 2. Equilibration

Always equilibrate your system before production:

```bash
# Step 1: Minimize
sander -O -i min.in -p system.prmtop -c system.inpcrd -o min.out -r min.rst

# Step 2: Heat (with weak restraints on ML region)
sander -O -i heat.in -p system.prmtop -c min.rst -o heat.out -r heat.rst

# Step 3: Equilibrate
sander -O -i equil.in -p system.prmtop -c heat.rst -o equil.out -r equil.rst

# Step 4: Production
sander -O -i prod.in -p system.prmtop -c equil.rst -o prod.out -x prod.nc -r prod.rst
```

### 3. Time Step

- Use `dt = 0.001` (1 fs) initially for stability testing
- Can increase to `dt = 0.002` (2 fs) with SHAKE (`mlp_shake = 1`)

### 4. Boundary Selection

When choosing where to place ML/MM boundaries:

- Cut at C-C single bonds (not C=C, C-N, etc.)
- Keep functional groups intact
- Include 1-2 atoms beyond the region of interest

### 5. Model File Location

Ensure model files are accessible:

```bash
# Check if model file exists
ls -la $AMBERHOME/lib/models/ani2x.pt

# Or place in current directory
ls -la ani2x.pt
```

### 6. Monitoring Output

Check the output file for ML/MM energy:

```bash
grep "MLP Energy" mlmm.out
```

### 7. MPI Parallelization

For large systems, use MPI:

```bash
mpirun -np 4 sander.MPI -O -i mlmm.in -p system.prmtop -c system.rst7 \
    -o mlmm.out -x mlmm.nc -r mlmm.rst
```

Note: MLP computation runs on rank 0 GPU; MM computation is parallelized.

---

## Common Issues and Solutions

### Issue: Model file not found

**Error**: `Error: Cannot load model file`

**Solution**: Ensure the model file is in the correct location and has the correct name.

### Issue: Element not supported

**Error**: `Element X not supported by model`

**Solution**: Choose a different model that supports the required elements, or exclude those atoms from the ML region.

### Issue: Unstable dynamics

**Symptoms**: Energy drift, NaN values, simulation crashes

**Solutions**:
1. Reduce time step (`dt = 0.0005`)
2. Check ML/MM boundary placement
3. Re-equilibrate the system
4. Verify atom selection mask

### Issue: Slow performance

**Solutions**:
1. Use GPU acceleration (`gpu_id = 0`)
2. Choose a faster model (ANI-2x vs MACE)
3. Reduce ML region size
4. Use appropriate MPI parallelization

---

## Energy and Force Components

### Total Energy Decomposition

```
E_total = E_ML(QM region) + E_MM(MM region) + E_cross(QM-MM)
```

Where:
- `E_ML`: Energy from neural network potential
- `E_MM`: Classical force field energy (bonds, angles, dihedrals, vdW, electrostatics)
- `E_cross`: QM-MM van der Waals and electrostatics (via Ewald/PME)

### Force Distribution

- QM atoms receive forces from MLP + QM-MM interactions
- MM atoms receive forces from MM force field + QM-MM interactions
- Link atoms forces are distributed to connected QM and MM atoms

---

## References

For detailed methodology, please cite:

1. Wang, X.; Wu, X.; Brooks, B. R.; Wang, J. "Machine Learning Potential Driven MD Simulations for Drug Molecules in Explicit Water Using Amber" *J. Chem. Theory Comput.* 2025.

2. Wang, X.; Wu, X.; Brooks, B. R.; Wang, J. "Accurate Free Energy Calculation via Multiscale Simulations Driven by Hybrid Machine Learning and Molecular Mechanics Potentials" *ChemRxiv* 2025.
