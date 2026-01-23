# ML/MM Installation Guide

This guide explains how to install Amber with ML/MM (Machine Learning / Molecular Mechanics) support.

## Prerequisites

### 1. LibTorch (PyTorch C++ Library)

Download from: https://pytorch.org/get-started/locally/

**Recommended version**: libtorch-cxx11-abi-shared-with-deps (CUDA or CPU version)

```bash
# Example for CUDA 12.1
wget https://download.pytorch.org/libtorch/cu121/libtorch-cxx11-abi-shared-with-deps-2.1.0%2Bcu121.zip

# For CPU-only
wget https://download.pytorch.org/libtorch/cpu/libtorch-cxx11-abi-shared-with-deps-2.1.0%2Bcpu.zip
```

**Expected location**: `$AMBER_SRC/libtorch/libtorch/`
- Note the nested structure: `libtorch/libtorch/`
- Must contain `share/cmake/Torch/TorchConfig.cmake`

### 2. Intel oneAPI MKL

Install Intel oneAPI MKL from: https://www.intel.com/content/www/us/en/developer/tools/oneapi/onemkl.html

**Expected location**: `/opt/intel/oneapi/mkl/latest/`

### 3. OpenMPI (for MPI support)

```bash
# Ubuntu/Debian
sudo apt install openmpi-bin libopenmpi-dev

# CentOS/RHEL
sudo yum install openmpi openmpi-devel
```

### 4. GCC Compiler

GCC 7.3+ or newer is required for C++17 support.

```bash
# Check version
gcc --version
```

---

## Installation Steps

### Step 1: Prepare Directories

```bash
# Set AMBER_PREFIX (modify as needed)
export AMBER_PREFIX=/path/to/amber_install

# Navigate to Amber source
cd $AMBER_PREFIX/amber22_src
```

### Step 2: Install LibTorch

```bash
# Download libtorch (example for CUDA 12.1)
cd $AMBER_PREFIX/amber22_src
wget https://download.pytorch.org/libtorch/cu121/libtorch-cxx11-abi-shared-with-deps-2.1.0%2Bcu121.zip

# Create nested structure
mkdir -p libtorch
cd libtorch
unzip ../libtorch-*.zip
cd ..

# Verify structure
ls libtorch/libtorch/share/cmake/Torch/TorchConfig.cmake
```

### Step 3: Copy Sander Files

Copy the sander folder from this repository to your Amber source tree:

```bash
# Backup original sander folder
mv $AMBER_PREFIX/amber22_src/AmberTools/src/sander $AMBER_PREFIX/amber22_src/AmberTools/src/sander.bak

# Copy new sander folder
cp -r /path/to/MLMM4AMBER/sander $AMBER_PREFIX/amber22_src/AmberTools/src/
```

### Step 4: Configure MKL Path

Edit `$AMBER_PREFIX/amber22_src/AmberTools/src/sander/CMakeLists.txt` (lines 17-19):

```cmake
set(MKL_ROOT "/opt/intel/oneapi/mkl/latest" CACHE PATH "MKL root directory")
set(ENV{MKLROOT} "/opt/intel/oneapi/mkl/latest")
list(APPEND CMAKE_PREFIX_PATH "/opt/intel/oneapi/mkl/latest")
```

### Step 5: Fix MKL 2025 Compatibility (if needed)

If using MKL 2025, replace `libtorch/libtorch/share/cmake/Caffe2/public/mkl.cmake`:

```cmake
# Modified mkl.cmake - skip find_package(MKL) due to MKL 2025 compatibility issues
if(TARGET caffe2::mkl)
  return()
endif()

add_library(caffe2::mkl INTERFACE IMPORTED)
set(MKL_ROOT "/opt/intel/oneapi/mkl/latest")
set(MKL_INCLUDE_DIR "${MKL_ROOT}/include")
set(MKL_LIB_DIR "${MKL_ROOT}/lib/intel64")

target_include_directories(caffe2::mkl INTERFACE ${MKL_INCLUDE_DIR})
target_link_libraries(caffe2::mkl INTERFACE
    ${MKL_LIB_DIR}/libmkl_intel_lp64.so
    ${MKL_LIB_DIR}/libmkl_gnu_thread.so
    ${MKL_LIB_DIR}/libmkl_core.so
    gomp pthread m dl)
target_link_directories(caffe2::mkl INTERFACE ${MKL_LIB_DIR})
```

### Step 6: Configure Build

Edit `$AMBER_PREFIX/amber22_src/build/run_cmake`:

```bash
#!/bin/bash

# Set libtorch path
LIBTORCH_PATH=${LIBTORCH_PATH:-$AMBER_PREFIX/amber22_src/libtorch/libtorch}

cmake $AMBER_PREFIX/amber22_src \
    -DCMAKE_INSTALL_PREFIX=$AMBER_PREFIX/amber22 \
    -DCOMPILER=GNU \
    -DMPI=TRUE -DCUDA=FALSE \
    -DINSTALL_TESTS=FALSE \
    -DDOWNLOAD_MINICONDA=FALSE \
    -DBUILD_SANDER_LES=FALSE -DBUILD_SANDER_API=FALSE \
    -DBUILD_PYTHON=FALSE \
    -DTORCH_HOME=$LIBTORCH_PATH \
    2>&1 | tee cmake.log
```

### Step 7: Build and Install

```bash
cd $AMBER_PREFIX/amber22_src/build

# Run cmake
./run_cmake

# Check cmake.log for "ML/MM enabled with libtorch"
grep "ML/MM enabled" cmake.log

# Build and install
make -j$(nproc)
make install
```

### Step 8: Install MLP Library

```bash
# Copy the ML/MM library to the install directory
cp $AMBER_PREFIX/amber22_src/build/AmberTools/src/sander/libmlp_potential_lib.so \
   $AMBER_PREFIX/amber22/lib/
```

### Step 9: Configure Environment

Add to `$AMBER_PREFIX/amber22/amber.sh`:

```bash
# Add libtorch library path for ML/MM support
LIBTORCH_LIB="$(dirname "$AMBERHOME")/amber22_src/libtorch/libtorch/lib"
if [ -d "$LIBTORCH_LIB" ]; then
    export LD_LIBRARY_PATH="$LIBTORCH_LIB:$LD_LIBRARY_PATH"
fi
```

---

## Verification

```bash
# Source the environment
source $AMBER_PREFIX/amber22/amber.sh

# Test sander
sander --version
# Expected output: sander: Version 22.0

# Check if libtorch is linked
ldd $AMBER_PREFIX/amber22/bin/sander | grep torch
# Should show libtorch.so, libc10.so, etc.
```

---

## Model Files

After installation, you need TorchScript model files (`.pt`). Place them in one of these locations:

1. Current working directory
2. `$AMBER_PREFIX/amber22/lib/models/` (recommended)
3. Path specified in `mlp_model_path` namelist parameter

### Required Model Files

| Model | File Name |
|-------|-----------|
| ANI-2x | `ani2x.pt` |
| ANI-1xnr | `ani1xnr.pt` |
| MACE-OFF23-S | `MACE-OFF23_small.model-lammps.pt` |
| MACE-OFF23-M | `MACE-OFF23_medium.model-lammps.pt` |
| MACE-OFF23-L | `MACE-OFF23_large.model-lammps.pt` |
| AIMNet2-NSE | `aimnet2nse.jpt` |

### Model File Sources

- **ANI**: https://github.com/aiqm/torchani
- **MACE**: https://github.com/ACEsuit/mace
- **AIMNet2**: https://github.com/isayevlab/AIMNet2

---

## Troubleshooting

### Error: Cannot find libtorch

- Check that `$LIBTORCH_PATH/share/cmake/Torch/TorchConfig.cmake` exists
- Verify the nested structure: `libtorch/libtorch/`

### Error: MKL not found or MKL 2025 target name error

- Replace `mkl.cmake` as shown in Step 5

### Error: libmlp_potential_lib.so not found

```bash
cp $AMBER_PREFIX/amber22_src/build/AmberTools/src/sander/libmlp_potential_lib.so \
   $AMBER_PREFIX/amber22/lib/
```

### Error: libtorch.so not found at runtime

Add to `LD_LIBRARY_PATH`:

```bash
export LD_LIBRARY_PATH=$AMBER_PREFIX/amber22_src/libtorch/libtorch/lib:$LD_LIBRARY_PATH
```

### Error: CUDA version mismatch

Ensure libtorch CUDA version matches your system CUDA:

```bash
# Check system CUDA version
nvcc --version

# Download matching libtorch version
# e.g., for CUDA 11.8:
wget https://download.pytorch.org/libtorch/cu118/libtorch-cxx11-abi-shared-with-deps-2.1.0%2Bcu118.zip
```

---

## Quick Checklist

- [ ] Install libtorch at `$AMBER_SRC/libtorch/libtorch/`
- [ ] Install Intel oneAPI MKL
- [ ] Copy sander folder to `AmberTools/src/sander/`
- [ ] Update MKL path in `sander/CMakeLists.txt`
- [ ] Update libtorch path in `build/run_cmake`
- [ ] Fix `mkl.cmake` if using MKL 2025
- [ ] Run `./run_cmake && make -j$(nproc) && make install`
- [ ] Copy `libmlp_potential_lib.so` to install lib directory
- [ ] Update `amber.sh` with libtorch library path
- [ ] Download required model files
- [ ] Test with `sander --version`

---

## Path Summary

| Component | Default Path | Config File |
|-----------|--------------|-------------|
| libtorch | `$AMBER_SRC/libtorch/libtorch/` | `build/run_cmake` |
| MKL | `/opt/intel/oneapi/mkl/latest/` | `sander/CMakeLists.txt` |
| Install prefix | `$AMBER_PREFIX/amber22/` | `build/run_cmake` |
| Model files | `$AMBER_PREFIX/amber22/lib/models/` | namelist parameter |
