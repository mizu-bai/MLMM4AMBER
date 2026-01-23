#ifndef MACE_MODULE_HPP
#define MACE_MODULE_HPP

#include <torch/script.h>
#include <torch/torch.h>
#include <string>

/**
 * MACE (Multi-Atomic Cluster Expansion) backend for ML/MM potential.
 * Supports MACE-OFF23 (small/medium/large) and Egret models.
 * Output units: eV (converted to kcal/mol in processing).
 */

/**
 * Initialize MACE model.
 * @param atom_num  Pointer to number of atoms
 * @param model_name  Model identifier (e.g., "mace_s", "mace_m", "mace_l", "egret_1s")
 * @throws std::runtime_error if MODEL_PATH not set or model file not found
 */
void init_mace(int* atom_num, const std::string& model_name);

/**
 * Run forward pass to compute energy.
 * @param input_species  Atomic numbers array [atom_num]
 * @param input_coordinates  Coordinates array [atom_num * 3] in Angstrom
 * @param atom_num  Pointer to number of atoms
 */
void mace_forward(int* input_species, float* input_coordinates, int* atom_num);

/**
 * Process forward results to extract energy and forces.
 * @param output_energy  Output energy in kcal/mol
 * @param output_gradient  Output forces array [atom_num * 3] in kcal/(mol*A)
 */
void mace_process(float* output_energy, double* output_gradient);

#endif // MACE_MODULE_HPP
