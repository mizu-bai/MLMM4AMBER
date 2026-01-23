#ifndef AIMNET_MODULE_HPP
#define AIMNET_MODULE_HPP

#include <torch/script.h>
#include <torch/torch.h>
#include <string>

/**
 * AIMNet2 backend for ML/MM potential.
 * Supports AIMNet2 and AIMNet2-NSE models.
 * Output units: eV (converted to kcal/mol in processing).
 */

/**
 * Initialize AIMNet model.
 * @param atom_num  Pointer to number of atoms (unused, for interface consistency)
 * @param model_name  Model identifier (e.g., "aimnet2", "aimnet2nse")
 * @throws std::runtime_error if MODEL_PATH not set or model file not found
 */
void init_aim(int* atom_num, const std::string& model_name);

/**
 * Run forward pass to compute energy.
 * @param input_species  Atomic numbers array [atom_num]
 * @param input_coordinates  Coordinates array [atom_num * 3] in Angstrom
 * @param atom_num  Pointer to number of atoms
 */
void aim_forward(int* input_species, float* input_coordinates, int* atom_num);

/**
 * Process forward results to extract energy and forces.
 * @param output_energy  Output energy in kcal/mol
 * @param output_force  Output forces array [atom_num * 3] in kcal/(mol*A)
 */
void aim_process(float* output_energy, double* output_force);

#endif // AIMNET_MODULE_HPP
