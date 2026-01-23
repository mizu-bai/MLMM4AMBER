#ifndef FIRANN_MODULE_HPP
#define FIRANN_MODULE_HPP

#include <torch/script.h>
#include <torch/torch.h>
#include <string>

/**
 * EANN (Embedded Atom Neural Network) backend for ML/MM potential.
 * Output units: eV (converted to kcal/mol in processing).
 */

/**
 * Initialize EANN model.
 * @param atom_num  Pointer to number of atoms (unused, for interface consistency)
 * @param model_name  Model identifier (e.g., "eann")
 * @throws std::runtime_error if MODEL_PATH not set or model file not found
 */
void init_eann(int* atom_num, const std::string& model_name);

/**
 * Run forward pass to compute energy.
 * @param input_species  Atomic numbers array [atom_num]
 * @param input_coordinates  Coordinates array [atom_num * 3] in Angstrom
 * @param atom_num  Pointer to number of atoms
 */
void eann_forward(int* input_species, float* input_coordinates, int* atom_num);

/**
 * Process forward results to extract energy and forces.
 * @param output_energy  Output energy in kcal/mol
 * @param output_force  Output forces array [atom_num * 3] in kcal/(mol*A)
 */
void eann_process(float* output_energy, double* output_force);

#endif // FIRANN_MODULE_HPP
