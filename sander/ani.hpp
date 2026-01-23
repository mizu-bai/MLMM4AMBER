#ifndef ANI_MODULE_HPP
#define ANI_MODULE_HPP

#include <torch/script.h>
#include <torch/torch.h>
#include <string>

/**
 * ANI (Accurate NeurAl networK engINe) backend for ML/MM potential.
 * Supports ANI-2x and ANI-1xnr models.
 * Output units: Hartree (converted to kcal/mol in processing).
 */

/**
 * Initialize ANI model.
 * @param atom_num  Pointer to number of atoms (unused, for interface consistency)
 * @param model_name  Model identifier (e.g., "ani2x", "ani1xnr")
 * @throws std::runtime_error if MODEL_PATH not set or model file not found
 */
void init_ani(int* atom_num, const std::string& model_name);

/**
 * Run forward pass to compute energy.
 * @param input_species  Atomic numbers array [atom_num]
 * @param input_coordinates  Coordinates array [atom_num * 3] in Angstrom
 * @param atom_num  Pointer to number of atoms
 */
void ani_forward(int* input_species, float* input_coordinates, int* atom_num);

/**
 * Process forward results to extract energy and forces.
 * @param output_energy  Output energy in kcal/mol
 * @param output_gradient  Output forces array [atom_num * 3] in kcal/(mol*A)
 */
void ani_process(float* output_energy, double* output_gradient);

#endif // ANI_MODULE_HPP
