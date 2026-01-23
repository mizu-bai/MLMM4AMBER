#ifndef MLP_POTENTIAL_HPP
#define MLP_POTENTIAL_HPP

#include <vector>
#include <string>

/**
 * ML/MM Potential Interface
 *
 * Unified C interface for machine learning potentials in Amber sander.
 * Supports multiple backends: ANI, MACE, AIMNet, SpookyNet, EANN.
 */

extern "C" {
    /**
     * Initialize MLP potential.
     * @param atom_num  Pointer to number of atoms
     * @param mlp_model  Model name (e.g., "ani2x", "mace_s", "aimnet2") or legacy numeric ID
     * @param gpu_id  GPU device ID (-1 for CPU)
     */
    void init_mlp_potential(int* atom_num, const char* mlp_model, int* gpu_id);

    /**
     * Run forward pass to compute energy.
     * @param input_species  Atomic numbers array [atom_num]
     * @param input_coordinates  Coordinates array [atom_num * 3] in Angstrom
     * @param atom_num  Pointer to number of atoms
     */
    void mlp_potential_forward(int* input_species, float* input_coordinates, int* atom_num);

    /**
     * Process forward results to extract energy and forces.
     * @param output_energy  Output energy in kcal/mol
     * @param output_force  Output forces array [atom_num * 3] in kcal/(mol*A)
     */
    void mlp_potential_process(float* output_energy, double* output_force);

    /**
     * Set system charge and multiplicity for spin-polarized calculations.
     * Required for AIMNet2-NSE models; optional for others.
     * @param charge  System charge (0 = neutral)
     * @param mult    Multiplicity 2S+1 (1 = singlet, 2 = doublet, etc.)
     */
    void set_mlp_charge_mult(float* charge, int* mult);
}

/**
 * Get the configured system charge.
 * @return System charge (default 0.0)
 */
float get_mlp_charge();

/**
 * Get the configured system multiplicity.
 * @return Multiplicity 2S+1 (default 1)
 */
int get_mlp_mult();

/**
 * Function pointer types for backend implementations.
 * Used internally to dispatch to the appropriate backend.
 */
typedef void (*InitFunc)(int*, const std::string&);   // (atom_num, model_name)
typedef void (*ForwardFunc)(int*, float*, int*);      // (species, coords, atom_num)
typedef void (*ProcessFunc)(float*, double*);          // (energy, forces)

extern InitFunc initFunc;
extern ForwardFunc forwardFunc;
extern ProcessFunc processFunc;

#endif // MLP_POTENTIAL_HPP
