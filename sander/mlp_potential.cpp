#include "mlp_potential.hpp"
#include "mlp_models.hpp"
#include "mlp_device.hpp"
#include "ani.hpp"
#include "mace.hpp"
#include "aimnet.hpp"
#include "spookynet.hpp"
#include "eann.hpp"

torch::jit::script::Module model;
std::unique_ptr<torch::Device> g_device = nullptr;
InitFunc initFunc = nullptr;
ForwardFunc forwardFunc = nullptr;
ProcessFunc processFunc = nullptr;

// Global storage for charge and multiplicity (used by AIMNet models)
namespace {
    float g_mlp_charge = 0.0f;
    int   g_mlp_mult = 1;
}

// Getter functions for charge and multiplicity
float get_mlp_charge() { return g_mlp_charge; }
int   get_mlp_mult()   { return g_mlp_mult; }

extern "C" {
    void init_mlp_potential(int* atom_num, const char* mlp_model, int* gpu_id) {
        set_device(*gpu_id);

        // Parse model name (supports both string names and legacy numeric IDs)
        std::string model_name = mlp::parse_model_name(mlp_model);

        if (model_name.empty()) {
            std::cerr << "Error: Unknown model: " << mlp_model << std::endl;
            std::cerr << "Available models: ani2x, ani1xnr, mace_s, mace_m, mace_l, "
                      << "egret_1s, aimnet2, aimnet2nse, spookynet, eann" << std::endl;
            return;
        }

        // Get backend type for this model
        mlp::Backend backend = mlp::get_backend(model_name);

        try {
            // Select backend based on model type
            switch (backend) {
                case mlp::Backend::ANI:
                    initFunc    = init_ani;
                    forwardFunc = ani_forward;
                    processFunc = ani_process;
                    break;

                case mlp::Backend::MACE:
                    initFunc    = init_mace;
                    forwardFunc = mace_forward;
                    processFunc = mace_process;
                    break;

                case mlp::Backend::AIMNET:
                    initFunc    = init_aim;
                    forwardFunc = aim_forward;
                    processFunc = aim_process;
                    break;

                case mlp::Backend::SPOOKYNET:
                    initFunc    = init_spooky;
                    forwardFunc = spooky_forward;
                    processFunc = spooky_process;
                    break;

                case mlp::Backend::EANN:
                    initFunc    = init_eann;
                    forwardFunc = eann_forward;
                    processFunc = eann_process;
                    break;

                default:
                    throw std::invalid_argument("Unknown backend for model: " + model_name);
            }
        } catch (const std::invalid_argument& e) {
            std::cerr << "Error: " << e.what() << std::endl;
            return;
        }

        try {
            if (initFunc) {
                initFunc(atom_num, model_name);
            } else {
                std::cerr << "Initialization error: initFunc is null." << std::endl;
            }
        } catch (const std::exception& e) {
            std::cerr << "Initialization error: " << e.what() << std::endl;
            return;
        }
    }

    void mlp_potential_forward(int* input_species, float* input_coordinates, int* atom_num) {
        if (forwardFunc) {
            forwardFunc(input_species, input_coordinates, atom_num);
        } else {
            std::cerr << "Error: forwardFunc is not initialized." << std::endl;
        }
    }

    void mlp_potential_process(float* output_energy, double* output_force) {
        if (processFunc) {
            processFunc(output_energy, output_force);
        } else {
            std::cerr << "Error: processFunc is not initialized." << std::endl;
        }
    }

    void set_mlp_charge_mult(float* charge, int* mult) {
        g_mlp_charge = *charge;
        g_mlp_mult = *mult;
    }
}
