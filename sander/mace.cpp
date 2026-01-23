#include <torch/script.h>
#include <torch/torch.h>
#include <iostream>
#include <vector>
#include <map>
#include <stdexcept>
#include <cstdlib>
#include <string>
#include <algorithm>
#include "mace.hpp"
#include "mlp_device.hpp"
#include "mlp_constants.hpp"
#include "mlp_models.hpp"
#include "mlp_potential.hpp"  // for get_mlp_charge(), get_mlp_mult()

extern torch::jit::script::Module model;

namespace {
    // Default atomic numbers for MACE-OFF (hardcoded)
    const std::vector<int> AtomicNumberTable_OFF = {1, 6, 7, 8, 9, 15, 16, 17, 35, 53};

    // Dynamic atomic numbers for MACE-OMOL (read from model)
    std::vector<int> g_atomic_numbers;

    // Model parameters
    double g_r_max = 5.0;       // cutoff radius
    bool g_is_omol = false;     // whether OMOL model

    c10::IValue g_output;
} // namespace

void init_mace(int* atom_num, const std::string& model_name) {
    const auto& device = gdevice();

    const char* model_env_path = std::getenv("MODEL_PATH");
    if (model_env_path == nullptr || !*model_env_path) {
        std::cerr << "Error: Environment variable MODEL_PATH is not set." << std::endl;
        throw std::runtime_error("MODEL_PATH not set");
    }

    // Get model file from model name
    std::string model_file = mlp::get_model_file(model_name);
    if (model_file.empty()) {
        std::cerr << "Error: Unknown MACE model: " << model_name << std::endl;
        throw std::runtime_error("Unknown model: " + model_name);
    }

    std::string model_path = std::string(model_env_path) + "/" + model_file;
    std::string display_name = mlp::get_display_name(model_name);

    // Check if this is OMOL model
    g_is_omol = (model_name == "maceomol");

    // Load model
    try {
        model = torch::jit::load(model_path);
        model.to(device);
        model.eval();

        // Read model metadata
        if (g_is_omol) {
            // MACE-OMOL: read atomic_numbers and r_max from model buffers
            try {
                auto atomic_numbers_t = model.attr("atomic_numbers").toTensor();
                g_atomic_numbers.clear();
                for (int64_t i = 0; i < atomic_numbers_t.size(0); ++i) {
                    g_atomic_numbers.push_back(atomic_numbers_t[i].item<int>());
                }
                g_r_max = model.attr("r_max").toTensor().item<double>();
            } catch (const c10::Error& e) {
                std::cerr << "Warning: Could not read model metadata, using defaults" << std::endl;
                g_atomic_numbers = std::vector<int>(AtomicNumberTable_OFF);
                g_r_max = 6.0;
            }
            std::cout << "Model " << display_name << " loaded successfully!"
                      << " (r_max=" << g_r_max
                      << ", elements=" << g_atomic_numbers.size() << ")\n";
        } else {
            // MACE-OFF: use hardcoded values
            g_atomic_numbers = std::vector<int>(AtomicNumberTable_OFF);
            g_r_max = 5.0;
            std::cout << "Model " << display_name << " loaded successfully!\n";
        }
    }
    catch (const c10::Error& e) {
        std::cerr << "Error: Failed to load MACE model: " << e.msg() << std::endl;
        throw;
    }
}



void calculate_edge_index_and_shifts(int* atom_num, torch::Tensor atom_coords, torch::Tensor& edge_index, torch::Tensor& shifts, double r_max_squared) {
    int n_nodes = *atom_num;
    int n_edges = 0;

    // Step 1: Calculate the number of edges
    std::vector<int> n_edges_vec(n_nodes, 0);
    #pragma omp parallel for reduction(+:n_edges)
    for (int ii = 0; ii < n_nodes; ++ii) {
        for (int jj = 0; jj < n_nodes; ++jj) {
            if (ii != jj) {
                double delx = atom_coords[ii][0].item<double>() - atom_coords[jj][0].item<double>();
                double dely = atom_coords[ii][1].item<double>() - atom_coords[jj][1].item<double>();
                double delz = atom_coords[ii][2].item<double>() - atom_coords[jj][2].item<double>();
                double rsq = delx * delx + dely * dely + delz * delz;

                if (rsq < r_max_squared) {
                    n_edges_vec[ii]++;
                    n_edges++;
                }
            }
        }
    }

    // Step 2: Build the first_edge array
    std::vector<int> first_edge(n_nodes);
    first_edge[0] = 0;
    for (int ii = 0; ii < n_nodes - 1; ++ii) {
        first_edge[ii + 1] = first_edge[ii] + n_edges_vec[ii];
    }

    // Step 3: Initialize edge_index and shifts (all zeros)
    edge_index = torch::empty({2, n_edges}, torch::dtype(torch::kInt64));
    shifts = torch::zeros({n_edges, 3}, torch::dtype(torch::kFloat64));

    // Fill edge_index
    #pragma omp parallel for
    for (int ii = 0; ii < n_nodes; ++ii) {
        int k = first_edge[ii];
        for (int jj = 0; jj < n_nodes; ++jj) {
            if (ii != jj) {
                double delx = atom_coords[ii][0].item<double>() - atom_coords[jj][0].item<double>();
                double dely = atom_coords[ii][1].item<double>() - atom_coords[jj][1].item<double>();
                double delz = atom_coords[ii][2].item<double>() - atom_coords[jj][2].item<double>();
                double rsq = delx * delx + dely * dely + delz * delz;

                if (rsq < r_max_squared) {
                    edge_index[0][k] = ii;
                    edge_index[1][k] = jj;
                    k++;
                }
            }
        }
    }
}

void mace_forward(int* input_species, float* input_coordinates, int* atom_num) {
    const auto& device = gdevice();
    const int n_atoms = *atom_num;

    // Use dynamic r_max from model
    double r_max_squared = g_r_max * g_r_max;

    // Dtype: OMOL uses float64, OFF uses float32
    auto dtype = g_is_omol ? torch::kFloat64 : torch::kFloat32;

    // Copy input coordinates to tensor
    auto coordinates = torch::empty({n_atoms, 3}, dtype);
    #pragma omp parallel for
    for (int ii = 0; ii < n_atoms; ++ii) {
        if (g_is_omol) {
            coordinates[ii][0] = static_cast<double>(input_coordinates[ii * 3 + 0]);
            coordinates[ii][1] = static_cast<double>(input_coordinates[ii * 3 + 1]);
            coordinates[ii][2] = static_cast<double>(input_coordinates[ii * 3 + 2]);
        } else {
            coordinates[ii][0] = input_coordinates[ii * 3 + 0];
            coordinates[ii][1] = input_coordinates[ii * 3 + 1];
            coordinates[ii][2] = input_coordinates[ii * 3 + 2];
        }
    }

    // Calculate edge_index and shifts
    torch::Tensor edge_index, shifts;
    calculate_edge_index_and_shifts(atom_num, coordinates, edge_index, shifts, r_max_squared);

    // Move tensors to device
    edge_index = edge_index.to(device);
    shifts = shifts.to(device);
    coordinates = coordinates.to(device);

    // OMOL needs gradient for force calculation via autograd
    if (g_is_omol) {
        coordinates.requires_grad_(true);
    }

    // One-hot encoding using dynamic atomic number table
    auto node_attrs = torch::zeros({n_atoms, static_cast<int64_t>(g_atomic_numbers.size())}, torch::dtype(torch::kFloat64));
    for (int i = 0; i < n_atoms; ++i) {
        int atomic_number = input_species[i];
        auto it = std::find(g_atomic_numbers.begin(), g_atomic_numbers.end(), atomic_number);
        if (it != g_atomic_numbers.end()) {
            int idx = it - g_atomic_numbers.begin();
            node_attrs[i][idx] = 1.0;
        } else {
            throw std::runtime_error("Unsupported atomic number: " + std::to_string(atomic_number));
        }
    }
    node_attrs = node_attrs.to(device);

    // Initialize common tensors
    auto batch = torch::zeros({n_atoms}, torch::dtype(torch::kInt64).device(device));
    auto cell = torch::zeros({3, 3}, torch::dtype(torch::kFloat64).device(device));
    auto ptr = torch::tensor({0, n_atoms}, torch::dtype(torch::kInt64).device(device));
    auto unit_shifts = torch::zeros({edge_index.size(1), 3}, torch::dtype(torch::kFloat64).device(device));

    // local_or_ghost mask (all local atoms)
    auto local_or_ghost = torch::ones({n_atoms}, torch::dtype(torch::kFloat64).device(device));

    // Prepare data_dict
    c10::Dict<std::string, torch::Tensor> data_dict;

    data_dict.insert("positions", coordinates);
    data_dict.insert("node_attrs", node_attrs);
    data_dict.insert("edge_index", edge_index);
    data_dict.insert("shifts", shifts);
    data_dict.insert("unit_shifts", unit_shifts);
    data_dict.insert("batch", batch);
    data_dict.insert("ptr", ptr);
    data_dict.insert("cell", cell);

    if (g_is_omol) {
        // MACE-OMOL specific: add total_charge and total_spin
        // total_spin = multiplicity (2S+1), e.g., 1 for singlet
        auto total_charge = torch::tensor({static_cast<double>(get_mlp_charge())},
                                          torch::dtype(torch::kFloat64).device(device));
        auto total_spin = torch::tensor({static_cast<double>(get_mlp_mult())},
                                        torch::dtype(torch::kFloat64).device(device));
        data_dict.insert("total_charge", total_charge);
        data_dict.insert("total_spin", total_spin);

        // Forward with JIT optimization disabled (critical for avoiding in-place op errors)
        // Similar to AIMNet2-NSE fix
        c10::IValue out_iv;
        {
            torch::jit::GraphOptimizerEnabledGuard guard(false);
            out_iv = model.forward({data_dict, local_or_ghost, false});  // compute_virials=false
        }
        g_output = out_iv;
    } else {
        // MACE-OFF: original interface
        auto energy = torch::tensor({0.0}, torch::dtype(torch::kFloat64).device(device));
        auto force = torch::zeros({n_atoms, 3}, torch::dtype(torch::kFloat64).device(device));
        auto weight = torch::tensor({1.0}, torch::dtype(torch::kFloat64).device(device));
        data_dict.insert("energy", energy);
        data_dict.insert("forces", force);
        data_dict.insert("weight", weight);

        g_output = model.forward({data_dict, local_or_ghost});
    }
}

void mace_process(float* output_energy, double* output_force) {
    auto output_dict = g_output.toGenericDict();

    torch::Tensor out_energy, out_forces;

    if (g_is_omol) {
        // MACE-OMOL: outputs total_energy_local and forces
        out_energy = output_dict.at("total_energy_local").toTensor();
        out_forces = output_dict.at("forces").toTensor();
    } else {
        // MACE-OFF: outputs energy and forces
        out_energy = output_dict.at("energy").toTensor();
        out_forces = output_dict.at("forces").toTensor();
    }

    // Convert forces: eV/Å → kcal/(mol·Å)
    out_forces = out_forces.cpu().to(torch::kDouble).contiguous();
    const double* forces_ptr = out_forces.data_ptr<double>();
    const int64_t n_forces = out_forces.numel();
    for (int64_t i = 0; i < n_forces; ++i) {
        output_force[i] = forces_ptr[i] * mlp::EV_TO_KCAL;
    }

    // Convert energy: eV → kcal/mol
    out_energy = out_energy.cpu();
    double energy_ev = out_energy.sum().item<double>();
    *output_energy = static_cast<float>(energy_ev * mlp::EV_TO_KCAL);
}
