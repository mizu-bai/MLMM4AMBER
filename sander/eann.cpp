#include <torch/script.h>
#include <torch/torch.h>
#include <iostream>
#include <vector>
#include <string>
#include <cstdlib>
#include <algorithm>
#include <cmath>
#include "eann.hpp"
#include "mlp_device.hpp"
#include "mlp_constants.hpp"
#include "mlp_models.hpp"

extern torch::jit::script::Module model;

namespace {
static c10::IValue g_out;
static int g_lastN = 0;

// Build neighbor pairs based on coordinates; output:
//   atom_index: linear [i0,j0,i1,j1,...] (length 2E)
//   neigh_list: [j0,j1,...] (length E)
inline void build_neighbor_pairs(const float* xyz, int N, double cutoff,
                                 std::vector<int64_t>& atom_index,
                                 std::vector<int64_t>& neigh_list) {
    const double r2cut = cutoff * cutoff;
    atom_index.clear();
    neigh_list.clear();
    atom_index.reserve(static_cast<size_t>(N) * 64);
    neigh_list.reserve(static_cast<size_t>(N) * 64);

    for (int i = 0; i < N; ++i) {
        const double xi = xyz[3*i + 0];
        const double yi = xyz[3*i + 1];
        const double zi = xyz[3*i + 2];
        for (int j = 0; j < N; ++j) {
            if (j == i) continue;
            const double dx = xi - xyz[3*j + 0];
            const double dy = yi - xyz[3*j + 1];
            const double dz = zi - xyz[3*j + 2];
            const double r2 = dx*dx + dy*dy + dz*dz;
            if (r2 < r2cut) {
                atom_index.push_back(i);
                atom_index.push_back(j);
                neigh_list.push_back(j);
            }
        }
    }
}

} // namespace


// ----------------- init -----------------

void init_eann(int* /*atom_num*/, const std::string& model_name) {
    const auto& device = gdevice();

    const char* model_env_path = std::getenv("MODEL_PATH");
    if (model_env_path == nullptr || !*model_env_path) {
        std::cerr << "Error: Environment variable MODEL_PATH is not set." << std::endl;
        throw std::runtime_error("MODEL_PATH not set");
    }

    // Get model file from model name
    std::string model_file = mlp::get_model_file(model_name);
    if (model_file.empty()) {
        std::cerr << "Error: Unknown EANN model: " << model_name << std::endl;
        throw std::runtime_error("Unknown model: " + model_name);
    }

    std::string model_path = std::string(model_env_path) + "/" + model_file;
    std::string display_name = mlp::get_display_name(model_name);

    try {
        model = torch::jit::load(model_path);
        model.to(device);
        model.eval();

        // Sync device/dtype attributes if available
        try { model.setattr("device", c10::Device(device.type(), device.index())); } catch (...) {}
        try { model.setattr("dtype",  c10::ScalarType::Float); } catch (...) {}

        std::cout << "Model " << display_name << " loaded successfully!"
                  << " on " << (device.is_cuda() ? ("cuda:" + std::to_string(device.index())) : "cpu")
                  << std::endl;
    } catch (const c10::Error& e) {
        std::cerr << "Error: Failed to load EANN model: " << e.msg() << std::endl;
        throw;
    }
}


// ----------------- forward -----------------

void eann_forward(int* input_species, float* input_coordinates, int* atom_num) {
    g_lastN = *atom_num;
    auto device = gdevice();

    // Optional: force CPU via environment variable (for debugging)
    if (const char* f = std::getenv("EANN_FORCE_CPU"); f && *f == '1') {
        device = torch::Device(torch::kCPU);
    }

    // R: [N,3] float32
    auto R = torch::from_blob(input_coordinates, {g_lastN, 3}, torch::kFloat32)
                 .clone()                 // owns memory
                 .to(device)
                 .contiguous();

    // local_species: [N] int64 (0-based type; if atomic number is passed, use Z-1)
    std::vector<int64_t> h_species(g_lastN);
    for (int i = 0; i < g_lastN; ++i) {
        h_species[i] = static_cast<int64_t>(input_species[i]) - 1;
        if (h_species[i] < 0) h_species[i] = 0;
    }
    auto local_species = torch::from_blob(h_species.data(), {g_lastN}, torch::kInt64)
                             .clone()
                             .to(device)
                             .contiguous();

    // ef: [3] float32 (no external field -> zero)
    auto ef = torch::zeros({3}, torch::dtype(torch::kFloat32).device(device)).contiguous();

    // Neighbor list (cutoff=5 Angstrom)
    std::vector<int64_t> atom_index_lin, neigh_list_vec;
    build_neighbor_pairs(input_coordinates, g_lastN, /*cutoff=*/5.0, atom_index_lin, neigh_list_vec);
    const int64_t E = static_cast<int64_t>(neigh_list_vec.size());

    auto atom_index_E2 = torch::from_blob(atom_index_lin.data(), {E, 2}, torch::kInt64)
                             .clone()
                             .to(device)
                             .contiguous();
    auto atom_index_2E = atom_index_E2.permute({1, 0}).contiguous(); // [2, E]

    auto neigh_list_T  = torch::from_blob(neigh_list_vec.data(), {E}, torch::kInt64)
                             .clone()
                             .to(device)
                             .contiguous();

    // forward(cart, ef, atom_index, local_species, neigh_list)
    std::vector<torch::jit::IValue> inputs;
    inputs.emplace_back(R);
    inputs.emplace_back(ef);
    inputs.emplace_back(atom_index_2E);
    inputs.emplace_back(local_species);
    inputs.emplace_back(neigh_list_T);

    g_out = model.forward(inputs);
}


// ----------------- process -----------------

void eann_process(float* output_energy, double* output_force) {
    auto out = g_out;
    if (!out.isTuple()) {
        throw std::runtime_error("EANN forward did not return a tuple");
    }

    auto tup = out.toTuple();
    const auto& elems = tup->elements();
    if (elems.size() < 2) {
        throw std::runtime_error("EANN forward must return at least (energy, forces)");
    }

    // energy: eV → kcal/mol
    auto E = elems[0].toTensor().cpu();
    *output_energy = static_cast<float>(E.item<double>() * mlp::EV_TO_KCAL);

    // forces: [N,3] eV/Å → kcal/(mol·Å)
    auto F = elems[1].toTensor().cpu().to(torch::kDouble).contiguous();
    const double* src = F.data_ptr<double>();
    const int64_t n   = F.numel();
    for (int64_t i = 0; i < n; ++i) {
        output_force[i] = src[i] * mlp::EV_TO_KCAL;
    }
}
