#include <torch/script.h>
#include <torch/torch.h>
#include <iostream>
#include <vector>
#include <string>
#include <cstdlib>
#include "spookynet.hpp"
#include "mlp_device.hpp"
#include "mlp_constants.hpp"
#include "mlp_models.hpp"

extern torch::jit::script::Module model;

namespace {
static c10::IValue g_out;
static int g_lastN = 0;
} // namespace

// ----------------- C interface implementation -----------------

void init_spooky(int* /*atom_num*/, const std::string& model_name) {
    const auto& device = gdevice();

    const char* model_env_path = std::getenv("MODEL_PATH");
    if (model_env_path == nullptr || !*model_env_path) {
        std::cerr << "Error: Environment variable MODEL_PATH is not set." << std::endl;
        throw std::runtime_error("MODEL_PATH not set");
    }

    // Get model file from model name
    std::string model_file = mlp::get_model_file(model_name);
    if (model_file.empty()) {
        std::cerr << "Error: Unknown SpookyNet model: " << model_name << std::endl;
        throw std::runtime_error("Unknown model: " + model_name);
    }

    std::string model_path = std::string(model_env_path) + "/" + model_file;
    std::string display_name = mlp::get_display_name(model_name);

    try {
        model = torch::jit::load(model_path);
        model.to(device);
        model.eval();
        std::cout << "Model " << display_name << " loaded successfully!\n";
    } catch (const c10::Error& e) {
        std::cerr << "Error: Failed to load SpookyNet model: " << e.msg() << std::endl;
        throw;
    }
}

void spooky_forward(int* input_species, float* input_coordinates, int* atom_num) {
    g_lastN = *atom_num;
    const auto& device = gdevice();

    // Z: int -> int64
    auto Z_i32 = torch::from_blob(input_species, {g_lastN}, torch::kInt32).clone(); // CPU-owning
    auto Z     = Z_i32.to(torch::kInt64).to(device);

    // R: [N,3] float32
    auto R_cpu = torch::from_blob(input_coordinates, {g_lastN, 3}, torch::kFloat32).clone(); // CPU-owning
    auto R     = R_cpu.to(device);

    // Q, S: scalar or [1] both work, using [1] float32 here
    auto Q = torch::tensor({0.0f}, torch::dtype(torch::kFloat32).device(device));
    auto S = torch::tensor({0.0f}, torch::dtype(torch::kFloat32).device(device));

    // Call TorchScript: forward(Z, Q, S, R); create_graph uses default
    g_out = model.forward({Z, Q, S, R});
}

void spooky_process(float* output_energy, double* output_force) {
    auto tup = g_out.toTuple();
    const auto& elems = tup->elements();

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
