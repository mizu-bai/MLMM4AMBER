#include <torch/script.h>
#include <torch/torch.h>
#include <iostream>
#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include "ani.hpp"
#include "mlp_device.hpp"
#include "mlp_constants.hpp"
#include "mlp_models.hpp"

extern torch::jit::script::Module model;

namespace {
    torch::Tensor g_energy;
    torch::Tensor g_coordinates;
    c10::intrusive_ptr<c10::ivalue::Tuple> g_outputs;
} // namespace

void init_ani(int* atom_num, const std::string& model_name)
{
    const auto& device = gdevice();

    const char* model_env_path = std::getenv("MODEL_PATH");
    if (model_env_path == nullptr || !*model_env_path) {
        std::cerr << "Error: Environment variable MODEL_PATH is not set." << std::endl;
        throw std::runtime_error("MODEL_PATH not set");
    }

    // Get model file from model name
    std::string model_file = mlp::get_model_file(model_name);
    if (model_file.empty()) {
        std::cerr << "Error: Unknown ANI model: " << model_name << std::endl;
        throw std::runtime_error("Unknown model: " + model_name);
    }

    std::string model_path = std::string(model_env_path) + "/" + model_file;
    std::string display_name = mlp::get_display_name(model_name);

    // Load model
    try {
        model = torch::jit::load(model_path);
        model.to(device);
        std::cout << "Model " << display_name << " loaded successfully!\n";
    }
    catch (const c10::Error& e) {
        std::cerr << "Error: Failed to load ANI model: " << e.msg() << std::endl;
        throw;
    }
}

void ani_forward(int* input_species, float* input_coordinates, int* atom_num) {
    const auto& device = gdevice();

    auto species = torch::from_blob(input_species, {1, *atom_num}, torch::kInt32).to(device);
    g_coordinates = torch::from_blob(input_coordinates, {1, *atom_num, 3}, torch::kFloat32)
                        .to(device)
                        .set_requires_grad(true);

    g_outputs = model.forward({species, g_coordinates}).toTuple();
}

void ani_process(float* output_energy, double* output_gradient) {
    torch::cuda::synchronize();
    g_energy = g_outputs->elements()[0].toTensor();
    g_energy.backward();
    *output_energy = g_energy.item<float>() * mlp::HARTREE_TO_KCAL;

    auto grad = g_coordinates.grad().cpu().neg() * mlp::HARTREE_TO_KCAL;

    // Copy gradient data
    std::copy(grad.data_ptr<float>(), grad.data_ptr<float>() + grad.numel(), output_gradient);
}
