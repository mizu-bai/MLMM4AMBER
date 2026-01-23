#include <torch/script.h>
#include <torch/torch.h>
#include <iostream>
#include <vector>
#include <string>
#include <algorithm>
#include <limits>
#include <cstdlib>
#include "aimnet.hpp"
#include "mlp_device.hpp"
#include "mlp_constants.hpp"
#include "mlp_models.hpp"
#include "mlp_potential.hpp"  // for get_mlp_charge(), get_mlp_mult()

extern torch::jit::script::Module model;

namespace {

// Global cache (not thread-safe)
static c10::IValue g_out;
static int         g_lastN = 0;

// Neighbor list parameters (defaults, may be overridden from model)
static double g_cutoff    = 5.0;
static double g_cutoff_lr = 10.0;
static int    g_max_nb_sr = 128;
static int    g_max_nb_lr = 256;
// Pure CPU construction of radius neighbor list (AIMNet2 spec: nbmat [N+1, max_nb], padding=N)
torch::Tensor dense_nblist_radius_aimnet2_cpu(const torch::Tensor& coord_cpu,
                                              double cutoff, int max_nb) {
    TORCH_CHECK(!coord_cpu.is_cuda(), "coord_cpu must be on CPU");
    TORCH_CHECK(coord_cpu.dim() == 2 && coord_cpu.size(1) == 3,
                "coord shape must be [N,3]");

    const int64_t N = coord_cpu.size(0);
    const float* xyz = coord_cpu.data_ptr<float>();
    const double cutoff2 = cutoff * cutoff;

    auto nb = torch::full({N, max_nb}, (long)N, torch::dtype(torch::kInt64).device(torch::kCPU));

    for (int64_t i = 0; i < N; ++i) {
        std::vector<std::pair<float,int64_t>> neigh;
        neigh.reserve(256);
        const float xi = xyz[3*i + 0];
        const float yi = xyz[3*i + 1];
        const float zi = xyz[3*i + 2];
        for (int64_t j = 0; j < N; ++j) {
            if (i == j) continue;
            float dx = xi - xyz[3*j + 0];
            float dy = yi - xyz[3*j + 1];
            float dz = zi - xyz[3*j + 2];
            float r2 = dx*dx + dy*dy + dz*dz;
            if ((double)r2 < cutoff2) {
                neigh.emplace_back(r2, j);
            }
        }
        std::sort(neigh.begin(), neigh.end(),
                  [](const auto& a, const auto& b){ return a.first < b.first; });
        const int kmax = std::min<int>(max_nb, (int)neigh.size());
        if (kmax > 0) {
            auto row = nb[i].data_ptr<int64_t>();
            for (int k = 0; k < kmax; ++k) row[k] = neigh[k].second;
        }
    }

    auto virtual_row = torch::full({1, max_nb}, (long)N, torch::dtype(torch::kInt64).device(torch::kCPU));
    return torch::cat({nb, virtual_row}, /*dim=*/0).contiguous();  // [N+1, max_nb]
}

// Read cutoff / cutoff_lr from model (if not present, keep default or set to 2*cutoff)
void try_load_cutoffs_from_model() {
    try {
        auto cut = model.attr("cutoff");  // 可能是 double/int
        if (cut.isDouble()) g_cutoff = cut.toDouble();
        else if (cut.isInt()) g_cutoff = static_cast<double>(cut.toInt());
    } catch (...) { /* ignore */ }

    try {
        auto cutlr = model.attr("cutoff_lr");
        if (cutlr.isDouble()) g_cutoff_lr = cutlr.toDouble();
        else if (cutlr.isInt()) g_cutoff_lr = static_cast<double>(cutlr.toInt());
    } catch (...) {
        g_cutoff_lr = 2.0 * g_cutoff;
    }
}

} // namespace


// ----------------- C interface implementation -----------------

void init_aim(int* /*atom_num*/, const std::string& model_name) {
    const auto& device = gdevice();

    const char* model_env_path = std::getenv("MODEL_PATH");
    if (model_env_path == nullptr || !*model_env_path) {
        std::cerr << "Error: Environment variable MODEL_PATH is not set." << std::endl;
        throw std::runtime_error("MODEL_PATH not set");
    }

    // Get model file from model name
    std::string model_file = mlp::get_model_file(model_name);
    if (model_file.empty()) {
        std::cerr << "Error: Unknown AIMNet model: " << model_name << std::endl;
        throw std::runtime_error("Unknown model: " + model_name);
    }

    std::string model_path = std::string(model_env_path) + "/" + model_file;
    std::string display_name = mlp::get_display_name(model_name);

    try {
        model = torch::jit::load(model_path);
        model.to(device);
        model.eval();
        try_load_cutoffs_from_model();
        std::cout << "Model " << display_name << " loaded successfully!"
                  << " (cutoff=" << g_cutoff
                  << ", cutoff_lr=" << g_cutoff_lr << ")"
                  << std::endl;
    } catch (const c10::Error& e) {
        std::cerr << "Error: Failed to load AIMNet model: " << e.msg() << std::endl;
        throw;
    }
}

void aim_forward(int* input_species, float* input_coordinates, int* atom_num) {
    using torch::indexing::Slice;

    g_lastN = *atom_num;
    const auto& device = gdevice();

    // numbers: int32 input -> int64 (clone owns memory)
    auto numbers_i32 = torch::from_blob(input_species, {g_lastN}, torch::kInt32).clone(); // CPU
    auto numbers     = numbers_i32.to(torch::kInt64);                                     // CPU

    // coord: [N,3] float32 (clone owns memory)
    auto coord_cpu = torch::from_blob(input_coordinates, {g_lastN, 3}, torch::kFloat32).clone(); // CPU

    // Neighbor lists (built on CPU, then moved to device)
    auto nb_sr_cpu = dense_nblist_radius_aimnet2_cpu(coord_cpu, g_cutoff,    g_max_nb_sr); // [N+1, M1]
    auto nb_lr_cpu = dense_nblist_radius_aimnet2_cpu(coord_cpu, g_cutoff_lr, g_max_nb_lr); // [N+1, M2]

    auto nb_sr_mask_cpu = (nb_sr_cpu == g_lastN);
    auto nb_lr_mask_cpu = (nb_lr_cpu == g_lastN);

    // Pad coord/numbers/mol_idx to N+1 (on device)
    auto coord_dev = coord_cpu.to(device);
    auto pad_row_f = torch::zeros({1,3}, coord_dev.options());
    coord_dev = torch::cat({coord_dev, pad_row_f}, 0).contiguous(); // [N+1,3]
    coord_dev.requires_grad_(true);                                  // needed for force calculation
    coord_dev = coord_dev * 1.0;  // Make non-leaf to allow in-place ops in model (e.g. mask_i_)

    auto numbers_dev = numbers.to(device);
    auto last_num    = numbers_dev.index({Slice(g_lastN - 1, g_lastN)}).clone(); // [1]
    numbers_dev      = torch::cat({numbers_dev, last_num}, 0).contiguous();      // [N+1]

    auto mol_idx = torch::zeros({g_lastN + 1}, torch::dtype(torch::kInt64).device(device)).contiguous();

    // Get charge and multiplicity from global state (set via set_mlp_charge_mult)
    auto charge = torch::tensor({get_mlp_charge()},
                                torch::dtype(torch::kFloat32).device(device)).contiguous(); // [1]
    auto mult = torch::tensor({static_cast<float>(get_mlp_mult())},
                              torch::dtype(torch::kFloat32).device(device)).contiguous();   // [1]

    // nb and mask moved to device (explicit contiguous)
    auto nb_sr      = nb_sr_cpu.to(device).contiguous();
    auto nb_lr      = nb_lr_cpu.to(device).contiguous();
    auto nb_mask_sr = nb_sr_mask_cpu.to(torch::kBool).to(device).contiguous();
    auto nb_mask_lr = nb_lr_mask_cpu.to(torch::kBool).to(device).contiguous();

    // Assemble data dict (key names match .jpt expectations)
    c10::Dict<std::string, torch::Tensor> data;
    data.insert("coord",          coord_dev);
    data.insert("numbers",        numbers_dev);
    data.insert("charge",         charge);       // [1] - system charge
    data.insert("mult",           mult);         // [1] - multiplicity (required for NSE models)
    data.insert("mol_idx",        mol_idx);

    data.insert("nbmat",          nb_sr);
    data.insert("nb_pad_mask",    nb_mask_sr);
    data.insert("nbmat_lr",       nb_lr);
    data.insert("nb_pad_mask_lr", nb_mask_lr);

    // forward - disable JIT graph optimization to match Python's torch.jit.optimized_execution(False)
    // This is critical for NSE models to avoid in-place operation errors in mask_i_
    c10::IValue out_iv;
    {
        torch::jit::GraphOptimizerEnabledGuard guard(false);
        out_iv = model.forward({data});
    }

    // Get energy (sum if multiple scalars) and compute forces = -dE/dR
    auto out_dict  = out_iv.toGenericDict();
    TORCH_CHECK(out_dict.contains("energy"), "AIMNet output dict has no key 'energy'");
    auto energy_T  = out_dict.at("energy").toTensor();
    if (energy_T.numel() > 1) energy_T = energy_T.sum();

    auto grads = torch::autograd::grad({energy_T}, {coord_dev},
                                       /*grad_outputs=*/{}, /*retain_graph=*/false,
                                       /*create_graph=*/false, /*allow_unused=*/false);
    auto forces_all = -grads[0];  // [N+1,3]
    auto forces     = forces_all.index({Slice(0, g_lastN), Slice()}).contiguous(); // [N,3]

    // Keep only energy/forces for aim_process to use
    c10::Dict<std::string, torch::Tensor> pack;
    pack.insert("energy", energy_T);
    pack.insert("forces", forces);
    g_out = pack;
}

void aim_process(float* output_energy, double* output_force) {
    TORCH_CHECK(!g_out.isNone(), "aim_process called before aim_forward produced output.");
    auto dict = g_out.toGenericDict();

    // forces: eV/Å → kcal/(mol·Å)
    auto F = dict.at("forces").toTensor().cpu().to(torch::kDouble).contiguous();
    const double* src = F.data_ptr<double>();
    const int64_t n   = F.numel();
    for (int64_t i = 0; i < n; ++i) {
        output_force[i] = src[i] * mlp::EV_TO_KCAL;
    }

    // energy: eV → kcal/mol
    auto E = dict.at("energy").toTensor().cpu();
    *output_energy = static_cast<float>(E.item<double>() * mlp::EV_TO_KCAL);
}