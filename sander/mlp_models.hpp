#pragma once
#include <string>
#include <unordered_map>
#include <algorithm>
#include <cctype>
#include <iostream>

namespace mlp {

// Model backend types
enum class Backend {
    ANI,
    MACE,
    AIMNET,
    SPOOKYNET,
    EANN,
    UNKNOWN
};

// Model name to file path mapping
inline const std::unordered_map<std::string, std::string>& get_model_files() {
    static const std::unordered_map<std::string, std::string> MODEL_FILES = {
        {"ani2x",       "ani2x_model.pt"},
        {"ani1xnr",     "ani1_xnr.pt"},
        {"mace_s",      "MACE-OFF23_small.pt"},
        {"mace_m",      "MACE-OFF23_medium.pt"},
        {"mace_l",      "MACE-OFF23_large.pt"},
        {"maceomol",    "maceomol_v2.pt"},
        {"egret_1s",    "egret-s.pt"},
        {"aimnet2",     "aimnet2.jpt"},
        {"aimnet2nse",  "aimnet2nse.jpt"},
        {"spookynet",   "spookynet.pt"},
        {"eann",        "fireann2.pt"}
    };
    return MODEL_FILES;
}

// Model name to backend mapping
inline const std::unordered_map<std::string, Backend>& get_model_backends() {
    static const std::unordered_map<std::string, Backend> MODEL_BACKENDS = {
        {"ani2x",       Backend::ANI},
        {"ani1xnr",     Backend::ANI},
        {"mace_s",      Backend::MACE},
        {"mace_m",      Backend::MACE},
        {"mace_l",      Backend::MACE},
        {"maceomol",    Backend::MACE},
        {"egret_1s",    Backend::MACE},
        {"aimnet2",     Backend::AIMNET},
        {"aimnet2nse",  Backend::AIMNET},
        {"spookynet",   Backend::SPOOKYNET},
        {"eann",        Backend::EANN}
    };
    return MODEL_BACKENDS;
}

// Legacy numeric model ID to model name mapping (for backward compatibility)
inline const std::unordered_map<int, std::string>& get_legacy_model_names() {
    static const std::unordered_map<int, std::string> LEGACY_MODELS = {
        {0,  "ani2x"},
        {1,  "mace_s"},
        {2,  "ani1xnr"},
        {3,  "mace_m"},
        {4,  "mace_l"},
        {5,  "aimnet2"},
        {6,  "aimnet2nse"},
        {8,  "spookynet"},
        {9,  "eann"},
        {10, "egret_1s"},
        {11, "maceomol"}
    };
    return LEGACY_MODELS;
}

// Convert string to lowercase
inline std::string to_lower(const std::string& str) {
    std::string result = str;
    std::transform(result.begin(), result.end(), result.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    return result;
}

// Trim whitespace from string
inline std::string trim(const std::string& str) {
    size_t first = str.find_first_not_of(" \t\n\r");
    if (first == std::string::npos) return "";
    size_t last = str.find_last_not_of(" \t\n\r");
    return str.substr(first, last - first + 1);
}

// Check if string is numeric (for legacy support)
inline bool is_numeric(const std::string& str) {
    if (str.empty()) return false;
    for (char c : str) {
        if (!std::isdigit(c)) return false;
    }
    return true;
}

// Parse model name and return normalized name
// Supports both string names and legacy numeric IDs
inline std::string parse_model_name(const std::string& input) {
    std::string normalized = to_lower(trim(input));

    // Check for legacy numeric ID
    if (is_numeric(normalized)) {
        int model_id = std::stoi(normalized);
        const auto& legacy = get_legacy_model_names();
        auto it = legacy.find(model_id);
        if (it != legacy.end()) {
            return it->second;
        }
        return "";  // Unknown numeric ID
    }

    // Check if it's a valid model name
    const auto& files = get_model_files();
    if (files.find(normalized) != files.end()) {
        return normalized;
    }

    return "";  // Unknown model name
}

// Get model file path for a model name
inline std::string get_model_file(const std::string& model_name) {
    const auto& files = get_model_files();
    auto it = files.find(model_name);
    if (it != files.end()) {
        return it->second;
    }
    return "";
}

// Get backend type for a model name
inline Backend get_backend(const std::string& model_name) {
    const auto& backends = get_model_backends();
    auto it = backends.find(model_name);
    if (it != backends.end()) {
        return it->second;
    }
    return Backend::UNKNOWN;
}

// Get display name for a model
inline std::string get_display_name(const std::string& model_name) {
    static const std::unordered_map<std::string, std::string> DISPLAY_NAMES = {
        {"ani2x",       "ANI-2x"},
        {"ani1xnr",     "ANI-1xnr"},
        {"mace_s",      "MACE-OFF23(S)"},
        {"mace_m",      "MACE-OFF23(M)"},
        {"mace_l",      "MACE-OFF23(L)"},
        {"maceomol",    "MACE-OMOL"},
        {"egret_1s",    "Egret-1S"},
        {"aimnet2",     "AIMNet2"},
        {"aimnet2nse",  "AIMNet2-NSE"},
        {"spookynet",   "SpookyNet"},
        {"eann",        "EANN"}
    };

    auto it = DISPLAY_NAMES.find(model_name);
    if (it != DISPLAY_NAMES.end()) {
        return it->second;
    }
    return model_name;
}

// Print all available models
inline void print_available_models() {
    std::cout << "Available ML/MM models:\n";
    std::cout << "  String Name    | Display Name     | Backend\n";
    std::cout << "  ---------------|------------------|--------\n";

    const auto& backends = get_model_backends();
    for (const auto& [name, backend] : backends) {
        std::string backend_str;
        switch (backend) {
            case Backend::ANI:       backend_str = "ANI"; break;
            case Backend::MACE:      backend_str = "MACE"; break;
            case Backend::AIMNET:    backend_str = "AIMNet"; break;
            case Backend::SPOOKYNET: backend_str = "SpookyNet"; break;
            case Backend::EANN:      backend_str = "EANN"; break;
            default:                 backend_str = "Unknown"; break;
        }
        printf("  %-14s | %-16s | %s\n",
               name.c_str(), get_display_name(name).c_str(), backend_str.c_str());
    }
}

}  // namespace mlp
