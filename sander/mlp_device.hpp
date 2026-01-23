#pragma once
#include <memory>
#include <stdexcept>
#include <iostream>
#include <torch/torch.h>

/**
 * Device management for ML/MM potentials.
 * Handles GPU/CPU selection and provides global device access.
 */

extern std::unique_ptr<torch::Device> g_device;

/**
 * Set the compute device for ML models.
 * @param gpu_id  GPU device index (0-based). Falls back to CPU if CUDA unavailable.
 */
inline void set_device(int gpu_id) {
    // Invalid gpu_id: default to GPU 0
    if (gpu_id < 0) {
        std::cerr << "Warning: Invalid gpu_id=" << gpu_id
                  << ", defaulting to GPU 0" << std::endl;
        gpu_id = 0;
    }

    // Try to use CUDA
    if (torch::cuda::is_available()) {
        int device_count = torch::cuda::device_count();
        if (device_count > 0) {
            // Check if the specified GPU exists
            if (gpu_id >= device_count) {
                std::cerr << "Warning: Requested GPU " << gpu_id
                          << " but only " << device_count
                          << " GPU(s) available. Using GPU 0." << std::endl;
                gpu_id = 0;
            }
            std::cout << "ML/MM: Using CUDA device " << gpu_id << std::endl;
            g_device = std::make_unique<torch::Device>(torch::kCUDA, gpu_id);
            return;
        }
    }

    // CUDA not available or no GPUs found, fall back to CPU
    std::cerr << "Warning: CUDA not available or no GPU found, falling back to CPU" << std::endl;
    std::cout << "ML/MM: Using CPU device" << std::endl;
    g_device = std::make_unique<torch::Device>(torch::kCPU);
}

/**
 * Get the current compute device.
 * @return Reference to the global torch::Device
 */
inline const torch::Device& gdevice() {
    return *g_device;
}