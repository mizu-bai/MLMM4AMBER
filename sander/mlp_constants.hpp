#pragma once

// Unified unit conversion constants for ML/MM potentials

namespace mlp {
    // Energy conversion factors
    constexpr double HARTREE_TO_KCAL = 627.5094740631;   // ANI models output in Hartree
    constexpr double EV_TO_KCAL = 23.060541945329;       // MACE, AIMNet, SpookyNet, EANN output in eV

    // Length conversion factors
    constexpr double BOHR_TO_ANGSTROM = 0.529177210903;
    constexpr double ANGSTROM_TO_BOHR = 1.8897259886;
}
