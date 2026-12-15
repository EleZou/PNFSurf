#pragma once
// Same footprint as AmbiSuR's native forward/backward. Compile settings are
// fixed per process and included in extension names; every replay path shares it.
#ifndef PNFSURF_RUN_AMBISUR_TRUNC_POWER
#define PNFSURF_RUN_AMBISUR_TRUNC_POWER -2.0
#endif
#ifndef PNFSURF_RUN_AMBISUR_DISABLE_TRUNC
#define PNFSURF_RUN_AMBISUR_DISABLE_TRUNC 0
#endif
__device__ __forceinline__ float pnf_truncated_power(float power) {
    return (!PNFSURF_RUN_AMBISUR_DISABLE_TRUNC && power < PNFSURF_RUN_AMBISUR_TRUNC_POWER)
        ? power * 100.0f : power;
}
