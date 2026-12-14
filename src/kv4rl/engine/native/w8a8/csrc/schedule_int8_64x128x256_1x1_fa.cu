#include "w8a8_gemm.cuh"
#include "schedules.cuh"

W8A8_DEFINE_SCHEDULE(int8, 64, 128, 256, 1, 1, fa, true)
