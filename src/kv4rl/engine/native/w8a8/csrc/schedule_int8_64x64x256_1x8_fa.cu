#include "w8a8_gemm.cuh"
#include "schedules.cuh"

W8A8_DEFINE_SCHEDULE(int8, 64, 64, 256, 1, 8, fa, false)
