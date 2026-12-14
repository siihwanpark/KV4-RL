#include "w8a8_gemm.cuh"
#include "schedules.cuh"

W8A8_DEFINE_SCHEDULE(int8, 128, 16, 256, 1, 1, co, true)
