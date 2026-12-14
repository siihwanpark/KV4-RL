#include "w8a8_gemm.cuh"
#include "schedules.cuh"

W8A8_DEFINE_SCHEDULE(int8, 256, 128, 128, 2, 1, co, false)
