// The tile configurations the rowwise GEMM is compiled at, one translation unit per (element, row).
#pragma once

#include <torch/all.h>

// Row: (tile M, N, K, cluster M, N, family, swap_ab). Families: ``fa`` non-persistent, ``pp``
// Pingpong, ``co`` Cooperative (the only one taking stream-K). swap_ab puts channels on tile M.
#define W8A8_FOR_EACH_SCHEDULE(F)         \
  F(64, 16, 256, 1, 1, fa, true)          \
  F(64, 64, 256, 1, 1, fa, true)          \
  F(64, 128, 256, 1, 1, fa, true)         \
  F(64, 128, 128, 2, 1, pp, false)        \
  F(128, 128, 128, 2, 1, pp, false)       \
  F(128, 128, 128, 1, 1, co, false)       \
  F(256, 128, 128, 2, 1, co, false)       \
  F(128, 16, 256, 1, 1, co, true)         \
  F(128, 64, 256, 1, 1, co, true)         \
  F(128, 128, 256, 1, 1, co, true)        \
  F(64, 64, 256, 1, 8, fa, false)

#define W8A8_SCHEDULE_NAME(TM, TN, TK, CM, CN, SCHED, SWAP) \
  #TM "x" #TN "x" #TK "_" #CM "x" #CN "_" #SCHED

#define W8A8_DECLARE_ROW(ELEM, TM, TN, TK, CM, CN, SCHED)                                       \
  torch::Tensor mm_##ELEM##_##TM##x##TN##x##TK##_##CM##x##CN##_##SCHED(                         \
      torch::Tensor const& a, torch::Tensor const& b, torch::Tensor const& a_scales,            \
      torch::Tensor const& b_scales, torch::Tensor const& workspace, bool stream_k);            \
  int64_t workspace_bytes_##ELEM##_##TM##x##TN##x##TK##_##CM##x##CN##_##SCHED(                  \
      int64_t m, int64_t n, int64_t k, int64_t device, bool stream_k);

#define W8A8_DECLARE_SCHEDULE(TM, TN, TK, CM, CN, SCHED, SWAP) \
  W8A8_DECLARE_ROW(fp8, TM, TN, TK, CM, CN, SCHED)             \
  W8A8_DECLARE_ROW(int8, TM, TN, TK, CM, CN, SCHED)

namespace kv4rl::w8a8 {

W8A8_FOR_EACH_SCHEDULE(W8A8_DECLARE_SCHEDULE)

/// The device's SM count, cached: left at zero, ``to_underlying_arguments`` would query
/// ``cudaGetDeviceProperties`` on every launch.
int sm_count(int64_t device);

}  // namespace kv4rl::w8a8
