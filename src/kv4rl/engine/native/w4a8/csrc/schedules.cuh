// The (channel tile, token tile, cluster) rows this extension compiles, one translation unit each.
#pragma once

#include <torch/all.h>

// A macro so the dispatch in w4a8_ops.cpp expands the same rows: every compiled row is reachable.
#define W4A8_FOR_EACH_SCHEDULE(F) \
  F(256, 128, 1)                  \
  F(256, 64, 1)                   \
  F(256, 32, 1)                   \
  F(256, 16, 1)                   \
  F(128, 256, 2)                  \
  F(128, 256, 1)                  \
  F(128, 128, 1)                  \
  F(128, 64, 1)                   \
  F(128, 32, 1)                   \
  F(128, 16, 1)

// Channel tiles below the cooperative schedule's 128 floor: pingpong, hence persistent-only.
#define W4A8_FOR_EACH_NARROW_SCHEDULE(F) \
  F(64, 128, 1)                          \
  F(64, 64, 1)                           \
  F(64, 32, 1)                           \
  F(64, 16, 1)

#define W4A8_FOR_EACH_TILE(F)  \
  W4A8_FOR_EACH_SCHEDULE(F)    \
  W4A8_FOR_EACH_NARROW_SCHEDULE(F)

#define W4A8_SCHEDULE_NAME(CH, TOK, CL) #CH "x" #TOK "_" #CL "x1x1"

#define W4A8_DECLARE_SCHEDULE(CH, TOK, CL)                                               \
  torch::Tensor mm_##CH##x##TOK##_##CL##x1x1(                                            \
      torch::Tensor const& A, torch::Tensor const& B, torch::Tensor const& group_scales, \
      int64_t group_size, torch::Tensor const& channel_scales,                           \
      torch::Tensor const& token_scales, torch::Tensor const& workspace, bool stream_k); \
  int64_t workspace_bytes_##CH##x##TOK##_##CL##x1x1(int64_t m, int64_t n, int64_t k,     \
                                                    int64_t device, bool stream_k);

namespace kv4rl::w4a8 {

W4A8_FOR_EACH_TILE(W4A8_DECLARE_SCHEDULE)

/// The device's SM count, cached: left at zero, ``to_underlying_arguments`` would query
/// ``cudaGetDeviceProperties`` on every launch.
int sm_count(int64_t device);

}  // namespace kv4rl::w4a8
