// Schedule dispatch for the w4a8 GEMM, inside the op because the forward is traced once at its
// widest width: a Python branch would be reused by every narrower captured graph.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAFunctions.h>
#include <torch/all.h>
#include <torch/library.h>

#include <algorithm>
#include <string>

#include "schedules.cuh"

namespace kv4rl::w4a8 {

// K-tiles stream-K must take off the busiest CTA to pay for its split and fp32 reduction.
static constexpr int64_t kStreamKMinSaving = 25;
// Saving above which dividing the K walk beats the 64-wide tile's halved per-CTA conversion.
static constexpr int64_t kNarrowYieldsToStreamK = 45;

struct Tile {
  int64_t channel;
  int64_t token;
  int64_t cluster;
};

struct Choice {
  std::string schedule;
  bool stream_k;
};

struct NarrowRow {
  int64_t token;
  char const* schedule;
};

#define W4A8_NARROW_ROW(CH, TOK, CL) {TOK, W4A8_SCHEDULE_NAME(CH, TOK, CL)},

/// Generated from the list that compiles the narrow rows, so the two cannot disagree.
static constexpr NarrowRow kNarrowRows[] = {W4A8_FOR_EACH_NARROW_SCHEDULE(W4A8_NARROW_ROW)};

Tile tile_of(std::string const& schedule);
int64_t schedule_workspace_bytes(int64_t m, int64_t n, int64_t k, int64_t device,
                                 std::string const& schedule, bool stream_k);

int64_t ceil_div(int64_t a, int64_t b) { return (a + b - 1) / b; }

/// Output tiles a problem covers: channel tiles rounded up to the cluster, times token tiles.
int64_t tile_count(int64_t m, int64_t n, Tile tile) {
  return ceil_div(ceil_div(n, tile.channel), tile.cluster) * tile.cluster
         * ceil_div(m, tile.token);
}

/// K-tiles the busiest CTA walks: persistent gives a CTA every K-tile of each tile it owns, stream-K
/// spreads all (tile x K-tile) work over one wave.
int64_t busiest_ktiles(int64_t m, int64_t k, int64_t n, Tile tile, bool stream_k, int64_t sms) {
  int64_t tiles = tile_count(m, n, tile);
  int64_t ktiles = ceil_div(k, 128);
  if (stream_k) {
    return ceil_div(tiles * ktiles, sms);
  }
  return ceil_div(tiles, std::min(tiles, sms)) * ktiles;
}

/// The 64-wide row to take, or nullptr: it pays while its doubled channel tiles fit the card or the
/// token axis is one tile. Among qualifying rows the smallest token tile has the deepest pipeline.
char const* narrow_schedule(int64_t m, int64_t n, int64_t sms) {
  int64_t channel_tiles = ceil_div(n, 64);
  char const* chosen = nullptr;
  int64_t chosen_token = 0;
  for (NarrowRow const& row : kNarrowRows) {
    int64_t token_tiles = ceil_div(m, row.token);
    if ((channel_tiles * token_tiles > sms && token_tiles > 1)
        || (chosen != nullptr && row.token >= chosen_token)) {
      continue;
    }
    chosen = row.schedule;
    chosen_token = row.token;
  }
  return chosen;
}

/// The cooperative tile per problem size: vLLM's heuristic (``w4a8_mm_entry.cu`` ``mm``) verbatim.
char const* heuristic_tile(int64_t m, int64_t k, int64_t n) {
  char const* schedule;
  if (m <= 16) {
    schedule = (k == 16384 && n == 18432) ? "256x16_1x1x1" : "128x16_1x1x1";
  } else if (m <= 32) {
    schedule = (k == 16384 && n == 18432) ? "256x32_1x1x1" : "128x32_1x1x1";
  } else if (m <= 64) {
    if (k == 16384 && n == 18432) {
      schedule = "256x64_1x1x1";
    } else if (n <= 8192 && k <= 8192) {
      schedule = "128x32_1x1x1";
    } else {
      schedule = "128x64_1x1x1";
    }
  } else if (m <= 128) {
    if (k == 16384 && n == 18432) {
      schedule = "256x128_1x1x1";
    } else {
      schedule = n <= 8192 ? "128x64_1x1x1" : "128x128_1x1x1";
    }
  } else if (m <= 256) {
    if (n <= 4096) {
      schedule = "128x64_1x1x1";
    } else {
      schedule = n <= 8192 ? "128x128_1x1x1" : "128x256_1x1x1";
    }
  } else if (m <= 512 && n <= 4096) {
    schedule = "128x128_1x1x1";
  } else {
    schedule = m <= 1024 ? "128x256_1x1x1" : "128x256_2x1x1";
  }
  return schedule;
}

/// Tile and scheduler family for one problem size.
Choice choose(int64_t m, int64_t k, int64_t n) {
  char const* schedule = heuristic_tile(m, k, n);
  Tile tile = tile_of(schedule);
  int64_t sms = sm_count(c10::cuda::current_device());
  int64_t saving = busiest_ktiles(m, k, n, tile, false, sms)
                   - busiest_ktiles(m, k, n, tile, true, sms);
  bool stream_k = saving >= kStreamKMinSaving;
  char const* narrow = narrow_schedule(m, n, sms);
  if (narrow != nullptr && !(stream_k && saving >= kNarrowYieldsToStreamK)) {
    return {narrow, false};
  }
  return {schedule, stream_k};
}

#define W4A8_TILE_ROW(CH, TOK, CL)                   \
  if (schedule == W4A8_SCHEDULE_NAME(CH, TOK, CL)) { \
    return Tile{CH, TOK, CL};                        \
  }

Tile tile_of(std::string const& schedule) {
  W4A8_FOR_EACH_TILE(W4A8_TILE_ROW)
  TORCH_CHECK(false, "unknown w4a8 schedule: ", schedule);
}

#define W4A8_DISPATCH_MM(CH, TOK, CL)                                                     \
  if (schedule == W4A8_SCHEDULE_NAME(CH, TOK, CL)) {                                      \
    return mm_##CH##x##TOK##_##CL##x1x1(A, B, group_scales, group_size, channel_scales,   \
                                        token_scales, workspace, stream_k);               \
  }

#define W4A8_DISPATCH_WORKSPACE(CH, TOK, CL)                                              \
  if (schedule == W4A8_SCHEDULE_NAME(CH, TOK, CL)) {                                      \
    return workspace_bytes_##CH##x##TOK##_##CL##x1x1(m, n, k, device, stream_k);          \
  }

/// Falls back to the persistent family when the reserved workspace cannot hold stream-K's partials:
/// a captured graph cannot grow the buffer, so a wider call takes the family that needs none.
Choice within_workspace(int64_t m, int64_t k, int64_t n, Choice picked, int64_t reserved) {
  if (!picked.stream_k) {
    return picked;
  }
  int64_t device = static_cast<int64_t>(c10::cuda::current_device());
  if (schedule_workspace_bytes(m, n, k, device, picked.schedule, true) <= reserved) {
    return picked;
  }
  char const* narrow = narrow_schedule(m, n, sm_count(device));
  return {narrow != nullptr ? narrow : heuristic_tile(m, k, n), false};
}

torch::Tensor mm(torch::Tensor const& A, torch::Tensor const& B,
                 torch::Tensor const& group_scales, int64_t group_size,
                 torch::Tensor const& channel_scales, torch::Tensor const& token_scales,
                 torch::Tensor const& workspace) {
  Choice picked = within_workspace(A.size(0), A.size(1), B.size(1),
                                   choose(A.size(0), A.size(1), B.size(1)), workspace.numel());
  std::string const& schedule = picked.schedule;
  bool stream_k = picked.stream_k;
  W4A8_FOR_EACH_TILE(W4A8_DISPATCH_MM)
  TORCH_CHECK(false, "unknown w4a8 schedule: ", schedule);
}

int64_t schedule_workspace_bytes(int64_t m, int64_t n, int64_t k, int64_t device,
                                 std::string const& schedule, bool stream_k) {
  W4A8_FOR_EACH_TILE(W4A8_DISPATCH_WORKSPACE)
  TORCH_CHECK(false, "unknown w4a8 schedule: ", schedule);
}

/// Largest stream-K workspace any width up to ``max_rows`` needs. Every width is walked because the
/// chosen tile changes with it, and a wider problem can need fewer partials.
int64_t reserve_bytes(int64_t n, int64_t k, int64_t max_rows) {
  int64_t device = static_cast<int64_t>(c10::cuda::current_device());
  int64_t most = 0;
  for (int64_t m = 1; m <= max_rows; ++m) {
    Choice picked = choose(m, k, n);
    if (!picked.stream_k) {
      continue;
    }
    most = std::max(most, schedule_workspace_bytes(m, n, k, device, picked.schedule, true));
  }
  return most;
}

int sm_count(int64_t device) {
  static int cached[16] = {};
  TORCH_CHECK(device >= 0 && device < 16, "device ordinal out of range: ", device);
  if (cached[device] == 0) {
    cached[device] = at::cuda::getDeviceProperties(device)->multiProcessorCount;
  }
  return cached[device];
}

TORCH_LIBRARY(kv4rl_w4a8, m) {
  m.def(
      "mm(Tensor A, Tensor B, Tensor group_scales, int group_size, Tensor channel_scales, "
      "Tensor token_scales, Tensor(a!) workspace) -> Tensor");
  m.def("reserve_bytes(int n, int k, int max_rows) -> int");
}

TORCH_LIBRARY_IMPL(kv4rl_w4a8, CUDA, m) {
  m.impl("mm", &mm);
}

TORCH_LIBRARY_IMPL(kv4rl_w4a8, CompositeExplicitAutograd, m) {
  m.impl("reserve_bytes", &reserve_bytes);
}

}  // namespace kv4rl::w4a8
