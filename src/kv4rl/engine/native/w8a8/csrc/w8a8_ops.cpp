// Schedule dispatch for the 8-bit rowwise GEMMs, inside the op because the forward is traced once
// at its widest width: a Python branch would be reused by every narrower captured graph.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAFunctions.h>
#include <torch/all.h>
#include <torch/library.h>

#include <algorithm>
#include <array>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "schedules.cuh"

namespace kv4rl::w8a8 {

// Widest row count the ``m``-less ``workspace_bytes`` scan covers; not a bound on what runs, so a
// caller with wider capture widths asks per width.
static constexpr int64_t kDecodeMaxRows = 256;

struct Tile {
  int64_t rows;      // tile extent on the axis the config's first tile dimension covers
  int64_t cols;
  int64_t depth;
  int64_t cluster_rows;
  int64_t cluster_cols;
  bool swap_ab;
};

struct Choice {
  std::string schedule;
  bool stream_k;
};

enum Element : int64_t { kFp8 = 0, kInt8 = 1 };

Element element_of(std::string const& name) {
  if (name == "fp8") {
    return kFp8;
  }
  if (name == "int8") {
    return kInt8;
  }
  TORCH_CHECK(false, "unknown w8a8 element: ", name, " (fp8 | int8)");
}

/// Tuned schedules keyed by (element, rows, n, k), written at setup: a captured graph keeps what
/// ``choose`` answered. Function-local so its construction cannot race other statics.
std::map<std::array<int64_t, 4>, Choice>& tuned_table() {
  static std::map<std::array<int64_t, 4>, Choice> table;
  return table;
}

Tile tile_of(std::string const& schedule);

int64_t ceil_div(int64_t a, int64_t b) { return (a + b - 1) / b; }

int64_t round_up(int64_t a, int64_t b) { return ceil_div(a, b) * b; }

/// Output tiles a problem covers, each axis rounded up to its cluster extent; swapped configs put
/// output channels on the first axis.
int64_t tile_count(int64_t m, int64_t n, Tile tile) {
  int64_t rows = tile.swap_ab ? n : m;
  int64_t cols = tile.swap_ab ? m : n;
  return round_up(ceil_div(rows, tile.rows), tile.cluster_rows)
         * round_up(ceil_div(cols, tile.cols), tile.cluster_cols);
}

/// The swapped 256-deep tiles, narrowest token tile first; extents come from ``tile_of`` so the two
/// cannot disagree.
std::vector<std::pair<Tile, char const*>> const& swapped_tiles() {
  static std::vector<std::pair<Tile, char const*>> const tiles = [] {
    std::vector<std::pair<Tile, char const*>> rows;
    for (char const* name : {"64x16x256_1x1_fa", "64x64x256_1x1_fa", "64x128x256_1x1_fa"}) {
      rows.emplace_back(tile_of(name), name);
    }
    return rows;
  }();
  return tiles;
}

/// A tuned entry if one exists; else the narrowest swapped 256-deep tile whose output tiles fit one
/// wave, falling back to vLLM's shipped configs when none fits.
Choice choose(Element element, int64_t m, int64_t n, int64_t k) {
  auto const& table = tuned_table();
  auto measured = table.find({element, m, n, k});
  if (measured != table.end()) {
    return measured->second;
  }
  int64_t sms = sm_count(static_cast<int64_t>(c10::cuda::current_device()));
  for (auto const& [tile, schedule] : swapped_tiles()) {
    if (tile_count(m, n, tile) <= sms) {
      return {schedule, false};
    }
  }
  char const* shipped;
  if (m <= 16) {
    shipped = "64x16x256_1x1_fa";
  } else if (m <= 64) {
    shipped = "64x64x256_1x1_fa";
  } else if (m <= 128) {
    shipped = "64x128x128_2x1_pp";
  } else if (m >= 8192 && k >= 6144) {
    shipped = "256x128x128_2x1_co";
  } else {
    shipped = "128x128x128_2x1_pp";
  }
  return {shipped, false};
}

#define W8A8_TILE_ROW(TM, TN, TK, CM, CN, SCHED, SWAP)                       \
  if (schedule == W8A8_SCHEDULE_NAME(TM, TN, TK, CM, CN, SCHED, SWAP)) {     \
    return Tile{TM, TN, TK, CM, CN, SWAP};                                   \
  }

Tile tile_of(std::string const& schedule) {
  W8A8_FOR_EACH_SCHEDULE(W8A8_TILE_ROW)
  TORCH_CHECK(false, "unknown w8a8 schedule: ", schedule);
}

#define W8A8_MM_ROW(ELEM, TM, TN, TK, CM, CN, SCHED, SWAP)                                       \
  if (schedule == W8A8_SCHEDULE_NAME(TM, TN, TK, CM, CN, SCHED, SWAP)) {                         \
    return mm_##ELEM##_##TM##x##TN##x##TK##_##CM##x##CN##_##SCHED(a, b, a_scales, b_scales,      \
                                                                  workspace, stream_k);          \
  }

#define W8A8_WORKSPACE_ROW(ELEM, TM, TN, TK, CM, CN, SCHED, SWAP)                                \
  if (schedule == W8A8_SCHEDULE_NAME(TM, TN, TK, CM, CN, SCHED, SWAP)) {                         \
    return workspace_bytes_##ELEM##_##TM##x##TN##x##TK##_##CM##x##CN##_##SCHED(m, n, k, device,  \
                                                                               stream_k);        \
  }

#define W8A8_DISPATCH_MM_FP8(...) W8A8_MM_ROW(fp8, __VA_ARGS__)
#define W8A8_DISPATCH_MM_INT8(...) W8A8_MM_ROW(int8, __VA_ARGS__)
#define W8A8_DISPATCH_WORKSPACE_FP8(...) W8A8_WORKSPACE_ROW(fp8, __VA_ARGS__)
#define W8A8_DISPATCH_WORKSPACE_INT8(...) W8A8_WORKSPACE_ROW(int8, __VA_ARGS__)

torch::Tensor mm(torch::Tensor const& a, torch::Tensor const& b, torch::Tensor const& a_scales,
                 torch::Tensor const& b_scales, torch::Tensor const& workspace,
                 std::optional<std::string> maybe_schedule, std::optional<bool> maybe_stream_k) {
  Choice picked = choose(kFp8, a.size(0), b.size(1), a.size(1));
  std::string schedule = maybe_schedule.value_or(picked.schedule);
  bool stream_k = maybe_stream_k.value_or(picked.stream_k);
  W8A8_FOR_EACH_SCHEDULE(W8A8_DISPATCH_MM_FP8)
  TORCH_CHECK(false, "unknown w8a8 schedule: ", schedule);
}

/// The dtype check matters: operand pointers are reinterpreted, so a bf16 tensor would read as
/// twice as many codes and return plausible garbage.
torch::Tensor mm_int8(torch::Tensor const& a, torch::Tensor const& b,
                      torch::Tensor const& a_scales, torch::Tensor const& b_scales,
                      torch::Tensor const& workspace, std::optional<std::string> maybe_schedule,
                      std::optional<bool> maybe_stream_k) {
  TORCH_CHECK(a.dtype() == torch::kInt8 && b.dtype() == torch::kInt8,
              "kv4rl_w8a8::mm_int8 takes int8 operands, got ", a.dtype(), " and ", b.dtype());
  Choice picked = choose(kInt8, a.size(0), b.size(1), a.size(1));
  std::string schedule = maybe_schedule.value_or(picked.schedule);
  bool stream_k = maybe_stream_k.value_or(picked.stream_k);
  W8A8_FOR_EACH_SCHEDULE(W8A8_DISPATCH_MM_INT8)
  TORCH_CHECK(false, "unknown w8a8 schedule: ", schedule);
}

int64_t schedule_workspace_bytes(Element element, int64_t m, int64_t n, int64_t k, int64_t device,
                                 std::string const& schedule, bool stream_k) {
  if (element == kInt8) {
    W8A8_FOR_EACH_SCHEDULE(W8A8_DISPATCH_WORKSPACE_INT8)
  } else {
    W8A8_FOR_EACH_SCHEDULE(W8A8_DISPATCH_WORKSPACE_FP8)
  }
  TORCH_CHECK(false, "unknown w8a8 schedule: ", schedule);
}

/// Stream-K workspace bytes for an [n, k] weight: for one ``maybe_m`` call, or else the maximum
/// up to ``kDecodeMaxRows``, to reserve before capture.
int64_t workspace_bytes(int64_t n, int64_t k, std::optional<int64_t> maybe_m,
                        std::optional<std::string> maybe_schedule,
                        std::optional<bool> maybe_stream_k, std::string const& element_name) {
  Element element = element_of(element_name);
  int64_t device = static_cast<int64_t>(c10::cuda::current_device());
  if (maybe_m.has_value()) {
    Choice picked = choose(element, *maybe_m, n, k);
    return schedule_workspace_bytes(element, *maybe_m, n, k, device,
                                    maybe_schedule.value_or(picked.schedule),
                                    maybe_stream_k.value_or(picked.stream_k));
  }
  int64_t most = 0;
  for (int64_t m = 1; m <= kDecodeMaxRows; ++m) {
    Choice picked = choose(element, m, n, k);
    if (!picked.stream_k) {
      continue;
    }
    most = std::max(most,
                    schedule_workspace_bytes(element, m, n, k, device, picked.schedule, true));
  }
  return most;
}

#define W8A8_SCHEDULE_ROW_NAME(TM, TN, TK, CM, CN, SCHED, SWAP)               \
  if (!stream_k || std::string_view(#SCHED) == "co") {                        \
    names.emplace_back(W8A8_SCHEDULE_NAME(TM, TN, TK, CM, CN, SCHED, SWAP));  \
  }

/// The compiled configs in table order; for stream-K, only the cooperative rows.
std::vector<std::string> schedules(bool stream_k) {
  std::vector<std::string> names;
  W8A8_FOR_EACH_SCHEDULE(W8A8_SCHEDULE_ROW_NAME)
  return names;
}

/// Record one shape's schedule, rejecting an unknown name now rather than at the first capture.
void set_tuned_schedule(int64_t m, int64_t n, int64_t k, std::string const& schedule,
                        bool stream_k, std::string const& element) {
  tile_of(schedule);      // raises on a name no compiled row answers to
  tuned_table()[{element_of(element), m, n, k}] = Choice{schedule, stream_k};
}

void clear_tuned_schedules() { tuned_table().clear(); }

int sm_count(int64_t device) {
  static int cached[16] = {};
  TORCH_CHECK(device >= 0 && device < 16, "device ordinal out of range: ", device);
  if (cached[device] == 0) {
    cached[device] = at::cuda::getDeviceProperties(device)->multiProcessorCount;
  }
  return cached[device];
}

TORCH_LIBRARY(kv4rl_w8a8, m) {
  m.def(
      "mm(Tensor a, Tensor b, Tensor a_scales, Tensor b_scales, Tensor(a!) workspace, "
      "str? schedule, bool? stream_k) -> Tensor");
  m.def(
      "mm_int8(Tensor a, Tensor b, Tensor a_scales, Tensor b_scales, Tensor(a!) workspace, "
      "str? schedule, bool? stream_k) -> Tensor");
  m.def(
      "rotate_quantize_rowwise(Tensor x, int block) -> (Tensor, Tensor)");
  m.def(
      "workspace_bytes(int n, int k, int? m, str? schedule, bool? stream_k, "
      "str element=\"fp8\") -> int");
  m.def("schedules(bool stream_k) -> str[]");
  m.def(
      "set_tuned_schedule(int m, int n, int k, str schedule, bool stream_k, "
      "str element=\"fp8\") -> ()");
  m.def("clear_tuned_schedules() -> ()");
}

TORCH_LIBRARY_IMPL(kv4rl_w8a8, CUDA, m) {
  m.impl("mm", &mm);
  m.impl("mm_int8", &mm_int8);
}

TORCH_LIBRARY_IMPL(kv4rl_w8a8, CompositeExplicitAutograd, m) {
  m.impl("workspace_bytes", &workspace_bytes);
  m.impl("schedules", &schedules);
  m.impl("set_tuned_schedule", &set_tuned_schedule);
  m.impl("clear_tuned_schedules", &clear_tuned_schedules);
}

}  // namespace kv4rl::w8a8
