// The 8-bit rowwise Hopper GEMM of vllm/csrc/quantization/w8a8/cutlass/c3x, with the operand grid,
// the tile configuration and the tile scheduler lifted into template parameters and the workspace
// handed in by the caller.
#pragma once

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/all.h>

#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/gemm/kernel/tile_scheduler.hpp"
#include "cutlass/util/packed_stride.hpp"

#include "cutlass_extensions/common.hpp"
#include "cutlass_extensions/epilogue/scaled_mm_epilogues_c3x.hpp"

#include "schedules.cuh"

namespace kv4rl::w8a8 {

using namespace cute;

using ElementD = cutlass::bfloat16_t;
using ElementC = ElementD;

/// Operand grids: e4m3 accumulates in fp32, int8 exactly in int32. ``fast_accum`` is an fp8-only
/// mainloop option, so int8 takes the plain kernel of each family.
struct Fp8Operand {
  using ElementAB = cutlass::float_e4m3_t;
  using ElementAcc = float;
  static constexpr bool fast_accum = true;
};

struct Int8Operand {
  using ElementAB = int8_t;
  using ElementAcc = int32_t;
  static constexpr bool fast_accum = false;
};

// The tags the schedule table's rows name.
using Operand_fp8 = Fp8Operand;
using Operand_int8 = Int8Operand;

using LayoutA = cutlass::layout::RowMajor;
using LayoutA_T = typename cutlass::layout::LayoutTranspose<LayoutA>::type;
using LayoutB = cutlass::layout::ColumnMajor;
using LayoutB_T = typename cutlass::layout::LayoutTranspose<LayoutB>::type;
using LayoutD = cutlass::layout::RowMajor;
using LayoutD_T = typename cutlass::layout::LayoutTranspose<LayoutD>::type;

static constexpr int AlignmentCD = 128 / cutlass::sizeof_bits<ElementD>::value;

/// Only the cooperative family may take stream-K: the plain TMA kernel asserts a void or persistent
/// scheduler and Pingpong rejects StreamK.
struct FastAccumSchedule {
  template <class Operand>
  using Kernel = conditional_t<Operand::fast_accum,
                               cutlass::gemm::KernelTmaWarpSpecializedFP8FastAccum,
                               cutlass::gemm::KernelTmaWarpSpecialized>;
  using Epilogue = cutlass::epilogue::TmaWarpSpecialized;
  static constexpr bool takes_stream_k = false;
};

struct PingpongSchedule {
  template <class Operand>
  using Kernel = conditional_t<Operand::fast_accum,
                               cutlass::gemm::KernelTmaWarpSpecializedPingpongFP8FastAccum,
                               cutlass::gemm::KernelTmaWarpSpecializedPingpong>;
  using Epilogue = cutlass::epilogue::TmaWarpSpecialized;
  static constexpr bool takes_stream_k = false;
};

struct CooperativeSchedule {
  template <class Operand>
  using Kernel = conditional_t<Operand::fast_accum,
                               cutlass::gemm::KernelTmaWarpSpecializedCooperativeFP8FastAccum,
                               cutlass::gemm::KernelTmaWarpSpecializedCooperative>;
  using Epilogue = cutlass::epilogue::TmaWarpSpecializedCooperative;
  static constexpr bool takes_stream_k = true;
};

// The tags the schedule table's rows name.
using Schedule_fa = FastAccumSchedule;
using Schedule_pp = PingpongSchedule;
using Schedule_co = CooperativeSchedule;

template <class Operand, class TileShape_, class ClusterShape_, class Schedule, bool swap_ab,
          class TileSchedulerTag>
struct W8A8GemmKernel {
  using TileShape = TileShape_;
  using ClusterShape = ClusterShape_;
  using ElementAB = typename Operand::ElementAB;
  using ElementAcc = typename Operand::ElementAcc;
  using KernelSchedule = typename Schedule::template Kernel<Operand>;

  static constexpr int AlignmentAB = 128 / cutlass::sizeof_bits<ElementAB>::value;

  using Epilogue = vllm::c3x::ScaledEpilogue<ElementAcc, ElementD, TileShape>;
  using EVTCompute = typename Epilogue::EVTCompute;

  using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, TileShape, ClusterShape,
      cutlass::epilogue::collective::EpilogueTileAuto, ElementAcc, float, ElementC,
      conditional_t<swap_ab, LayoutD_T, LayoutD>, AlignmentCD, ElementD,
      conditional_t<swap_ab, LayoutD_T, LayoutD>, AlignmentCD, typename Schedule::Epilogue,
      EVTCompute>::CollectiveOp;

  using Stages = typename cutlass::gemm::collective::StageCountAutoCarveout<
      static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>;

  using CollectiveMainloop = conditional_t<
      swap_ab,
      typename cutlass::gemm::collective::CollectiveBuilder<
          cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, ElementAB, LayoutB_T, AlignmentAB,
          ElementAB, LayoutA_T, AlignmentAB, ElementAcc, TileShape, ClusterShape, Stages,
          KernelSchedule>::CollectiveOp,
      typename cutlass::gemm::collective::CollectiveBuilder<
          cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, ElementAB, LayoutA, AlignmentAB,
          ElementAB, LayoutB, AlignmentAB, ElementAcc, TileShape, ClusterShape, Stages,
          KernelSchedule>::CollectiveOp>;

  using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
      cute::Shape<int, int, int, int>, CollectiveMainloop, CollectiveEpilogue, TileSchedulerTag>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;

  using StrideA = typename GemmKernel::StrideA;
  using StrideB = typename GemmKernel::StrideB;
  using StrideC = typename GemmKernel::StrideC;
  using Args = typename Gemm::Arguments;
  using SchedulerArguments = typename GemmKernel::TileSchedulerArguments;

  static constexpr bool kStreamK =
      cute::is_same_v<TileSchedulerTag, cutlass::gemm::StreamKScheduler>;

  /// Deterministic (turnstile) reduction keeps graph replays bitwise stable. StreamK decomposition
  /// is forced: CUTLASS's heuristic often declines to split, silently aliasing persistent.
  static SchedulerArguments scheduler_args() {
    SchedulerArguments args{};
    if constexpr (kStreamK) {
      args.reduction_mode = cutlass::gemm::kernel::detail::ReductionMode::Deterministic;
      args.decomposition_mode = cutlass::gemm::kernel::detail::DecompositionMode::StreamK;
    }
    return args;
  }

  static cutlass::KernelHardwareInfo hardware_info(int device) {
    cutlass::KernelHardwareInfo info;
    info.device_id = device;
    info.sm_count = sm_count(device);
    return info;
  }

  /// Swapped configs solve the transpose: tile M walks output channels and tokens land on N.
  static cute::Shape<int, int, int, int> problem_shape(int m, int n, int k) {
    return swap_ab ? cute::make_shape(n, m, k, 1) : cute::make_shape(m, n, k, 1);
  }

  /// Host-side size of the scheduler's partials and barriers (zero when persistent); only shape,
  /// hardware info and scheduler arguments are read, so operand arguments stay default.
  static int64_t workspace_size(int m, int n, int k, int device) {
    Args args;
    args.mode = cutlass::gemm::GemmUniversalMode::kGemm;
    args.problem_shape = problem_shape(m, n, k);
    args.hw_info = hardware_info(device);
    args.scheduler = scheduler_args();
    return static_cast<int64_t>(Gemm::get_workspace_size(args));
  }

  /// ``a`` [m, k] row-major @ ``b`` [k, n] column-major, scaled per token and per channel; under
  /// swap_ab the scale arguments swap along with the operands.
  static torch::Tensor mm(torch::Tensor const& a, torch::Tensor const& b,
                          torch::Tensor const& a_scales, torch::Tensor const& b_scales,
                          torch::Tensor const& workspace) {
    int m = a.size(0);
    int k = a.size(1);
    int n = b.size(1);

    const at::cuda::OptionalCUDAGuard device_guard(device_of(a));
    auto device = a.device();
    auto stream = at::cuda::getCurrentCUDAStream(device.index());
    torch::Tensor out =
        torch::empty({m, n}, torch::TensorOptions().dtype(torch::kBFloat16).device(device));

    auto a_ptr = static_cast<ElementAB const*>(a.const_data_ptr());
    auto b_ptr = static_cast<ElementAB const*>(b.const_data_ptr());
    auto out_ptr = static_cast<ElementD*>(out.data_ptr());

    StrideA a_stride = cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(m, k, 1));
    StrideB b_stride = cutlass::make_cute_packed_stride(StrideB{}, cute::make_shape(n, k, 1));
    StrideC c_stride = cutlass::make_cute_packed_stride(
        StrideC{}, swap_ab ? cute::make_shape(n, m, 1) : cute::make_shape(m, n, 1));

    typename GemmKernel::MainloopArguments mainloop_args =
        swap_ab ? typename GemmKernel::MainloopArguments{b_ptr, b_stride, a_ptr, a_stride}
                : typename GemmKernel::MainloopArguments{a_ptr, a_stride, b_ptr, b_stride};
    typename GemmKernel::EpilogueArguments epilogue_args{
        swap_ab ? Epilogue::prepare_args(b_scales, a_scales)
                : Epilogue::prepare_args(a_scales, b_scales),
        out_ptr, c_stride, out_ptr, c_stride};

    Args args{cutlass::gemm::GemmUniversalMode::kGemm,
              problem_shape(m, n, k),
              mainloop_args,
              epilogue_args,
              hardware_info(device.index()),
              scheduler_args()};

    size_t needed = Gemm::get_workspace_size(args);
    TORCH_CHECK(static_cast<size_t>(workspace.numel()) >= needed, "w8a8 stream-K workspace is ",
                workspace.numel(), " B but this call needs ", needed,
                " B; it is sized once at setup and a captured graph cannot grow it");

    Gemm gemm;
    CUTLASS_CHECK(gemm.can_implement(args));
    CUTLASS_CHECK(gemm.initialize(args, workspace.data_ptr(), stream));
    CUTLASS_CHECK(gemm.run(stream));
    return out;
  }
};

/// The stream-K arm of a row, specialized because an ``if constexpr`` in the plain entry point would
/// still instantiate the StreamK kernels the non-cooperative families static_assert against.
template <class Operand, class TileShape, class ClusterShape, class Schedule, bool swap_ab,
          bool takes_stream_k = Schedule::takes_stream_k>
struct StreamKRow {
  static torch::Tensor mm(torch::Tensor const&, torch::Tensor const&, torch::Tensor const&,
                          torch::Tensor const&, torch::Tensor const&) {
    TORCH_CHECK(false, "this schedule's warp-specialization family cannot carry stream-K");
  }
  static int64_t workspace_size(int, int, int, int) {
    TORCH_CHECK(false, "this schedule's warp-specialization family cannot carry stream-K");
  }
};

template <class Operand, class TileShape, class ClusterShape, class Schedule, bool swap_ab>
struct StreamKRow<Operand, TileShape, ClusterShape, Schedule, swap_ab, true> {
  using Kernel = W8A8GemmKernel<Operand, TileShape, ClusterShape, Schedule, swap_ab,
                                cutlass::gemm::StreamKScheduler>;

  static torch::Tensor mm(torch::Tensor const& a, torch::Tensor const& b,
                          torch::Tensor const& a_scales, torch::Tensor const& b_scales,
                          torch::Tensor const& workspace) {
    return Kernel::mm(a, b, a_scales, b_scales, workspace);
  }
  static int64_t workspace_size(int m, int n, int k, int device) {
    return Kernel::workspace_size(m, n, k, device);
  }
};

}  // namespace kv4rl::w8a8

// The two entry points one (operand grid, row) pair contributes, selected at run time by
// ``stream_k``; a row that cannot take stream-K raises rather than silently serving persistent.
#define W8A8_DEFINE_SCHEDULE(ELEM, TM, TN, TK, CM, CN, SCHED, SWAP)                               \
  namespace kv4rl::w8a8 {                                                                          \
  using Tile_##ELEM##_##TM##x##TN##x##TK##_##CM##x##CN##_##SCHED =                                \
      cute::Shape<cute::Int<TM>, cute::Int<TN>, cute::Int<TK>>;                                   \
  using Cluster_##ELEM##_##TM##x##TN##x##TK##_##CM##x##CN##_##SCHED =                             \
      cute::Shape<cute::Int<CM>, cute::Int<CN>, cute::_1>;                                        \
  using Persistent_##ELEM##_##TM##x##TN##x##TK##_##CM##x##CN##_##SCHED =                          \
      W8A8GemmKernel<Operand_##ELEM, Tile_##ELEM##_##TM##x##TN##x##TK##_##CM##x##CN##_##SCHED,    \
                     Cluster_##ELEM##_##TM##x##TN##x##TK##_##CM##x##CN##_##SCHED,                 \
                     Schedule_##SCHED, SWAP, cutlass::gemm::PersistentScheduler>;                 \
  using StreamK_##ELEM##_##TM##x##TN##x##TK##_##CM##x##CN##_##SCHED =                             \
      StreamKRow<Operand_##ELEM, Tile_##ELEM##_##TM##x##TN##x##TK##_##CM##x##CN##_##SCHED,        \
                 Cluster_##ELEM##_##TM##x##TN##x##TK##_##CM##x##CN##_##SCHED, Schedule_##SCHED,   \
                 SWAP>;                                                                           \
  torch::Tensor mm_##ELEM##_##TM##x##TN##x##TK##_##CM##x##CN##_##SCHED(                           \
      torch::Tensor const& a, torch::Tensor const& b, torch::Tensor const& a_scales,              \
      torch::Tensor const& b_scales, torch::Tensor const& workspace, bool stream_k) {             \
    if (stream_k) {                                                                               \
      return StreamK_##ELEM##_##TM##x##TN##x##TK##_##CM##x##CN##_##SCHED::mm(                     \
          a, b, a_scales, b_scales, workspace);                                                   \
    }                                                                                             \
    return Persistent_##ELEM##_##TM##x##TN##x##TK##_##CM##x##CN##_##SCHED::mm(                    \
        a, b, a_scales, b_scales, workspace);                                                     \
  }                                                                                               \
  int64_t workspace_bytes_##ELEM##_##TM##x##TN##x##TK##_##CM##x##CN##_##SCHED(                    \
      int64_t m, int64_t n, int64_t k, int64_t device, bool stream_k) {                           \
    if (stream_k) {                                                                               \
      return StreamK_##ELEM##_##TM##x##TN##x##TK##_##CM##x##CN##_##SCHED::workspace_size(         \
          m, n, k, device);                                                                       \
    }                                                                                             \
    return Persistent_##ELEM##_##TM##x##TN##x##TK##_##CM##x##CN##_##SCHED::workspace_size(        \
        m, n, k, device);                                                                         \
  }                                                                                               \
  }
