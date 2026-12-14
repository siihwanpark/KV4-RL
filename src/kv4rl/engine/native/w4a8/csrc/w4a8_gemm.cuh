// The int4 x e4m3 Hopper GEMM of vllm/csrc/quantization/cutlass_w4a8/w4a8_mm_entry.cu, with the
// tile scheduler lifted into a template parameter and the workspace handed in by the caller.
#pragma once

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/all.h>

#include <limits>

#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/gemm/kernel/tile_scheduler.hpp"
#include "cutlass/util/packed_stride.hpp"
#include "cutlass/util/mixed_dtype_utils.hpp"

#include "cutlass_extensions/common.hpp"
#include "cutlass_extensions/torch_utils.hpp"
#include "cutlass_extensions/epilogue/scaled_mm_epilogues_c3x.hpp"

#include "mixed_input_mainloop.hpp"
#include "schedules.cuh"

namespace kv4rl::w4a8 {

using namespace cute;

using MmaType = cutlass::float_e4m3_t;
using QuantType = cutlass::int4b_t;

static int constexpr TileShapeK = 128 * 8 / sizeof_bits<MmaType>::value;
static int constexpr ScalePackSize = 8;

using ElementA = MmaType;
using LayoutA = cutlass::layout::RowMajor;
using LayoutA_Transpose = typename cutlass::layout::LayoutTranspose<LayoutA>::type;
constexpr int AlignmentA = 128 / cutlass::sizeof_bits<ElementA>::value;
using StrideA = cutlass::detail::TagToStrideA_t<LayoutA>;

using ElementB = QuantType;
using LayoutB = cutlass::layout::ColumnMajor;
constexpr int AlignmentB = 128 / cutlass::sizeof_bits<ElementB>::value;
using StrideB = cutlass::detail::TagToStrideB_t<LayoutB>;

using LayoutAtomQuant = decltype(cutlass::compute_memory_reordering_atom<MmaType>());
using LayoutB_Reordered = decltype(cute::tile_to_shape(
    LayoutAtomQuant{}, Layout<Shape<int, int, int>, StrideB>{}));

using ElementScale = MmaType;
using ElementSChannel = float;

using ElementC = cutlass::bfloat16_t;
using LayoutC = cutlass::layout::RowMajor;
constexpr int AlignmentC = 128 / cutlass::sizeof_bits<ElementC>::value;
using ElementD = ElementC;
using LayoutD = LayoutC;
constexpr int AlignmentD = 128 / cutlass::sizeof_bits<ElementD>::value;

using ElementAccumulator = float;
using ArchTag = cutlass::arch::Sm90;
using OperatorClass = cutlass::arch::OpClassTensorOp;
using EpilogueTileType = cutlass::epilogue::collective::EpilogueTileAuto;

template <class TileShape_MN, class ClusterShape_MNK, class TileSchedulerTag>
struct W4A8GemmKernel {
  using TileShape = decltype(cute::append(TileShape_MN{}, cute::Int<TileShapeK>{}));
  using ClusterShape = ClusterShape_MNK;

  /// Cooperative splits tile M over two warpgroups of 64-wide GMMA atoms, flooring it at 128; a
  /// 64-wide channel tile needs pingpong, one warpgroup per output tile.
  static constexpr bool kNarrowChannelTile = cute::size<0>(TileShape{}) == 64;
  using KernelSchedule = cute::conditional_t<kNarrowChannelTile,
                                             cutlass::gemm::KernelTmaWarpSpecializedPingpong,
                                             cutlass::gemm::KernelTmaWarpSpecializedCooperative>;
  using EpilogueSchedule = cute::conditional_t<kNarrowChannelTile,
                                               cutlass::epilogue::TmaWarpSpecialized,
                                               cutlass::epilogue::TmaWarpSpecializedCooperative>;

  using ChTokScalesEpilogue =
      typename vllm::c3x::ScaledEpilogue<ElementAccumulator, ElementD, TileShape>;
  using EVTCompute = typename ChTokScalesEpilogue::EVTCompute;
  using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
      ArchTag, OperatorClass, TileShape, ClusterShape, EpilogueTileType, ElementAccumulator,
      ElementSChannel, ElementC, typename cutlass::layout::LayoutTranspose<LayoutC>::type,
      AlignmentC, ElementD, typename cutlass::layout::LayoutTranspose<LayoutD>::type, AlignmentD,
      EpilogueSchedule, EVTCompute>::CollectiveOp;

  /// The mainloop takes every smem stage the epilogue leaves; only the carveout form of
  /// ``StageCount`` reaches the mixed-input builder.
  using StageCountType = cutlass::gemm::collective::StageCountAutoCarveout<
      static_cast<int>(sizeof(typename CollectiveEpilogue::SharedStorage))>;

  /// The builder's collective with our consumer loop over it.
  using CollectiveMainloopShuffled = MixedInputMainloop<
      typename cutlass::gemm::collective::CollectiveBuilder<
          ArchTag, OperatorClass,
          cute::tuple<ElementB, cutlass::Array<ElementScale, ScalePackSize>>, LayoutB_Reordered,
          AlignmentB, ElementA, LayoutA_Transpose, AlignmentA, ElementAccumulator, TileShape,
          ClusterShape,
          StageCountType, KernelSchedule>::CollectiveOp>;

  using GemmKernelShuffled =
      cutlass::gemm::kernel::GemmUniversal<Shape<int, int, int, int>, CollectiveMainloopShuffled,
                                           CollectiveEpilogue, TileSchedulerTag>;
  using GemmShuffled = cutlass::gemm::device::GemmUniversalAdapter<GemmKernelShuffled>;

  using StrideD = typename GemmKernelShuffled::StrideD;
  using StrideS = typename CollectiveMainloopShuffled::StrideScale;
  using Args = typename GemmShuffled::Arguments;
  using MainloopArguments = typename GemmKernelShuffled::MainloopArguments;
  using EpilogueArguments = typename GemmKernelShuffled::EpilogueArguments;
  using SchedulerArguments = typename GemmKernelShuffled::TileSchedulerArguments;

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

  /// Host-side size of the scheduler's partials and barriers (zero when persistent); only shape,
  /// hardware info and scheduler arguments are read, so operand arguments stay default.
  static int64_t workspace_size(int m, int n, int k, int device) {
    Args args;
    args.mode = cutlass::gemm::GemmUniversalMode::kGemm;
    args.problem_shape = {n, m, k, 1};
    args.hw_info = hardware_info(device);
    args.scheduler = scheduler_args();
    return static_cast<int64_t>(GemmShuffled::get_workspace_size(args));
  }

  static torch::Tensor mm(torch::Tensor const& A, torch::Tensor const& B,
                          torch::Tensor const& group_scales, int64_t group_size,
                          torch::Tensor const& channel_scales,
                          torch::Tensor const& token_scales, torch::Tensor const& workspace) {
    int m = A.size(0);
    int k = A.size(1);
    int n = B.size(1);
    TORCH_CHECK(group_size > 0 && group_size <= std::numeric_limits<int>::max(),
                "group_size out of supported range for int: ", group_size);
    int const group_size_int = static_cast<int>(group_size);

    const at::cuda::OptionalCUDAGuard device_guard(device_of(A));
    auto device = A.device();
    auto stream = at::cuda::getCurrentCUDAStream(device.index());
    torch::Tensor D = torch::empty(
        {m, n}, torch::TensorOptions().dtype(equivalent_scalar_type_v<ElementD>).device(device));

    auto A_ptr = static_cast<MmaType const*>(A.const_data_ptr());
    auto B_ptr = static_cast<QuantType const*>(B.const_data_ptr());
    auto D_ptr = static_cast<ElementD*>(D.data_ptr());
    auto S_ptr = static_cast<cutlass::Array<ElementScale, ScalePackSize> const*>(
        group_scales.const_data_ptr());

    auto shape_B = cute::make_shape(n, k, 1);
    LayoutB_Reordered layout_B_reordered = cute::tile_to_shape(LayoutAtomQuant{}, shape_B);

    int const scale_k = cutlass::ceil_div(k, group_size_int);
    StrideA stride_A =
        cutlass::make_cute_packed_stride(StrideA{}, cute::make_shape(m, k, 1));
    StrideD stride_D =
        cutlass::make_cute_packed_stride(StrideD{}, cute::make_shape(n, m, 1));
    StrideS stride_S =
        cutlass::make_cute_packed_stride(StrideS{}, cute::make_shape(n, scale_k, 1));

    MainloopArguments mainloop_arguments{B_ptr, layout_B_reordered, A_ptr, stride_A,
                                         S_ptr, stride_S,           group_size_int};
    EpilogueArguments epilogue_arguments{
        ChTokScalesEpilogue::prepare_args(channel_scales, token_scales),
        nullptr,
        {},
        D_ptr,
        stride_D};

    Args arguments{cutlass::gemm::GemmUniversalMode::kGemm,
                   {n, m, k, 1},
                   mainloop_arguments,
                   epilogue_arguments,
                   hardware_info(device.index()),
                   scheduler_args()};

    size_t needed = GemmShuffled::get_workspace_size(arguments);
    TORCH_CHECK(static_cast<size_t>(workspace.numel()) >= needed,
                "w4a8 stream-K workspace is ", workspace.numel(), " B but this call needs ", needed,
                " B; it is sized once at setup and a captured graph cannot grow it");

    GemmShuffled gemm;
    CUTLASS_CHECK(gemm.can_implement(arguments));
    CUTLASS_CHECK(gemm.initialize(arguments, workspace.data_ptr(), stream));
    CUTLASS_CHECK(gemm.run(stream));
    return D;
  }
};

}  // namespace kv4rl::w4a8

// The two entry points one schedule row contributes, selected at run time by ``stream_k``.
#define W4A8_KERNEL(CH, TOK, CL, SCHEDULER)                                \
  kv4rl::w4a8::W4A8GemmKernel<cute::Shape<cute::Int<CH>, cute::Int<TOK>>,     \
                             cute::Shape<cute::Int<CL>, cute::_1, cute::_1>, \
                             SCHEDULER>

#define W4A8_DEFINE_ENTRY_POINTS(CH, TOK, CL, STREAM_K_MM, STREAM_K_WORKSPACE)                   \
  namespace kv4rl::w4a8 {                                                                         \
  using Persistent_##CH##x##TOK##_##CL##x1x1 =                                                   \
      W4A8_KERNEL(CH, TOK, CL, cutlass::gemm::PersistentScheduler);                              \
  torch::Tensor mm_##CH##x##TOK##_##CL##x1x1(                                                    \
      torch::Tensor const& A, torch::Tensor const& B, torch::Tensor const& group_scales,         \
      int64_t group_size, torch::Tensor const& channel_scales,                                   \
      torch::Tensor const& token_scales, torch::Tensor const& workspace, bool stream_k) {        \
    if (stream_k) {                                                                              \
      STREAM_K_MM;                                                                               \
    }                                                                                            \
    return Persistent_##CH##x##TOK##_##CL##x1x1::mm(A, B, group_scales, group_size,              \
                                                    channel_scales, token_scales, workspace);    \
  }                                                                                              \
  int64_t workspace_bytes_##CH##x##TOK##_##CL##x1x1(int64_t m, int64_t n, int64_t k,             \
                                                    int64_t device, bool stream_k) {             \
    if (stream_k) {                                                                              \
      STREAM_K_WORKSPACE;                                                                        \
    }                                                                                            \
    return Persistent_##CH##x##TOK##_##CL##x1x1::workspace_size(m, n, k, device);                \
  }                                                                                              \
  }

#define W4A8_DEFINE_SCHEDULE(CH, TOK, CL)                                                        \
  namespace kv4rl::w4a8 {                                                                         \
  using StreamK_##CH##x##TOK##_##CL##x1x1 =                                                      \
      W4A8_KERNEL(CH, TOK, CL, cutlass::gemm::StreamKScheduler);                                 \
  }                                                                                              \
  W4A8_DEFINE_ENTRY_POINTS(                                                                      \
      CH, TOK, CL,                                                                               \
      return StreamK_##CH##x##TOK##_##CL##x1x1::mm(A, B, group_scales, group_size,               \
                                                   channel_scales, token_scales, workspace),     \
      return StreamK_##CH##x##TOK##_##CL##x1x1::workspace_size(m, n, k, device))

// Narrow-channel rows are persistent-only: CUTLASS's pingpong kernel rejects stream-K, so asking
// for it raises rather than silently serving persistent.
#define W4A8_DEFINE_NARROW_SCHEDULE(CH, TOK, CL)                                                 \
  W4A8_DEFINE_ENTRY_POINTS(                                                                      \
      CH, TOK, CL,                                                                               \
      TORCH_CHECK(false, "w4a8 schedule " W4A8_SCHEDULE_NAME(CH, TOK, CL)                        \
                         " is pingpong, which CUTLASS does not build against stream-K"),         \
      TORCH_CHECK(false, "w4a8 schedule " W4A8_SCHEDULE_NAME(CH, TOK, CL)                        \
                         " is pingpong, which CUTLASS does not build against stream-K"))
