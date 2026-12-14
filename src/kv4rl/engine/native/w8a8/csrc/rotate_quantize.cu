// Block-diagonal Hadamard rotation plus per-row symmetric absmax INT8, in one pass and one launch.
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/all.h>
#include <torch/library.h>

#include <algorithm>
#include <tuple>

namespace kv4rl::w8a8 {

namespace {

constexpr int kMaxWarps = 16;
// Rotation blocks one warp may hold in registers before the array would spill.
constexpr int kMaxResidentSlots = 2;
// Rows past which a second register slot costs more occupancy than the shared round trip saves.
constexpr int64_t kResidentMaxRows = 256;
constexpr float kQmax = 127.0f;
// Both normalisers multiply by a float reciprocal, as torch's divide-by-scalar does on CUDA: one ulp
// is one code for a value on a quantization boundary. The divide by the row scale stays a divide.
constexpr float kInvQmax = 1.0f / kQmax;
constexpr float kScaleFloor = 1e-12f;      // guards the divide alone; the stored scale is unfloored

/// ``1 / float(block ** 0.5)`` per width as a literal, since no square root is constexpr; see
/// ``kInvQmax``.
template <int kRotation>
struct RotationNorm;
template <>
struct RotationNorm<256> {
  static constexpr float value = 1.0f / 16.0f;
};

/// One lane's 128-bit load. fp32 inputs arrive too, while the engine's leaves still carry the
/// trainer's fp32 master dtype.
template <class Elem>
struct Lane;
template <>
struct Lane<unsigned short> {
  using Vec = ushort4;
};
template <>
struct Lane<float> {
  using Vec = float4;
};

/// bf16 is the top half of the fp32 with the same value, so widening is a shift.
__device__ __forceinline__ float widen(unsigned short bits) {
  return __uint_as_float(static_cast<unsigned int>(bits) << 16);
}
__device__ __forceinline__ float widen(float value) { return value; }

/// One lane's share of a rotation block, rotated in place: register-local stages, then shuffles.
/// The lane holding the LOWER element of a pair keeps the sum.
template <int kPerLane>
__device__ __forceinline__ void rotate(float (&v)[kPerLane], int lane) {
#pragma unroll
  for (int h = 1; h < kPerLane; h <<= 1) {
#pragma unroll
    for (int base = 0; base < kPerLane; base += 2 * h) {
#pragma unroll
      for (int j = 0; j < h; ++j) {
        float lower = v[base + j], upper = v[base + j + h];
        v[base + j] = lower + upper;
        v[base + j + h] = lower - upper;
      }
    }
  }
  for (int mask = 1; mask <= 16; mask <<= 1) {
#pragma unroll
    for (int j = 0; j < kPerLane; ++j) {
      float partner = __shfl_xor_sync(0xffffffffu, v[j], mask);
      v[j] = (lane & mask) ? partner - v[j] : v[j] + partner;
    }
  }
}

template <int kPerLane, class Elem>
__device__ __forceinline__ void load_lane(Elem const* __restrict__ x, int at,
                                          float (&v)[kPerLane]) {
  using Vec = typename Lane<Elem>::Vec;
#pragma unroll
  for (int chunk = 0; chunk < kPerLane / 4; ++chunk) {
    Vec raw = *reinterpret_cast<Vec const*>(x + at + 4 * chunk);
    v[4 * chunk] = widen(raw.x);
    v[4 * chunk + 1] = widen(raw.y);
    v[4 * chunk + 2] = widen(raw.z);
    v[4 * chunk + 3] = widen(raw.w);
  }
}

__device__ __forceinline__ signed char snap_code(float value, float divisor) {
  float code = fminf(fmaxf(rintf(value / divisor), -kQmax), kQmax);
  return static_cast<signed char>(code);
}

/// Row-wide absmax divisor. Thread zero stores the UNFLOORED scale so an all-zero row dequantizes
/// to zero; the barrier inside also orders the shared-memory kernel's two passes.
__device__ __forceinline__ float row_divisor(float amax, float (&warp_amax)[kMaxWarps], int lane,
                                             int warp, int warps, float* scale_out) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    amax = fmaxf(amax, __shfl_down_sync(0xffffffffu, amax, offset));
  }
  if (lane == 0) {
    warp_amax[warp] = amax;
  }
  __syncthreads();
  float row_amax = 0.0f;
  for (int w = 0; w < warps; ++w) {
    row_amax = fmaxf(row_amax, warp_amax[w]);
  }
  float const scale = row_amax * kInvQmax;
  if (threadIdx.x == 0) {
    *scale_out = scale;
  }
  return fmaxf(scale, kScaleFloor);
}

template <int kRotation, class Elem>
__global__ void rotate_quantize_kernel(Elem const* __restrict__ x, signed char* __restrict__ codes,
                                       float* __restrict__ scales, int size_k) {
  constexpr int kPerLane = kRotation / 32;
  extern __shared__ float rotated[];
  __shared__ float warp_amax[kMaxWarps];

  int const lane = threadIdx.x % 32;
  int const warp = threadIdx.x / 32;
  int const warps = blockDim.x / 32;
  int const blocks = size_k / kRotation;
  long long const row = static_cast<long long>(blockIdx.x) * size_k;

  float amax = 0.0f;
  for (int b = warp; b < blocks; b += warps) {
    int const at = b * kRotation + kPerLane * lane;
    float v[kPerLane];
    load_lane<kPerLane, Elem>(x + row, at, v);
    rotate<kPerLane>(v, lane);
#pragma unroll
    for (int chunk = 0; chunk < kPerLane / 4; ++chunk) {
      float4 out = make_float4(v[4 * chunk] * RotationNorm<kRotation>::value,
                               v[4 * chunk + 1] * RotationNorm<kRotation>::value,
                               v[4 * chunk + 2] * RotationNorm<kRotation>::value,
                               v[4 * chunk + 3] * RotationNorm<kRotation>::value);
      *reinterpret_cast<float4*>(rotated + at + 4 * chunk) = out;
      amax = fmaxf(amax, fmaxf(fmaxf(fabsf(out.x), fabsf(out.y)),
                               fmaxf(fabsf(out.z), fabsf(out.w))));
    }
  }
  float const divisor = row_divisor(amax, warp_amax, lane, warp, warps, scales + blockIdx.x);
  for (int b = warp; b < blocks; b += warps) {
    int const at = b * kRotation + kPerLane * lane;
#pragma unroll
    for (int chunk = 0; chunk < kPerLane / 4; ++chunk) {
      float4 v = *reinterpret_cast<float4 const*>(rotated + at + 4 * chunk);
      char4 q = make_char4(snap_code(v.x, divisor), snap_code(v.y, divisor),
                           snap_code(v.z, divisor), snap_code(v.w, divisor));
      *reinterpret_cast<char4*>(codes + row + at + 4 * chunk) = q;
    }
  }
}

/// The same pass with the rotated row held in REGISTERS across the reduction, writing the same
/// codes. The bounds test skips a warp's empty last slot when warps do not divide the block count.
template <int kRotation, int kSlots, class Elem>
__global__ void rotate_quantize_resident_kernel(Elem const* __restrict__ x,
                                                signed char* __restrict__ codes,
                                                float* __restrict__ scales, int size_k) {
  constexpr int kPerLane = kRotation / 32;
  __shared__ float warp_amax[kMaxWarps];

  int const lane = threadIdx.x % 32;
  int const warp = threadIdx.x / 32;
  int const warps = blockDim.x / 32;
  int const blocks = size_k / kRotation;
  long long const row = static_cast<long long>(blockIdx.x) * size_k;

  float held[kSlots][kPerLane];
  float amax = 0.0f;
#pragma unroll
  for (int slot = 0; slot < kSlots; ++slot) {
    int const b = warp + slot * warps;
    if (b < blocks) {
      load_lane<kPerLane, Elem>(x + row, b * kRotation + kPerLane * lane, held[slot]);
      rotate<kPerLane>(held[slot], lane);
#pragma unroll
      for (int j = 0; j < kPerLane; ++j) {
        held[slot][j] *= RotationNorm<kRotation>::value;
        amax = fmaxf(amax, fabsf(held[slot][j]));
      }
    }
  }
  float const divisor = row_divisor(amax, warp_amax, lane, warp, warps, scales + blockIdx.x);
#pragma unroll
  for (int slot = 0; slot < kSlots; ++slot) {
    int const b = warp + slot * warps;
    if (b < blocks) {
      int const at = b * kRotation + kPerLane * lane;
#pragma unroll
      for (int chunk = 0; chunk < kPerLane / 4; ++chunk) {
        char4 q = make_char4(snap_code(held[slot][4 * chunk], divisor),
                             snap_code(held[slot][4 * chunk + 1], divisor),
                             snap_code(held[slot][4 * chunk + 2], divisor),
                             snap_code(held[slot][4 * chunk + 3], divisor));
        *reinterpret_cast<char4*>(codes + row + at + 4 * chunk) = q;
      }
    }
  }
}

/// Opt into dynamic shared memory up to the per-block maximum LESS the kernel's static usage (asking
/// for the whole maximum is ``cudaErrorInvalidValue``), cached per device off the launch path.
template <int kRotation, class Elem>
int shared_memory_limit(int device) {
  static int cached[16] = {};
  TORCH_CHECK(device >= 0 && device < 16, "device ordinal out of range: ", device);
  if (cached[device] == 0) {
    cudaFuncAttributes held{};
    C10_CUDA_CHECK(cudaFuncGetAttributes(&held, rotate_quantize_kernel<kRotation, Elem>));
    int most = at::cuda::getDeviceProperties(device)->sharedMemPerBlockOptin
               - static_cast<int>(held.sharedSizeBytes);
    C10_CUDA_CHECK(cudaFuncSetAttribute(rotate_quantize_kernel<kRotation, Elem>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize, most));
    cached[device] = most;
  }
  return cached[device];
}

struct Launch {
  unsigned int rows;
  int threads;
  cudaStream_t stream;
};

int warps_for(int64_t size_k, int64_t block) {
  return static_cast<int>(std::min<int64_t>(size_k / block, kMaxWarps));
}

/// Rotation blocks one warp owns, which is the resident kernel's register array width.
int slots_per_warp(int warps, int64_t size_k, int64_t block) {
  int64_t const blocks = size_k / block;
  return static_cast<int>((blocks + warps - 1) / warps);
}

/// Whether this shape keeps its rotated row in registers.
bool holds_row(int slots, int64_t rows) {
  return slots == 1 || (slots <= kMaxResidentSlots && rows <= kResidentMaxRows);
}

Launch plan(torch::Tensor const& x, int64_t block, char const* who) {
  TORCH_CHECK(x.dim() == 2 && x.is_contiguous(), who, " wants a contiguous [m, k]");
  TORCH_CHECK(x.dtype() == torch::kBFloat16 || x.dtype() == torch::kFloat32, who,
              " wants bf16 or fp32, got ", x.dtype());
  TORCH_CHECK(x.size(1) >= block && x.size(1) % block == 0, who, ": the rotation is ", block,
              " wide and k is ", x.size(1));
  int warps = warps_for(x.size(1), block);
  return {static_cast<unsigned int>(x.size(0)), warps * 32,
          at::cuda::getCurrentCUDAStream(x.device().index())};
}

/// Dispatch over rotation width (a template parameter: it sets a lane's share) and element type.
#define W8A8_DISPATCH_ROTATION(BLOCK, X, WHO, BODY)                                               \
  switch (BLOCK) {                                                                                \
    case 256:                                                                                     \
      if ((X).dtype() == torch::kBFloat16) { BODY(256, unsigned short) } else { BODY(256, float) } \
      break;                                                                                      \
    default:                                                                                      \
      TORCH_CHECK(false, WHO, ": the rotation is compiled at 256, got ", BLOCK);                  \
  }

}  // namespace

/// ``(int8 codes, fp32 row scale)`` of the ``block``-wide block-Hadamard of ``x`` [m, k]; the scale
/// is the GEMM epilogue's per-token (or, for a weight, per-channel) scale.
std::tuple<torch::Tensor, torch::Tensor> rotate_quantize_rowwise(torch::Tensor const& x,
                                                                 int64_t block) {
  Launch launch = plan(x, block, "rotate_quantize_rowwise");
  const at::cuda::OptionalCUDAGuard device_guard(device_of(x));
  auto device = x.device();
  int64_t size_k = x.size(1);
  auto codes = torch::empty({x.size(0), size_k},
                            torch::TensorOptions().dtype(torch::kInt8).device(device));
  auto scales = torch::empty({x.size(0), 1},
                             torch::TensorOptions().dtype(torch::kFloat32).device(device));
  if (launch.rows == 0) {
    return {codes, scales};
  }
  size_t shared = static_cast<size_t>(size_k) * sizeof(float);
  int slots = slots_per_warp(launch.threads / 32, size_k, block);
  bool resident = holds_row(slots, x.size(0));
  auto* codes_ptr = static_cast<signed char*>(codes.data_ptr());
  auto* scales_ptr = static_cast<float*>(scales.data_ptr());
#define W8A8_LAUNCH_ROTATE_QUANTIZE(WIDTH, ELEM)                                                  \
    if (resident) {                                                                               \
      W8A8_LAUNCH_RESIDENT(WIDTH, 1, ELEM) else W8A8_LAUNCH_RESIDENT(WIDTH, 2, ELEM)              \
    } else {                                                                                      \
      TORCH_CHECK(shared <= static_cast<size_t>(shared_memory_limit<WIDTH, ELEM>(device.index())),\
                  "rotate_quantize_rowwise: a row of ", size_k, " needs ", shared,                \
                  " B of shared memory, past this device's per-block limit");                     \
      rotate_quantize_kernel<WIDTH, ELEM><<<launch.rows, launch.threads, shared, launch.stream>>>(\
          static_cast<ELEM const*>(x.const_data_ptr()), codes_ptr, scales_ptr,                    \
          static_cast<int>(size_k));                                                              \
    }
#define W8A8_LAUNCH_RESIDENT(WIDTH, SLOTS, ELEM)                                                  \
    if (slots == SLOTS) {                                                                         \
      rotate_quantize_resident_kernel<WIDTH, SLOTS, ELEM>                                         \
          <<<launch.rows, launch.threads, 0, launch.stream>>>(                                    \
              static_cast<ELEM const*>(x.const_data_ptr()), codes_ptr, scales_ptr,                \
              static_cast<int>(size_k));                                                          \
    }
  W8A8_DISPATCH_ROTATION(block, x, "rotate_quantize_rowwise", W8A8_LAUNCH_ROTATE_QUANTIZE)
#undef W8A8_LAUNCH_RESIDENT
#undef W8A8_LAUNCH_ROTATE_QUANTIZE
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {codes, scales};
}

TORCH_LIBRARY_IMPL(kv4rl_w8a8, CUDA, m) {
  m.impl("rotate_quantize_rowwise", &rotate_quantize_rowwise);
}

}  // namespace kv4rl::w8a8
