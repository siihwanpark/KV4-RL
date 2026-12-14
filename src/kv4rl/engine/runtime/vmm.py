"""VA-preserving device arenas over CUDA virtual memory, releasable without invalidating captured graphs."""

import ctypes
import math

import torch
from cuda.bindings import driver as cuda

# torch dtype -> (DLPack type code, bits). kDLInt=0, kDLUInt=1, kDLFloat=2, kDLBfloat=4,
# kDLFloat8_e4m3fn=10 (the code torch itself exports for that dtype, not the generic e4m3 8).
_DLPACK_DTYPE = {
    torch.bfloat16: (4, 16),
    torch.float16: (2, 16),
    torch.float32: (2, 32),
    torch.float64: (2, 64),
    torch.uint8: (1, 8),
    torch.int8: (0, 8),
    torch.int32: (0, 32),
    torch.float8_e4m3fn: (10, 8),
}
_KDL_CUDA = 2


def _ck(ret):
    """Unwrap a cuda-python ``(CUresult, *out)`` tuple, raising on error.
    OOM raises ``torch.cuda.OutOfMemoryError`` so catch-and-shrink callers handle it like torch's."""
    err = ret[0]
    if err != cuda.CUresult.CUDA_SUCCESS:
        msg = f"cuMem driver call failed: {cuda.cuGetErrorName(err)[1]!r} ({int(err)})"
        if err == cuda.CUresult.CUDA_ERROR_OUT_OF_MEMORY:
            raise torch.cuda.OutOfMemoryError(msg)
        raise RuntimeError(msg)
    out = ret[1:]
    return out[0] if len(out) == 1 else out


def _unmap(va, size, handle) -> None:
    """Return a mapping's physical pages after draining the device.
    ``cuMemUnmap`` is not stream-ordered, so a still-queued kernel would read unmapped memory."""
    torch.cuda.synchronize()
    _ck(cuda.cuMemUnmap(va, size))
    _ck(cuda.cuMemRelease(handle))


class _DLDevice(ctypes.Structure):
    _fields_ = [("device_type", ctypes.c_int), ("device_id", ctypes.c_int)]


class _DLDataType(ctypes.Structure):
    _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]


class _DLTensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("device", _DLDevice),
        ("ndim", ctypes.c_int),
        ("dtype", _DLDataType),
        ("shape", ctypes.POINTER(ctypes.c_int64)),
        ("strides", ctypes.POINTER(ctypes.c_int64)),
        ("byte_offset", ctypes.c_uint64),
    ]


class _DLManagedTensor(ctypes.Structure):
    pass


_Deleter = ctypes.CFUNCTYPE(None, ctypes.POINTER(_DLManagedTensor))
_DLManagedTensor._fields_ = [
    ("dl_tensor", _DLTensor),
    ("manager_ctx", ctypes.c_void_p),
    ("deleter", _Deleter),
]


@_Deleter
def _noop_deleter(_):
    # Bytes are cuMem-managed (freed by cuMemUnmap/Release/AddressFree), never by DLPack.
    pass


# The imported storage may outlive its pool (a captured graph holds it) and its deleter calls into
# the manager struct, so managers are pinned for the process lifetime.
_PINNED_DLPACK_MANAGERS: list = []


def _wrap_device_ptr(dev_ptr: int, numel: int, dtype: torch.dtype, device_id: int):
    """1-D tensor of ``numel`` ``dtype`` elements over ``dev_ptr``, outside torch's caching allocator.
    Returns ``(tensor, keepalive)``."""
    code, bits = _DLPACK_DTYPE[dtype]
    shape = (ctypes.c_int64 * 1)(numel)
    strides = (ctypes.c_int64 * 1)(1)
    managed = _DLManagedTensor()
    managed.dl_tensor.data = ctypes.c_void_p(dev_ptr)
    managed.dl_tensor.device = _DLDevice(_KDL_CUDA, device_id)
    managed.dl_tensor.ndim = 1
    managed.dl_tensor.dtype = _DLDataType(code, bits, 1)
    managed.dl_tensor.shape = shape
    managed.dl_tensor.strides = strides
    managed.dl_tensor.byte_offset = 0
    managed.manager_ctx = None
    managed.deleter = _noop_deleter

    new_capsule = ctypes.pythonapi.PyCapsule_New
    new_capsule.restype = ctypes.py_object
    new_capsule.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    capsule = new_capsule(ctypes.addressof(managed), b"dltensor", None)
    tensor = torch.utils.dlpack.from_dlpack(capsule)
    keepalive = (managed, shape, strides)
    _PINNED_DLPACK_MANAGERS.append(keepalive)
    return tensor, keepalive


class KVVMMPool:
    """Fixed-size KV pool with a stable VA and releasable physical backing (``sleep`` / ``wake_up``).
    The VA is reserved outside torch's allocator, whose MemPool path requires expandable_segments off."""

    def __init__(self, shape: tuple[int, ...], dtype: torch.dtype, device: torch.device):
        if dtype not in _DLPACK_DTYPE:
            raise ValueError(f"KVVMMPool: unsupported dtype {dtype}")
        self.shape = tuple(int(s) for s in shape)
        self.dtype = dtype
        self.device = device
        self._device_id = device.index if device.index is not None else torch.cuda.current_device()
        self._numel = math.prod(self.shape)
        nbytes = self._numel * torch.empty((), dtype=dtype).element_size()

        with torch.cuda.device(self.device):
            if int(_ck(cuda.cuCtxGetCurrent())) == 0:
                raise RuntimeError("KVVMMPool: no current CUDA context (call after torch CUDA init)")
            self._prop = cuda.CUmemAllocationProp()
            self._prop.type = cuda.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
            self._prop.location.type = cuda.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
            self._prop.location.id = self._device_id
            self._access = cuda.CUmemAccessDesc()
            self._access.location.type = cuda.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
            self._access.location.id = self._device_id
            self._access.flags = cuda.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE

            gran = _ck(cuda.cuMemGetAllocationGranularity(
                self._prop, cuda.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM))
            self._size = ((nbytes + gran - 1) // gran) * gran
            self._va = _ck(cuda.cuMemAddressReserve(self._size, gran, 0, 0))
            self._handle = None
            self._map_physical()
            self._tensor, _ = _wrap_device_ptr(
                int(self._va), self._numel, dtype, self._device_id)
        assert self._tensor.data_ptr() == int(self._va), "DLPack wrap landed at a different address"

    @property
    def mapped(self) -> bool:
        return self._handle is not None

    @property
    def tensor(self) -> torch.Tensor:
        """The pool view ``[shape]``; same ``data_ptr`` for the pool's lifetime."""
        if not self.mapped:
            raise RuntimeError("KVVMMPool.tensor accessed while physical pages are released")
        return self._tensor.view(self.shape)

    def sleep(self) -> None:
        """Release physical pages to the driver, keep the VA reservation."""
        if self._handle is None:
            return
        with torch.cuda.device(self.device):
            _unmap(self._va, self._size, self._handle)
        self._handle = None

    def wake_up(self) -> None:
        """Map fresh physical pages back onto the reserved VA (contents undefined).
        Safe because paged attention only reads KV the current request wrote."""
        if self._handle is not None:
            return
        with torch.cuda.device(self.device):
            self._map_physical()

    def close(self) -> None:
        """Free physical pages (if any) and the VA reservation. Idempotent."""
        if self._va is None:
            return
        with torch.cuda.device(self.device):
            if self._handle is not None:
                _unmap(self._va, self._size, self._handle)
                self._handle = None
            _ck(cuda.cuMemAddressFree(self._va, self._size))
        self._va = None

    def _map_physical(self) -> None:
        self._handle = _ck(cuda.cuMemCreate(self._size, self._prop, 0))
        _ck(cuda.cuMemMap(self._va, self._size, 0, self._handle, 0))
        _ck(cuda.cuMemSetAccess(self._va, self._size, [self._access], 1))


class WeightVMMPool:
    """VA-preserving arena for engine weights, packing many param sub-views (``view``) into one mapping.
    Pages are uninitialized after ``map_physical``, so resync must overwrite every byte before a forward."""

    def __init__(self, nbytes: int, dtype: torch.dtype, device: torch.device):
        if dtype not in _DLPACK_DTYPE:
            raise ValueError(f"WeightVMMPool: unsupported dtype {dtype}")
        self.dtype = dtype
        self.device = device
        self._device_id = device.index if device.index is not None else torch.cuda.current_device()
        with torch.cuda.device(self.device):
            if int(_ck(cuda.cuCtxGetCurrent())) == 0:
                raise RuntimeError("WeightVMMPool: no current CUDA context (call after torch CUDA init)")
            self._prop = cuda.CUmemAllocationProp()
            self._prop.type = cuda.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
            self._prop.location.type = cuda.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
            self._prop.location.id = self._device_id
            self._access = cuda.CUmemAccessDesc()
            self._access.location.type = cuda.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
            self._access.location.id = self._device_id
            self._access.flags = cuda.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
            gran = _ck(cuda.cuMemGetAllocationGranularity(
                self._prop, cuda.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM))
            self._size = ((nbytes + gran - 1) // gran) * gran
            self._va = _ck(cuda.cuMemAddressReserve(self._size, gran, 0, 0))
            self._handle = None
            self._map_physical_pages()
            self._base, _ = _wrap_device_ptr(int(self._va), self._size, torch.uint8, self._device_id)
        assert self._base.data_ptr() == int(self._va), "DLPack wrap landed at a different address"

    @property
    def mapped(self) -> bool:
        return self._handle is not None

    def view(self, shape, dtype: torch.dtype, offset_bytes: int) -> torch.Tensor:
        if not self.mapped:
            raise RuntimeError("WeightVMMPool.view accessed while physical pages are released")
        numel = math.prod(shape)
        nbytes = numel * torch.empty((), dtype=dtype).element_size()
        if offset_bytes + nbytes > self._size:
            raise ValueError(f"view [{offset_bytes}:{offset_bytes + nbytes}] exceeds arena {self._size}")
        flat = self._base[offset_bytes:offset_bytes + nbytes].view(dtype)
        return flat.view(shape)

    def unmap(self) -> None:
        if self._handle is None:
            return
        with torch.cuda.device(self.device):
            _unmap(self._va, self._size, self._handle)
        self._handle = None

    def map_physical(self) -> None:
        if self._handle is not None:
            return
        with torch.cuda.device(self.device):
            self._map_physical_pages()

    def close(self) -> None:
        if self._va is None:
            return
        with torch.cuda.device(self.device):
            if self._handle is not None:
                _unmap(self._va, self._size, self._handle)
                self._handle = None
            _ck(cuda.cuMemAddressFree(self._va, self._size))
        self._va = None

    def _map_physical_pages(self) -> None:
        self._handle = _ck(cuda.cuMemCreate(self._size, self._prop, 0))
        _ck(cuda.cuMemMap(self._va, self._size, 0, self._handle, 0))
        _ck(cuda.cuMemSetAccess(self._va, self._size, [self._access], 1))
