//! `kimi31::gpu::vmm` — 2 MiB-granularity CUDA VMM arena (`cuMemCreate` pinned device memory)
//! backing large static weight slabs (`>= 2 MiB`) on GB10 UMA.
//!
//! Empirically probed on NVIDIA GB10 (`sm_121a`, CUDA 13.0):
//!   - `cuMemCreate` (`CU_MEM_ALLOCATION_TYPE_PINNED`, `2 MiB` granularity) sustains
//!     `+7.6% to +14.9%` higher sequential read bandwidth than default 4 KiB `cudaMalloc`
//!     while preserving non-coherent GPU-direct memory semantics (whereas `cudaHostRegister`
//!     or `cudaMallocManaged` + `MADV_HUGEPAGE` forces C2C coherent snooping and loses `12–24%`).
//!   - Sub-allocating 256-byte-aligned slabs out of 64 MiB VMM chunks eliminates per-slab 2 MiB
//!     rounding waste while guaranteeing clean RAII unmap/release/free on drop (never calls
//!     `cuMemFree` on VMM addresses).

use crate::stage_cache::{StageReader, StageWriter};
use anyhow::{bail, ensure, Result};
use cudarc::driver::{sys as cu, CudaDevice, CudaSlice, DevicePtr, DeviceRepr, DeviceSlice, ValidAsZeroBits};
use std::marker::PhantomData;
use std::sync::{Arc, Mutex};

const PAGE_2M: usize = 2 << 20;
const CHUNK_64M: usize = 64 << 20;
const SLAB_ALIGN: usize = 256;
/// Minimum tensor size routed into the 2 MiB VMM arena (tiny vectors/scales stay in `CudaSlice`).
pub const VMM_MIN_BYTES: usize = 2 << 20;

struct VmmChunk {
    va: cu::CUdeviceptr,
    bytes: usize,
    handle: cu::CUmemGenericAllocationHandle,
    cursor: usize,
}

struct VmmArenaInner {
    dev_id: i32,
    gran: usize,
    chunks: Vec<VmmChunk>,
    total_allocated: usize,
    total_used: usize,
}

pub struct VmmArena {
    dev: Arc<CudaDevice>,
    inner: Mutex<VmmArenaInner>,
}

unsafe impl Send for VmmArena {}
unsafe impl Sync for VmmArena {}

impl VmmArena {
    pub fn new(dev: &Arc<CudaDevice>) -> Result<Arc<Self>> {
        dev.bind_to_thread()?;
        let dev_id = dev.ordinal() as i32;
        let mut prop: cu::CUmemAllocationProp = unsafe { std::mem::zeroed() };
        prop.type_ = cu::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type_ = cu::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = dev_id;
        let mut gran = 0usize;
        let r = unsafe {
            cu::cuMemGetAllocationGranularity(
                &mut gran,
                &prop,
                cu::CUmemAllocationGranularity_flags::CU_MEM_ALLOC_GRANULARITY_MINIMUM,
            )
        };
        ensure!(
            r == cu::CUresult::CUDA_SUCCESS && gran > 0 && PAGE_2M % gran == 0,
            "vmm: cuMemGetAllocationGranularity failed ({r:?}, gran={gran})"
        );
        Ok(Arc::new(Self {
            dev: Arc::clone(dev),
            inner: Mutex::new(VmmArenaInner {
                dev_id,
                gran,
                chunks: Vec::new(),
                total_allocated: 0,
                total_used: 0,
            }),
        }))
    }

    pub fn alloc_bytes(&self, bytes: usize) -> Result<u64> {
        ensure!(bytes > 0, "vmm: zero-byte alloc");
        self.dev.bind_to_thread()?;
        let mut g = self.inner.lock().unwrap();
        // First-fit scan across existing chunks (tiny vec, prevents tail fragmentation between
        // 255 MiB TFQ5 expert slabs and 4-50 MiB dense slabs).
        for ch in g.chunks.iter_mut() {
            let off = (ch.cursor + SLAB_ALIGN - 1) & !(SLAB_ALIGN - 1);
            if off.saturating_add(bytes) <= ch.bytes {
                ch.cursor = off + bytes;
                let ptr = ch.va + off as u64;
                g.total_used += bytes;
                return Ok(ptr);
            }
        }
        // Allocate a fresh 2 MiB-aligned chunk (>= 64 MiB unless a single slab is larger).
        let min_chunk = bytes.max(CHUNK_64M);
        let step = PAGE_2M.max(g.gran);
        let chunk_bytes = min_chunk.div_ceil(step) * step;

        let mut prop: cu::CUmemAllocationProp = unsafe { std::mem::zeroed() };
        prop.type_ = cu::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type_ = cu::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = g.dev_id;

        let mut handle: cu::CUmemGenericAllocationHandle = 0;
        let r_create = unsafe { cu::cuMemCreate(&mut handle, chunk_bytes, &prop, 0) };
        if r_create != cu::CUresult::CUDA_SUCCESS {
            bail!("vmm: cuMemCreate({chunk_bytes} B) failed: {r_create:?}");
        }
        let mut va: cu::CUdeviceptr = 0;
        let r_res = unsafe { cu::cuMemAddressReserve(&mut va, chunk_bytes, step, 0, 0) };
        if r_res != cu::CUresult::CUDA_SUCCESS {
            unsafe { let _ = cu::cuMemRelease(handle); }
            bail!("vmm: cuMemAddressReserve({chunk_bytes} B) failed: {r_res:?}");
        }
        let r_map = unsafe { cu::cuMemMap(va, chunk_bytes, 0, handle, 0) };
        if r_map != cu::CUresult::CUDA_SUCCESS {
            unsafe {
                let _ = cu::cuMemAddressFree(va, chunk_bytes);
                let _ = cu::cuMemRelease(handle);
            }
            bail!("vmm: cuMemMap({chunk_bytes} B) failed: {r_map:?}");
        }
        let mut ad: cu::CUmemAccessDesc = unsafe { std::mem::zeroed() };
        ad.location.type_ = cu::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
        ad.location.id = g.dev_id;
        ad.flags = cu::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        let r_acc = unsafe { cu::cuMemSetAccess(va, chunk_bytes, &ad, 1) };
        if r_acc != cu::CUresult::CUDA_SUCCESS {
            unsafe {
                let _ = cu::cuMemUnmap(va, chunk_bytes);
                let _ = cu::cuMemAddressFree(va, chunk_bytes);
                let _ = cu::cuMemRelease(handle);
            }
            bail!("vmm: cuMemSetAccess({chunk_bytes} B) failed: {r_acc:?}");
        }

        g.total_allocated += chunk_bytes;
        g.total_used += bytes;
        g.chunks.push(VmmChunk {
            va,
            bytes: chunk_bytes,
            handle,
            cursor: bytes,
        });
        Ok(va)
    }

    pub fn stats_bytes(&self) -> (usize, usize) {
        let g = self.inner.lock().unwrap();
        (g.total_used, g.total_allocated)
    }
}

impl Drop for VmmArena {
    fn drop(&mut self) {
        let _ = self.dev.bind_to_thread();
        let mut g = self.inner.lock().unwrap();
        for c in g.chunks.drain(..) {
            unsafe {
                let _ = cu::cuMemUnmap(c.va, c.bytes);
                let _ = cu::cuMemRelease(c.handle);
                let _ = cu::cuMemAddressFree(c.va, c.bytes);
            }
        }
    }
}

/// GPU weight buffer backed either by 2 MiB-granularity VMM (`VmmArena`, for slabs >= 2 MiB)
/// or standard `CudaSlice<T>` (fallback / tiny tensors). Safe RAII on drop.
pub enum WeightBuf<T> {
    Cuda(CudaSlice<T>),
    Vmm {
        _arena: Arc<VmmArena>,
        ptr: u64,
        len: usize,
        _marker: PhantomData<T>,
    },
}

unsafe impl<T: Send> Send for WeightBuf<T> {}
unsafe impl<T: Sync> Sync for WeightBuf<T> {}

impl<T> WeightBuf<T> {
    #[inline]
    pub fn device_ptr_u64(&self) -> u64 {
        match self {
            Self::Cuda(s) => *s.device_ptr(),
            Self::Vmm { ptr, .. } => *ptr,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::Cuda(s) => s.len(),
            Self::Vmm { len, .. } => *len,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn write_stage(&self, wr: &mut StageWriter, dev: &Arc<CudaDevice>) -> Result<()> {
        let nbytes = self.len() * std::mem::size_of::<T>();
        wr.write_raw_device(dev, self.device_ptr_u64(), nbytes)
    }
}

impl<T: DeviceRepr + ValidAsZeroBits> WeightBuf<T> {
    pub fn upload(dev: &Arc<CudaDevice>, arena: Option<&Arc<VmmArena>>, host: &[T]) -> Result<Self> {
        let nbytes = host.len() * std::mem::size_of::<T>();
        if nbytes >= VMM_MIN_BYTES {
            if let Some(a) = arena {
                if let Ok(ptr) = a.alloc_bytes(nbytes) {
                    dev.bind_to_thread()?;
                    let r = unsafe {
                        cu::cuMemcpyHtoD_v2(ptr, host.as_ptr() as *const std::ffi::c_void, nbytes)
                    };
                    ensure!(r == cu::CUresult::CUDA_SUCCESS, "vmm htod ({nbytes} B): {r:?}");
                    return Ok(Self::Vmm {
                        _arena: Arc::clone(a),
                        ptr,
                        len: host.len(),
                        _marker: PhantomData,
                    });
                }
            }
        }
        Ok(Self::Cuda(dev.htod_sync_copy(host)?))
    }

    pub fn from_stage(rd: &mut StageReader, dev: &Arc<CudaDevice>, arena: Option<&Arc<VmmArena>>) -> Result<Self> {
        let nbytes = rd
            .peek_next_len()
            .ok_or_else(|| anyhow::anyhow!("stage_cache reader: blob stream exhausted"))?;
        let elem = std::mem::size_of::<T>();
        ensure!(nbytes % elem == 0, "stage_cache blob {nbytes} not multiple of {elem}");
        let len = nbytes / elem;
        if nbytes >= VMM_MIN_BYTES {
            if let Some(a) = arena {
                if let Ok(ptr) = a.alloc_bytes(nbytes) {
                    rd.next_raw_into(dev, ptr, nbytes)?;
                    return Ok(Self::Vmm {
                        _arena: Arc::clone(a),
                        ptr,
                        len,
                        _marker: PhantomData,
                    });
                }
            }
        }
        Ok(Self::Cuda(rd.next_slice::<T>(dev)?))
    }
}
