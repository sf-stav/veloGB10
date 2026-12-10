//! Owning stock K/V storage and non-owning views of the serve worker's VMM planes.

use anyhow::Result;
use cudarc::driver::{CudaDevice, CudaSlice, DeviceSlice};
use std::sync::Arc;

use crate::kv_vmm::KvVmm;

pub(super) enum KvPlane {
    Device(CudaSlice<u16>),
    Vmm { addr: u64, len: usize },
}

impl KvPlane {
    pub(super) fn pair(dev: &Arc<CudaDevice>, len: usize, pool: Option<&mut KvVmm>) -> Result<(Self, Self)> {
        if let Some(pool) = pool {
            let bytes = len * std::mem::size_of::<u16>();
            let k = pool.reserve(bytes, false)?;
            let v = pool.reserve(bytes, false)?;
            return Ok((Self::Vmm { addr: k, len }, Self::Vmm { addr: v, len }));
        }
        let mut k = dev.alloc_zeros::<u16>(len)?;
        let mut v = dev.alloc_zeros::<u16>(len)?;
        dev.memset_zeros(&mut k)?;
        dev.memset_zeros(&mut v)?;
        Ok((Self::Device(k), Self::Device(v)))
    }

    pub(super) fn ptr(&self) -> u64 {
        match self {
            Self::Device(slice) => super::gpu::dp(slice),
            Self::Vmm { addr, .. } => *addr,
        }
    }

    pub(super) fn len(&self) -> usize {
        match self {
            Self::Device(slice) => slice.len(),
            Self::Vmm { len, .. } => *len,
        }
    }
}

/// One VMM reservation with its logical position stride.
#[derive(Clone, Copy)]
pub(super) struct PoolPlane {
    pub(super) addr: u64,
    pub(super) row_bytes: usize,
}

pub(super) fn pooled_planes<'a>(kc: &'a [KvPlane], vc: &'a [KvPlane], caps: &'a [usize])
                                -> impl Iterator<Item = PoolPlane> + 'a {
    kc.iter().zip(vc).zip(caps).flat_map(|((k, v), &cap)| {
        [k, v].into_iter().filter_map(move |plane| match plane {
            KvPlane::Vmm { addr, len } => Some(PoolPlane { addr: *addr, row_bytes: len / cap * std::mem::size_of::<u16>() }),
            KvPlane::Device(_) => None,
        })
    })
}
