//! Row extents over the worker's separately reserved K/V planes (Inkling-2 `--kv-pool lazy`).

use anyhow::{bail, ensure, Result};
use cudarc::driver::{sys, CudaDevice};
use std::sync::Arc;

use crate::inkling2::kv::PoolPlane;
use crate::kv_vmm::{rows_grid, KvVmm, Mode, PAGE};

const FLOOR: usize = 4096;

pub(super) fn requested_bytes(mode: Mode, bytes: Option<usize>) -> Result<Option<usize>> {
    match mode {
        Mode::Full => Ok(None),
        Mode::Lazy => bytes.map(Some).ok_or_else(|| anyhow::anyhow!("Inkling-2 --kv-pool lazy requires --kv-pool-gb")),
    }
}

// Model, target work and image tower are already allocated when this fit check runs.
pub(super) struct Fit {
    fixed: usize,
    serving: usize,
    floor: u64,
}

impl Fit {
    pub(super) fn new(g: &super::GpuModel, lanes: usize, ctx: usize, mtp: bool, prefix: bool, image_tokens: Option<usize>) -> Self {
        let c = &g.cfg;
        let n = c.visits();
        let sliding = (0..n).filter(|&slot| {
            let l = if slot < c.layers { slot } else { c.loop_start + (slot - c.layers) % c.loop_len() };
            c.is_sliding[l]
        }).count();
        let kvw = g.rank.kvw();
        let rings = n * super::RING * (2 * kvw + 2 * c.hidden) * 4;
        let target = sliding * super::SWA_CAP * kvw * 4 + rings;
        // The drafter's planes are all per-lane device rings (its full-attention layer is capped at
        // MTP_FULL_CAP rows), none pooled; the prefix snapshot copies every ring whole.
        let drafter = if mtp {
            let (layers, local) = c.mtp.as_ref().map_or((0, 0), |m| (m.layers, m.local_layer_ids.len()));
            let full_ring = ctx.max(16).next_power_of_two().min(crate::inkling2::mtp::gpu::MTP_FULL_CAP)
                .max(crate::inkling2::mtp::gpu::LOCAL_CAP);
            local * crate::inkling2::mtp::gpu::LOCAL_CAP * 1024 * 4 + (layers - local) * full_ring * 1024 * 4 + c.hidden * 2
        } else { 0 };
        let fixed = (target + drafter + if mtp { 128 << 20 } else { 0 }) * lanes
            + if mtp { 2 << 30 } else { 0 };
        let snapshot = if prefix { sliding * super::prefix::WIN * kvw * 4 + rings + drafter } else { 0 };
        let image = image_tokens.map_or(0, |tokens| tokens * (c.hidden * 4 + 4 * 4800 * 4));
        let tower = image_tokens.map_or(0, |_| 256 << 20);
        let serving = (snapshot + 3 * ctx * 4 + image) * lanes + tower + (1 << 30);
        let configured: u64 = crate::opts::var(crate::opt!("fit-floor-gb")).ok().and_then(|v| v.parse().ok()).unwrap_or(20);
        let floor = (configured * 1_000_000_000).max(crate::dsv41::tp::mem::floor());
        Self { fixed, serving, floor }
    }

    pub(super) fn check(&self, pool_to_allocate: Option<usize>) -> Result<()> {
        let available = crate::memwatch::mem_available_bytes().ok_or_else(|| anyhow::anyhow!("Inkling-2 Lazy fit: MemAvailable is unavailable"))?;
        let pending = pool_to_allocate.map_or(0, |bytes| bytes.div_ceil(PAGE) * PAGE + self.fixed);
        let need = pending as u64 + self.serving as u64 + self.floor;
        ensure!(available >= need,
            "Inkling-2 Lazy KV pool does not fit: need {:.2} GB available (pending {:.2}, serving {:.2}, floor {:.2}); MemAvailable {:.2} GB",
            need as f64 / 1e9, pending as f64 / 1e9, self.serving as f64 / 1e9, self.floor as f64 / 1e9, available as f64 / 1e9);
        Ok(())
    }
}

/// A request needs its whole prompt and the first decode row. The length already includes a reused prefix.
pub(super) fn admission_extent(tokens: usize, cap: usize) -> Option<usize> {
    (tokens > 0 && tokens < cap).then(|| tokens + 1)
}

struct LaneExtent {
    planes: Vec<PoolPlane>,
    mapped: usize,
}

pub(super) struct Layout {
    cap: usize,
    lanes: Vec<LaneExtent>,
}

impl Layout {
    pub(super) fn new(cap: usize, planes: Vec<Vec<PoolPlane>>) -> Self {
        Self { cap, lanes: planes.into_iter().map(|planes| LaneExtent { planes, mapped: 0 }).collect() }
    }

    fn extent(&self, rows: usize) -> usize {
        rows_grid(rows.max(FLOOR), self.cap)
    }

    // Only idle lanes above the floor can give back pages. Lower mapped extents go first.
    fn victims(&self, busy: &[bool], keep: usize) -> Vec<usize> {
        let floor = self.extent(0);
        let mut idle: Vec<_> = (0..self.lanes.len())
            .filter(|&i| i != keep && !busy[i] && self.lanes[i].mapped > floor)
            .collect();
        idle.sort_unstable_by_key(|&i| (self.lanes[i].mapped, i));
        idle
    }

    fn pages(&self, requested_lane: usize, rows: usize) -> usize {
        self.lanes.iter().enumerate().map(|(i, lane)| {
            let extent = self.extent(if i == requested_lane { rows } else { 0 });
            lane.planes.iter().map(|p| page_count(extent, p.row_bytes)).sum::<usize>()
        }).sum()
    }
}

fn page_count(rows: usize, row_bytes: usize) -> usize {
    (rows * row_bytes).div_ceil(PAGE)
}

fn page_span(plane: PoolPlane, from: usize, to: usize) -> (u64, usize) {
    let a = page_count(from, plane.row_bytes) * PAGE;
    let b = page_count(to, plane.row_bytes) * PAGE;
    (plane.addr + a as u64, b - a)
}

pub(super) struct LazyKv<'a> {
    pub(super) layout: Layout,
    pool: &'a mut KvVmm,
    dev: &'a Arc<CudaDevice>,
}

impl<'a> LazyKv<'a> {
    pub(super) fn new(layout: Layout, pool: &'a mut KvVmm, dev: &'a Arc<CudaDevice>) -> Self {
        Self { layout, pool, dev }
    }

    pub(super) fn floor(&self) -> usize { self.layout.extent(0) }
    pub(super) fn covers(&self, lane: usize, rows: usize) -> bool { self.layout.lanes[lane].mapped >= rows }

    pub(super) fn boot(&mut self) -> Result<()> {
        ensure!(self.fits_alone(0, self.floor()), "Inkling-2 KV pool is smaller than the lane floors");
        for i in 0..self.layout.lanes.len() {
            ensure!(self.ensure(i, self.floor())?, "Inkling-2 KV pool ran out while mapping the lane floors");
        }
        Ok(())
    }

    pub(super) fn fits_alone(&self, lane: usize, rows: usize) -> bool {
        rows <= self.layout.cap && self.layout.pages(lane, rows) <= self.pool.pool_pages()
    }

    pub(super) fn victims(&self, busy: &[bool], keep: usize) -> Vec<usize> { self.layout.victims(busy, keep) }

    /// One lane's full-attention planes grow as one transaction. Capacity failure maps nothing.
    pub(super) fn ensure(&mut self, li: usize, rows: usize) -> Result<bool> {
        ensure!(rows <= self.layout.cap, "Inkling-2 KV extent {rows} exceeds context {}", self.layout.cap);
        let want = self.layout.extent(rows);
        let lane = &mut self.layout.lanes[li];
        let old = lane.mapped;
        if want <= old { return Ok(true); }
        let needed = lane.planes.iter().map(|&plane| page_span(plane, old, want).1 / PAGE).sum::<usize>();
        if needed > self.pool.free_pages() { return Ok(false); }
        self.dev.bind_to_thread()?;
        for &plane in &lane.planes {
            let (at, len) = page_span(plane, old, want);
            if let Err(e) = self.pool.ensure(at, len) {
                for &plane in &lane.planes {
                    let (at, len) = page_span(plane, old, want);
                    if let Err(rollback) = self.pool.drop_range(at, len) {
                        bail!("Inkling-2 KV map failed: {e:#}; rollback failed: {rollback:#}");
                    }
                }
                return Err(e);
            }
        }
        lane.mapped = want;
        Ok(true)
    }

    /// Invalidation of any affected prefix precedes this call. Wait for graph and eager work alike.
    pub(super) fn trim(&mut self, li: usize, keep: usize) -> Result<bool> {
        let want = self.layout.extent(keep);
        let lane = &mut self.layout.lanes[li];
        let old = lane.mapped;
        if want >= old { return Ok(false); }
        self.dev.bind_to_thread()?;
        let status = unsafe { sys::cuCtxSynchronize() };
        ensure!(status == sys::CUresult::CUDA_SUCCESS, "Inkling-2 KV reclaim synchronization: {status:?}");
        lane.mapped = want;
        for &plane in &lane.planes {
            let (at, len) = page_span(plane, want, old);
            self.pool.drop_range(at, len)?;
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lazy_requires_explicit_pool_size() {
        assert!(requested_bytes(Mode::Lazy, None).unwrap_err().to_string().contains("--kv-pool-gb"));
        assert_eq!(requested_bytes(Mode::Lazy, Some(40_000_000_000)).unwrap(), Some(40_000_000_000));
        assert_eq!(requested_bytes(Mode::Full, Some(1_000_000_000)).unwrap(), None);
    }

    #[test]
    fn floor_grid_and_page_bounds() {
        let layout = Layout::new(1_048_576, Vec::new());
        assert_eq!(layout.extent(0), 4096);
        assert_eq!(layout.extent(4096), 4096);
        assert_eq!(layout.extent(4097), 8192);
        let layout = Layout::new(4100, Vec::new());
        assert_eq!(layout.extent(4097), 4100);
        let plane = PoolPlane { addr: 0x400000, row_bytes: 2048 };
        assert_eq!(page_span(plane, 0, 1024), (0x400000, PAGE));
        assert_eq!(page_span(plane, 1024, 1025), (0x400000 + PAGE as u64, PAGE));
        assert_eq!(page_span(plane, 4096, 4100), (0x400000 + 4 * PAGE as u64, PAGE));
    }

    #[test]
    fn admission_bounds_and_pool_capacity_use_the_whole_prompt() {
        assert_eq!(admission_extent(0, 1_048_576), None);
        assert_eq!(admission_extent(1_048_576, 1_048_576), None);
        assert_eq!(admission_extent(1_048_575, 1_048_576), Some(1_048_576));
        assert_eq!(admission_extent(4096, 1_048_576), Some(4097));
        let plane = PoolPlane { addr: 0, row_bytes: 2048 };
        let layout = Layout::new(1_048_576, vec![vec![plane; 18]; 8]);
        assert_eq!(layout.pages(0, 1_048_576), 18_936);
        assert!(layout.pages(0, 1_048_576) * PAGE < 40_000_000_000);
    }

    #[test]
    fn eviction_is_smallest_idle_first_and_protects_the_current_lane() {
        let mut layout = Layout::new(1_048_576, vec![vec![]; 5]);
        for (lane, mapped) in layout.lanes.iter_mut().zip([16_384, 4_096, 8_192, 12_288, 20_480]) {
            lane.mapped = mapped;
        }
        assert_eq!(layout.victims(&[false, false, false, true, false], 4), vec![2, 0]);
    }
}
