//! Extent/range math for the shared KV pool (`--kv-pool lazy|full`): every KV dtype
//! registers its positional planes (K/V or sealed, plus QSA raw keys) into one
//! `PoolGeom` registry, so map/drop/write/alias is written once.
//!
//! Dependency-free on purpose (the constants duplicated from `kv_vmm` are pinned by
//! `debug_assert`), so its tests run where there is no CUDA toolchain:
//! `rustc --edition 2021 --test src/gpu/kv_pool_geom.rs`.

/// Rows every lane maps at boot (capture warmup probes touch row 0).
pub const KV_POOL_FLOOR_ROWS: usize = 4096;
/// Rows mapped ahead of `pos` (verify block, seal lag, QSA read-ahead).
pub const KV_POOL_MARGIN_ROWS: usize = 1024;
/// Physical page size of the shared pool. Must equal `crate::kv_vmm::PAGE`.
pub const KV_POOL_PAGE: usize = 2 << 20;
/// Extent grid: mapped extents round up to a multiple of this many rows.
pub const KV_POOL_GRID_ROWS: usize = 4096;

/// `kv_vmm::rows_grid`: round `rows` up to the extent grid, capped at `cap`.
pub fn rows_grid(rows: usize, cap: usize) -> usize {
    rows.div_ceil(KV_POOL_GRID_ROWS).saturating_mul(KV_POOL_GRID_ROWS).min(cap)
}

/// Mapped extent (rows) for a lane about to touch position rows `< rows`.
pub fn extent_rows(rows: usize, cap: usize) -> usize {
    rows_grid(rows.saturating_add(KV_POOL_MARGIN_ROWS), cap)
}

/// The extent every lane keeps mapped even when idle/evicted.
pub fn floor_extent(cap: usize) -> usize {
    extent_rows(KV_POOL_FLOOR_ROWS, cap)
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// Smallest `rows` with `rows * row_bytes` a multiple of `KV_POOL_PAGE`: a `cap`
/// that is a multiple of it puts every (slot, head) range on a page boundary.
/// 144 B -> 131072 rows, 320/192 B -> 32768, 128 B -> 16384.
pub fn page_aligned_row_step(row_bytes: usize) -> usize {
    if row_bytes == 0 {
        return 1;
    }
    KV_POOL_PAGE / gcd(KV_POOL_PAGE, row_bytes)
}

/// Smallest sealed-block stride whose byte size is a whole number of pages.
pub fn page_aligned_stride_blocks(usable_blocks: usize, nsub: usize, blk_bytes: usize) -> usize {
    let unit = nsub * blk_bytes;
    if unit == 0 {
        return usable_blocks;
    }
    let step = KV_POOL_PAGE / gcd(KV_POOL_PAGE, unit);
    usable_blocks.div_ceil(step) * step
}

/// Pooled planes of one SealKV state; a QSA base of 0 = no QSA plane.
#[derive(Clone, Debug)]
pub struct SealPoolGeom {
    /// KV stride: positions per slot (the per-lane context cap).
    pub cap: usize,
    pub slots: usize,
    /// KV heads per slot (TP-local; the pool is TP=1 only, so this is the full count).
    pub nkv: usize,
    /// 128-dim sub-blocks per head (`head_dim / 128`).
    pub nsub: usize,
    /// Bytes per sealed 16-token block, per sub-block.
    pub blk_bytes: usize,
    /// Sealed-block stride per (slot, head). Lazy pads it to whole pages so every
    /// range is page-aligned; the descriptor sent to the kernels carries it.
    pub max_blocks: usize,
    /// Sealed blocks that can hold data at that stride.
    pub usable_blocks: usize,
    /// Sink capacity: positions below it live in the unpooled sink ring.
    pub sink_cap: usize,
    pub blk_tokens: usize,
    /// QSA indexer head dim (0 = no QSA planes pooled).
    pub hdx: usize,
    pub sealed_bases: Vec<u64>,
    pub qsa_bases: Vec<u64>,
}

/// Alias `shared_len` bytes at the source, copy the next `copy_len` privately.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AliasRange {
    pub src_at: u64,
    pub dst_at: u64,
    pub shared_len: usize,
    pub copy_len: usize,
}

/// The full fork plan across every pooled plane (see `PoolGeom::alias_plan`).
#[derive(Clone, Debug, Default)]
pub struct AliasPlan {
    pub ranges: Vec<AliasRange>,
}

impl AliasPlan {
    pub fn shared_pages(&self) -> usize {
        self.ranges.iter().map(|r| r.shared_len / KV_POOL_PAGE).sum()
    }
    pub fn copy_bytes(&self) -> usize {
        self.ranges.iter().map(|r| r.copy_len).sum()
    }
}

impl SealPoolGeom {
    /// Bytes of one (slot, head) sealed plane.
    pub fn head_stride_bytes(&self) -> usize {
        self.max_blocks * self.nsub * self.blk_bytes
    }

    /// Sealed blocks covering positions `< rows` (mapping the full prefix is safe).
    pub fn sealed_blocks_for(&self, rows: usize) -> usize {
        rows.saturating_sub(self.sink_cap)
            .div_ceil(self.blk_tokens)
            .min(self.usable_blocks)
    }

    /// Prefix bytes of one (slot, head) sealed plane covering positions `< rows`.
    pub fn sealed_prefix_bytes(&self, rows: usize) -> usize {
        self.sealed_blocks_for(rows) * self.nsub * self.blk_bytes
    }

    /// Prefix bytes of one slot's QSA plane covering positions `< rows`.
    pub fn qsa_prefix_bytes(&self, rows: usize) -> usize {
        rows.min(self.cap) * self.hdx * 2
    }

    /// Bytes of one slot's whole QSA plane.
    pub fn qsa_slot_bytes(&self) -> usize {
        self.cap * self.hdx * 2
    }

}

/// Pooled planes of one row-major state: per layer a K, a V and a QSA plane, laid
/// out `[kv_slots][nkv][stride][row_bytes]` (QSA `[kv_slots][stride][hdx]`). No sink,
/// no seal frontier: rows before the resume point are written and immutable.
#[derive(Clone, Debug)]
pub struct RowPoolGeom {
    pub cap: usize,
    pub slots: usize,
    pub nkv: usize,
    /// Bytes per position row, one head (k8v4 at head_dim 256: K 320, V 192).
    pub k_row_bytes: usize,
    pub v_row_bytes: usize,
    pub hdx: usize,
    pub k_bases: Vec<u64>,
    pub v_bases: Vec<u64>,
    pub qsa_bases: Vec<u64>,
}

impl RowPoolGeom {
    fn qsa_slot_bytes(&self) -> usize {
        self.cap * self.hdx * 2
    }

}

/// How a range's filled prefix grows with rows: linear, or in sealed blocks.
#[derive(Clone, Copy, Debug)]
pub enum PrefixKind {
    /// `rows * bytes_per_row`, capped at the range capacity.
    Linear { bytes_per_row: usize },
    /// Sealed: blocks of `block_bytes`, at most `usable_blocks`; a fork stops at the
    /// source's seal frontier.
    Sealed { sink_cap: usize, blk_tokens: usize, block_bytes: usize, usable_blocks: usize },
}

impl PrefixKind {
    fn prefix_bytes(&self, rows: usize, cap: usize, capacity: usize) -> usize {
        match *self {
            PrefixKind::Linear { bytes_per_row } =>
                rows.min(cap) * bytes_per_row,
            PrefixKind::Sealed { sink_cap, blk_tokens, block_bytes, usable_blocks } =>
                rows.saturating_sub(sink_cap).div_ceil(blk_tokens)
                    .min(usable_blocks) * block_bytes,
        }.min(capacity)
    }
    fn is_sealed(&self) -> bool { matches!(self, PrefixKind::Sealed { .. }) }
}

/// One positional range: a byte prefix at `offset` in the slot's plane slice.
#[derive(Clone, Copy, Debug)]
pub struct RangeDesc {
    pub offset: usize,
    pub capacity: usize,
    pub prefix: PrefixKind,
    /// Keep up to the resume row (sealed: the 16-aligned boundary below it).
    pub qsa_keep: bool,
}

/// Role of a registered plane, for allocation-side base lookup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlaneRole { Sealed, K, V, Qsa }

/// One reserved VA plane: `slots` slices of `slot_stride`, holding `ranges`.
#[derive(Clone, Debug)]
pub struct PlaneDesc {
    pub base: u64,
    pub role: PlaneRole,
    pub layer: usize,
    pub slot_stride: usize,
    pub ranges: Vec<RangeDesc>,
}

/// The registry of one state's pooled planes; scheduler and state code go through
/// these methods only.
#[derive(Clone, Debug)]
pub struct PoolGeom {
    pub cap: usize,
    pub slots: usize,
    pub planes: Vec<PlaneDesc>,
    /// SealKV descriptor stride when a sealed plane is registered.
    pub seal_max_blocks: Option<usize>,
}

impl PoolGeom {
    pub fn cap(&self) -> usize { self.cap }

    pub fn plane_base(&self, role: PlaneRole, layer: usize) -> u64 {
        self.planes.iter()
            .find(|p| p.role == role && p.layer == layer)
            .map(|p| p.base).unwrap_or(0)
    }
    pub fn qsa_base(&self, ord: usize) -> u64 { self.plane_base(PlaneRole::Qsa, ord) }

    fn range_at(&self, plane: &PlaneDesc, range: &RangeDesc, slot: usize) -> u64 {
        plane.base + (slot * plane.slot_stride + range.offset) as u64
    }

    pub fn slot_ranges(&self, slot: usize, rows: usize) -> Vec<(u64, usize)> {
        let mut out = Vec::new();
        for plane in &self.planes {
            if plane.base == 0 { continue; }
            for range in &plane.ranges {
                let len = range.prefix.prefix_bytes(rows, self.cap, range.capacity);
                if len > 0 {
                    out.push((self.range_at(plane, range, slot), len));
                }
            }
        }
        out
    }

    pub fn slot_drop_ranges(&self, slot: usize, keep_rows: usize) -> Vec<(u64, usize)> {
        self.slot_write_ranges_past(slot, keep_rows, keep_rows)
    }

    /// Ranges a resuming lane writes: from the kept prefix, straddling page included.
    pub fn slot_write_ranges_past(
        &self, slot: usize, sealed_keep_rows: usize, qsa_keep_rows: usize,
    ) -> Vec<(u64, usize)> {
        let mut out = Vec::new();
        for plane in &self.planes {
            if plane.base == 0 { continue; }
            for range in &plane.ranges {
                let keep_rows = if range.qsa_keep { qsa_keep_rows } else { sealed_keep_rows };
                let keep = range.prefix.prefix_bytes(keep_rows, self.cap, range.capacity);
                if keep < range.capacity {
                    out.push((self.range_at(plane, range, slot) + keep as u64,
                              range.capacity - keep));
                }
            }
        }
        out
    }

    /// Alias the completely filled pages of `[0, reuse)`, copy each range's partial
    /// tail privately. Sealed stops at `seal_end`; an unaligned range copies whole.
    pub fn alias_plan(&self, src: usize, dst: usize, reuse: usize, seal_end: usize) -> AliasPlan {
        let mut ranges = Vec::new();
        for plane in &self.planes {
            if plane.base == 0 { continue; }
            for range in &plane.ranges {
                let filled_rows = if range.prefix.is_sealed() {
                    seal_end.min(reuse)
                } else {
                    reuse
                };
                let filled = range.prefix.prefix_bytes(filled_rows, self.cap, range.capacity);
                if filled == 0 { continue; }
                let src_at = self.range_at(plane, range, src);
                let dst_at = self.range_at(plane, range, dst);
                let shared_len = if src_at.is_multiple_of(KV_POOL_PAGE as u64)
                    && dst_at.is_multiple_of(KV_POOL_PAGE as u64)
                {
                    filled / KV_POOL_PAGE * KV_POOL_PAGE
                } else {
                    0
                };
                ranges.push(AliasRange {
                    src_at, dst_at, shared_len, copy_len: filled - shared_len,
                });
            }
        }
        AliasPlan { ranges }
    }

    pub fn slot_pages(&self, slot: usize, rows: usize) -> usize {
        union_pages(&self.slot_ranges(slot, rows))
    }

    pub fn floor_pages(&self) -> usize {
        let rows = floor_extent(self.cap);
        (0..self.slots).map(|s| self.slot_pages(s, rows)).sum()
    }

    pub fn fits_alone(&self, rows: usize, pool_pages: usize) -> bool {
        if rows > self.cap || self.slots == 0 {
            return false;
        }
        let one = self.slot_pages(0, extent_rows(rows, self.cap));
        let floors = self.floor_pages() - self.slot_pages(0, floor_extent(self.cap));
        one + floors <= pool_pages
    }
}

impl SealPoolGeom {
    /// Register the sealed + QSA planes in the generic registry.
    pub fn pool_geom(&self) -> PoolGeom {
        let head_stride = self.head_stride_bytes();
        let mut planes = Vec::new();
        for (li, &base) in self.sealed_bases.iter().enumerate() {
            planes.push(PlaneDesc {
                base, role: PlaneRole::Sealed, layer: li,
                slot_stride: self.nkv * head_stride,
                ranges: (0..self.nkv).map(|h| RangeDesc {
                    offset: h * head_stride,
                    capacity: head_stride,
                    prefix: PrefixKind::Sealed {
                        sink_cap: self.sink_cap,
                        blk_tokens: self.blk_tokens,
                        block_bytes: self.nsub * self.blk_bytes,
                        usable_blocks: self.usable_blocks,
                    },
                    qsa_keep: false,
                }).collect(),
            });
            let qbase = self.qsa_bases.get(li).copied().unwrap_or(0);
            if qbase != 0 {
                planes.push(PlaneDesc {
                    base: qbase, role: PlaneRole::Qsa, layer: li,
                    slot_stride: self.qsa_slot_bytes(),
                    ranges: vec![RangeDesc {
                        offset: 0,
                        capacity: self.qsa_slot_bytes(),
                        prefix: PrefixKind::Linear { bytes_per_row: self.hdx * 2 },
                        qsa_keep: true,
                    }],
                });
            }
        }
        PoolGeom { cap: self.cap, slots: self.slots, planes,
                   seal_max_blocks: Some(self.max_blocks) }
    }
}

impl RowPoolGeom {
    /// Register the K + V + QSA planes (row bytes are the only per-dtype difference).
    pub fn pool_geom(&self) -> PoolGeom {
        let mut planes = Vec::new();
        for (li, (&kb, &vb)) in self.k_bases.iter().zip(self.v_bases.iter()).enumerate() {
            for (base, role, row_bytes) in
                [(kb, PlaneRole::K, self.k_row_bytes), (vb, PlaneRole::V, self.v_row_bytes)]
            {
                let head_stride = self.cap * row_bytes;
                planes.push(PlaneDesc {
                    base, role, layer: li,
                    slot_stride: self.nkv * head_stride,
                    ranges: (0..self.nkv).map(|h| RangeDesc {
                        offset: h * head_stride,
                        capacity: head_stride,
                        prefix: PrefixKind::Linear { bytes_per_row: row_bytes },
                        qsa_keep: true,
                    }).collect(),
                });
            }
            let qbase = self.qsa_bases.get(li).copied().unwrap_or(0);
            if qbase != 0 {
                planes.push(PlaneDesc {
                    base: qbase, role: PlaneRole::Qsa, layer: li,
                    slot_stride: self.qsa_slot_bytes(),
                    ranges: vec![RangeDesc {
                        offset: 0,
                        capacity: self.qsa_slot_bytes(),
                        prefix: PrefixKind::Linear { bytes_per_row: self.hdx * 2 },
                        qsa_keep: true,
                    }],
                });
            }
        }
        PoolGeom { cap: self.cap, slots: self.slots, planes, seal_max_blocks: None }
    }
}

/// Exact count of distinct `KV_POOL_PAGE` pages touched by `ranges` (VA, len).
pub fn union_pages(ranges: &[(u64, usize)]) -> usize {
    let mut iv: Vec<(u64, u64)> = ranges
        .iter()
        .filter(|&&(_, len)| len > 0)
        .map(|&(at, len)| (at / KV_POOL_PAGE as u64, (at + len as u64).div_ceil(KV_POOL_PAGE as u64)))
        .collect();
    iv.sort_unstable();
    let mut total = 0u64;
    let mut cur: Option<(u64, u64)> = None;
    for (a, b) in iv {
        match cur {
            Some((ca, cb)) if a <= cb => cur = Some((ca, cb.max(b))),
            Some((ca, cb)) => {
                total += cb - ca;
                cur = Some((a, b));
            }
            None => cur = Some((a, b)),
        }
    }
    if let Some((ca, cb)) = cur {
        total += cb - ca;
    }
    total as usize
}

/// Idle-lane eviction order: mapped past the floor, smallest extent first, keeping the
/// largest idle lane (the long conversation goes last).
pub fn victim_order(mapped_rows: &[usize], keep: &[bool], floor_rows: usize) -> Vec<usize> {
    let mut idle: Vec<(usize, usize)> = mapped_rows
        .iter()
        .enumerate()
        .filter(|&(s, &rows)| rows > floor_rows && !keep.get(s).copied().unwrap_or(true))
        .map(|(s, &rows)| (rows, s))
        .collect();
    idle.sort_unstable();
    if idle.len() > 1 {
        idle.pop();
    }
    idle.into_iter().map(|(_, s)| s).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Qwen4-35B-A3B geometry at a 1M stride: 10 full-attention layers, 2 KV heads,
    /// head_dim 256 (nsub 2), SealKV k4v2 blocks, QSA indexer head dim 128.
    fn qwen4_geom(slots: usize, cap: usize) -> SealPoolGeom {
        let layers = 10;
        SealPoolGeom {
            cap,
            slots,
            nkv: 2,
            nsub: 2,
            blk_bytes: 1888,
            max_blocks: page_aligned_stride_blocks((cap - 128).div_ceil(16), 2, 1888),
            usable_blocks: (cap - 128).div_ceil(16),
            sink_cap: 128,
            blk_tokens: 16,
            hdx: 128,
            // Page-aligned, well-separated plane bases (real reserves are 2 MiB aligned).
            sealed_bases: (0..layers).map(|i| 0x1_0000_0000 + (i as u64) * 0x4000_0000).collect(),
            qsa_bases: (0..layers).map(|i| 0x2_0000_0000 + (i as u64) * 0x4000_0000).collect(),
        }
    }

    #[test]
    fn extent_grid_and_cap() {
        assert_eq!(extent_rows(0, 1 << 20), 4096);
        assert_eq!(extent_rows(4096, 1 << 20), 8192); // floor + margin rounds to next grid
        assert_eq!(floor_extent(1 << 20), 8192);
        assert_eq!(extent_rows(100_000, 1 << 20), 102_400);
        assert_eq!(extent_rows(1 << 20, 1 << 20), 1 << 20); // capped at the stride
        assert_eq!(floor_extent(4096), 4096); // small stride: floor is the whole window
    }

    #[test]
    fn sealed_prefix_boundaries() {
        let g = qwen4_geom(8, 1 << 20);
        assert_eq!(g.sealed_blocks_for(0), 0);
        assert_eq!(g.sealed_blocks_for(128), 0); // sink only, nothing sealed yet
        assert_eq!(g.sealed_blocks_for(129), 1);
        assert_eq!(g.sealed_blocks_for(144), 1);
        assert_eq!(g.sealed_blocks_for(145), 2);
        assert_eq!(g.sealed_blocks_for(1 << 20), g.usable_blocks);
        assert_eq!(g.sealed_prefix_bytes(1 << 20), g.usable_blocks * g.nsub * g.blk_bytes);
        // Lazy stride is padded to whole pages so every (slot, head) range is page-aligned.
        assert_eq!(g.head_stride_bytes() % KV_POOL_PAGE, 0);
        assert!(g.max_blocks >= g.usable_blocks);
        // k2v2 blocks are smaller; prefix scales with blk_bytes only.
        let mut g2 = g.clone();
        g2.blk_bytes = 1376;
        assert_eq!(g2.sealed_prefix_bytes(8192), g.sealed_prefix_bytes(8192) * 1376 / 1888);
    }

    #[test]
    fn slot_ranges_shape_and_offsets() {
        let g = qwen4_geom(8, 1 << 20);
        let rows = 100_000;
        let r = g.pool_geom().slot_ranges(3, rows);
        assert_eq!(r.len(), 10 * (2 + 1)); // per layer: 2 heads + QSA
        let head_stride = g.head_stride_bytes();
        // First range: layer 0, slot 3, head 0.
        assert_eq!(r[0].0, g.sealed_bases[0] + (3 * 2 * head_stride) as u64);
        assert_eq!(r[0].1, g.sealed_prefix_bytes(rows));
        // Second: head 1, one head-stride later.
        assert_eq!(r[1].0, r[0].0 + head_stride as u64);
        // Third: QSA prefix of slot 3.
        assert_eq!(r[2].0, g.qsa_bases[0] + (3 * g.qsa_slot_bytes()) as u64);
        assert_eq!(r[2].1, rows * 128 * 2);
        // No QSA planes -> sealed ranges only.
        let mut gq = g.clone();
        gq.qsa_bases = vec![0; 10];
        assert_eq!(gq.pool_geom().slot_ranges(0, rows).len(), 20);
        // Sink-only extent maps no sealed bytes but still maps QSA rows.
        let r0 = g.pool_geom().slot_ranges(0, 128);
        assert_eq!(r0.len(), 10);
        assert!(r0.iter().all(|&(_, len)| len == 128 * 128 * 2));
    }

    #[test]
    fn drop_ranges_complement_prefix() {
        let g = qwen4_geom(8, 1 << 20);
        let keep = floor_extent(g.cap);
        let pre = g.pool_geom().slot_ranges(1, keep);
        let drop = g.pool_geom().slot_drop_ranges(1, keep);
        assert_eq!(pre.len(), drop.len());
        for ((pa, pl), (da, dl)) in pre.iter().zip(drop.iter()) {
            assert_eq!(pa + *pl as u64, *da); // drop starts where the prefix ends
            let _ = dl;
        }
        // Truncating to the full stride drops only the sealed alignment padding
        // (QSA has none at a 1M stride).
        let full_drop = g.pool_geom().slot_drop_ranges(0, g.cap);
        assert_eq!(full_drop.len(), 20);
        assert!(full_drop.iter().all(|&(_, len)| len == g.head_stride_bytes() - g.sealed_prefix_bytes(g.cap)));
    }

    #[test]
    fn page_aligned_row_step_matches_row_sizes() {
        use super::{page_aligned_row_step, KV_POOL_PAGE};
        // First token count whose rows fill whole pool pages.
        assert_eq!(page_aligned_row_step(144), 131_072); // nvfp4 K/V rows
        assert_eq!(page_aligned_row_step(320), 32_768); // k8v4 K
        assert_eq!(page_aligned_row_step(192), 32_768); // k8v4 V
        assert_eq!(page_aligned_row_step(128), 16_384); // FP8 QSA
        assert_eq!(page_aligned_row_step(256), 8_192); // bf16 QSA
        assert_eq!(page_aligned_row_step(KV_POOL_PAGE), 1);
        // Exactly that many rows is aligned; one row less is not.
        for (row, step) in [(144, 131_072), (320, 32_768), (128, 16_384)] {
            assert_eq!((step * row) % KV_POOL_PAGE, 0);
            assert_ne!((step - 1) * row % KV_POOL_PAGE, 0);
        }
        // The shipped Qwen4 strides: 32K misaligns nvfp4 K/V, 128K/256K/1M do not.
        assert_ne!(32_768 % page_aligned_row_step(144), 0);
        for cap in [131_072, 262_144, 524_288, 1_048_576] {
            assert_eq!(cap % page_aligned_row_step(144), 0);
        }
    }

    #[test]
    fn union_pages_exact() {
        let p = KV_POOL_PAGE as u64;
        assert_eq!(union_pages(&[]), 0);
        assert_eq!(union_pages(&[(0, 1)]), 1);
        assert_eq!(union_pages(&[(0, KV_POOL_PAGE)]), 1);
        assert_eq!(union_pages(&[(0, KV_POOL_PAGE + 1)]), 2);
        // Two ranges sharing a page count once; disjoint ranges add.
        assert_eq!(union_pages(&[(0, 100), (100, 100)]), 1);
        assert_eq!(union_pages(&[(0, 100), (p, 100)]), 2);
        assert_eq!(union_pages(&[(p - 50, 100)]), 2); // straddles the boundary
    }

    #[test]
    fn pool_sizing_qwen4_1m() {
        // The motivating shape: c=8, 1M stride, ~3M-token shared pool. One 1M lane's
        // sealed+QSA footprint and the 8-lane floor must leave a 32 GiB pool usable.
        let g = qwen4_geom(8, 1 << 20);
        let one_m = g.pool_geom().slot_pages(0, extent_rows(1 << 20, g.cap)) * KV_POOL_PAGE;
        // ~4.6 GiB sealed (k4v2: 10 layers x 2 heads x 65528 blocks x 2 sub x 1888 B)
        // + 2.5 GiB QSA (10 x 1M x 128 x 2 B), page-rounded per range.
        assert!(one_m > 5 << 30 && one_m < 8 << 30, "one 1M lane = {one_m} B");
        let floors = g.pool_geom().floor_pages() * KV_POOL_PAGE;
        assert!(floors < 1 << 30, "8 floors = {floors} B");
        let pool32 = (32usize << 30) / KV_POOL_PAGE;
        assert!(g.pool_geom().fits_alone(1 << 20, pool32));
        assert!(!g.pool_geom().fits_alone(1 << 20, (4usize << 30) / KV_POOL_PAGE));
        assert!(!g.pool_geom().fits_alone((1 << 20) + 1, pool32)); // past the stride never fits
        // Three 1M lanes' extents fit the 32 GiB pool; eight do not (that is the point
        // of the pool: the budget is shared, not per-lane).
        let lane = g.pool_geom().slot_pages(0, extent_rows(1 << 20, g.cap));
        assert!(3 * lane <= pool32 && 8 * lane > pool32);
    }

    #[test]
    fn alias_plan_shares_only_completely_filled_pages() {
        let g = qwen4_geom(8, 1 << 20);
        // 100K fork, source sealed well past the fork point.
        let plan = g.pool_geom().alias_plan(0, 1, 100_000, 200_000);
        assert_eq!(plan.ranges.len(), 30);
        for r in &plan.ranges {
            assert_eq!(r.shared_len % KV_POOL_PAGE, 0);
            assert!(r.copy_len < KV_POOL_PAGE, "only the partial tail page is copied");
            assert_eq!(r.src_at % KV_POOL_PAGE as u64, r.dst_at % KV_POOL_PAGE as u64);
        }
        // Sealed: 236 B/token/head -> 11 full pages + partial; QSA: 256 B/token -> 12 + partial.
        let sealed = &plan.ranges[0];
        assert_eq!(sealed.shared_len, 11 * KV_POOL_PAGE);
        assert_eq!(sealed.shared_len + sealed.copy_len, g.sealed_prefix_bytes(100_000));
        let qsa = &plan.ranges[2];
        assert_eq!(qsa.shared_len, 12 * KV_POOL_PAGE);
        assert_eq!(qsa.shared_len + qsa.copy_len, 100_000 * 256);
        assert_eq!(plan.shared_pages(), 10 * (2 * 11 + 12));
        assert!(plan.copy_bytes() <= 30 * KV_POOL_PAGE);

        // Source sealed only to 50K: sealed pages past the seal frontier are
        // not completely filled and must not be aliased, however far the
        // shared prefix extends. QSA rows are all written, so they still share.
        let lagging = g.pool_geom().alias_plan(0, 1, 100_000, 50_000);
        assert_eq!(lagging.ranges[0].shared_len + lagging.ranges[0].copy_len,
                   g.sealed_prefix_bytes(50_000));
        assert_eq!(lagging.ranges[2].shared_len, 12 * KV_POOL_PAGE);

        // Short fork: no completely filled page yet, everything is the copy tail.
        let short = g.pool_geom().alias_plan(0, 1, 4096, 8192);
        assert_eq!(short.shared_pages(), 0);
        assert!(short.copy_bytes() > 0);
    }

    #[test]
    fn alias_plan_copies_unaligned_qsa_stride() {
        // A stride that is not a multiple of 8192 rows puts slot 1's QSA range
        // at a different in-page phase than slot 0's: aliasing would shift the
        // bytes, so the plan copies QSA and still aliases the padded sealed ranges.
        let g = qwen4_geom(8, 100_000);
        let plan = g.pool_geom().alias_plan(0, 1, 50_000, 90_000);
        assert!(plan.ranges[0].shared_len > 0, "sealed ranges stay page-aligned");
        assert_eq!(plan.ranges[2].shared_len, 0);
        assert_eq!(plan.ranges[2].copy_len, 50_000 * 256);
    }

    #[test]
    fn alias_plan_copies_same_nonzero_phase_qsa() {
        // cap 12288: QSA slot stride is 3 MiB, so slots 1 and 3 both start at
        // phase 1 MiB inside their page. Equal phase is not enough — cuMemMap
        // needs page-aligned addresses, so QSA copies and sealed still aliases.
        let g = qwen4_geom(8, 12_288);
        let plan = g.pool_geom().alias_plan(1, 3, 8192, 8192);
        assert_eq!(plan.ranges[2].shared_len, 0);
        assert_eq!(plan.ranges[2].copy_len, 8192 * 256);
    }

    #[test]
    fn write_ranges_past_include_straddling_page() {
        let g = qwen4_geom(8, 1 << 20);
        let keep = 32_768;
        let write = g.pool_geom().slot_write_ranges_past(1, keep, keep);
        assert_eq!(write.len(), 30);
        // First sealed write range starts exactly at the kept prefix, inside
        // the page that straddles it — privatizing must touch that page.
        let expect = g.sealed_bases[0] + (2 * g.head_stride_bytes() + g.sealed_prefix_bytes(keep)) as u64;
        assert_eq!(write[0].0, expect);
        assert!(write[0].0 % KV_POOL_PAGE as u64 != 0);
    }

    /// k8v4 geometry at a 1M stride: K row 320 B, V row 192 B, QSA 256 B/token/layer.
    fn k8v4_geom(slots: usize, cap: usize) -> RowPoolGeom {
        let layers = 10;
        RowPoolGeom {
            cap,
            slots,
            nkv: 2,
            k_row_bytes: 320,
            v_row_bytes: 192,
            hdx: 128,
            k_bases: (0..layers).map(|i| 0x1_0000_0000 + (i as u64) * 0x4_0000_0000).collect(),
            v_bases: (0..layers).map(|i| 0x3_0000_0000 + (i as u64) * 0x4_0000_0000).collect(),
            qsa_bases: (0..layers).map(|i| 0x2_0000_0000 + (i as u64) * 0x4_0000_0000).collect(),
        }
    }

    #[test]
    fn row_ranges_and_sizing_k8v4() {
        let g = k8v4_geom(8, 1 << 20);
        let r = g.pool_geom().slot_ranges(3, 100_000);
        assert_eq!(r.len(), 10 * (2 * 2 + 1)); // per layer: K/V x 2 heads + QSA
        assert_eq!(r[0], (g.k_bases[0] + (3 * 2 * (1 << 20) * 320) as u64, 100_000 * 320));
        assert_eq!(r[2].1, 100_000 * 192);
        assert_eq!(r[4].1, 100_000 * 256);
        // 12,800 B/token all-in: a 32 GB (decimal) pool holds ~2.5M tokens.
        let lane_1m = g.pool_geom().slot_pages(0, extent_rows(1 << 20, g.cap)) * KV_POOL_PAGE;
        assert_eq!(lane_1m, (1 << 20) * 12_800);
        let pool32 = 32_000_000_000usize / KV_POOL_PAGE;
        assert!(g.pool_geom().fits_alone(1 << 20, pool32));
        assert!(2 * g.pool_geom().slot_pages(0, extent_rows(1 << 20, g.cap)) <= pool32);
        // Drop ranges complement the kept prefix per plane.
        let keep = floor_extent(g.cap);
        let pre = g.pool_geom().slot_ranges(1, keep);
        let drop = g.pool_geom().slot_drop_ranges(1, keep);
        assert_eq!(pre.len(), drop.len());
        for ((pa, pl), (da, _)) in pre.iter().zip(drop.iter()) {
            assert_eq!(pa + *pl as u64, *da);
        }
    }

    #[test]
    fn row_alias_plan_k8v4() {
        let g = k8v4_geom(8, 1 << 20);
        // 25K unaligned fork: K filled 8.0 MB/head (3 pages + tail), V 4.8 MB
        // (2 pages + tail), QSA 6.4 MB (3 pages + tail) at a 1M stride, where
        // every (slot, head) plane start is page-aligned.
        let plan = g.pool_geom().alias_plan(0, 1, 25_000, 0);
        assert_eq!(plan.ranges.len(), 50);
        assert_eq!(plan.ranges[0].shared_len, 3 * KV_POOL_PAGE);
        assert_eq!(plan.ranges[0].shared_len + plan.ranges[0].copy_len, 25_000 * 320);
        assert_eq!(plan.ranges[2].shared_len, 2 * KV_POOL_PAGE);
        assert_eq!(plan.ranges[2].shared_len + plan.ranges[2].copy_len, 25_000 * 192);
        assert_eq!(plan.ranges[4].shared_len, 3 * KV_POOL_PAGE);
        assert!(plan.copy_bytes() <= 50 * KV_POOL_PAGE);
        // A stride whose head planes are not page multiples: slot 1 starts at a
        // nonzero phase, so nothing aliases and the whole prefix copies.
        let g2 = k8v4_geom(8, 100_000);
        let plan2 = g2.pool_geom().alias_plan(0, 1, 50_000, 0);
        assert_eq!(plan2.ranges[0].shared_len, 0);
        assert_eq!(plan2.ranges[0].copy_len, 50_000 * 320);
    }

    #[test]
    fn dtype_matrix_all_row_major_formats_register() {
        // Every row-major KV dtype is the same registry entry with different
        // row byte counts (head_dim 256 unless noted): bf16, q4, k8v4, k8v8,
        // tq (head_dim 128). Ranges, alias plan and sizing must all work.
        for (name, k_row, v_row) in [
            ("bf16", 512, 512), ("q4", 192, 192), ("k8v4", 320, 192),
            ("k8v8", 320, 320), ("tq", 52, 52), ("tq-b3", 68, 68),
        ] {
            let mut g = k8v4_geom(8, 1 << 20);
            g.k_row_bytes = k_row;
            g.v_row_bytes = v_row;
            let pool = g.pool_geom();
            let r = pool.slot_ranges(0, 100_000);
            assert_eq!(r.len(), 50, "{name}");
            assert_eq!(r[0].1, 100_000 * k_row, "{name} K prefix");
            assert_eq!(r[2].1, 100_000 * v_row, "{name} V prefix");
            let plan = pool.alias_plan(0, 1, 100_000, 0);
            assert_eq!(plan.ranges.len(), 50, "{name}");
            for range in &plan.ranges {
                assert_eq!(range.shared_len % KV_POOL_PAGE, 0, "{name}");
                assert!(range.copy_len < KV_POOL_PAGE, "{name} tail copy");
            }
            assert!(pool.fits_alone(1 << 20, 64_000_000_000 / KV_POOL_PAGE), "{name}");
            // Drop complements the kept prefix.
            let keep = floor_extent(pool.cap);
            let pre = pool.slot_ranges(1, keep);
            let drop = pool.slot_drop_ranges(1, keep);
            assert_eq!(pre.len(), drop.len(), "{name}");
            for ((pa, pl), (da, _)) in pre.iter().zip(drop.iter()) {
                assert_eq!(pa + *pl as u64, *da, "{name}");
            }
        }
        // SealKV k2v2 registers through the sealed prefix rule.
        let mut g = qwen4_geom(8, 1 << 20);
        g.blk_bytes = 1376;
        g.max_blocks = page_aligned_stride_blocks(g.usable_blocks, 2, 1376);
        let pool = g.pool_geom();
        assert_eq!(pool.slot_ranges(0, 100_000).len(), 30);
        assert_eq!(pool.alias_plan(0, 1, 100_000, 200_000).ranges.len(), 30);
    }

    #[test]
    fn victim_order_smallest_first_largest_kept() {
        let floor = 8192;
        // slots: 0 busy(keep), 1 idle 64K, 2 idle 16K, 3 idle 512K, 4 at floor.
        let mapped = [1 << 20, 65_536, 16_384, 524_288, floor];
        let keep = [true, false, false, false, false];
        // Smallest first; the largest idle (slot 3) is protected while others exist.
        assert_eq!(victim_order(&mapped, &keep, floor), vec![2, 1]);
        // A single idle candidate is evictable (the alternative is failing a request).
        let keep2 = [true, true, true, false, true];
        assert_eq!(victim_order(&mapped, &keep2, floor), vec![3]);
        // Nothing past the floor / everything kept -> no victims.
        assert!(victim_order(&[floor, floor], &[false, false], floor).is_empty());
        assert!(victim_order(&mapped, &[true; 5], floor).is_empty());
    }
}
