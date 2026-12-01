//! S5: tensor-parallel sharding of the Naive pack (PLAN/NAIVE_N05_PORT.md §5.1).
//!
//! Rank r of W holds: query heads [r*64/W, (r+1)*64/W), the matching kv heads (GQA groups stay
//! whole: 64/8 = 8 and 64/4 = 16 query heads per kv head, both multiples of 64/W for W in {1, 2, 4}),
//! o_proj's rows of those heads, the sinks of those heads, every expert e with e % W == r
//! (interleaved deal), 1/W of the dense layer-0 intermediate, and REPLICATED copies of the norms,
//! router, indexer, embeddings and lm_head. Two fp32 all-reduces per layer (after o_proj, after the
//! MLP) make the residual identical on every rank.
//!
//! Slicing an EXL3 quad: the trellis is `[k/16][n/16][words]`, `suh` is per input row (k), `svh`
//! per output column (n), and the Hadamards act on 128-blocks of k and of n. A k-slice (o_proj,
//! down_proj) at a 128-multiple is exact: the rank keeps its tile rows and `suh` entries, the
//! output Hadamard sees a partial sum that the all-reduce completes (H is linear). An n-slice at
//! a 128-multiple is exact too (its 128-blocks are whole). A kv-head range that is NOT 128-aligned
//! (DSA at W = 4: 192 columns per rank) is loaded as the covering 128-blocks and compacted after
//! the chain (`col_off`, `nv_cols_copy`).
use anyhow::{ensure, Context, Result};
use cudarc::driver::CudaDevice;
use std::sync::Arc;

use super::gpu::{chain_plan, GpuQuad};
use super::pack::{NaivePack, Quad};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shard {
    pub rank: usize,
    pub world: usize,
}

impl Shard {
    pub fn single() -> Self { Shard { rank: 0, world: 1 } }

    /// This rank's contiguous share [first, first + n) of `total` equal units.
    pub fn span(&self, total: usize) -> Result<(usize, usize)> {
        ensure!(total % self.world == 0, "{total} units do not split over {} ranks", self.world);
        let n = total / self.world;
        Ok((self.rank * n, n))
    }
    /// This rank's contiguous `align`-aligned share `[first, first + n)` of `total` units.
    /// For power-of-two worlds dividing `total / align`, this is identical to `span(total)`;
    /// for non-power-of-two worlds (e.g., TP=3 / TP=6 on Naive-N0.5-Flash), earlier ranks receive
    /// one extra `align`-block so every rank holds a valid 128-aligned EXL3 slice and the W slices
    /// partition `0..total` exactly once.
    pub fn span_aligned(&self, total: usize, align: usize) -> Result<(usize, usize)> {
        ensure!(align > 0 && total % align == 0, "{total} units are not {align}-aligned");
        let blocks = total / align;
        ensure!(blocks >= self.world, "{total} units ({blocks} x {align}-blocks) do not cover {} ranks", self.world);
        let base = blocks / self.world;
        let rem = blocks % self.world;
        let n_blocks = base + usize::from(self.rank < rem);
        let start_blocks = self.rank * base + self.rank.min(rem);
        Ok((start_blocks * align, n_blocks * align))
    }
    pub fn vocab_span(&self, vocab: usize) -> Result<(usize, usize)> { self.span_aligned(vocab, 128) }
    pub fn dense_inter_span(&self, inter: usize) -> Result<(usize, usize)> { self.span_aligned(inter, 128) }
    pub fn moe_inter_span(&self, mi: usize) -> Result<(usize, usize)> { self.span_aligned(mi, 128) }
    /// The query heads of this rank. Equal split when `nh % world == 0`; otherwise split in
    /// largest power-of-two units `<= nh / world` dividing `nh` (e.g., nh=64 at TP=6 -> [16,16,8,8,8,8],
    /// TP=3 -> [32,16,16]; drafter nh=32 at TP=6 -> [8,8,4,4,4,4], TP=3 -> [16,8,8]), preserving
    /// uniform GQA groups per rank and 128-aligned q_proj / o_proj slices on every rank.
    pub fn q_heads(&self, nh: usize) -> Result<(usize, usize)> {
        if nh % self.world == 0 {
            return self.span(nh);
        }
        ensure!(nh >= self.world, "{nh} query heads do not cover {} ranks", self.world);
        let max_u = nh / self.world;
        let mut unit = 1usize;
        while unit * 2 <= max_u && nh % (unit * 2) == 0 { unit *= 2; }
        self.span_aligned(nh, unit)
    }
    /// The kv heads of this rank (the GQA groups of its query heads; replicates 1 KV head across
    /// `group / qn` adjacent ranks when `world > kv` or on uneven TP=6 ranks).
    pub fn kv_heads(&self, nh: usize, kv: usize) -> Result<(usize, usize)> {
        let (q0, qn) = self.q_heads(nh)?;
        let group = nh / kv;
        if qn % group == 0 {
            ensure!(q0 % group == 0, "rank {} q_heads [{q0}..{}) straddles GQA group {group}", self.rank, q0 + qn);
            return Ok((q0 / group, qn / group));
        }
        ensure!(group % qn == 0, "GQA group {group} and the rank's {qn} query heads divide neither way");
        let k0 = q0 / group;
        let k_end = (q0 + qn - 1) / group;
        ensure!(k0 == k_end, "rank {} q_heads [{q0}..{}) straddles KV heads {k0}..={k_end}", self.rank, q0 + qn);
        Ok((k0, 1))
    }
    pub fn owns_expert(&self, e: usize) -> bool { e % self.world == self.rank }
    /// Number of experts owned by this rank under the interleaved EP deal.
    pub fn expert_count(&self, e_total: usize) -> usize { (0..e_total).filter(|e| self.owns_expert(*e)).count() }
    /// Global ids of this rank's experts, in local order.
    pub fn local_experts(&self, e_total: usize) -> Vec<usize> { (0..e_total).filter(|e| self.owns_expert(*e)).collect() }
    /// local_of[e] = local index or -1 (the `nv_moe_route` ownership map).
    pub fn local_of(&self, e_total: usize) -> Vec<i32> {
        let mut v = vec![-1i32; e_total];
        for (i, e) in self.local_experts(e_total).into_iter().enumerate() { v[e] = i as i32; }
        v
    }
}

/// A column (n) slice [a, b) of a quad, rounded OUT to 128-blocks. Returns the quad of the covering
/// blocks and the offset of column `a` inside it.
pub fn upload_quad_cols(dev: &Arc<CudaDevice>, pack: &NaivePack, q: &Quad, a: usize, b: usize) -> Result<(GpuQuad, usize)> {
    ensure!(a < b && b <= q.n && a % 16 == 0 && b % 16 == 0, "{}: column slice [{a}, {b}) of n {}", q.name, q.n);
    let (a128, b128) = (a / 128 * 128, (b + 127) / 128 * 128);
    let b128 = b128.min(q.n);
    ensure!(b128 % 128 == 0 || b128 == q.n, "{}: n {} is not a 128-multiple", q.name, q.n);
    let words = q.bits.words();
    let (kb, nb) = (q.k / 16, q.n / 16);
    let tr = pack.reader.read_u16_meta(&q.trellis)?;
    ensure!(tr.len() == kb * nb * words, "{}: trellis length", q.name);
    let (ta, tb) = (a128 / 16, b128 / 16);
    let mut out = Vec::with_capacity(kb * (tb - ta) * words);
    for r in 0..kb {
        let row = &tr[r * nb * words..(r + 1) * nb * words];
        out.extend_from_slice(&row[ta * words..tb * words]);
    }
    ensure!(q.suh.n_bytes == q.k * 2 && q.svh.n_bytes == q.n * 2, "{}: suh/svh length", q.name);
    let suh = pack.reader.read_u16_meta(&q.suh)?;
    let n = b128 - a128;
    let svh = pack.reader.read_u16_at_u64(&q.svh.shard, q.svh.offset as u64 + (a128 * 2) as u64, n * 2, &q.svh.name)?;
    Ok((GpuQuad {
        name: format!("{}[:, {a128}..{b128}]", q.name),
        tr: dev.htod_sync_copy(&out)?,
        suh: dev.htod_sync_copy(&suh)?,
        svh: dev.htod_sync_copy(&svh)?,
        k: q.k, n, bpb: words, ks: chain_plan(q.k, n).0, a1: chain_plan(q.k, n).1,
    }, a - a128))
}

/// A row (k) slice [a, b) of a quad; a and b must be 128-multiples (exact by linearity of the
/// output Hadamard once the ranks' partial sums are added).
pub fn upload_quad_rows(dev: &Arc<CudaDevice>, pack: &NaivePack, q: &Quad, a: usize, b: usize) -> Result<GpuQuad> {
    ensure!(a < b && b <= q.k && a % 128 == 0 && b % 128 == 0, "{}: row slice [{a}, {b}) of k {} must be 128-aligned", q.name, q.k);
    let words = q.bits.words();
    let (kb, nb) = (q.k / 16, q.n / 16);
    ensure!(q.trellis.n_bytes == kb * nb * words * 2, "{}: trellis length", q.name);
    let (ra, rb) = (a / 16, b / 16);
    let k = b - a;
    let tr = pack.reader.read_u16_at_u64(
        &q.trellis.shard,
        q.trellis.offset as u64 + (ra * nb * words * 2) as u64,
        (rb - ra) * nb * words * 2,
        &q.trellis.name,
    )?;
    let suh = pack.reader.read_u16_at_u64(&q.suh.shard, q.suh.offset as u64 + (a * 2) as u64, k * 2, &q.suh.name)?;
    let svh = pack.reader.read_u16_meta(&q.svh)?;
    Ok(GpuQuad {
        name: format!("{}[{a}..{b}, :]", q.name),
        tr: dev.htod_sync_copy(&tr)?,
        suh: dev.htod_sync_copy(&suh)?,
        svh: dev.htod_sync_copy(&svh)?,
        k, n: q.n, bpb: words, ks: chain_plan(k, q.n).0, a1: chain_plan(k, q.n).1,
    })
}

/// Host-side gather of one expert's trellis / suh / svh (for the rank's concatenated expert set).
pub fn read_quad_host(pack: &NaivePack, q: &Quad) -> Result<(Vec<u16>, Vec<u16>, Vec<u16>)> {
    Ok((pack.reader.read_u16_meta(&q.trellis).with_context(|| q.name.clone())?,
        pack.reader.read_u16_meta(&q.suh)?, pack.reader.read_u16_meta(&q.svh)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn head_and_expert_deals_cover_the_model_exactly() {
        for w in [1usize, 2, 3, 4, 6, 8] {
            let mut q_seen = vec![0u8; 64]; let mut kv8 = vec![0u8; 8]; let mut kv4 = vec![0u8; 4]; let mut ex = vec![0u8; 256];
            let (mut v_tot, mut di_tot, mut mi_tot) = (0usize, 0usize, 0usize);
            let mut dq_seen = vec![0u8; 32]; let mut dkv4 = vec![0u8; 4];
            let (mut dh_tot, mut dinter_tot) = (0usize, 0usize);
            for r in 0..w {
                let s = Shard { rank: r, world: w };
                let (q0, qn) = s.q_heads(64).unwrap();
                assert_eq!((qn * 192) % 128, 0, "w{w} r{r} q_proj 128-aligned");
                assert_eq!((qn * 128) % 128, 0, "w{w} r{r} o_proj 128-aligned");
                for h in q0..q0 + qn { q_seen[h] += 1; }
                let (k0, kn) = s.kv_heads(64, 8).unwrap();
                assert_eq!(qn % kn, 0, "w{w} r{r} uniform SWA GQA");
                for h in k0..k0 + kn { kv8[h] += 1; }
                // the rank's query heads must map onto its own kv heads (GQA group 8)
                for h in q0..q0 + qn { assert!((h / 8) >= k0 && (h / 8) < k0 + kn, "w{w} r{r} q{h}"); }
                let (k0, kn) = s.kv_heads(64, 4).unwrap();
                assert_eq!(qn % kn, 0, "w{w} r{r} uniform DSA GQA");
                for h in k0..k0 + kn { kv4[h] += 1; }
                for h in q0..q0 + qn { assert!((h / 16) >= k0 && (h / 16) < k0 + kn); }
                for e in s.local_experts(256) { ex[e] += 1; }
                let lo = s.local_of(256);
                assert_eq!(lo.iter().filter(|x| **x >= 0).count(), s.expert_count(256));
                let (v0, vl) = s.vocab_span(152_576).unwrap();
                assert_eq!(v0, v_tot); assert_eq!(vl % 128, 0); v_tot += vl;
                let (d0, dl) = s.dense_inter_span(16_384).unwrap();
                assert_eq!(d0, di_tot); assert_eq!(dl % 128, 0); di_tot += dl;
                let (m0, ml) = s.moe_inter_span(2048).unwrap();
                assert_eq!(m0, mi_tot); assert_eq!(ml % 128, 0); mi_tot += ml;
                // DSpark drafter geometry: 32 q heads, 4 kv heads, H=4096, inter=4096
                let (dq0, dqn) = s.q_heads(32).unwrap();
                let (dk0, dkn) = s.kv_heads(32, 4).unwrap();
                assert_eq!(dqn % dkn, 0);
                for h in dq0..dq0 + dqn { dq_seen[h] += 1; assert!((h / 8) >= dk0 && (h / 8) < dk0 + dkn); }
                for h in dk0..dk0 + dkn { dkv4[h] += 1; }
                let (h0, hl) = s.span_aligned(4096, 128).unwrap();
                assert_eq!(h0, dh_tot); assert_eq!(hl % 128, 0); dh_tot += hl;
                let (i0, il) = s.span_aligned(4096, 128).unwrap();
                assert_eq!(i0, dinter_tot); assert_eq!(il % 128, 0); dinter_tot += il;
            }
            assert!(q_seen.iter().all(|c| *c == 1) && kv8.iter().all(|c| *c == 1) && kv4.iter().all(|c| *c >= 1) && ex.iter().all(|c| *c == 1), "world {w}");
            assert!(dq_seen.iter().all(|c| *c == 1) && dkv4.iter().all(|c| *c >= 1), "drafter world {w}");
            assert_eq!((v_tot, di_tot, mi_tot, dh_tot, dinter_tot), (152_576, 16_384, 2048, 4096, 4096), "world {w}");
        }
    }
}

/// `--probe-naive-shard --model-dir <pack>`: the slicing math on ONE GPU, no transport. For real quads of
/// layer 0: a column slice's chain must equal the matching columns of the whole chain (same tiles, same
/// suh, sliced svh — up to the split-K summation order), and the two row slices' chains must SUM to the
/// whole chain (the output Hadamard is linear; f16 rounding of each half's output is the only noise).
pub fn probe_shard(dir: &str) -> Result<()> {
    use super::gpu::{chain, load_module, upload_quad};
    let pack = NaivePack::open(dir)?;
    let dev = CudaDevice::new(0).context("CudaDevice::new(0)")?;
    load_module(&dev)?;
    let m = 4usize;
    let mut ok = true;
    let x_of = |k: usize| -> Vec<u16> { (0..m * k).map(|i| half::f16::from_f32((((i * 2654435761usize) % 1000) as f32 / 500.0 - 1.0) * 0.05).to_bits()).collect() };
    let f32s = |v: &[u16]| -> Vec<f32> { v.iter().map(|b| half::f16::from_bits(*b).to_f32()).collect() };
    // column slices: q_proj (heads), k_proj (kv heads), gate_proj (intermediate)
    for (name, a, b) in [("model.layers.0.self_attn.q_proj", 6144usize, 12288usize), ("model.layers.0.self_attn.k_proj", 384, 768),
                         ("model.layers.0.self_attn.v_proj", 0, 384), ("model.layers.0.mlp.gate_proj", 8192, 16384),
                         ("model.layers.1.self_attn.k_proj", 768, 1536), ("model.layers.1.self_attn.q_proj", 0, 6144)] {
        let q = pack.quad(name)?;
        let whole = upload_quad(&dev, &pack, q)?;
        let (sl, off) = upload_quad_cols(&dev, &pack, q, a, b)?;
        let x = dev.htod_sync_copy(&x_of(q.k))?;
        let yw = f32s(&dev.dtoh_sync_copy(&chain(&dev, &whole, &x, m)?)?);
        let ys = f32s(&dev.dtoh_sync_copy(&chain(&dev, &sl, &x, m)?)?);
        let n = b - a;
        let mut want = Vec::with_capacity(m * n); let mut got = Vec::with_capacity(m * n);
        for r in 0..m { want.extend_from_slice(&yw[r * q.n + a..r * q.n + b]); got.extend_from_slice(&ys[r * sl.n + off..r * sl.n + off + n]); }
        let rel = super::cpu::rel_l2(&got, &want);
        println!("  cols {name} [{a}, {b}) (slice n {} off {off}, ks {} vs {}): rel-L2 {rel:.3e}", sl.n, sl.ks, whole.ks);
        if rel > 1e-3 { ok = false; }
    }
    // row slices: o_proj (attention output), down_proj (intermediate)
    for (name, mid) in [("model.layers.0.self_attn.o_proj", 4096usize), ("model.layers.0.mlp.down_proj", 8192usize)] {
        let q = pack.quad(name)?;
        let whole = upload_quad(&dev, &pack, q)?;
        let xa = x_of(q.k);
        let x = dev.htod_sync_copy(&xa)?;
        let yw = f32s(&dev.dtoh_sync_copy(&chain(&dev, &whole, &x, m)?)?);
        let mut sum = vec![0f32; m * q.n];
        for (a, b) in [(0, mid), (mid, q.k)] {
            let sl = upload_quad_rows(&dev, &pack, q, a, b)?;
            let mut xs = Vec::with_capacity(m * (b - a));
            for r in 0..m { xs.extend_from_slice(&xa[r * q.k + a..r * q.k + b]); }
            let xd = dev.htod_sync_copy(&xs)?;
            let y = f32s(&dev.dtoh_sync_copy(&chain(&dev, &sl, &xd, m)?)?);
            for i in 0..m * q.n { sum[i] += y[i]; }
        }
        let rel = super::cpu::rel_l2(&sum, &yw);
        println!("  rows {name} halves summed vs whole: rel-L2 {rel:.3e}");
        if rel > 1e-2 { ok = false; }
    }
    if !ok { anyhow::bail!("NAIVE_SHARD_FAIL"); }
    println!("NAIVE_SHARD_OK");
    Ok(())
}
