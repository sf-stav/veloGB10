//! S5: the Naive family's tensor-parallel transport — the engine's RDMA doorbell all-reduce
//! (`tp_xport` K1 publish / K2 wait-and-add, serial single-block pairs on the model's own stream),
//! fp32 in place, canonical summation order on every rank (so the residual is bit-identical across
//! ranks and the head's sampled token is reproducible on the node). World 2 at S5; world 4 (the
//! recursive-doubling rounds need the round-phase alignment the EXL3 path carries) is S9.
//!
//! Lever 1 (perf review §5 #1, 2026-10-20): at world 4 every decode-width reduce (a plain step's 96
//! partial sums, a verify block's rows, the sampler's exchange phases, the sharded drafter's hidden) is ONE
//! all-peers stage on a dedicated uniform one-shot ctx (`--tp-reduce auto|single`; the EXL3 path's TP-4F2
//! mechanism), instead of the two recursive-doubling stages: half the link round-trips per reduce. The K2
//! (`tp_wait_add_4way_f32`) forms `(p0 + p2) + (p1 + p3)`, exactly the association of the aligned two-stage
//! tree, so every served number is bitwise what the tree produced. Reduces wider than the single ctx's slot
//! (prefill chunks) stay on the tree over the primary link; world 2 has one stage already and is untouched.
use anyhow::{ensure, Context, Result};
use cudarc::driver::{CudaDevice, CudaSlice, DevicePtr, DeviceSlice};
use std::sync::Arc;

/// The doorbell kernels load under their own module name (never the gpu.rs or EXL3 names).
const TP_MODULE: &str = "naive_tp";
/// The proxy thread's core (the engine's pinned-proxy rule).
const TP_PROXY_CORE: i32 = 19;
/// Lever 1: the single-stage ctx's kernels load under their own module name (the K2 is not in
/// `tp_xport::KERNEL_NAMES`), and its proxy takes the core the EXL3 path's single-stage proxy uses (a big
/// X925 no other thread of this path is pinned to; 19 = the primary proxy).
const SINGLE_MODULE: &str = "naive_tp_single";
const SINGLE_K2: &str = "tp_wait_add_4way_f32";
/// Lever 1b: the K2 of the single-stage ctx under the v2 receive mode (`--tp-gpu-recv on`): the proxy skips its CPU
/// receive stage and the kernel validates every peer's NIC-written tail itself (no CPU bounce per reduce).
const SINGLE_K2_GPU: &str = "tp_wait_add_4way_f32g";
/// Lever 1c: the multi-block K1 of the single-stage ctx (`--naive-tp-k1 multi`, the default): the payload copy into
/// the mapped send ring spread over several blocks with 16 B stores (the single-block K1 took ~14 us per reduce).
const SINGLE_K1_MB: &str = "tp_gate_copy_signal_os_mb";

/// Lever 1c: `--naive-tp-k1 multi|single` (default multi): the pure resolution.
pub fn k1_multi_resolve(raw: Option<&str>) -> bool {
    !matches!(raw.map(|v| v.trim().to_ascii_lowercase()).as_deref(), Some("single"))
}

/// Lever 1c: the multi-block K1's grid for an `n`-float payload: one 16 B store per thread per block of 256, at
/// most 32 blocks (a 16-row verify block = 64 Ki floats -> 16 Ki uint4 -> 32 blocks of 2 stores per thread).
pub fn k1_mb_blocks(n: usize) -> u32 { ((n / 4).div_ceil(256)).clamp(1, 32) as u32 }
const TP_SINGLE_PROXY_CORE: i32 = 17;
/// Lever 1: the single-stage ctx's ring-slot capacity = its payload bound: MAX_ROWS (16) rows x 4096 x 4 B =
/// 256 KiB covers a verify block, a sampler phase and the drafter's exchange; a reduce above it (a prefill
/// chunk: 1024 rows) takes the tree on the primary link. The bound is ALSO the K1 / proxy agreement rule
/// (K1's qp_mask says "all peers" only for `len <= payload_bytes`; the uniform proxy always posts to all
/// peers), so a reduce is routed here only when `n * 4 <= payload`.
pub const SINGLE_CAP_BYTES: usize = 256 * 1024;

/// Lever 1b: the PURE resolution of `--tp-gpu-recv` for the Naive single-stage ctx: an explicit on/1/true selects the
/// GPU-validated receive (the proxy never validates or releases on this ctx); anything else = the CPU bounce.
pub fn gpu_recv_resolve(raw: Option<&str>) -> bool {
    matches!(raw.map(|v| v.trim().to_ascii_lowercase()).as_deref(), Some("1") | Some("on") | Some("true"))
}

/// ISSUES 100: reduces of more than this many bytes take the pipelined transport (prefill chunks: 1024 rows = 16 MiB);
/// the decode-width ones keep the serial pair / the single stage. The EXL3 path's threshold (XPORT_MIN_BYTES).
pub const PIPE_MIN_BYTES: usize = 256 * 1024;

/// ISSUES 100: `--naive-tp-prefill-xport pipe|serial` (default pipe): the pure resolution.
pub fn prefill_pipe_resolve(raw: Option<&str>) -> bool {
    !matches!(raw.map(|v| v.trim().to_ascii_lowercase()).as_deref(), Some("serial"))
}

/// Lever 1: the PURE resolution of `--tp-reduce` for the Naive path: `(single on, why)`. `auto` (and an unset
/// flag) = single at world 4; `rd` = the tree everywhere; `single` at world 2 FALLS BACK to the tree with a
/// reason (world 2 already reduces in one stage: nothing to fuse, nothing to refuse — AGENTS §1b-bis 8).
pub fn reduce_single_resolve(raw: Option<&str>, world: i32) -> (bool, String) {
    let v = raw.map(|v| v.trim().to_ascii_lowercase());
    match (v.as_deref(), world) {
        (Some("rd"), _) => (false, "--tp-reduce rd: the recursive-doubling tree".to_string()),
        (Some("single"), 4) => (true, "--tp-reduce single".to_string()),
        (Some("single"), w) => (false, format!("--tp-reduce single asked, world {w} reduces in ONE stage already: nothing to fuse (the tree runs)")),
        (_, 4) => (true, "--tp-reduce auto = single at world 4".to_string()),
        (_, w) => (false, format!("--tp-reduce auto = the tree at world {w}")),
    }
}

/// Wave 2: `--naive-wire-bf16 on|off` (default `on`): BF16 activation wire + consumer-fused collect/resnorm.
pub fn wire_bf16_resolve(raw: Option<&str>) -> bool {
    !matches!(raw.map(|v| v.trim().to_ascii_lowercase()).as_deref(), Some("0" | "off" | "false"))
}

pub struct NaiveTp {
    pub rank: i32,
    pub world: i32,
    pub wire_bf16: bool,
    bf16_chunk: usize,
    kind: Kind,
    /// fp32 scratch for the partial sums ([MAX_ROWS][H] + the MoE combine)
    pub part: CudaSlice<f32>,
}

/// Wave 6: largest float slice per call that stays on Velo-Fabric's 2-RTT GPU-recv dual-rail BF16 Direct RS+AG
/// (or 1-RTT dual-rail BF16 pair at world=2), avoiding FP32 Pipe fallback during wide prefill chunks.
fn resolve_bf16_prefill_chunk(fabric: &crate::dsv41::tp::rdma::RdmaXport, world: usize) -> usize {
    if world == 2 {
        let cap = (crate::tp::TP_SLOT_BYTES.saturating_sub(64)) / 2;
        let c = (cap / 4096) * 4096;
        return if c >= 4096 && fabric.can_graph_all_reduce(c, true) { c } else { 0 };
    }
    if world < 3 || world > 8 { return 0; }
    let single_cap = crate::opts::get(crate::opt!("dsv41-tp4-single-kib"))
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map(|k| k * 1024)
        .unwrap_or(crate::dsv41::tp::rdma::SINGLE_CAP_BYTES_XCHG4);
    let g = 8 * world;
    let mut c = if fabric.dual_on() {
        let mut x = (single_cap / g) * g;
        while x > 0 && !crate::dsv41::tp::rdma::use_direct_rsag_dual(x, world, 2, 1, single_cap) {
            x = x.saturating_sub(g);
        }
        x
    } else {
        let mut x = ((single_cap / 2) / g) * g;
        while x > 0 && !crate::dsv41::tp::rdma::use_direct_rsag(x, world, 2, 1, single_cap) {
            x = x.saturating_sub(g);
        }
        x
    };
    while c >= g && !fabric.can_graph_all_reduce(c, true) {
        c = c.saturating_sub(g);
    }
    if c >= 4096 { c } else { 0 }
}

enum Kind {
    /// Full Velo-Fabric RDMA transport (TP2/TP3/TP4/TP6/TP8, dual-rail, zero-CPU-bounce GPU-validated PDL,
    /// BlueFlame inline for Naive's small distributed exact sampler slot exchanges, dual-rail RS+AG & Pipe).
    Fabric(crate::dsv41::tp::rdma::RdmaXport),
    /// one box, W threads: the partials cross host channels (a development / gate transport — canonical
    /// `canonical_reduce_f32` association matching Velo-Fabric at W ∈ {2, 3, 4, 6, 8})
    Loop { txs: Vec<std::sync::mpsc::Sender<Vec<f32>>>, rx: std::sync::Mutex<std::sync::mpsc::Receiver<Vec<f32>>>, dev: Arc<CudaDevice> },
}

impl NaiveTp {
    /// A pair of loopback transports for two shards on ONE device (rank 0, rank 1).
    pub fn loopback_pair(dev: &Arc<CudaDevice>, h: usize, max_rows: usize) -> Result<(NaiveTp, NaiveTp)> {
        let mut g = Self::loopback_group(dev, h, max_rows, 2)?;
        let b = g.pop().unwrap(); let a = g.pop().unwrap();
        Ok((a, b))
    }

    /// `world` loopback transports for `world` shards on ONE device (ranks 0..world).
    pub fn loopback_group(dev: &Arc<CudaDevice>, h: usize, max_rows: usize, world: usize) -> Result<Vec<NaiveTp>> {
        let mut txs = Vec::new(); let mut rxs = Vec::new();
        for _ in 0..world { let (t, r) = std::sync::mpsc::channel::<Vec<f32>>(); txs.push(t); rxs.push(r); }
        let mut out = Vec::new();
        for (rank, rx) in rxs.into_iter().enumerate() {
            out.push(NaiveTp { rank: rank as i32, world: world as i32, wire_bf16: false, bf16_chunk: 0,
                               kind: Kind::Loop { txs: txs.clone(), rx: std::sync::Mutex::new(rx), dev: dev.clone() },
                               part: dev.alloc_zeros::<f32>(max_rows * h)? });
        }
        Ok(out)
    }

    /// Attach the brought-up link via unified Velo-Fabric (`RdmaXport`, TP2/3/4/6/8).
    pub fn attach(dev: &Arc<CudaDevice>, ctx: crate::tp::TpContext, h: usize, max_rows: usize) -> Result<Self> {
        ensure!(matches!(ctx.world, 2 | 3 | 4 | 6 | 8), "NAIVE TP: world {} (2, 3, 4, 6, or 8)", ctx.world);
        let (rank, world) = (ctx.rank, ctx.world);
        let wire_bf16 = wire_bf16_resolve(crate::opts::get(crate::opt!("naive-wire-bf16")).as_deref());
        let fabric = crate::dsv41::tp::rdma::RdmaXport::attach_with_branch(dev, ctx, h * 4, &crate::tp::TpBranch::Naive)
            .context("NAIVE TP Velo-Fabric attach")?;
        let bf16_chunk = if wire_bf16 { resolve_bf16_prefill_chunk(&fabric, world as usize) } else { 0 };
        let part = dev.alloc_zeros::<f32>(max_rows * h)?;
        dev.synchronize()?;
        let line = format!("[naive-tp] rank {rank}/{world} attached on Velo-Fabric (act wire: {}, pf_chunk: {}): {}",
                           if wire_bf16 { "BF16" } else { "FP32" }, bf16_chunk, fabric.describe);
        if rank == 0 { println!("{line}"); } else { crate::dprintln!("{line}"); }
        let tp = NaiveTp { rank, world, wire_bf16, bf16_chunk, kind: Kind::Fabric(fabric), part };
        // One self-test reduce before any model traffic rides the fabric (catches transport faults immediately).
        let stream = crate::gpu::fork_blocking_stream(dev);
        let bad = tp.self_test(dev, &stream, 4096).context("velo-fabric self-test")?;
        ensure!(bad == 0, "NAIVE TP Velo-Fabric self-test: {bad} wrong floats of 4096 (rank {rank}/{world})");
        Ok(tp)
    }

    /// True when the Velo-Fabric single-stage one-shot ctx is live (world >= 3).
    pub fn single_stage(&self) -> bool {
        matches!(&self.kind, Kind::Fabric(f) if f.single_ctx().is_some())
    }

    /// Transport self-test: rank r fills `n` floats with (r + 1) * (i % 7), reduces, and checks the
    /// canonical sum sum_r (r + 1) * (i % 7). Returns the number of wrong floats.
    pub fn self_test(&self, dev: &Arc<CudaDevice>, stream: &cudarc::driver::CudaStream, n: usize) -> Result<usize> {
        let w = self.world as usize;
        let mine: Vec<f32> = (0..n).map(|i| (self.rank as f32 + 1.0) * (i % 7) as f32).collect();
        let want: Vec<f32> = (0..n).map(|i| (1..=w).map(|r| r as f32).sum::<f32>() * (i % 7) as f32).collect();
        let buf = dev.htod_sync_copy(&mine)?;
        self.all_reduce(stream, &buf, n)?;
        unsafe { cudarc::driver::result::stream::synchronize(stream.stream) }?;
        dev.synchronize()?;
        let got = dev.dtoh_sync_copy(&buf)?;
        let bad = got.iter().zip(&want).filter(|(a, b)| a != b).count();
        crate::dprintln!("[naive-tp] rank {}: self-test {n} floats, {bad} wrong (got[0..8] {:?}, want {:?})", self.rank, &got[..8.min(n)], &want[..8.min(n)]);
        Ok(bad)
    }

    /// The transport's abort word (0 = healthy). An abort is cooperative (a status word, never a trap): the reduce
    /// kernels see it and no-op, so every reduce after it returns a PARTIAL sum and nothing fails by itself.
    pub fn abort_code(&self) -> u64 {
        match &self.kind {
            Kind::Fabric(f) => f.abort_code(),
            Kind::Loop { .. } => 0,
        }
    }

    /// Fail loudly once the link has aborted (`what` = where it was noticed; preserves §4.6 per-chunk abort checks).
    pub fn check_link(&self, what: &str) -> Result<()> {
        let c = self.abort_code();
        ensure!(c == 0, "NAIVE TP rank {}: the transport ABORTED (code {c:#x}), noticed {what}: every reduce since returned a partial sum; \
                         the output would be wrong, so this rank stops (the watchdog dump is in /tmp/tp_wdog.rank{}.dump)", self.rank, self.rank);
        Ok(())
    }

    /// Wave 2: neural activation/residual partial all-reduce (uses BF16 1-RTT wire when `--naive-wire-bf16 on`).
    /// Never used for exact sampler slots or token IDs (those keep `all_reduce_at` in exact FP32).
    pub fn all_reduce_act_at(&self, stream: &cudarc::driver::CudaStream, buf: &CudaSlice<f32>, off: usize, n: usize) -> Result<()> {
        if !self.wire_bf16 {
            return self.all_reduce_at(stream, buf, off, n);
        }
        ensure!(off + n <= buf.len(), "all_reduce_act: {off} + {n} floats exceed the buffer ({})", buf.len());
        let base = *buf.device_ptr() as u64 + (off * 4) as u64;
        match &self.kind {
            Kind::Fabric(f) => {
                if self.bf16_chunk > 0 && n > self.bf16_chunk {
                    let g = 8 * (self.world as usize);
                    let mut done = 0usize;
                    while done < n {
                        let rem = n - done;
                        let step = if rem > self.bf16_chunk {
                            self.bf16_chunk
                        } else if rem >= g && rem % g != 0 && rem * 2 > 256 * 1024 {
                            (rem / g) * g
                        } else {
                            rem
                        };
                        f.all_reduce_raw_b16(stream.stream, stream, base + (done * 4) as u64, step, None)?;
                        done += step;
                    }
                    return Ok(());
                }
                let wide_rl = if n % 4096 == 0 { Some(4096) } else { None };
                f.all_reduce_raw_b16(stream.stream, stream, base, n, wide_rl)
            }
            Kind::Loop { .. } => self.all_reduce_at(stream, buf, off, n),
        }
    }

    /// In-place fp32 sum all-reduce of the first `n` floats of `buf` (the model's default stream).
    pub fn all_reduce(&self, stream: &cudarc::driver::CudaStream, buf: &CudaSlice<f32>, n: usize) -> Result<()> {
        self.all_reduce_at(stream, buf, 0, n)
    }

    /// In-place fp32 sum all-reduce of buf[off .. off + n).
    pub fn all_reduce_at(&self, stream: &cudarc::driver::CudaStream, buf: &CudaSlice<f32>, off: usize, n: usize) -> Result<()> {
        ensure!(off + n <= buf.len(), "all_reduce: {off} + {n} floats exceed the buffer ({})", buf.len());
        let base = *buf.device_ptr() as u64 + (off * 4) as u64;
        match &self.kind {
            Kind::Fabric(f) => {
                // Uses Velo-Fabric's full fast path: BlueFlame inline single-stage PDL for small sampler slots &
                // decode frames, dual-rail RS+AG / 2-rail Pipe for wide prefill chunks (wide_row_len=4096),
                // and 2-RTT direct RS+AG on TP3/6. Pass stream.stream so CUDA graph capture is detected accurately.
                let wide_rl = if n % 4096 == 0 { Some(4096) } else { None };
                f.all_reduce_raw(stream.stream, stream, base, n, wide_rl)
            }
            Kind::Loop { txs, rx, dev: _ } => {
                // a host round trip: wait for the stream, exchange with every peer, sum in canonical Velo-Fabric order, write back
                unsafe { cudarc::driver::result::stream::synchronize(stream.stream) }.context("loop sync")?;
                let w = self.world as usize;
                let mut mine = vec![0f32; n];
                unsafe { cudarc::driver::result::memcpy_dtoh_sync(&mut mine, base) }.context("loop dtoh")?;
                let mut tagged = mine.clone(); tagged.push(self.rank as f32);
                for (r, tx) in txs.iter().enumerate() { if r != self.rank as usize { tx.send(tagged.clone()).context("loopback peer gone")?; } }
                let mut parts: Vec<Option<Vec<f32>>> = vec![None; w];
                parts[self.rank as usize] = Some(mine);
                let rxg = rx.lock().unwrap();
                for _ in 0..w - 1 {
                    let mut v = rxg.recv().context("loopback peer gone")?;
                    let r = v.pop().unwrap() as usize;
                    parts[r] = Some(v);
                }
                drop(rxg);
                let dense: Vec<Vec<f32>> = parts.into_iter().map(|p| p.unwrap()).collect();
                let sum = crate::dist::xport::canonical_reduce_f32(&dense)?;
                unsafe { cudarc::driver::result::memcpy_htod_sync(base, &sum) }.context("loop htod")?;
                Ok(())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Lever 1: `--tp-reduce` on the Naive path: auto/unset = single at world 4 only; rd = the tree; single at world 2 = a
    /// graceful fallback with a reason (never a refusal).
    #[test]
    fn reduce_single_resolution() {
        assert!(reduce_single_resolve(None, 4).0);
        assert!(reduce_single_resolve(Some("auto"), 4).0);
        assert!(reduce_single_resolve(Some(" Single "), 4).0);
        assert!(!reduce_single_resolve(Some("rd"), 4).0);
        assert!(!reduce_single_resolve(None, 2).0);
        assert!(!reduce_single_resolve(Some("single"), 2).0);
        assert!(reduce_single_resolve(Some("single"), 2).1.contains("nothing to fuse"));
        assert!(!reduce_single_resolve(Some("rd"), 2).0);
    }

    /// Lever 1: the K2 launched by name on the served path is defined in gpu_batch.cu and present in the embedded PTX
    /// (the module load list is this file's own `[SINGLE_K2]`, so a missing symbol would only show at the first boot).
    #[test]
    fn single_stage_k2_is_in_the_embedded_ptx() {
        for k in [SINGLE_K2, SINGLE_K2_GPU, SINGLE_K1_MB] {
            assert!(src_text!("kernels/gpu_batch").contains(&format!("void {k}(")), "{k} not defined in gpu_batch.cu");
            assert!(crate::ptx_embed::GPU_BATCH.contains(&format!(".entry {k}(")), "{k} missing from the embedded gpu_batch.ptx");
        }
    }

    /// Lever 1c: the multi-block K1 is the default; only `single` selects the single-block K1. Its grid covers a plain
    /// step (4096 floats: 4 blocks) up to a 16-row verify block (32 blocks), one or two 16 B stores per thread.
    #[test]
    fn k1_multi_resolution_and_grid() {
        assert!(k1_multi_resolve(None) && k1_multi_resolve(Some("multi")) && !k1_multi_resolve(Some("single")));
        assert_eq!(k1_mb_blocks(4096), 4);
        assert_eq!(k1_mb_blocks(16 * 4096), 32);
        assert_eq!(k1_mb_blocks(32), 1);
        assert_eq!(k1_mb_blocks(8 * 4096), 32);
    }

    /// ISSUES 100: the pipelined prefill transport is the default; `serial` keeps the one-block pair. Only reduces above
    /// the decode width take it (a plain step / verify block never does).
    #[test]
    fn prefill_pipe_resolution() {
        assert!(prefill_pipe_resolve(None) && prefill_pipe_resolve(Some("pipe")) && !prefill_pipe_resolve(Some("serial")));
        assert!(crate::naive::model::MAX_ROWS * 4096 * 4 <= PIPE_MIN_BYTES);
        assert!(1024 * 4096 * 4 > PIPE_MIN_BYTES);
    }

    /// Lever 1b: only an explicit on/1/true selects the GPU-validated receive on the single-stage ctx.
    #[test]
    fn gpu_recv_resolution() {
        assert!(gpu_recv_resolve(Some("on")) && gpu_recv_resolve(Some("1")) && gpu_recv_resolve(Some(" True ")));
        assert!(!gpu_recv_resolve(None) && !gpu_recv_resolve(Some("off")) && !gpu_recv_resolve(Some("0")) && !gpu_recv_resolve(Some("auto")));
    }

    /// Lever 1: the routing bound is the payload bound (K1's qp_mask / the uniform proxy agree only under it): a plain
    /// step, a 16-row verify block and the drafter's exchange are under it at h = 4096; a 1024-row prefill chunk is not.
    #[test]
    fn single_stage_bound_covers_decode_width_only() {
        let h = 4096usize;
        assert!(h * 4 <= SINGLE_CAP_BYTES);
        assert!(crate::naive::model::MAX_ROWS * h * 4 <= SINGLE_CAP_BYTES);
        assert!(1024 * h * 4 > SINGLE_CAP_BYTES);
        // the payload must satisfy the shim's rule (8 B multiple, <= slot capacity)
        assert_eq!(SINGLE_CAP_BYTES % 8, 0);
    }
}
