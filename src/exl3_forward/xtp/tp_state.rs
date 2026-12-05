//! The TP transport attachment: `TpAttach` / `TpState` / `SingleXport` / `DecXport` and `impl TpState`
//! (attach, the sp all-gather / reduce-scatter helpers, the decode doorbell accessors). The knobs that pick
//! the transports live in `tp_config.rs`. See `mod.rs` for the map.

use super::*;

// ---------------------------------------------------------------------------------------------
// Transport attachment
// ---------------------------------------------------------------------------------------------

/// The gpu_batch doorbell kernels (K1 tp_gate_copy_signal / K2 tp_wait_add), loaded under their
/// own module name so the EXL3 engine never collides with a gpu.rs-loaded gpu_batch module.
const TP_MODULE: &str = "exl3_tp";
/// The proxy thread's core: a big X925 (the pinned-proxy rule, memory note pin-the-tp-proxy-thread).
const TP_PROXY_CORE: i32 = 19;
/// Widest all-reduce row count the partial buffer holds: decode 1 … verify 16, and (TP-B) a
/// prefill chunk (the reduce is chunked into ring slots). TP-D: 4096 — the served default C=2048
/// with WP16 C1 tail checkpoints merges chunks up to 2C - 1 = 4095 rows (psc_rows); 2048 failed the
/// first served 32K prompt ("row-parallel chain m=2778 … exceeds the TP partial buffer"). The serve
/// boot refuses a --prefill-chunk whose widest chunk exceeds this (exl3_serve::build_serve).
pub const TP_MAX_ROWS: usize = 4096;

/// What `FwdModel::load_tp` needs to attach TP: this rank, the world and the brought-up link.
pub struct TpAttach {
    pub rank: i32,
    pub world: i32,
    pub link: crate::net::TpLink,
}

pub struct TpState {
    pub rank: i32,
    pub world: i32,
    pub(super) ctx: u64,
    pub(super) part: CudaSlice<f32>,
    /// Unified Velo-Fabric RDMA transport (TP2/3/4/6/8: dual-rail, zero-CPU-bounce GPU-validated PDL,
    /// 2-rail Pipe on pow2 worlds, 1-RTT direct all-gather & 2-RTT direct RS+AG on TP3/6).
    pub(super) velo: crate::dsv41::tp::rdma::RdmaXport,
    pub(super) kern: crate::tp_xport::Kernels,
    /// TP-G decode transport (--tp-dec-xport): active for folded K1 + f16 collect + --tp-k2-prefetch on world 2,
    /// plus arrive counter for vp_greedy_tail / dh_bmax_k2 on pow2 worlds {2, 4, 8}.
    pub(in crate::exl3_forward) dec: Option<DecXport>,
    /// TP-4Z2 (`--tp-k2-prefetch`): hint the NEXT decode K2 with the weights of the kernel that consumes this reduce's
    /// output, so its idle threads pull them into L2 during the wait. `pf_hint` = [p0, n0, p1, n1], set by the layer
    /// loop at capture time and consumed (swapped to zero) by the first K2 launched after it. A prefetch only.
    pf_on: bool,
    pf_hint: [std::sync::atomic::AtomicU64; 4],
}

/// TP-4F2: the uniform one-shot ctx the single-stage decode/verify reduce rides (its own proxy + epoch counter).
pub(super) struct SingleXport {
    /// device address of the ctx (the first argument of the folded K1 producers and `xq_tp_wait_add_dec_single`)
    pub(super) ctx: u64,
}

/// TP-G (T2 lever #2): the decode (<= 16 rows) all-reduce with K1 folded into the producer's last
/// block (xq_ks_combine_f32_k1l / xq_moe_combine_ep_k1l / xq_cvt_f16_f32_k1l) and a multi-block K2
/// (xq_tp_wait_add_dec) that writes the f16 sum (the cvt launch folded) and also gates GPU-side on the
/// payload tail (--tp-dec-grecv, default on), whichever of that and the proxy's cpu_done comes first.
pub(in crate::exl3_forward) struct DecXport {
    /// K1 last-block arrive counter (device memory, zeroed; re-armed by the last block)
    pub arrive: CudaSlice<u32>,
    /// GPU-side receive (xq_tp_wait_add_dec io bit 3): commit hint + payload tail, OR the cpu_done
    pub grecv: bool,
    /// K2 grid (blocks x 256 threads)
    pub blocks: u32,
}

impl TpState {
    pub fn attach(dev: &Arc<CudaDevice>, _stream: &CudaStream, t: TpAttach, h: usize) -> Result<Self> {
        anyhow::ensure!(matches!(t.world, 2 | 3 | 4 | 6 | 8), "EXL3 TP: attach needs world in {{2,3,4,6,8}} (got {})", t.world);
        world_gt2_flag_refusals(t.world)?;
        world_gt2_overlap_refusal(t.world, pf_overlap_code())?;
        anyhow::ensure!(t.world == 2 || !(t.world as usize).is_power_of_two() || !t.link.oneshot_on(),
            "EXL3 TP world {}: the transport ctx selected the one-shot all-peers push — refused on the EXL3 path", t.world);
        let kern = crate::tp_xport::Kernels::load(dev, TP_MODULE)?;
        let mut link = t.link;
        let trace = crate::opts::var(crate::opt!("tp-trace")).is_ok() || crate::tp::tp_config().map_or(false, |c| c.trace);
        if trace {
            crate::net::trace_enable(&mut link);
            crate::dprintln!("[exl3-tp] per-barrier tracing ON");
        }
        // Attach unified Velo-Fabric transport (brings up rail-1 + cold-cache boot rendezvous + R10 alignment +
        // rail-1 single-stage GPU-recv ctx + rail-2 auto-agree twins + 2-rail Pipe on pow2 worlds).
        let velo = crate::dsv41::tp::rdma::RdmaXport::attach_checked(
            dev, t.rank, t.world, link, h * 4, "exl3-velo-fabric", t.world > 2,
        ).with_context(|| format!("EXL3 TP rank {}/{}: Velo-Fabric attach", t.rank, t.world))?;
        let ctx = velo.primary_ctx();
        let part = dev.alloc_zeros::<f32>(TP_MAX_ROWS * h)?;
        let dec = if dec_xport_mode() == 1 {
            let mut arrive = dev.alloc_zeros::<u32>(1)?;
            dev.memset_zeros(&mut arrive)?;   // AGENTS §2.2: alloc_zeros does not zero
            let grecv = t.world <= 2 && crate::opts::var(crate::opt!("tp-dec-grecv")).map_or(true, |v| v.trim() != "0");
            let blocks = crate::opts::var(crate::opt!("tp-dec-blocks")).ok().and_then(|v| v.parse().ok()).unwrap_or(8u32).clamp(1, 64);
            Some(DecXport { arrive, grecv, blocks })
        } else { None };
        dev.synchronize()?;
        let pf_on = !matches!(crate::opts::var(crate::opt!("tp-k2-prefetch")).map(|v| v.trim().to_ascii_lowercase()).as_deref(),
                              Ok("off") | Ok("0") | Ok("false"));
        crate::dprintln!("[exl3-tp] rank {}/{} attached on Velo-Fabric (EP deal '{}', partial {} rows, k2-prefetch {}): {}",
                         t.rank, t.world, ep_deal_kind(), TP_MAX_ROWS, if pf_on { "ON" } else { "OFF" }, velo.describe);
        Ok(TpState { rank: t.rank, world: t.world, ctx, part, velo, kern, dec, pf_on, pf_hint: Default::default() })
    }

    /// In-place FP32 sum-all-reduce of `n` floats at device address `p` via unified Velo-Fabric
    /// (supports TP2/3/4/6/8, dual-rail GPU-validated PDL single-stage, dual-rail RS+AG, and 2-rail Pipe).
    pub(super) fn all_reduce_f32(&self, l: &Launcher, p: u64, n: usize) -> Result<()> {
        self.rail2_check()?;
        self.velo.all_reduce_raw(l.stream.stream, l.stream, p, n, None)
    }

    /// TP-F fused prefill reduce (lossless f16 wire + single f16 rounding) on power-of-two Velo-Fabric worlds {2, 4, 8}.
    pub(super) fn all_reduce_io(&self, io: crate::tp_xport::Io, n: usize) -> Result<Option<crate::tp_xport::Io>> {
        if prefill_xport_mode() == 0 { return Ok(None); }
        match self.velo.pipe_ref() {
            Some((_, x)) if n * 4 > XPORT_MIN_BYTES && crate::tp_xport::pipe_ok(n) => {
                if x.rounds == 1 { return Ok(Some(io)); }
                anyhow::ensure!(n <= self.part.len(), "world > 2 staged reduce: {n} floats exceed the fp32 partial buffer ({})",
                                self.part.len());
                Ok(Some(crate::tp_xport::Io { mid: if io.mid != 0 { io.mid } else { self.part_ptr() }, ..io }))
            }
            _ => Ok(None),
        }
    }

    pub(super) fn reduce_io(&self, l: &Launcher, io: crate::tp_xport::Io, n: usize) -> Result<()> {
        self.reduce_io_hooked(l, io, n, None)
    }

    /// reduce_io with the TP-I2 rows-landed hook (None = reduce_io).
    pub(super) fn reduce_io_hooked(&self, l: &Launcher, io: crate::tp_xport::Io, n: usize,
                        hook: Option<crate::tp_xport::RowHook<'_>>) -> Result<()> {
        let (kern, x) = self.velo.pipe_ref().context("reduce_io without the pipelined transport")?;
        self.rail2_check()?;
        crate::tp_xport::reduce_pipe_hooked(kern, l.stream, x, io, n, hook)
    }

    pub(super) fn part_ptr(&self) -> u64 { *self.part.device_ptr() as u64 }

    /// Recursive-doubling rounds per all-reduce: log2(world) on pow2 worlds.
    pub(super) fn rounds(&self) -> usize { (self.world as u32).trailing_zeros() as usize }

    /// TP-SP: sequence-parallel prefill is supported on all Velo-Fabric worlds {2, 3, 4, 6, 8}.
    pub(in crate::exl3_forward) fn sp_ready(&self) -> bool {
        if prefill_xport_mode() == 0 && (self.world as usize).is_power_of_two() { return false; }
        self.velo.sp_ready()
    }

    /// Surface any Velo-Fabric link abort on the primary link.
    fn rail2_check(&self) -> Result<()> {
        let st = self.velo.abort_code();
        if st != 0 {
            crate::net::abort_link();
            anyhow::bail!("Velo-Fabric transport ABORT (status {st:#x}) — aborting the primary link");
        }
        Ok(())
    }

    /// TP-SP: all-gather `row_bytes`-byte rows at `base` across all ranks (TP2/3/4/6/8).
    pub(in crate::exl3_forward) fn sp_all_gather(&self, l: &Launcher, base: u64, row_bytes: usize, sp: &SpRows) -> Result<()> {
        self.sp_all_gather_multi(l, &[(base, row_bytes)], sp)
    }

    /// TP-SP2: all-gather several row buffers of the same row blocks in ONE exchange program (TP2/3/4/6/8).
    pub(in crate::exl3_forward) fn sp_all_gather_multi(&self, l: &Launcher, bufs: &[(u64, usize)], sp: &SpRows) -> Result<()> {
        self.rail2_check()?;
        let _ = self.velo.sp_all_gather_multi(l.stream, bufs, &sp.blocks[..sp.world])?;
        Ok(())
    }

    /// TP-SP: reduce-scatter a c-row partial (`io` as reduce_io, row_len elements per row) across TP2/3/4/6/8.
    pub(in crate::exl3_forward) fn sp_reduce_scatter(&self, l: &Launcher, io: crate::tp_xport::Io, row_len: usize, sp: &SpRows,
                                    hook: Option<crate::tp_xport::SpHook<'_>>) -> Result<()> {
        self.rail2_check()?;
        if !sp.world.is_power_of_two() {
            // TP3 / TP6: convert f16 partial -> f32 staging if needed, run 1-RTT direct Velo-Fabric RS, convert own rows back.
            let total = sp.c * row_len;
            let g = |e: usize| (((e + 255) / 256) as u32, 1, 1);
            let f32_base = if io.src_f16 {
                anyhow::ensure!(total <= self.part.len(), "TP-SP reduce-scatter: {total} floats exceed partial buffer ({})", self.part.len());
                let p = self.part_ptr();
                xqlaunch!(l, "xq_cvt_f16_f32", g(total), (256, 1, 1), 0, (p, io.src, total as i64))?;
                p
            } else {
                io.src
            };
            let _ = self.velo.sp_reduce_scatter(l.stream, f32_base, row_len, &sp.blocks[..sp.world])?;
            let (r0, r1) = sp.own;
            let own_n = (r1 - r0) * row_len;
            if own_n > 0 {
                if io.out_f16 {
                    xqlaunch!(l, "xq_cvt_f32_f16", g(own_n), (256, 1, 1), 0,
                              (io.out + (r0 * row_len * 2) as u64, f32_base + (r0 * row_len * 4) as u64, own_n as i64))?;
                } else if io.out != f32_base {
                    let r = unsafe {
                        cudarc::driver::sys::cuMemcpyDtoDAsync_v2(
                            io.out + (r0 * row_len * 4) as u64,
                            f32_base + (r0 * row_len * 4) as u64,
                            own_n * 4,
                            l.stream.stream,
                        )
                    };
                    anyhow::ensure!(r == cudarc::driver::sys::CUresult::CUDA_SUCCESS, "sp_reduce_scatter copy own: {r:?}");
                }
            }
            if let Some(hk) = hook {
                if r1 > r0 { (hk.f)(r0, r1)?; }
            }
            return Ok(());
        }
        let (kern, x) = self.velo.pipe_ref().context("TP-SP reduce-scatter without the pipelined transport")?;
        if sp.world == 8 {
            anyhow::ensure!(sp.c * row_len <= self.part.len(), "TP-8S reduce-scatter: {} floats exceed the fp32 partial buffer ({})",
                            sp.c * row_len, self.part.len());
            let io = crate::tp_xport::Io { mid: if io.mid != 0 { io.mid } else { self.part_ptr() }, ..io };
            return crate::tp_xport::reduce_scatter_rows_w8(kern, l.stream, x, io, row_len, &sp.blocks, sp.rank, hook);
        }
        if sp.world == 4 {
            anyhow::ensure!(sp.c * row_len <= self.part.len(), "TP-4S reduce-scatter: {} floats exceed the fp32 partial buffer ({})",
                            sp.c * row_len, self.part.len());
            let io = crate::tp_xport::Io { mid: if io.mid != 0 { io.mid } else { self.part_ptr() }, ..io };
            let b4: crate::tp_xport::Blocks4 = [sp.blocks[0], sp.blocks[1], sp.blocks[2], sp.blocks[3]];
            return crate::tp_xport::reduce_scatter_rows_w4(kern, l.stream, x, io, row_len, &b4, sp.rank, hook);
        }
        crate::tp_xport::reduce_scatter_rows(kern, l.stream, x, io, row_len, sp.own, sp.peer, hook)
    }

    /// TP-H #3: the device address of the doorbell context (the first argument of every folded K1 / K2).
    pub(in crate::exl3_forward) fn ctx_addr(&self) -> u64 { self.ctx }

    /// TP-H #3: the K1 arrive counter of the decode transport (None = the serial pair: no folds).
    pub(in crate::exl3_forward) fn dec_arrive(&self) -> Option<u64> { self.dec.as_ref().map(|d| *d.arrive.device_ptr() as u64) }

    /// TP-H #3 K2: out[n] (fp32) = canonical lower + upper of `local` (this rank's zero-padded fp32 block
    /// maxima) and the peer's payload of the epoch the preceding xq_dh_screen_k1 published.
    /// TP-4C: world-general (2 or 4). At world 4 it is the two-exchange screen (`dec_reduce_finish`): the
    /// intermediate is `out` itself (fp32), so the zero-padded `local` keeps its zeros for the next screen,
    /// and the sum over the ranks' disjoint spans (one non-zero contributor per entry) is bitwise the
    /// replicated array under any association.
    pub(in crate::exl3_forward) fn dh_bmax_k2(&self, l: &Launcher, out: u64, local: u64, n: usize) -> Result<()> {
        let d = self.dec.as_ref().context("the sharded DHEAD screen without the decode transport")?;
        anyhow::ensure!(n % 4 == 0 && n * 4 <= XPORT_MIN_BYTES, "the sharded DHEAD screen K2: n {n} is not a float4-clean decode-sized payload");
        anyhow::ensure!(out != local, "the sharded DHEAD screen K2: out must not alias the zero-padded local (the multi-round intermediate lives in out)");
        self.dec_reduce_finish(l, d, out, local, n, false, false)
    }

    /// TP-G decode K2: out (f16 when `out_f16`) = canonical lower + upper of `local` (f16 when
    /// `local_f16`) and the peer's fp32 payload of the epoch the preceding folded K1 published.
    fn dec_k2(&self, l: &Launcher, d: &DecXport, out: u64, local: u64, n: usize, local_f16: bool, out_f16: bool) -> Result<()> {
        let io = (local_f16 as i32) | ((out_f16 as i32) << 1) | ((d.grecv as i32) << 3);
        let pf = self.take_pf_hint();
        xqlaunch!(l, "xq_tp_wait_add_dec", (d.blocks, 1, 1), (256, 1, 1), 0,
                  (self.ctx, out, local, n as i32, io, pf[0], pf[1] as u32, pf[2], pf[3] as u32))
    }

    /// TP-4C: one decode-path LOGICAL reduce = `rounds` exchanges (`tp_xport::dec_exchanges`), exactly
    /// `rounds` device epochs (every K1 bumps the counter once, so the R10 round phase is invariant across
    /// arms). Exchange 0's K1 is the PRODUCER's folded K1 (already launched by the caller); K2 reads the
    /// caller's `local`. Exchanges k > 0 launch the plain single-block K1 over the fp32 intermediate (the
    /// round k-1 sum) and a K2 that reads it; only the last K2 writes `out` (f16 when `out_f16`).
    /// At world 2 (rounds == 1) this is exactly the single `dec_k2(out, local, ..)` launch of TP-G.
    fn dec_reduce_finish(&self, l: &Launcher, d: &DecXport, out: u64, local: u64, n: usize,
                         local_f16: bool, out_f16: bool) -> Result<()> {
        let rounds = self.rounds();
        anyhow::ensure!(rounds == 1 || !local_f16,
            "decode reduce at world {}: an f16 local operand would round between rounds", self.world);
        anyhow::ensure!(n <= crate::tp_xport::EPOCH_FLOATS, "decode reduce: {n} floats exceed one epoch");
        let inter = crate::tp_xport::dec_intermediate(local, out, out_f16);
        for x in crate::tp_xport::dec_exchanges(rounds) {
            if !x.folded_k1 { crate::tp_xport::k1_serial(&self.kern, l.stream, self.ctx, inter, n)?; }
            let a = crate::tp_xport::dec_exchange_args(&x, local, local_f16, out, out_f16);
            self.dec_k2(l, d, a.out, a.local, n, a.local_f16, a.out_f16)?;
        }
        Ok(())
    }

    /// TP-G: the doorbell ctx the producer-folded K1 publishes on (world 2 uses rail 1; world >= 3 rides Velo-Fabric).
    pub(in crate::exl3_forward) fn dec_ctx(&self) -> u64 { self.ctx }

    /// TP-4Z2: arm the L2 run-ahead of the NEXT decode K2 (two byte ranges: p0/n0, p1/n1). No-op when
    /// `--tp-k2-prefetch off`. The K2 that follows in launch (= capture) order consumes it.
    pub(in crate::exl3_forward) fn set_pf_hint(&self, r: [(u64, u32); 2]) {
        use std::sync::atomic::Ordering::Relaxed;
        if !self.pf_on { return; }
        PF_ARMED.fetch_add(1, Relaxed);
        self.pf_hint[0].store(r[0].0, Relaxed); self.pf_hint[1].store(r[0].1 as u64, Relaxed);
        self.pf_hint[2].store(r[1].0, Relaxed); self.pf_hint[3].store(r[1].1 as u64, Relaxed);
    }

    /// TP-4Z2: take (and clear) the pending hint: [p0, n0, p1, n1], all zero when none is armed.
    fn take_pf_hint(&self) -> [u64; 4] {
        use std::sync::atomic::Ordering::Relaxed;
        let h = [self.pf_hint[0].swap(0, Relaxed), self.pf_hint[1].swap(0, Relaxed), self.pf_hint[2].swap(0, Relaxed), self.pf_hint[3].swap(0, Relaxed)];
        if h[1] != 0 || h[3] != 0 { PF_USED.fetch_add(1, Relaxed); }
        h
    }

    /// TP-G decode/verify sum reduce finish (world 2 folded K1 + multi-block K2 with f16 cvt + L2 prefetch).
    pub(super) fn dec_sum_finish(&self, l: &Launcher, d: &DecXport, out: u64, local: u64, n: usize) -> Result<()> {
        self.dec_reduce_finish(l, d, out, local, n, false, true)
    }

    /// TP-G: folded K1 + f16 collect + --tp-k2-prefetch on world 2 (legacy rail 1 for small <16 KiB single-row payloads;
    /// payloads >= 16 KiB with dual-rail active route to `vf_dec_plan` for 2x wire bandwidth).
    pub(super) fn dec_ok(&self, n: usize) -> Option<&DecXport> {
        if self.world != 2 { return None; }
        if self.vf_dec_plan(n).is_some() { return None; }
        self.dec.as_ref().filter(|_| n % 4 == 0 && n * 4 <= XPORT_MIN_BYTES)
    }

    /// Phase 1b + 1c: Velo-Fabric producer-folded K1 + FP16 collect + `--tp-k2-prefetch` L2 run-ahead
    /// on world >= 3 (single- or dual-rail) AND world == 2 when dual-rail splits the payload (`c2 != 0`, >= 16 KiB).
    /// Returns `(ctx1, ctx2_or_0, arrive_ptr, nb1_bytes, nb2_bytes)`.
    pub(super) fn vf_dec_plan(&self, n: usize) -> Option<(u64, u64, u64, u32, u32)> {
        let d = self.dec.as_ref()?;
        let (c1, c2, ha, hb) = self.velo.exl3_folded_plan(n)?;
        if self.world == 2 && c2 == 0 { return None; }
        Some((c1, c2, *d.arrive.device_ptr() as u64, (ha * 4) as u32, (hb * 4) as u32))
    }

    /// Phase 1b + 1c: finish a Velo-Fabric producer-folded K1 reduction directly into FP16 `out`
    /// while warming L2 with the pending `pf_hint` during the NIC-tail wait.
    pub(super) fn vf_dec_collect_f16(&self, l: &Launcher, out: u64, local: u64, n: usize) -> Result<()> {
        self.rail2_check()?;
        let pf = self.take_pf_hint();
        self.velo.collect_f16_pf_raw(l.stream.stream, out, local, n, pf)
    }
}
