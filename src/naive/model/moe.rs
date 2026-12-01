//! The MoE sublayer of `GpuModel`: the TP partial reduce, the narrow and wide expert paths and the combine.
//! Siblings: `step.rs` calls these from `layer_forward_ws`; `mod.rs` has the map.

use super::*;

impl GpuModel {
    /// x += y (f16 partial [m][H]); under TP the partial is summed across the ranks first (fp32).
    /// `in_part`: the producer already wrote the fp32 partial into tp.part (F6), skip the convert.
    /// `fuse_norm`: when `Some((hbuf, norm_w))` under TP, fuses `x += tp.part` with `nv_rmsnorm(hbuf, x, norm_w)`.
    pub(super) fn add_reduced_ws_norm(&self, x: u64, y: u64, in_part: bool, m: usize, fuse_norm: Option<(u64, &CudaSlice<u16>)>) -> Result<()> {
        let h = self.cfg.hidden_size;
        let n = m * h;
        match &self.tp {
            None => self.l("nv_add_f16", b1(n), (x, y, n as i64)),
            Some(tp) => {
                if !in_part { self.l("nv_cvt_f16_f32", b1(n), (&tp.part, y, n as i64))?; }
                tp.all_reduce_act_at(&self.stream, &tp.part, 0, n)?;
                if let Some((hbuf, w)) = fuse_norm {
                    self.l("nv_add_rmsnorm", LaunchConfig { grid_dim: (m as u32, 1, 1), block_dim: (1024, 1, 1), shared_mem_bytes: 0 },
                           (hbuf, x, &tp.part, w, h as i32, self.cfg.rms_eps))
                } else {
                    self.l("nv_add_f32", b1(n), (x, &tp.part, n as i64))
                }
            }
        }
    }

    pub(super) fn moe_ws_norm(&self, mo: &GpuMoe, hbuf: u64, x: u64, m: usize, ws: &mut Ws, fuse_norm: Option<(u64, &CudaSlice<u16>)>) -> Result<()> {
        let c = &self.cfg;
        // mi = this rank's intermediate width per expert (expert TP: mi / world; the K-slice partial sums of the down
        // projection are completed by the same MoE reduce that sums the expert-parallel deal's partials)
        let (h, e, k, mi) = (c.hidden_size, c.num_experts, c.num_experts_per_tok, mo.mi_l);
        if m > MAX_ROWS { return self.moe_wide_ws_norm(mo, hbuf, x, m, ws, fuse_norm); }
        let ecap = e.min(m * k);
        let logits = ws.alloc::<f32>(m * e)?;
        let fuse = super::gpu::fuse_on();
        // Wave 3 fast path (m <= 16, E == 256, K <= 16, BPB == 56, fuse on):
        // 1. 1-warp/CTA streaming nv_router_logits (256 CTAs = 5.33 CTAs/SM, L2 evict_first + 1-step prefetch)
        // 2. Register-resident fused nv_router_topk_route (eliminates 47 launches + SMEM scan + produces row_mask)
        // 3. Fused MoE gate+up (nv_gemm_grouped_gu_a1c_56, 64 regs = 4 CTAs/SM, chunked-K SMEM, compact live rows)
        // 4. Live-row MoE down (nv_gemm_grouped_dn_a1c_56, 78 regs = 3 CTAs/SM, ks=1 zero-partial, scatters live rows)
        let wave3_moe = fuse && e == 256 && k <= 16 && mo.bpb == 56 && (h & 7) == 0 && (mi % 128 == 0) && (h % 128 == 0)
            && ecap * 2 * (mi / 128) <= super::gpu::FUSE_COUNTERS && ecap * (h / 128) <= super::gpu::FUSE_COUNTERS;
        if wave3_moe {
            self.l("nv_router_logits", LaunchConfig { grid_dim: (e as u32, 1, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0 },
                   (logits, hbuf, &mo.router, m as i32, e as i32, h as i32))?;
            let ids = ws.alloc::<i32>(m * k)?;
            let wts = ws.alloc::<f32>(m * k)?;
            let slotmap = ws.alloc::<i32>(e)?;
            let idxmap = ws.alloc::<i32>(ecap)?;
            let esel = ws.alloc::<i32>(1)?;
            let row_mask = ws.alloc::<i32>(ecap)?;
            let offs_g = ws.alloc::<u64>(ecap)?;
            let offs_u = ws.alloc::<u64>(ecap)?;
            let offs_d = ws.alloc::<u64>(ecap)?;
            let ro = super::gpu::NvRouteOut {
                slotmap, idxmap, esel, row_mask, offs_g, offs_u, offs_d,
                g_words: mo.g_words, u_words: mo.u_words, d_words: mo.d_words,
                local_of: dptr(&self.local_of),
            };
            let rblk = if m <= 8 { 256u32 } else { 512u32 };
            let mke_norm = (m | (k << 8) | ((c.norm_topk_prob as usize) << 16)) as i32;
            self.l("nv_router_topk_route", LaunchConfig { grid_dim: (1, 1, 1), block_dim: (rblk, 1, 1), shared_mem_bytes: 0 },
                   (ids, wts, logits, &mo.bias, mke_norm, mo.scale, ro))?;
            let ks_gu_auto = if 2 * k.min(e) * (mi / 128) >= 48 { 1usize } else { 4usize };
            let ks_gu_req = match crate::opts::get(crate::opt!("naive-moe-ks")).as_deref() {
                Some("1") => 1usize,
                Some("2") => 2usize,
                Some("4") => 4usize,
                _ => ks_gu_auto,
            };
            let ks_gu = if a1c_smem(m, h, ks_gu_req) > 0 { ks_gu_req } else { 1usize };
            let ks_d = 1usize;
            let smem_gu = a1c_smem(m, h, ks_gu);
            let smem_d = a1c_smem(m, mi, ks_d);
            if smem_gu > 0 && smem_d > 0 {
                let w_gu = if ks_gu == 1 { 0u64 } else { ws.alloc::<f32>(2 * ecap * ks_gu * m * mi)? };
                let yg = ws.alloc::<u16>(ecap * m * mi)?;
                let yu = ws.alloc::<u16>(ecap * m * mi)?;
                let pk = super::gpu::NvGuPack {
                    g_tr: dptr(&mo.g_tr), u_tr: dptr(&mo.u_tr),
                    offs_g, offs_u,
                    suh_g: dptr(&mo.suh_g), suh_u: dptr(&mo.suh_u),
                    svh_g: dptr(&mo.svh_g), svh_u: dptr(&mo.svh_u),
                    yg, yu,
                    cnt: if ks_gu == 1 { 0 } else { dptr(&self.fuse_cnt) },
                };
                self.l("nv_gemm_grouped_gu_a1c_56",
                       LaunchConfig { grid_dim: ((ecap * 2 * (mi / 128)) as u32, ks_gu as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem_gu },
                       (pk, hbuf, w_gu, esel, idxmap, row_mask, m as i32, (h | (mi << 16)) as i32))?;
                let yd = ws.alloc::<u16>(ecap * m * h)?;
                let fz_d = super::gpu::NvFuse { svh: dptr(&mo.svh_d), y: yd, out32: 0, cnt: 0 };
                self.l("nv_gemm_grouped_dn_a1c_56",
                       LaunchConfig { grid_dim: ((ecap * (h / 128)) as u32, ks_d as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem_d },
                       (&mo.d_tr, offs_d, yg, yu, 0u64, esel, idxmap, row_mask, &mo.suh_d, m as i32, (mi | (h << 16)) as i32, fz_d))?;
                return self.moe_combine_ws_norm(x, yd, ids, wts, slotmap, m, ws, fuse_norm);
            }
        }
        // Decode/verify (m <= 16): gridDim.y = 1 so each warp reads expert e's router weight row ONCE across all m rows!
        let rgrid_y = if (h & 7) == 0 { 1u32 } else { m as u32 };
        self.l("nv_router_logits", LaunchConfig { grid_dim: (((e + 3) / 4) as u32, rgrid_y, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 },
               (logits, hbuf, &mo.router, m as i32, e as i32, h as i32))?;
        let ids = ws.alloc::<i32>(m * k)?;
        let wts = ws.alloc::<f32>(m * k)?;
        self.l("nv_router_topk", LaunchConfig { grid_dim: (m as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: (e * 4) as u32 },
               (ids, wts, logits, &mo.bias, e as i32, k as i32, c.norm_topk_prob as i32, mo.scale))?;
        let slotmap = ws.alloc::<i32>(e)?;
        let idxmap = ws.alloc::<i32>(ecap)?;
        let esel = ws.alloc::<i32>(1)?;
        let offs_g = ws.alloc::<u64>(ecap)?;
        let offs_u = ws.alloc::<u64>(ecap)?;
        let offs_d = ws.alloc::<u64>(ecap)?;
        self.l("nv_moe_route", LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
               (ids, (m | (k << 8) | (e << 16)) as i32, slotmap, idxmap, esel, offs_g, offs_u, offs_d, mo.g_words, mo.u_words, mo.d_words, &self.local_of))?;
        // Pick split-K factors FIRST (pure function of shape, batch-invariant) such that (kk / ks) % 128 == 0:
        // - fixes the m >= 6 cliff (where checking a1(m, 4096, 1) > 0 silently dropped spec-block 7 into the 11-launch path!)
        // - supports uneven TP=6 mi_l = 384 (k128 = 3, ks_d = 1) without ever producing a1_smem == 0
        // - uses ks_d = 1 when down_proj already has >= 256 CTAs & kk <= 1024, triggering the zero-ws in-SMEM epilogue!
        let gks_128 = |kk: usize, nn: usize| -> usize {
            let tiles = k.min(e) * nn / 128;
            let kb = kk / 16;
            let k128 = kb / 8;
            if k128 == 0 || kb % 8 != 0 { return 1; }
            if tiles >= 256 && kk <= 1024 && super::gpu::fuse_on() { return 1; }
            let mut ks = 1usize;
            while tiles * ks * 2 <= 512 && k128 % (ks * 2) == 0 && kb / (ks * 2) >= 16 { ks *= 2; }
            if ks == 1 && kk > 1024 && k128 % 2 == 0 { ks = 2; }
            ks
        };
        let (ks_gu, ks_d) = (gks_128(h, mi), gks_128(mi, h));
        let (smem_gu, smem_d) = (a1_smem(m, h, ks_gu), a1_smem(m, mi, ks_d));
        if smem_gu > 0 && smem_d > 0 {
            // the fused form (S6 F1/F2 + F13 + ks==1 in-SMEM epilogue): 3 launches for the three expert GEMMs
            let cmb = |nn: usize| LaunchConfig { grid_dim: (((ecap * m * nn / 128) as u32 + 7) / 8, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let gemm = |nn: usize, ks: usize, smem: u32| LaunchConfig { grid_dim: ((ecap * nn / 128) as u32, ks as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem };
            let fuse = super::gpu::fuse_on() && ecap * (h.max(mi) / 128) <= super::gpu::FUSE_COUNTERS;
            let w = if ks_gu == 1 && fuse { 0u64 } else { ws.alloc::<f32>(ecap * ks_gu * m * mi)? };
            let yg = ws.alloc::<u16>(ecap * m * mi)?;
            let fzf = |svh: &CudaSlice<u16>, y: u64, ks: usize| if fuse {
                super::gpu::NvFuse { svh: dptr(svh), y, out32: 0, cnt: if ks == 1 { 0 } else { dptr(&self.fuse_cnt) } }
            } else { super::gpu::NvFuse::default() };
            self.l("nv_gemm_grouped_a1ks", gemm(mi, ks_gu, smem_gu), (&mo.g_tr, offs_g, hbuf, w, (m | (mo.bpb << 8)) as i32, (h | (mi << 16)) as i32, esel, &mo.suh_g, idxmap, 0u64, 0i32, fzf(&mo.svh_g, yg, ks_gu)))?;
            if !fuse { self.l("nv_ks_combine_grouped_had", cmb(mi), (w, &mo.svh_g, idxmap, yg, m as i32, mi as i32, ks_gu as i32, esel))?; }
            let yu = ws.alloc::<u16>(ecap * m * mi)?;
            self.l("nv_gemm_grouped_a1ks", gemm(mi, ks_gu, smem_gu), (&mo.u_tr, offs_u, hbuf, w, (m | (mo.bpb << 8)) as i32, (h | (mi << 16)) as i32, esel, &mo.suh_u, idxmap, 0u64, 0i32, fzf(&mo.svh_u, yu, ks_gu)))?;
            if !fuse { self.l("nv_ks_combine_grouped_had", cmb(mi), (w, &mo.svh_u, idxmap, yu, m as i32, mi as i32, ks_gu as i32, esel))?; }
            let wd = if ks_d == 1 && fuse { 0u64 } else { ws.alloc::<f32>(ecap * ks_d * m * h)? };
            let yd = ws.alloc::<u16>(ecap * m * h)?;
            self.l("nv_gemm_grouped_a1ks", gemm(h, ks_d, smem_d), (&mo.d_tr, offs_d, yg, wd, (m | (mo.bpb << 8)) as i32, (mi | (h << 16)) as i32, esel, &mo.suh_d, idxmap, yu, 2i32, fzf(&mo.svh_d, yd, ks_d)))?;
            if !fuse { self.l("nv_ks_combine_grouped_had", cmb(h), (wd, &mo.svh_d, idxmap, yd, m as i32, h as i32, ks_d as i32, esel))?; }
            return self.moe_combine_ws_norm(x, yd, ids, wts, slotmap, m, ws, fuse_norm);
        }
        let xh_e = ws.alloc::<u16>(ecap * m * h)?;
        let yg_raw = ws.alloc::<u16>(ecap * m * mi)?;
        let yg = ws.alloc::<u16>(ecap * m * mi)?;
        let yu_raw = ws.alloc::<u16>(ecap * m * mi)?;
        let yu = ws.alloc::<u16>(ecap * m * mi)?;
        // the grouped GEMM: ~512 resident CTAs via split-K with the staged body (bench: 8 experts
        // 174 -> 160 us); at wider M the expert count alone fills the grid
        // batch invariance (AGENTS 2.4): the split factor is a function of the SHAPE only (sized for
        // the decode grid of top-k experts), never of this step's row count
        let gks = |kk: usize, nn: usize| -> usize {
            let tiles = k.min(e) * nn / 128; let kb = kk / 16;
            let mut ks = 1usize;
            while tiles * ks * 2 <= 512 && kb % (ks * 2) == 0 && kb / (ks * 2) >= 16 { ks *= 2; }
            if a1_smem(m, kk, ks) == 0 { 1 } else { ks }
        };
        let mut grouped = |tr: &CudaSlice<u16>, offs: u64, xh: u64, y: u64, kk: usize, nn: usize, ws: &mut Ws| -> Result<()> {
            let ks = gks(kk, nn);
            if ks > 1 {
                let w = ws.alloc::<f32>(ecap * ks * m * nn)?;
                self.l("nv_gemm_grouped_a1ks", LaunchConfig { grid_dim: ((ecap * nn / 128) as u32, ks as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: a1_smem(m, kk, ks) },
                       (tr, offs, xh, w, (m | (mo.bpb << 8)) as i32, (kk | (nn << 16)) as i32, esel, 0u64, 0u64, 0u64, 1i32, super::gpu::NvFuse::default()))?;
                self.l("nv_ks_combine_grouped", b1(ecap * m * nn), (w, y, m as i32, nn as i32, ks as i32, esel))
            } else {
                self.l("nv_gemm_grouped_xh", LaunchConfig { grid_dim: ((ecap * nn / 128) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: a1_smem(m, kk, 1) },
                       (tr, offs, xh, y, m as i32, kk as i32, nn as i32, mo.bpb as i32, esel))
            }
        };
        self.l("nv_had_suh_multi", b32(ecap * m * (h / 128)), (hbuf, &mo.suh_g, idxmap, xh_e, m as i32, h as i32, esel, 0i32))?;
        grouped(&mo.g_tr, offs_g, xh_e, yg_raw, h, mi, ws)?;
        self.l("nv_had_svh_multi", b32(ecap * m * (mi / 128)), (yg_raw, &mo.svh_g, idxmap, yg, m as i32, mi as i32, esel))?;
        self.l("nv_had_suh_multi", b32(ecap * m * (h / 128)), (hbuf, &mo.suh_u, idxmap, xh_e, m as i32, h as i32, esel, 0i32))?;
        grouped(&mo.u_tr, offs_u, xh_e, yu_raw, h, mi, ws)?;
        self.l("nv_had_svh_multi", b32(ecap * m * (mi / 128)), (yu_raw, &mo.svh_u, idxmap, yu, m as i32, mi as i32, esel))?;
        let n = ecap * m * mi;
        let din = ws.alloc::<u16>(n)?;
        self.l("nv_silu_mul", b1(n), (din, yg, yu, n as i64))?;
        let xhd = ws.alloc::<u16>(n)?;
        self.l("nv_had_suh_multi", b32(ecap * m * (mi / 128)), (din, &mo.suh_d, idxmap, xhd, m as i32, mi as i32, esel, 1i32))?;
        let yd_raw = ws.alloc::<u16>(ecap * m * h)?;
        let yd = ws.alloc::<u16>(ecap * m * h)?;
        grouped(&mo.d_tr, offs_d, xhd, yd_raw, mi, h, ws)?;
        self.l("nv_had_svh_multi", b32(ecap * m * (h / 128)), (yd_raw, &mo.svh_d, idxmap, yd, m as i32, h as i32, esel))?;
        self.moe_combine_ws_norm(x, yd, ids, wts, slotmap, m, ws, fuse_norm)
    }

    /// S6b prefill MoE (m > 16): router -> histogram over this rank's experts -> gathered rows (the per-expert
    /// input transform applied in the gather) -> grouped wide GEMMs (gate, up; silu pair -> down) -> per-row
    /// output transforms -> the j-ordered combine. Every expert's weights are read ONCE per chunk.
    fn moe_wide_ws_norm(&self, mo: &GpuMoe, hbuf: u64, x: u64, m: usize, ws: &mut Ws, fuse_norm: Option<(u64, &CudaSlice<u16>)>) -> Result<()> {
        let c = &self.cfg;
        let (h, e, k, mi) = (c.hidden_size, c.num_experts, c.num_experts_per_tok, mo.mi_l);
        let el = mo.el;
        let logits = ws.alloc::<f32>(m * e)?;
        if h % 32 == 0 {
            self.l("nv_router_logits_wide", LaunchConfig { grid_dim: (((e + 63) / 64) as u32, ((m + 31) / 32) as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                   (logits, hbuf, &mo.router, m as i32, e as i32, h as i32))?;
        } else {
            self.l("nv_router_logits", LaunchConfig { grid_dim: (((e + 3) / 4) as u32, m as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 },
                   (logits, hbuf, &mo.router, m as i32, e as i32, h as i32))?;
        }
        let ids = ws.alloc::<i32>(m * k)?;
        let wts = ws.alloc::<f32>(m * k)?;
        self.l("nv_router_topk", LaunchConfig { grid_dim: (m as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: (e * 4) as u32 },
               (ids, wts, logits, &mo.bias, e as i32, k as i32, c.norm_topk_prob as i32, mo.scale))?;
        let cnt = ws.alloc::<i32>(el)?;
        let offs_row = ws.alloc::<i32>(el)?;
        let cursor = ws.alloc::<i32>(el)?;
        let esel = ws.alloc::<i32>(1)?;
        self.l("nv_zero_i32", b1(el), (cnt, el as i32))?;
        self.l("nv_moe_hist", b1(m * k), (ids, &self.local_of, cnt, (m * k) as i32))?;
        self.l("nv_moe_offsets", LaunchConfig { grid_dim: (1, 1, 1), block_dim: (1024, 1, 1), shared_mem_bytes: 0 }, (cnt, offs_row, cursor, esel, el as i32))?;
        let rmax = m * k; // rows (an upper bound: every pair owned)
        let xh_g = ws.alloc::<u16>(rmax * h)?;
        let xh_u = ws.alloc::<u16>(rmax * h)?;
        let rowmap = ws.alloc::<i32>(m * k)?;
        let row_e = ws.alloc::<i32>(rmax)?;
        // rows past the gathered count (pairs owned by other ranks) keep expert 0: the per-row transform kernels
        // run over rmax rows and must only ever index valid suh / svh (their padded outputs are never read)
        self.l("nv_zero_i32", b1(rmax), (row_e, rmax as i32))?;
        self.l("nv_moe_gather_had", LaunchConfig { grid_dim: ((m * k) as u32, 1, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 },
               (hbuf, &mo.suh_g, &mo.suh_u, ids, &self.local_of, cursor, xh_g, xh_u, rowmap, row_e, k as i32, h as i32))?;
        let rows_blocks = |nn: usize| LaunchConfig { grid_dim: (((rmax * nn / 128) as u32 + 7) / 8, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        // Wave 5A: zero-sync device tile worklist + 2-deep pipelined BPB=56 fused-svh wide grouped GEMM!
        // Eliminates 47x host sync + dtoh(cnt) per prefill chunk AND eliminates yg_raw/yu_raw/yd_raw + 3x nv_had_svh_rows!
        let yd = if mo.bpb == 56 && mi % 128 == 0 && h % 128 == 0 {
            let (mt, kname) = if m <= 512 { (2usize, "nv_gemm_wide_grouped_56_mt2") } else { (4usize, "nv_gemm_wide_grouped_56_mt4") };
            let mt_rows = mt * 16;
            let max_tiles = el + (rmax + mt_rows - 1) / mt_rows;
            let tile_e = ws.alloc::<i32>(max_tiles)?;
            let tile_m0 = ws.alloc::<i32>(max_tiles)?;
            let ntiles = ws.alloc::<i32>(1)?;
            self.l("nv_moe_tile_list", LaunchConfig { grid_dim: (1, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 },
                   (cnt, tile_e, tile_m0, ntiles, el as i32, mt_rows as i32))?;
            let smem = (mt_rows * (8 * 16 + 8) * 2) as u32;
            let wide56 = |tr: &CudaSlice<u16>, offs_w: &CudaSlice<u64>, xin: u64, svh: &CudaSlice<u16>, y: u64, kk: usize, nn: usize| -> Result<()> {
                self.l(kname, LaunchConfig { grid_dim: (max_tiles as u32, (nn / 128) as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: smem },
                       (tr, offs_w, xin, svh, y, offs_row, cnt, tile_e, tile_m0, ntiles, kk as i32, nn as i32))
            };
            let yg = ws.alloc::<u16>(rmax * mi)?;
            wide56(&mo.g_tr, &mo.offs_g, xh_g, &mo.svh_g, yg, h, mi)?;
            let yu = ws.alloc::<u16>(rmax * mi)?;
            wide56(&mo.u_tr, &mo.offs_g, xh_u, &mo.svh_u, yu, h, mi)?;
            let xhd = ws.alloc::<u16>(rmax * mi)?;
            self.l("nv_had_suh_rows_silu", rows_blocks(mi), (yg, yu, &mo.suh_d, row_e, xhd, rmax as i32, mi as i32))?;
            let yd = ws.alloc::<u16>(rmax * h)?;
            wide56(&mo.d_tr, &mo.offs_d, xhd, &mo.svh_d, yd, mi, h)?;
            yd
        } else {
            // The path is eager: read the per-expert counts so the grid covers the busiest expert, not the m*k bound.
            self.sync()?;
            let cnts = dtoh::<i32>(cnt, el)?;
            let cmax = (cnts.iter().copied().max().unwrap_or(0).max(1)) as usize;
            let mt = if cmax <= 32 { 2usize } else if cmax <= 64 { 4 } else { 8 };
            let msup = (cmax + mt * 16 - 1) / (mt * 16);
            let smem = (mt * 16 * (8 * 16 + 8) * 2) as u32;
            let wide = |tr: &CudaSlice<u16>, offs_w: &CudaSlice<u64>, xin: u64, y: u64, kk: usize, nn: usize| -> Result<()> {
                self.l("nv_gemm_wide_grouped", LaunchConfig { grid_dim: (msup as u32, (nn / 128) as u32, el as u32), block_dim: (256, 1, 1), shared_mem_bytes: smem },
                       (tr, offs_w, xin, y, offs_row, cnt, esel, kk as i32, nn as i32, mo.bpb as i32, mt as i32))
            };
            let yg_raw = ws.alloc::<u16>(rmax * mi)?;
            let yg = ws.alloc::<u16>(rmax * mi)?;
            wide(&mo.g_tr, &mo.offs_g, xh_g, yg_raw, h, mi)?;
            self.l("nv_had_svh_rows", rows_blocks(mi), (yg_raw, &mo.svh_g, row_e, yg, rmax as i32, mi as i32))?;
            let yu_raw = ws.alloc::<u16>(rmax * mi)?;
            let yu = ws.alloc::<u16>(rmax * mi)?;
            wide(&mo.u_tr, &mo.offs_g, xh_u, yu_raw, h, mi)?;
            self.l("nv_had_svh_rows", rows_blocks(mi), (yu_raw, &mo.svh_u, row_e, yu, rmax as i32, mi as i32))?;
            let xhd = ws.alloc::<u16>(rmax * mi)?;
            self.l("nv_had_suh_rows_silu", rows_blocks(mi), (yg, yu, &mo.suh_d, row_e, xhd, rmax as i32, mi as i32))?;
            let yd_raw = ws.alloc::<u16>(rmax * h)?;
            let yd = ws.alloc::<u16>(rmax * h)?;
            wide(&mo.d_tr, &mo.offs_d, xhd, yd_raw, mi, h)?;
            self.l("nv_had_svh_rows", rows_blocks(h), (yd_raw, &mo.svh_d, row_e, yd, rmax as i32, h as i32))?;
            yd
        };
        let g1m = LaunchConfig { grid_dim: (m as u32, 1, 1), block_dim: (1024, 1, 1), shared_mem_bytes: 0 };
        match &self.tp {
            None => self.l("nv_moe_gather_combine", g1m, (x, yd, rowmap, wts, k as i32, h as i32, 1i32)),
            Some(tp) => {
                let n = m * h;
                ensure!(n <= tp.part.len(), "TP partial buffer too small for {m} prefill rows");
                self.l("nv_moe_gather_combine", g1m, (&tp.part, yd, rowmap, wts, k as i32, h as i32, 0i32))?;
                tp.all_reduce_act_at(&self.stream, &tp.part, 0, n)?;
                if let Some((hb, w)) = fuse_norm {
                    self.l("nv_add_rmsnorm", LaunchConfig { grid_dim: (m as u32, 1, 1), block_dim: (1024, 1, 1), shared_mem_bytes: 0 },
                           (hb, x, &tp.part, w, h as i32, self.cfg.rms_eps))
                } else {
                    self.l("nv_add_f32", b1(n), (x, &tp.part, n as i64))
                }
            }
        }
    }

    /// The MoE combine into the residual (TP: into the fp32 partial, reduced, then added / fused with next norm).
    #[allow(clippy::too_many_arguments)]
    fn moe_combine_ws_norm(&self, x: u64, yd: u64, ids: u64, wts: u64, slotmap: u64, m: usize, _ws: &mut Ws, fuse_norm: Option<(u64, &CudaSlice<u16>)>) -> Result<()> {
        let (h, k) = (self.cfg.hidden_size, self.cfg.num_experts_per_tok);
        let g1m = LaunchConfig { grid_dim: (m as u32, 1, 1), block_dim: (1024, 1, 1), shared_mem_bytes: 0 };
        match &self.tp {
            None => self.l("nv_moe_combine", g1m, (x, yd, ids, wts, slotmap, k as i32, h as i32, m as i32, 1i32))?,
            Some(tp) => {
                let n = m * h;
                self.l("nv_moe_combine", g1m, (&tp.part, yd, ids, wts, slotmap, k as i32, h as i32, m as i32, 0i32))?;
                tp.all_reduce_act_at(&self.stream, &tp.part, 0, n)?;
                if let Some((hb, w)) = fuse_norm {
                    self.l("nv_add_rmsnorm", LaunchConfig { grid_dim: (m as u32, 1, 1), block_dim: (1024, 1, 1), shared_mem_bytes: 0 },
                           (hb, x, &tp.part, w, h as i32, self.cfg.rms_eps))?;
                } else {
                    self.l("nv_add_f32", b1(n), (x, &tp.part, n as i64))?;
                }
            }
        }
        Ok(())
    }

    // ---- eager entry points (the gates): allocate a workspace, run, copy back ----

}
