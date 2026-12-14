//! `impl GpuModel`: the qwen4_exp (Flash-Next) side of the batch kernels: hyper-connections, PLE (incl. the SSD-offloaded
//! table), `ple_forward`, `embed_*_resid*`, and the MTP mixing helpers. Everything is family-gated by `cfg.is_q4()` at call sites. Map: `mod.rs`.

use super::*;

// =====================================================================================================
// qwen4_exp (Qwen3.8-Flash-Next): hyper-connections + PLE — the GpuModel side of the kernels at the
// end of kernels/gpu_batch.cu. Everything here is family-gated by `cfg.is_q4()` at the call sites.
// =====================================================================================================
/// A device-resident qwen4 PLE table read by `GpuModel::preload_ple_table` while the trunk loaded.
pub(super) struct PlePreload {
    meta: crate::ple::PleTableMeta,
    buf: cudarc::driver::CudaSlice<u8>,
    /// Seconds the background read took; reported at attach time so the boot log keeps its order.
    secs: f32,
}

impl GpuModel {
    /// `--ple-offload ssd` (env [ple-offload]=ssd): keep the n-gram table on disk and `pread` the
    /// rows each forward needs. Costs one host round-trip per forward (graphs off); saves ~11–31 GB.
    pub fn ple_offload_ssd() -> bool {
        crate::opts::var(crate::opt!("ple-offload")).map(|v| v.eq_ignore_ascii_case("ssd")).unwrap_or(false)
    }

    /// `--bf16-pack auto|bf12|raw`: lossless `bf12` (`16b -> 12b`, exact `-25%` VRAM, `0-ULP`
    /// bit-identical to BF16) packing for stock BF16 weights and BF16 PLE.
    /// Default (`auto`): enabled on `qwen4_exp` so Stock Gold BF16 fits 100% GPU-resident with
    /// full CUDA graphs on a single 128 GiB GB10 (~85 GB vs ~114 GB raw BF16).
    pub fn bf12_pack_enabled(cfg: &Config) -> bool {
        match crate::opts::var(crate::opt!("bf16-pack")).ok().as_deref() {
            Some("bf12") => true,
            Some("raw") => false,
            _ => cfg.is_q4(),
        }
    }

    /// `--ple-offload auto`: keep the PLE table GPU-resident when it fits in memory, otherwise
    /// automatically switch to SSD offload (with automatic local NVMe staging when on NAS/HDD).
    pub fn ple_offload_auto() -> bool {
        crate::opts::var(crate::opt!("ple-offload")).map(|v| v.eq_ignore_ascii_case("auto")).unwrap_or(false)
    }

    /// The GDN output-gate norm kernel: silu gate (qwen3_5) or sigmoid gate (qwen4_exp).
    pub(crate) fn gdn_gate_kernel(&self) -> &'static str {
        if self.cfg.gdn_gate_sigmoid { "rmsnorm_gated_sig_b" } else { "rmsnorm_gated_b" }
    }

    /// CUDA-graph decode is impossible when the PLE table is on SSD (the gather is a host round-trip
    /// inside the forward). Everything else captures as before.
    pub fn decode_graphs_supported(&self) -> bool {
        !self.layers.iter().any(|l| matches!(
            l.ple.as_ref().map(|p| &p.table),
            Some(PleTable::Ssd(_)) | Some(PleTable::Bf16Ssd(_)) | Some(PleTable::Fp8Ssd { .. })
        ))
    }

    /// Attach the PLE n-gram table to an assembled PLE layer: NVFP4 records (`ple_ngram_nvfp4.json`,
    /// 96-B for dim=160 or 72-B for dim=128) OR raw BF16 shards (`shard_0..N-1.weight` from
    /// `model.safetensors.index.json`), either device-resident or SSD-offloaded (`--ple-offload ssd|auto`).
    /// Read the NVFP4 n-gram table straight into a device buffer.
    ///
    /// Parallel slice reads: one `read_exact` of an 11.5 GB table streams at ~1.2 GB/s when the
    /// block layer read-ahead is small (the stock 128 KB), because a single reader has one I/O in
    /// flight; the same bytes at 4 MB read-ahead run at ~4 GB/s. `--load-workers` slice readers keep
    /// the NVMe queue busy on either setting, the same parallelism it gives the `moe_L*.tffp5` host
    /// images. Each reader keeps a 1 GiB rolling host buffer, so peak host memory is `workers` GiB
    /// regardless of table size.
    fn read_ple_device(dev: &Arc<CudaDevice>, meta: &crate::ple::PleTableMeta) -> anyhow::Result<cudarc::driver::CudaSlice<u8>> {
        use std::os::unix::fs::FileExt;
        let total = meta.total_rows * meta.record_bytes;
        let buf = dev.alloc_zeros::<u8>(total)?;
        let workers = crate::opts::var(crate::opt!("load-workers")).ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|n| n.clamp(1, 16))
            .unwrap_or(8);
        let base = *buf.device_ptr();
        let chunk = (total / workers).max(1);
        let mut first_err: Option<anyhow::Error> = None;
        std::thread::scope(|s| {
            let mut hs = Vec::new();
            for w in 0..workers {
                let lo = w * chunk;
                if lo >= total { break; }
                let hi = if w + 1 == workers { total } else { (lo + chunk).min(total) };
                let path = meta.file.clone();
                let dev = dev.clone();
                hs.push(s.spawn(move || -> anyhow::Result<()> {
                    // CUDA contexts are per-thread: bind this reader's thread to the device before
                    // its H2D copy (cudarc's `bind_to_thread`).
                    dev.bind_to_thread()?;
                    let f = std::fs::File::open(&path)?;
                    let mut hb = vec![0u8; (hi - lo).min(1 << 30)];
                    let mut off = lo;
                    while off < hi {
                        let n = (hi - off).min(hb.len());
                        f.read_exact_at(&mut hb[..n], off as u64)?;
                        unsafe {
                            cudarc::driver::result::memcpy_htod_sync(base + off as u64, &hb[..n])?;
                        }
                        off += n;
                    }
                    Ok(())
                }));
            }
            for h in hs {
                match h.join() {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) => { first_err.get_or_insert(e); }
                    Err(_) => { first_err.get_or_insert(anyhow::anyhow!("PLE reader thread panicked")); }
                }
            }
        });
        if let Some(e) = first_err { return Err(e); }
        if let Ok(f) = std::fs::File::open(&meta.file) { crate::cluster::evict_file_cache(&f, 0, 0); }
        Ok(buf)
    }

    /// Start the device-resident qwen4 PLE table read on a background thread, so its ~11.5 GB lands
    /// while the trunk loads instead of after it (the read is 3.1 s of a 14 s weights stage on this
    /// box, 3.7 s at the stock read-ahead). `None` = no NVFP4 sidecar, or `--ple-offload ssd` keeps
    /// the table on disk anyway.
    pub(super) fn preload_ple_table(
        dev: &Arc<CudaDevice>,
        model_dir: &std::path::Path,
    ) -> Option<std::thread::JoinHandle<anyhow::Result<PlePreload>>> {
        if !model_dir.join("ple_ngram_nvfp4.json").is_file() || Self::ple_offload_ssd() {
            return None;
        }
        let dev = dev.clone();
        let dir = model_dir.to_path_buf();
        std::thread::Builder::new().name("ple-preload".into()).spawn(move || {
            dev.bind_to_thread()?;
            let meta = crate::ple::PleTableMeta::load(&dir)?;
            let t = std::time::Instant::now();
            let buf = Self::read_ple_device(&dev, &meta)?;
            Ok(PlePreload { meta, buf, secs: t.elapsed().as_secs_f32() })
        }).ok()
    }

    pub(super) fn attach_ple_table(
        dev: &Arc<CudaDevice>,
        ple: &mut GpuPle,
        model_dir: &std::path::Path,
        ple_layer: usize,
        use_ssd: bool,
        use_bf12: bool,
        pre: Option<PlePreload>,
    ) -> anyhow::Result<()> {
        let t0 = std::time::Instant::now();
        let heads = ple.hash.ngram_heads();
        if model_dir.join("ple_ngram_nvfp4.json").is_file() {
            // A boot starts this read on a background thread while the trunk loads
            // (`preload_ple_table`); without one it happens here, in line.
            let (meta, pre) = match pre {
                Some(p) => (p.meta, Some((p.buf, p.secs))),
                None => (crate::ple::PleTableMeta::load(model_dir)?, None),
            };
            anyhow::ensure!(meta.total_rows == ple.hash.total_rows,
                "PLE table has {} rows, config.json implies {} (vocab base / heads mismatch)", meta.total_rows, ple.hash.total_rows);
            ple.gs = dev.htod_sync_copy(&meta.shard_global_scales)?;
            ple.rows_per_shard = meta.rows_per_shard;
            ple.dim = meta.dim;
            ple.rec_bytes = meta.record_bytes;
            ple.stage = dev.alloc_zeros::<u8>(ple.stage_rows * heads * meta.record_bytes)?;
            let total = meta.total_rows * meta.record_bytes;
            if use_ssd {
                let ssd = crate::ple::PleSsd::open(meta)?;
                println!("PLE n-gram table: SSD-resident NVFP4 ({}, {} rows, dim={}, {} B/row, {:.2} GB on disk) — rows are read per forward",
                         ssd.backing_path.display(), ssd.meta.total_rows, ssd.meta.dim, ssd.meta.record_bytes,
                         (ssd.meta.total_rows * ssd.meta.record_bytes) as f64 / 1e9);
                ple.table = PleTable::Ssd(ssd);
            } else {
                let (buf, secs, how) = match pre {
                    Some((b, s)) => (b, s, " (background read, overlapped with the trunk load)"),
                    None => (Self::read_ple_device(dev, &meta)?, t0.elapsed().as_secs_f32(), ""),
                };
                dev.synchronize()?;
                println!("PLE n-gram table: device-resident NVFP4 ({:.2} GB, {} rows, dim={}, {} B/row) in {:.1}s{how}",
                         total as f64 / 1e9, meta.total_rows, meta.dim, meta.record_bytes, secs);
                ple.table = PleTable::Device(buf);
            }
            return Ok(());
        }

        // Fallback: raw HF BF16 or ModelOpt FP8 sharded PLE (`shard_0..127.weight` in model.safetensors.index.json).
        let meta = crate::ple::PleBf16Meta::discover(model_dir, ple_layer)?
            .ok_or_else(|| anyhow::anyhow!(
                "{}: neither ple_ngram_nvfp4.json nor raw BF16/FP8 PLE shards found",
                model_dir.display()
            ))?;
        anyhow::ensure!(meta.total_rows == ple.hash.total_rows,
            "PLE table has {} rows, config.json implies {}", meta.total_rows, ple.hash.total_rows);
        let is_fp8 = meta.is_fp8;
        let fp8_scale = meta.fp8_scale;
        ple.rows_per_shard = meta.rows_per_shard;
        ple.dim = meta.dim;
        ple.rec_bytes = meta.record_bytes;
        ple.stage = dev.alloc_zeros::<u8>(4)?; // unused on BF16/FP8 direct-to-emb path
        if use_ssd {
            let ssd = crate::ple::PleBf16Ssd::open(meta)?;
            let loc = match ssd.staged_path() {
                Some(p) => format!("local NVMe cache {}", p.display()),
                None => format!("{} shards", ssd.meta.shards.len()),
            };
            if is_fp8 {
                println!("PLE n-gram table: SSD-resident FP8 ({loc}, {} rows, dim={}, scale={:.6}, {:.2} GB on disk) — rows are read per forward",
                         ssd.meta.total_rows, ssd.meta.dim, fp8_scale,
                         (ssd.meta.total_rows * ssd.meta.record_bytes) as f64 / 1e9);
                ple.table = PleTable::Fp8Ssd { ssd, scale: fp8_scale };
            } else {
                println!("PLE n-gram table: SSD-resident raw BF16 ({loc}, {} rows, dim={}, {:.2} GB on disk) — rows are read per forward",
                         ssd.meta.total_rows, ssd.meta.dim,
                         (ssd.meta.total_rows * ssd.meta.record_bytes) as f64 / 1e9);
                ple.table = PleTable::Bf16Ssd(ssd);
            }
        } else if !is_fp8 && use_bf12 && meta.dim % 2 == 0 && meta.dim <= 1024 {
            use std::os::unix::fs::FileExt;
            let dim = meta.dim;
            let half_d = dim / 2;
            let row_bytes = dim + half_d;
            let bucket_rows: usize = 4096;
            let n_buckets = meta.total_rows.div_ceil(bucket_rows);
            let total_packed = meta.total_rows * row_bytes;
            let buf = dev.alloc_zeros::<u8>(total_packed)?;

            // Choose optimal global e_base from shard 0 (65K rows -> >99.97% coverage across all shards).
            let e_base = {
                let sh0 = &meta.shards[0];
                let sample_rows = sh0.rows.min(65536);
                let mut sample_raw = vec![0u8; sample_rows * meta.record_bytes];
                let f0 = std::fs::File::open(&sh0.file)?;
                f0.read_exact_at(&mut sample_raw, sh0.byte_offset)?;
                let bits = crate::podread::pod_cow::<u16>(&sample_raw);
                crate::bf12::choose_e_base(&bits)
            };

            let mut bkt_escs: Vec<Vec<u64>> = (0..n_buckets).map(|_| Vec::new()).collect();
            let th = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(8).clamp(1, 16);
            let mut row_base = 0usize;
            for sh in &meta.shards {
                let nbytes = sh.rows * meta.record_bytes;
                let mut raw = vec![0u8; nbytes];
                let f = std::fs::File::open(&sh.file)?;
                f.read_exact_at(&mut raw, sh.byte_offset)?;
                crate::cluster::evict_file_cache(&f, sh.byte_offset as i64, nbytes as i64);

                let bits = crate::podread::pod_cow::<u16>(&raw);
                let mut packed = vec![0u8; sh.rows * row_bytes];
                let per = sh.rows.div_ceil(th).max(1);
                let mut thread_escs: Vec<Vec<(usize, u64)>> = vec![Vec::new(); th];

                std::thread::scope(|sco| {
                    for (ci, (pchunk, escs_out)) in packed
                        .chunks_mut(per * row_bytes)
                        .zip(thread_escs.iter_mut())
                        .enumerate()
                    {
                        let r0_loc = ci * per;
                        let r_cnt = pchunk.len() / row_bytes;
                        let bits_ref = &bits[r0_loc * dim..(r0_loc + r_cnt) * dim];
                        let g_r0 = row_base + r0_loc;
                        sco.spawn(move || {
                            for rl in 0..r_cnt {
                                let grow = g_r0 + rl;
                                let bkt = grow / bucket_rows;
                                let src = &bits_ref[rl * dim..(rl + 1) * dim];
                                let dst = &mut pchunk[rl * row_bytes..(rl + 1) * row_bytes];
                                for j in 0..half_d {
                                    let b0 = src[2 * j];
                                    let b1 = src[2 * j + 1];
                                    dst[2 * j]     = (((b0 >> 8) & 0x80) | (b0 & 0x7F)) as u8;
                                    dst[2 * j + 1] = (((b1 >> 8) & 0x80) | (b1 & 0x7F)) as u8;
                                    let e0 = ((b0 >> 7) & 0xFF) as u32;
                                    let c0 = if e0 == 0 {
                                        0u8
                                    } else if e0 >= e_base && e0 < e_base + 14 {
                                        (e0 - e_base + 1) as u8
                                    } else {
                                        let key = ((grow as u64) << 10) | ((2 * j) as u64);
                                        escs_out.push((bkt, (key << 16) | (b0 as u64)));
                                        15u8
                                    };
                                    let e1 = ((b1 >> 7) & 0xFF) as u32;
                                    let c1 = if e1 == 0 {
                                        0u8
                                    } else if e1 >= e_base && e1 < e_base + 14 {
                                        (e1 - e_base + 1) as u8
                                    } else {
                                        let key = ((grow as u64) << 10) | ((2 * j + 1) as u64);
                                        escs_out.push((bkt, (key << 16) | (b1 as u64)));
                                        15u8
                                    };
                                    dst[dim + j] = c0 | (c1 << 4);
                                }
                            }
                        });
                    }
                });

                for v in thread_escs {
                    for (bkt, kv) in v {
                        bkt_escs[bkt].push(kv);
                    }
                }
                unsafe {
                    cudarc::driver::result::memcpy_htod_sync(
                        *buf.device_ptr() + (row_base * row_bytes) as u64,
                        &packed,
                    )?;
                }
                row_base += sh.rows;
            }

            let n_escapes: usize = bkt_escs.iter().map(|v| v.len()).sum();
            anyhow::ensure!(n_escapes < i32::MAX as usize, "PLE bf12 escape count overflow: {n_escapes}");
            let mut esc_off = Vec::with_capacity(n_buckets + 1);
            let mut esc_kv = Vec::with_capacity(n_escapes.max(1));
            let mut cur = 0i32;
            for mut v in bkt_escs {
                v.sort_unstable();
                esc_off.push(cur);
                cur += v.len() as i32;
                esc_kv.extend_from_slice(&v);
            }
            esc_off.push(cur);
            if esc_kv.is_empty() {
                esc_kv.push(0);
            }
            let d_esc_off = dev.htod_sync_copy(&esc_off)?;
            let d_esc_kv = dev.htod_sync_copy(&esc_kv)?;
            dev.synchronize()?;
            let esc_bytes = esc_off.len() * 4 + esc_kv.len() * 8;
            let esc_pct = 100.0 * (n_escapes as f64) / ((meta.total_rows * dim) as f64);
            println!(
                "PLE n-gram table: device-resident lossless bf12 ({:.2} GB = {:.2} GB packed + {:.1} MB escapes, \
                 e_base={}, esc={:.4}%, 0-ULP vs BF16, {} rows, dim={}) in {:.1}s",
                (total_packed + esc_bytes) as f64 / 1e9,
                total_packed as f64 / 1e9,
                esc_bytes as f64 / 1e6,
                e_base,
                esc_pct,
                meta.total_rows,
                dim,
                t0.elapsed().as_secs_f32()
            );
            ple.table = PleTable::Bf12Device {
                buf,
                esc_off: d_esc_off,
                esc_kv: d_esc_kv,
                e_base,
                bucket_rows,
            };
        } else {
            use std::os::unix::fs::FileExt;
            let total = meta.total_rows * meta.record_bytes;
            let buf = dev.alloc_zeros::<u8>(total)?;
            let mut off = 0usize;
            for sh in &meta.shards {
                let nbytes = sh.rows * meta.record_bytes;
                let mut chunk = vec![0u8; nbytes];
                let f = std::fs::File::open(&sh.file)?;
                f.read_exact_at(&mut chunk, sh.byte_offset)?;
                crate::cluster::evict_file_cache(&f, sh.byte_offset as i64, nbytes as i64);
                unsafe {
                    cudarc::driver::result::memcpy_htod_sync(*buf.device_ptr() + off as u64, &chunk)?;
                }
                off += nbytes;
            }
            dev.synchronize()?;
            if is_fp8 {
                println!("PLE n-gram table: device-resident FP8 ({:.2} GB, {} rows, dim={}, scale={:.6}) in {:.1}s",
                         total as f64 / 1e9, meta.total_rows, meta.dim, fp8_scale, t0.elapsed().as_secs_f32());
                ple.table = PleTable::Fp8Device { data: buf, scale: fp8_scale };
            } else {
                println!("PLE n-gram table: device-resident raw BF16 ({:.2} GB, {} rows, dim={}) in {:.1}s",
                         total as f64 / 1e9, meta.total_rows, meta.dim, t0.elapsed().as_secs_f32());
                ple.table = PleTable::Bf16Device(buf);
            }
        }
        Ok(())
    }

    /// Probe helper: the LM-head logits (f32, host) of the LAST column of a prefill's returned
    /// residual (`hout`, the pre-final-norm/mixer backbone hidden). Family-agnostic.
    pub fn probe_logits_of_hidden_col(&self, pool: &mut Pool, hout: &B, col: usize) -> Vec<f32> {
        let cfg = &self.cfg;
        let h = cfg.hidden_size; let rw = cfg.resid_width(); let v = cfg.vocab_size;
        let src = *hout.device_ptr() as u64 + (col * rw * 2) as u64;
        let out = pool.get_bf16(h);
        if cfg.is_q4() {
            self.hc_pre(pool, &out, None, src, self.hc_mixer.as_ref().unwrap(), 1);
        } else {
            blaunch!(self, "rmsnorm_b", (1u32,1,1), (1024,1,1), 4096u32, (d(&out), src, d(&self.final_norm), h as i32, 1i32, fbits(cfg.rms_eps)));
        }
        let logits = self.logits_batch(pool, &out, 1);
        self.sync_stream();
        let lh: Vec<half::bf16> = self.dev.dtoh_sync_copy(&logits).unwrap();
        pool.release_bf16(out, h); pool.release_bf16(logits, v);
        lh[..v].iter().map(|x| x.to_f32()).collect()
    }

    /// Probe helper: one decode step returning the raw (pre-penalty) logits on the host and the
    /// greedy token. `bufs.tokens_dev/pos_dev` must be written and synced by the caller.
    pub fn probe_decode_logits(&self, pool: &mut Pool, bufs: &mut DecodeBuffers, state: &mut BatchGpuState,
                               kv_stride: usize, max_pc: usize) -> (Vec<f32>, u32) {
        let v = self.cfg.vocab_size;
        let lg = self.forward_decode_logits(pool, bufs, state, kv_stride, max_pc, 1);
        self.sync_stream();
        let lh: Vec<f32> = match lg {
            DecodeLogits::Bf16(b) => { let x: Vec<half::bf16> = self.dev.dtoh_sync_copy(&b).unwrap(); pool.release_bf16(b, v); x[..v].iter().map(|x| x.to_f32()).collect() }
            DecodeLogits::F32(f) => { let x: Vec<f32> = self.dev.dtoh_sync_copy(&f).unwrap(); pool.release(f, v); x[..v].to_vec() }
        };
        let mut best = 0usize;
        for i in 1..v { if lh[i] > lh[best] { best = i; } }
        (lh, best as u32)
    }

    /// Zero a slot's PLE state (conv window) and reset its token ring to EOS (= empty history).
    pub(super) fn ple_zero_slot(&self, state: &mut BatchGpuState, slot: usize) {
        let cfg = &self.cfg;
        let Some(cs) = state.ple_conv_state.as_ref() else { return };
        let ring = state.ple_ring.as_ref().unwrap();
        let l = cfg.ple_conv_state_len(); let rw = cfg.resid_width();
        let ri = cfg.ple_ngram_size - 1;
        let stream = self.stream.stream;
        unsafe {
            let sb = l * rw * 4;
            cudarc::driver::sys::cuMemsetD8Async((*cs.device_ptr() as u64 + (slot * sb) as u64) as cudarc::driver::sys::CUdeviceptr, 0, sb, stream);
            cudarc::driver::sys::cuMemsetD32Async((*ring.device_ptr() as u64 + (slot * ri * 4) as u64) as cudarc::driver::sys::CUdeviceptr, cfg.eos_token_id as u32, ri, stream);
        }
    }

    /// Copy a slot's PLE state + ring (snapshot / rollback), on the compute stream.
    pub(super) fn ple_copy_slot(&self, state: &BatchGpuState, src: usize, dst: usize) {
        self.ple_copy_slot_idx(state, src, dst, 0, 0);
    }
    /// Same, with the destination slot read on device from `dst_ids[idx]` when `dst_ids != 0`.
    fn ple_copy_slot_idx(&self, state: &BatchGpuState, src: usize, dst: usize, dst_ids: u64, idx: usize) {
        let cfg = &self.cfg;
        let Some(cs) = state.ple_conv_state.as_ref() else { return };
        let ring = state.ple_ring.as_ref().unwrap();
        let sf = cfg.ple_conv_state_len() * cfg.resid_width();
        let ri = cfg.ple_ngram_size - 1;
        blaunch!(self, "ple_slot_copy_b", grid(sf.max(ri)), (256,1,1), 0,
            (d(cs), *ring.device_ptr() as u64, sf as u64, ri as i32, src as i32, dst as i32, dst_ids, idx as i32));
    }

    /// Hyper-connection PRE: from the stream stack at `resid_ptr` [rw, batch] produce the sublayer
    /// input `out` [h, batch] and (when `inj` is given and the block has an inject weight) the
    /// per-stream injection weights `inj` [hc, batch] f32.
    pub(crate) fn hc_pre(&self, pool: &mut Pool, out: &B, inj: Option<&S>, resid_ptr: u64, hc: &GpuHc, batch: usize) {
        self.hc_pre_p(pool, out, inj, resid_ptr, hc, batch, None);
    }

    /// Hyper-connection PRE with optional deferred `hc_post` fusion (`pend_post = Some(y_prev)`):
    /// fuses the prior sublayer's `hc_inject_b` into `hc_inj_norm_b` (bit-exact bf16 residual boundary),
    /// and on decode/verify FP8 hyper-connections replaces `gemm_mma_fp8_b(down)` + `silu_div_b` +
    /// `gemm_mma_fp8_b(up)` + `hc_mix_b` with 64-block `hc_down_sk_fp8_b` + 128-block fused
    /// `hc_up_mix_fp8_b` + 32-block vectorized `hc_winj_b` (zero `dd`/`uu` DRAM traffic, 48-SM saturated).
    pub(crate) fn hc_pre_p(&self, pool: &mut Pool, out: &B, inj: Option<&S>, resid_ptr: u64,
                           hc: &GpuHc, batch: usize, pend_post: Option<&B>) {
        self.hc_pre_p_ptrs(pool, d(out), inj.map(d).unwrap_or(0), resid_ptr, hc, batch, pend_post.map(d).unwrap_or(0));
    }

    /// Raw-pointer variant of `hc_pre_p` supporting TP=2 Sequence-Parallel HC-4 (`sp_n = n/2` slices)
    /// and last-token-only final norm without temporary copies. Uses the Phase P5 3-kernel zero-`fp8_quant_pack`
    /// fused MXFP8 tile (`hc_inj_norm_winj_mx8_b` -> `hc_down_silu_mx8_out_b` -> `hc_up_mix_mx8_b`) whenever
    /// eligible (`batch >= 64`, MXFP8 FP8 prefill enabled).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn hc_pre_p_ptrs(&self, pool: &mut Pool, out_base: u64, inj_base: u64, resid_ptr: u64,
                                hc: &GpuHc, batch: usize, y_base: u64) {
        let cfg = &self.cfg;
        let h = cfg.hidden_size; let hcn = cfg.hc_count; let rw = cfg.resid_width(); let lr = cfg.hc_lowrank;
        const HC_L2_TILE: usize = 768;
        let (hc_blk, hc_sm) = if h % 8 == 0 { (256u32, 0u32) } else { (1024u32, 4096u32) };
        let use_fused_norm_winj = batch > MAX_VERIFY && h <= 2048 && h % 8 == 0 && hcn == 4;
        if batch > HC_L2_TILE {
            // Phase P2 / P5: L2-resident 768-token tiling (`hn` 12 MB + `bq_hn` 6 MB + weights 4 MB < 24 MB L2):
            //   - Fast path (`hc_pre_fused_mx8_tile`): 3 kernels total, ZERO `fp8_quant_pack_mx8_b` launches,
            //     ZERO `hn` DRAM re-read for quant, ZERO `dd` BF16 round-trip, 96 CTAs = 2.0 waves on 48 SMs!
            let hn = pool.get_bf16(rw * HC_L2_TILE);
            let mut dd_opt: Option<B> = None;
            let mut uu_opt: Option<B> = None;
            let winj_ptr = hc.inject.as_ref().map(d).unwrap_or(0);
            let mut t0 = 0usize;
            while t0 < batch {
                let ns = (batch - t0).min(HC_L2_TILE);
                let r_ptr = resid_ptr + (t0 * rw * 2) as u64;
                let o_ptr = out_base + (t0 * h * 2) as u64;
                let i_ptr = if inj_base != 0 { inj_base + (t0 * hcn * 4) as u64 } else { 0 };
                let y_ptr = if y_base != 0 { y_base + (t0 * h * 2) as u64 } else { 0 };
                if self.hc_pre_fused_mx8_tile(pool, hc, d(&hn), r_ptr, y_ptr, i_ptr, o_ptr, h, hcn, lr, ns) {
                    t0 += ns;
                    continue;
                }
                let dd = dd_opt.get_or_insert_with(|| pool.get_bf16(lr * HC_L2_TILE));
                let did_winj = if use_fused_norm_winj {
                    blaunch!(self, "hc_inj_norm_winj_b", (ns as u32, 1, 1), (256, 1, 1), 0,
                        (d(&hn), r_ptr, y_ptr, i_ptr, d(&hc.norm), winj_ptr, h as i32, hcn as i32, ns as i32, fbits(cfg.rms_eps)));
                    true
                } else {
                    if y_base != 0 {
                        blaunch!(self, "hc_inj_norm_b", ((ns * hcn) as u32,1,1), (hc_blk,1,1), hc_sm,
                            (d(&hn), r_ptr, y_ptr, i_ptr, d(&hc.norm), h as i32, hcn as i32, ns as i32, fbits(cfg.rms_eps)));
                    } else {
                        blaunch!(self, "hc_norm_b", ((ns * hcn) as u32,1,1), (hc_blk,1,1), hc_sm,
                            (d(&hn), r_ptr, d(&hc.norm), h as i32, hcn as i32, ns as i32, fbits(cfg.rms_eps)));
                    }
                    false
                };
                if !self.gemm_fp8_hc_down_silu_prefill(&hc.down, &hn, dd, rw, lr, hcn, ns) {
                    self.gemm_act(&hc.down, &hn, dd, rw, lr, ns);
                    blaunch!(self, "silu_div_b", grid(lr * ns), (256,1,1), 0, (d(dd), hcn as f32, (lr * ns) as i32));
                }
                if !self.gemm_fp8_hc_up_mix_prefill(&hc.up, dd, d(&hn), o_ptr, lr, h, hcn, ns) {
                    let uu = uu_opt.get_or_insert_with(|| pool.get_bf16(rw * HC_L2_TILE));
                    self.gemm_act(&hc.up, dd, uu, lr, rw, ns);
                    if rw % 8 == 0 {
                        blaunch!(self, "hc_mix_b", (ns as u32,1,1), (hc_blk,1,1), hc_sm,
                            (o_ptr, 0u64, d(&hn), d(uu), 0u64, h as i32, hcn as i32, ns as i32));
                    } else {
                        let (ip, wp) = if !did_winj && inj_base != 0 && winj_ptr != 0 {
                            (i_ptr, winj_ptr)
                        } else {
                            (0, 0)
                        };
                        blaunch!(self, "hc_mix_b", (ns as u32,1,1), (1024,1,1), 4096u32,
                            (o_ptr, ip, d(&hn), d(uu), wp, h as i32, hcn as i32, ns as i32));
                    }
                }
                if !did_winj && rw % 8 == 0 && inj_base != 0 && winj_ptr != 0 {
                    blaunch!(self, "hc_winj_b", ((ns * hcn) as u32, 1, 1), (256,1,1), 0,
                        (i_ptr, d(&hn), winj_ptr, rw as i32, hcn as i32, ns as i32));
                }
                t0 += ns;
            }
            pool.release_bf16(hn, rw * HC_L2_TILE);
            if let Some(dd) = dd_opt { pool.release_bf16(dd, lr * HC_L2_TILE); }
            if let Some(uu) = uu_opt { pool.release_bf16(uu, rw * HC_L2_TILE); }
            return;
        }
        let hn = pool.get_bf16(rw * batch);
        if batch >= 64
            && self.hc_pre_fused_mx8_tile(pool, hc, d(&hn), resid_ptr, y_base, inj_base, out_base, h, hcn, lr, batch)
        {
            pool.release_bf16(hn, rw * batch);
            return;
        }
        let winj_ptr = hc.inject.as_ref().map(d).unwrap_or(0);
        let did_winj_small = if use_fused_norm_winj {
            blaunch!(self, "hc_inj_norm_winj_b", (batch as u32, 1, 1), (256, 1, 1), 0,
                (d(&hn), resid_ptr, y_base, inj_base, d(&hc.norm), winj_ptr, h as i32, hcn as i32, batch as i32, fbits(cfg.rms_eps)));
            true
        } else {
            if y_base != 0 {
                assert!(inj_base != 0, "hc_pre_p: pend_post requires inj");
                blaunch!(self, "hc_inj_norm_b", ((batch * hcn) as u32,1,1), (hc_blk,1,1), hc_sm,
                    (d(&hn), resid_ptr, y_base, inj_base, d(&hc.norm), h as i32, hcn as i32, batch as i32, fbits(cfg.rms_eps)));
            } else {
                blaunch!(self, "hc_norm_b", ((batch * hcn) as u32,1,1), (hc_blk,1,1), hc_sm,
                    (d(&hn), resid_ptr, d(&hc.norm), h as i32, hcn as i32, batch as i32, fbits(cfg.rms_eps)));
            }
            false
        };
        if batch <= MAX_VERIFY && h % 16 == 0 && lr % 16 == 0 && rw % 16 == 0
            && !self.is_rotated(&hc.down) && !self.is_rotated(&hc.up)
        {
            if let (
                W::Fp8 { data: dw, row_scale: ds, k32: dk32, .. },
                W::Fp8 { data: uw, row_scale: us, k32: uk32, .. },
            ) = (&hc.down, &hc.up) {
                // SK = 6 on M=256 (16 tiles) -> 96 blocks = exact 2.0 waves on 48 SMs (zero wave tail!).
                let sk = if (rw / if *dk32 { 32 } else { 16 }) >= 6 { 6usize } else { 1usize };
                let dd_part = pool.get(sk * batch * lr);
                let kd_name = if *dk32 { "hc_down_sk_fp8_k32_b" } else { "hc_down_sk_fp8_b" };
                blaunch!(self, kd_name, ((lr / 16) as u32, sk as u32, 1), (256,1,1), 0,
                    (d(&dd_part), *dw.device_ptr() as u64, d(&hn), lr as i32, rw as i32, batch as i32, sk as i32));
                // 8-warp `hc_up_mix_fp8_b`: MMA_SMEM = 2048 floats = 8192 B + dd_sh[batch * lr] bf16.
                let smem = (2048 * 4 + batch * lr * 2) as u32;
                let ku_name = if *uk32 { "hc_up_mix_fp8_k32_b" } else { "hc_up_mix_fp8_b" };
                blaunch!(self, ku_name, ((h / 16) as u32, 1, 1), (256,1,1), smem,
                    (out_base, *uw.device_ptr() as u64, d(us), d(&hn), d(&dd_part), d(ds),
                     h as i32, hcn as i32, lr as i32, batch as i32, sk as i32));
                if inj_base != 0 && winj_ptr != 0 {
                    blaunch!(self, "hc_winj_b", ((batch * hcn) as u32, 1, 1), (256,1,1), 0,
                        (inj_base, d(&hn), winj_ptr, rw as i32, hcn as i32, batch as i32));
                }
                pool.release(dd_part, sk * batch * lr);
                pool.release_bf16(hn, rw * batch);
                return;
            }
        }
        let mut dd = pool.get_bf16(lr * batch);
        if !self.gemm_fp8_hc_down_silu_prefill(&hc.down, &hn, &mut dd, rw, lr, hcn, batch) {
            self.gemm_act(&hc.down, &hn, &mut dd, rw, lr, batch);
            blaunch!(self, "silu_div_b", grid(lr * batch), (256,1,1), 0, (d(&dd), hcn as f32, (lr * batch) as i32));
        }
        if !self.gemm_fp8_hc_up_mix_prefill(&hc.up, &dd, d(&hn), out_base, lr, h, hcn, batch) {
            let mut uu = pool.get_bf16(rw * batch);
            self.gemm_act(&hc.up, &dd, &mut uu, lr, rw, batch);
            if rw % 8 == 0 {
                blaunch!(self, "hc_mix_b", (batch as u32,1,1), (hc_blk,1,1), hc_sm,
                    (out_base, 0u64, d(&hn), d(&uu), 0u64, h as i32, hcn as i32, batch as i32));
            } else {
                let (inj_ptr, wp): (u64, u64) = if !did_winj_small && inj_base != 0 && winj_ptr != 0 {
                    (inj_base, winj_ptr)
                } else {
                    (0, 0)
                };
                blaunch!(self, "hc_mix_b", (batch as u32,1,1), (1024,1,1), 4096u32,
                    (out_base, inj_ptr, d(&hn), d(&uu), wp, h as i32, hcn as i32, batch as i32));
            }
            pool.release_bf16(uu, rw * batch);
        }
        if !did_winj_small && rw % 8 == 0 && inj_base != 0 && winj_ptr != 0 {
            blaunch!(self, "hc_winj_b", ((batch * hcn) as u32, 1, 1), (256,1,1), 0,
                (inj_base, d(&hn), winj_ptr, rw as i32, hcn as i32, batch as i32));
        }
        pool.release_bf16(hn, rw * batch);
        pool.release_bf16(dd, lr * batch);
    }

    /// Hyper-connection POST: resid[s] += inj[s] * out, for every stream s.
    pub(crate) fn hc_post(&self, resid_ptr: u64, out: &B, inj: &S, batch: usize) {
        self.hc_post_ptrs(resid_ptr, d(out), d(inj), batch);
    }

    /// Raw-pointer variant of `hc_post`.
    pub(crate) fn hc_post_ptrs(&self, resid_ptr: u64, out_ptr: u64, inj_ptr: u64, batch: usize) {
        let cfg = &self.cfg;
        let h = cfg.hidden_size; let hcn = cfg.hc_count; let rw = cfg.resid_width();
        blaunch!(self, "hc_inject_b", grid(rw * batch), (256,1,1), 0,
            (resid_ptr, out_ptr, inj_ptr, h as i32, hcn as i32, batch as i32));
    }

    /// Embedding gather into the RESIDUAL layout: [h, batch] on the classic families, the hc-stream
    /// stack [rw, batch] (the embedding replicated per stream) on qwen4_exp.
    pub(crate) fn embed_gather_resid(&self, pool: &mut Pool, out_ptr: u64, toks_ptr: u64, batch: usize) {
        let cfg = &self.cfg;
        let h = cfg.hidden_size;
        if !cfg.is_q4() { self.embed_gather(out_ptr, toks_ptr, h, batch); return; }
        let tmp = pool.get_bf16(h * batch);
        self.embed_gather(d(&tmp), toks_ptr, h, batch);
        let hcn = cfg.hc_count;
        blaunch!(self, "hc_expand_b", grid(h * hcn * batch), (256,1,1), 0,
            (out_ptr, d(&tmp), h as i32, hcn as i32, batch as i32));
        pool.release_bf16(tmp, h * batch);
    }

    /// `embed_batch` in the residual layout (see `embed_gather_resid`).
    pub fn embed_batch_resid(&self, tokens: &[u32]) -> B { self.embed_batch_resid_vision(tokens, None, 0) }

    /// `embed_batch_resid` with the V3 image-embed splice applied to the token embeddings BEFORE
    /// the hyper-connection expansion (the residual is `[hc*h, n]`; the spans are h-wide rows of
    /// the embedding, exactly what `splice_vision` overwrites on the other families).
    pub fn embed_batch_resid_vision(&self, tokens: &[u32], vision: Option<(&B, &[crate::vision_encoder::ImageSpan])>, pos_start: usize) -> B {
        if !self.cfg.is_q4() {
            let r = self.embed_batch(tokens);
            if let Some((ve, spans)) = vision { self.splice_vision(ve, spans, &r, pos_start, tokens.len()); }
            return r;
        }
        let h = self.cfg.hidden_size; let rw = self.cfg.resid_width();
        let b = tokens.len();
        let toks_i32: Vec<i32> = tokens.iter().map(|&t| t as i32).collect();
        let toks_dev = self.dev.htod_sync_copy(&toks_i32).expect("htod tokens");
        let tmp = self.dev.alloc_zeros::<half::bf16>(h * b).unwrap();
        self.embed_gather(d(&tmp), *toks_dev.device_ptr() as u64, h, b);
        if let Some((ve, spans)) = vision { self.splice_vision(ve, spans, &tmp, pos_start, b); }
        let hidden = self.dev.alloc_zeros::<half::bf16>(rw * b).unwrap();
        blaunch!(self, "hc_expand_b", grid(rw * b), (256,1,1), 0,
            (d(&hidden), d(&tmp), h as i32, self.cfg.hc_count as i32, b as i32));
        self.sync_stream();   // tmp/toks_dev (non-pool) drop at return
        hidden
    }

    /// The PLE layer forward: resid[rw, n] += PLE(resid, tokens). `decode`: n independent lanes,
    /// each on its own slot (`slot_ids_ptr`), in-place state update. Otherwise the n columns are a
    /// chain (`parent_ptr == 0`) or a verify tree (`parent_ptr` = the packed DFS parents) over one
    /// slot (`slot0`, or per-column `slot_ids_ptr` for a forest); the committed state of the
    /// source slot is read, the last column's state is committed to it (through the scratch
    /// slot), and `ckpt_slot` writes one checkpoint per column at ckpt+t (the GDN contract).
    pub(crate) fn ple_forward(&self, pool: &mut Pool, resid_ptr: u64, ple: &GpuPle, state: &BatchGpuState,
                              tokens_ptr: u64, slot_ids_ptr: u64, slot0: usize, parent_ptr: u64, chain: bool,
                              n: usize, ckpt_slot: Option<usize>, decode: bool, fr_pos_start: Option<usize>) {
        self.ple_forward_snaps(pool, resid_ptr, ple, state, tokens_ptr, slot_ids_ptr, slot0, parent_ptr,
                               chain, n, ckpt_slot, decode, fr_pos_start, &[]);
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ple_forward_snaps(&self, pool: &mut Pool, resid_ptr: u64, ple: &GpuPle, state: &BatchGpuState,
                              tokens_ptr: u64, slot_ids_ptr: u64, slot0: usize, parent_ptr: u64, chain: bool,
                              n: usize, ckpt_slot: Option<usize>, decode: bool, fr_pos_start: Option<usize>,
                              in_chunk_snaps: &[(usize, usize)]) {
        self.ple_forward_snaps_ex(pool, resid_ptr, ple, state, tokens_ptr, slot_ids_ptr, slot0, parent_ptr,
                                  chain, n, ckpt_slot, decode, fr_pos_start, in_chunk_snaps, &[]);
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ple_forward_snaps_ex(&self, pool: &mut Pool, resid_ptr: u64, ple: &GpuPle, state: &BatchGpuState,
                              tokens_ptr: u64, slot_ids_ptr: u64, slot0: usize, parent_ptr: u64, chain: bool,
                              n: usize, ckpt_slot: Option<usize>, decode: bool, fr_pos_start: Option<usize>,
                              in_chunk_snaps: &[(usize, usize)],
                              packed_commits: &[(usize, usize)]) {
        assert!(tokens_ptr != 0, "qwen4_exp PLE needs the column token ids on device");
        assert!(n <= ple.stage_rows, "PLE staging holds {} tokens, forward has {n}", ple.stage_rows);
        let cfg = &self.cfg;
        let h = cfg.hidden_size; let hcn = cfg.hc_count; let rw = cfg.resid_width();
        let heads = ple.hash.ngram_heads(); let ng = ple.hash.ngram_size; let hpn = ple.hash.heads_per_ngram;
        // S-B15 tripwire: the PLE conv is FULL-width — a sharded (rw/2) weight here means a
        // load-time shard rule leaked onto a PLE tensor again; fail loudly, never run garbage.
        assert_eq!(ple.conv1d.len(), rw * cfg.ple_conv_kernel,
                   "ple.conv1d is {len} f32, expected rw*ck = {rw}*{ck} — a TP shard rule leaked onto a PLE tensor",
                   len = ple.conv1d.len(), ck = cfg.ple_conv_kernel);
        let pdim = cfg.ple_embed_dim;
        let l = cfg.ple_conv_state_len(); let kk = cfg.ple_conv_kernel; let dil = ng;
        let cs = state.ple_conv_state.as_ref().expect("PLE state");
        let ring = state.ple_ring.as_ref().unwrap();
        let ring_ptr = *ring.device_ptr() as u64;
        let chain_i = if chain { 1i32 } else { 0i32 };
        // B15 diagnostic (--ple-trace=<dir>): dump PLE intermediates per call — localize the
        // TP=2 layer-1 nondeterminism. DIAGNOSTIC ONLY; off in production.
        let ple_trace = crate::opts::var(crate::opt!("ple-trace")).ok();
        static PLE_TN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let tn = if ple_trace.is_some() { PLE_TN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) } else { 0 };
        if let Some(dir) = &ple_trace {
            self.sync_stream();
            let mut h = vec![0u8; rw * n * 2];
            unsafe { cudarc::driver::result::memcpy_dtoh_sync(&mut h, resid_ptr).expect("ple trace resid"); }
            let _ = std::fs::write(format!("{dir}/tn{tn:02}_rank{}_resid_in.bin", self.tp_rank), &h);
            let nr_ring = (state.state_slots + 1) * (ng as usize - 1);
            let mut hr = vec![0i32; nr_ring];
            unsafe { cudarc::driver::result::memcpy_dtoh_sync(&mut hr, ring_ptr).expect("ple trace ring"); }
            let _ = std::fs::write(format!("{dir}/tn{tn:02}_rank{}_ring.bin", self.tp_rank), bytemuck::cast_slice(&hr));
            let mut hc = vec![0f32; cs.len()];
            unsafe { cudarc::driver::result::memcpy_dtoh_sync(&mut hc, *cs.device_ptr()).expect("ple trace cs"); }
            let _ = std::fs::write(format!("{dir}/tn{tn:02}_rank{}_cs.bin", self.tp_rank), bytemuck::cast_slice(&hc));
        }
        // B15: capture the hash INPUTS (token ids from state + the t=0 ring tokens ple_hash_b reads)
        if let Some(dir) = &ple_trace {
            let mut toks = vec![0i32; n];
            unsafe { cudarc::driver::result::memcpy_dtoh_sync(&mut toks, tokens_ptr).expect("ple trace tokens"); }
            let _ = std::fs::write(format!("{dir}/tn{tn:02}_rank{}_tokens.bin", self.tp_rank), bytemuck::cast_slice(&toks));
            self.sync_stream();
            let ri = ng as usize - 1;
            let mut ring0 = vec![0i32; ri];
            unsafe { cudarc::driver::result::memcpy_dtoh_sync(&mut ring0, ring_ptr + (slot0 as u64) * (ri as u64) * 4).expect("ple trace ring0"); }
            let _ = std::fs::write(format!("{dir}/tn{tn:02}_rank{}_ring0.bin", self.tp_rank), bytemuck::cast_slice(&ring0));
        }
        // 1. row ids
        let hgeom = (ng as i32) | ((hpn as i32) << 8) | ((heads as i32) << 16) | (chain_i << 24);
        blaunch!(self, "ple_hash_b", grid(n), (256,1,1), 0,
            (d(&ple.ids), tokens_ptr, ring_ptr, slot_ids_ptr, slot0 as i32, parent_ptr,
             *ple.hash_tab.device_ptr() as u64, hgeom, ple.hash.eos, n as i32));
        let nrec = n * heads;
        if let Some(dir) = &ple_trace {
            self.sync_stream();
            let mut hi = vec![0i64; nrec];
            unsafe { cudarc::driver::result::memcpy_dtoh_sync(&mut hi, *ple.ids.device_ptr()).expect("ple trace ids"); }
            let _ = std::fs::write(format!("{dir}/tn{tn:02}_rank{}_ids.bin", self.tp_rank), bytemuck::cast_slice(&hi));
        }
        // 2 & 3. records -> emb [pdim, n]
        let emb = pool.get_bf16(pdim * n);
        let nblk = ple.dim / 16;
        let rec_u32 = ple.rec_bytes / 4;
        match &ple.table {
            PleTable::Device(t) => {
                blaunch!(self, "ple_gather_rows_b", grid(nrec * rec_u32), (256,1,1), 0,
                    (d(&ple.stage), d(t), d(&ple.ids), nrec as i32, rec_u32 as i32));
                blaunch!(self, "ple_dequant_rows_b", grid(nrec * nblk), (256,1,1), 0,
                    (d(&emb), d(&ple.stage), d(&ple.ids), d(&ple.gs),
                     ple.rows_per_shard as i32, heads as i32, n as i32, ple.dim as i32, ple.rec_bytes as i32));
            }
            PleTable::Ssd(ssd) => {
                self.sync_stream();
                let mut ids = vec![0i64; nrec];
                unsafe { cudarc::driver::result::memcpy_dtoh_sync(&mut ids, *ple.ids.device_ptr()).expect("ple ids dtoh"); }
                let mut host = vec![0u8; nrec * ple.rec_bytes];
                ssd.gather(&ids, &mut host).expect("PLE SSD gather");
                unsafe { cudarc::driver::result::memcpy_htod_sync(*ple.stage.device_ptr(), &host).expect("ple stage htod"); }
                blaunch!(self, "ple_dequant_rows_b", grid(nrec * nblk), (256,1,1), 0,
                    (d(&emb), d(&ple.stage), d(&ple.ids), d(&ple.gs),
                     ple.rows_per_shard as i32, heads as i32, n as i32, ple.dim as i32, ple.rec_bytes as i32));
            }
            PleTable::Bf16Device(t) => {
                // Direct coalesced BF16 gather into emb: r = col*heads + head matches emb[col*(heads*dim) + head*dim].
                let bf16_u32 = ple.dim / 2;
                blaunch!(self, "ple_gather_rows_b", grid(nrec * bf16_u32), (256,1,1), 0,
                    (d(&emb), d(t), d(&ple.ids), nrec as i32, bf16_u32 as i32));
            }
            PleTable::Bf12Device { buf, esc_off, esc_kv, e_base, bucket_rows } => {
                // Exact 0-ULP lossless bf12 gather (192 B/row vs 256 B/row raw BF16, full CUDA graphs).
                let half_d = ple.dim / 2;
                blaunch!(self, "ple_gather_bf12_b", grid(nrec * half_d), (256,1,1), 0,
                    (d(&emb), d(buf), *esc_off.device_ptr() as u64, *esc_kv.device_ptr() as u64,
                     d(&ple.ids), *e_base, nrec as i32, ple.dim as i32, *bucket_rows as i32));
            }
            PleTable::Bf16Ssd(ssd) => {
                self.sync_stream();
                let mut ids = vec![0i64; nrec];
                unsafe { cudarc::driver::result::memcpy_dtoh_sync(&mut ids, *ple.ids.device_ptr()).expect("ple bf16 ids dtoh"); }
                let mut host = vec![0u8; nrec * ple.rec_bytes];
                ssd.gather(&ids, &mut host).expect("PLE BF16 SSD gather");
                unsafe { cudarc::driver::result::memcpy_htod_sync(*emb.device_ptr(), &host).expect("ple bf16 emb htod"); }
            }
            PleTable::Fp8Device { data, scale } => {
                blaunch!(self, "ple_gather_fp8_b", grid(nrec * ple.dim), (256,1,1), 0,
                    (d(&emb), d(data), d(&ple.ids), fbits(*scale), nrec as i32, ple.dim as i32));
            }
            PleTable::Fp8Ssd { ssd, scale } => {
                self.sync_stream();
                let mut ids = vec![0i64; nrec];
                unsafe { cudarc::driver::result::memcpy_dtoh_sync(&mut ids, *ple.ids.device_ptr()).expect("ple fp8 ids dtoh"); }
                let mut host = vec![0u8; nrec * ple.rec_bytes];
                ssd.gather(&ids, &mut host).expect("PLE FP8 SSD gather");
                let s = *scale;
                let bf: Vec<half::bf16> = host.iter().map(|&b| half::bf16::from_f32(crate::quant::e4m3_to_f32(b) * s)).collect();
                unsafe { cudarc::driver::result::memcpy_htod_sync(*emb.device_ptr(), &bf).expect("ple fp8 emb htod"); }
            }
        }
        if let Some(dir) = &ple_trace {
            self.sync_stream();
            let mut he = vec![0u8; pdim * n * 2];
            unsafe { cudarc::driver::result::memcpy_dtoh_sync(&mut he, *emb.device_ptr()).expect("ple trace emb"); }
            let _ = std::fs::write(format!("{dir}/tn{tn:02}_rank{}_emb.bin", self.tp_rank), &he);
        }
        // 4. key / value projections, grouped norms, gate
        let mut key = pool.get_bf16(rw * n);
        self.gemm_act(&ple.key_proj, &emb, &mut key, pdim, rw, n);
        let (ple_blk, ple_sm) = if h % 8 == 0 { (256u32, 0u32) } else { (1024u32, 4096u32) };
        let kn = pool.get_bf16(rw * n);
        blaunch!(self, "hc_norm_b", ((n * hcn) as u32,1,1), (ple_blk,1,1), ple_sm,
            (d(&kn), d(&key), d(&ple.norm_key), h as i32, hcn as i32, n as i32, fbits(cfg.rms_eps)));
        let mut val = pool.get_bf16(h * n);
        self.gemm_act(&ple.value_proj, &emb, &mut val, pdim, h, n);
        let qn = pool.get_bf16(rw * n);
        blaunch!(self, "hc_norm_b", ((n * hcn) as u32,1,1), (ple_blk,1,1), ple_sm,
            (d(&qn), resid_ptr, d(&ple.norm_query), h as i32, hcn as i32, n as i32, fbits(cfg.rms_eps)));
        let gv = pool.get_bf16(rw * n);
        blaunch!(self, "ple_gate_b", ((n * hcn) as u32,1,1), (1024,1,1), 4096u32,
            (d(&gv), d(&kn), d(&qn), d(&val), h as i32, hcn as i32, n as i32));
        let gvn = pool.get_bf16(rw * n);
        blaunch!(self, "hc_norm_b", ((n * hcn) as u32,1,1), (ple_blk,1,1), ple_sm,
            (d(&gvn), d(&gv), d(&ple.norm_conv), h as i32, hcn as i32, n as i32, fbits(cfg.rms_eps)));
        if let Some(pos_start) = fr_pos_start {
            if !decode {
                self.frontier_record_ple(state, slot0, pos_start, n, d(&gvn));
            }
        }
        // 5. dilated conv + add into the residual; state / ring commits
        if let Some(dir) = &ple_trace {
            self.sync_stream();
            let mut hv = vec![0u8; h * n * 2];
            unsafe { cudarc::driver::result::memcpy_dtoh_sync(&mut hv, *val.device_ptr()).expect("ple trace val"); }
            let _ = std::fs::write(format!("{dir}/tn{tn:02}_rank{}_val.bin", self.tp_rank), &hv);
            let mut hw = vec![0f32; ple.conv1d.len()];
            unsafe { cudarc::driver::result::memcpy_dtoh_sync(&mut hw, *ple.conv1d.device_ptr()).expect("ple trace conv1d"); }
            let _ = std::fs::write(format!("{dir}/tn{tn:02}_rank{}_conv1d.bin", self.tp_rank), bytemuck::cast_slice(&hw));
        }
        if decode {
            blaunch!(self, "ple_dconv_decode_b", grid(rw * n), (256,1,1), 0,
                (resid_ptr, d(&gv), d(&gvn), d(cs), d(&ple.conv1d), slot_ids_ptr, rw as i32, l as i32, kk as i32, dil as i32, n as i32));
            blaunch!(self, "ple_ring_commit_b", (n as u32,1,1), (32,1,1), 0,
                (ring_ptr, 0i32, ring_ptr, tokens_ptr, slot_ids_ptr, slot0 as i32, parent_ptr, chain_i, ng as i32, n as i32, -2i32));
        } else {
            let cgeom = (l as i32) | ((kk as i32) << 8) | ((dil as i32) << 16) | (chain_i << 24);
            blaunch!(self, "ple_dconv_prefill_b", grid(rw * n), (256,1,1), 0,
                (resid_ptr, d(&gv), d(&gvn), d(cs), slot_ids_ptr, slot0 as i32, parent_ptr,
                 d(&ple.conv1d), rw as i32, cgeom, n as i32));
            let gx = ((rw * l).div_ceil(256)) as u32;
            if let Some(ck) = ckpt_slot {
                blaunch!(self, "ple_dconv_state_b", (gx, n as u32, 1), (256,1,1), 0,
                    (d(cs), ck as i32, d(cs), slot_ids_ptr, slot0 as i32, parent_ptr, chain_i, d(&gvn), rw as i32, l as i32, n as i32, -1i32));
                blaunch!(self, "ple_ring_commit_b", (n as u32,1,1), (32,1,1), 0,
                    (ring_ptr, ck as i32, ring_ptr, tokens_ptr, slot_ids_ptr, slot0 as i32, parent_ptr, chain_i, ng as i32, n as i32, -1i32));
            }
            // Phase P3: in-chunk multi-scale ring checkpoints (captured before `slot0` is mutated).
            for &(rel_len, dst_slot) in in_chunk_snaps {
                debug_assert!(rel_len > 0 && rel_len < n && dst_slot != slot0);
                let col_i = (rel_len - 1) as i32;
                blaunch!(self, "ple_dconv_state_b", (gx, 1, 1), (256,1,1), 0,
                    (d(cs), dst_slot as i32, d(cs), slot_ids_ptr, slot0 as i32, parent_ptr, chain_i, d(&gvn), rw as i32, l as i32, n as i32, col_i));
                blaunch!(self, "ple_ring_commit_b", (1u32,1,1), (32,1,1), 0,
                    (ring_ptr, dst_slot as i32, ring_ptr, tokens_ptr, slot_ids_ptr, slot0 as i32, parent_ptr, chain_i, ng as i32, n as i32, col_i));
            }
            // Main-slot commit: either per-segment packed multi-prompt commits or single-slot commit.
            let scratch = state.ple_scratch_slot;
            if !packed_commits.is_empty() {
                for &(last_col, dst_slot) in packed_commits {
                    blaunch!(self, "ple_dconv_state_b", (gx, 1, 1), (256,1,1), 0,
                        (d(cs), scratch as i32, d(cs), slot_ids_ptr, dst_slot as i32, parent_ptr, chain_i, d(&gvn), rw as i32, l as i32, n as i32, last_col as i32));
                    blaunch!(self, "ple_ring_commit_b", (1u32,1,1), (32,1,1), 0,
                        (ring_ptr, scratch as i32, ring_ptr, tokens_ptr, slot_ids_ptr, dst_slot as i32, parent_ptr, chain_i, ng as i32, n as i32, last_col as i32));
                    self.ple_copy_slot_idx(state, scratch, dst_slot, 0, 0);
                }
            } else {
                blaunch!(self, "ple_dconv_state_b", (gx, 1, 1), (256,1,1), 0,
                    (d(cs), scratch as i32, d(cs), slot_ids_ptr, slot0 as i32, parent_ptr, chain_i, d(&gvn), rw as i32, l as i32, n as i32, (n - 1) as i32));
                blaunch!(self, "ple_ring_commit_b", (1u32,1,1), (32,1,1), 0,
                    (ring_ptr, scratch as i32, ring_ptr, tokens_ptr, slot_ids_ptr, slot0 as i32, parent_ptr, chain_i, ng as i32, n as i32, (n - 1) as i32));
                // Destination = the last column's lane slot, read ON DEVICE (slot_ids[n-1]) so the
                // commit stays capture-legal (no dtoh); uniform slot0 when there is no slot array.
                self.ple_copy_slot_idx(state, scratch, slot0, slot_ids_ptr, n - 1);
            }
        }
        if let Some(dir) = &ple_trace {
            self.sync_stream();
            let mut hg = vec![0u8; rw * n * 2];
            unsafe { cudarc::driver::result::memcpy_dtoh_sync(&mut hg, *gvn.device_ptr()).expect("ple trace gvn"); }
            let _ = std::fs::write(format!("{dir}/tn{tn:02}_rank{}_gvn.bin", self.tp_rank), &hg);
            let mut hr2 = vec![0u8; rw * n * 2];
            unsafe { cudarc::driver::result::memcpy_dtoh_sync(&mut hr2, resid_ptr).expect("ple trace resid_out"); }
            let _ = std::fs::write(format!("{dir}/tn{tn:02}_rank{}_resid_out.bin", self.tp_rank), &hr2);
        }
        pool.release_bf16(emb, pdim * n);
        pool.release_bf16(key, rw * n); pool.release_bf16(kn, rw * n);
        pool.release_bf16(val, h * n); pool.release_bf16(qn, rw * n);
        pool.release_bf16(gv, rw * n); pool.release_bf16(gvn, rw * n);
    }
}

impl GpuModel {
    /// Width of the backbone / MTP hidden columns the scheduler moves around (`hout`, `vout`,
    /// `mtp_h_prev`): the hc-stream stack on qwen4_exp, the hidden size elsewhere.
    pub fn mtp_hidden_width(&self) -> usize { self.cfg.resid_width() }

    /// Copy one column of pitch `w` (bf16 elems) out of a column-major buffer.
    pub fn copy_col_w(&self, dst_ptr: u64, src: &B, col: usize, w: usize) {
        let stream = self.stream.stream;
        unsafe {
            let src_ptr = *src.device_ptr() as u64 + (col as u64) * (w as u64) * 2;
            cudarc::driver::result::memcpy_dtod_async(dst_ptr, src_ptr, w * 2, stream).unwrap();
        }
    }

    /// qwen4_exp: the MTP head's mixer (streams → hidden) before the LM head. None on the other
    /// families (their MTP output already IS the head input).
    pub(crate) fn mtp_mix_for_head(&self, pool: &mut Pool, streams: &B, batch: usize) -> Option<B> {
        let q = self.mtp.as_ref()?.q4.as_ref()?;
        let out = pool.get_bf16(self.cfg.hidden_size * batch);
        self.hc_pre(pool, &out, None, d(streams), &q.mixer, batch);
        Some(out)
    }

    /// qwen4_exp MTP head forward (Qwen4ExpForCausalLMMTP, sglang qwen4_exp_mtp.py):
    ///   streams = fc_hidden(rmsnorm_full(hidden_streams)) + fc_embedding(rmsnorm(embed(tok)))  [per stream]
    ///   one hyper-connected decoder layer (attention with the head's own KV, MoE)
    /// Returns the OUTPUT STREAMS [rw, batch] — the next draft step's input; `mtp_mix_for_head`
    /// turns them into the LM-head input.
    pub(super) fn mtp_forward_q4(&self, pool: &mut Pool, hidden: &B, token_ptr: u64,
                      pos_dev: &cudarc::driver::CudaSlice<i32>,
                      mtp_kc_ptr: u64, mtp_vc_ptr: u64, max_pc: usize,
                      cos: &S, sin: &S, kv_stride: usize, batch: usize,
                      prefill_pos_start: Option<usize>) -> B {
        let slot_ids_ptr = *self.mtp_sids.device_ptr() as u64;
        let cfg = &self.cfg;
        let h = cfg.hidden_size; let hcn = cfg.hc_count; let rw = cfg.resid_width();
        let mtp = self.mtp.as_ref().unwrap();
        let q = mtp.q4.as_ref().unwrap();
        // 1. hidden streams: full-width RMSNorm (1+w over all hc*h), then fc_hidden per stream — the
        //    [rw, batch] column-major buffer IS a [h, hc*batch] matrix.
        let norm_h = pool.get_bf16(rw * batch);
        blaunch!(self, "rmsnorm_b", (batch as u32,1,1), (1024,1,1), 4096u32,
            (d(&norm_h), d(hidden), d(&mtp.pre_fc_norm_hidden), rw as i32, batch as i32, fbits(cfg.rms_eps)));
        let mut streams = pool.get_bf16(rw * batch);
        self.gemm_act(&q.fc_hidden, &norm_h, &mut streams, h, h, hcn * batch);
        pool.release_bf16(norm_h, rw * batch);
        // 2. embedding term, broadcast into every stream
        let norm_e = pool.get_bf16(h * batch);
        self.embed_gather(*norm_e.device_ptr() as u64, token_ptr, h, batch);
        blaunch!(self, "rmsnorm_b", (batch as u32,1,1), (1024,1,1), 4096u32,
            (d(&norm_e), d(&norm_e), d(&mtp.pre_fc_norm_embedding), h as i32, batch as i32, fbits(cfg.rms_eps)));
        let mut fce = pool.get_bf16(h * batch);
        self.gemm_act(&q.fc_embedding, &norm_e, &mut fce, h, h, batch);
        blaunch!(self, "hc_add_bcast_b", grid(rw * batch), (256,1,1), 0,
            (d(&streams), d(&fce), h as i32, hcn as i32, batch as i32));
        pool.release_bf16(norm_e, h * batch);
        pool.release_bf16(fce, h * batch);
        // 3. the hyper-connected decoder layer
        let inj = pool.get(hcn * batch);
        let normed = pool.get_bf16(h * batch);
        self.hc_pre(pool, &normed, Some(&inj), d(&streams), &q.hc.0, batch);
        let qsa = self.qsa_in_mtp(&mtp.fa, mtp_kc_ptr, kv_stride, *pos_dev.device_ptr() as u64);
        let ReduceOut::Full(mixer) = self.full_attn_batch(pool, &normed, &mtp.fa, pos_dev, max_pc, kv_stride,
                                         mtp_kc_ptr, mtp_vc_ptr, cos, sin, slot_ids_ptr, batch,
                                         prefill_pos_start, mtp.attn_sharded, KVCacheMode::Bf16, false, qsa) else {
            unreachable!("qwen4_exp MTP: fused TP reduce is not supported")
        };
        self.hc_pre_p(pool, &normed, Some(&inj), d(&streams), &q.hc.1, batch, Some(&mixer));
        pool.release_bf16(mixer, h * batch);
        let ReduceOut::Full(mlp_out) = self.ffn_batch(pool, &normed, &mtp.mlp, batch, mtp.mlp_sharded, false) else {
            unreachable!("qwen4_exp MTP: fused TP reduce is not supported")
        };
        self.hc_post(d(&streams), &mlp_out, &inj, batch);
        pool.release_bf16(mlp_out, h * batch);
        pool.release_bf16(normed, h * batch);
        pool.release(inj, hcn * batch);
        streams
    }
}
