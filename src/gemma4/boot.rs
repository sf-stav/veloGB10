//! `gemma4::boot` — Startup `configuration:` block rows for Gemma 4 (mirroring `dsv41::boot`),
//! so every Gemma 4 launch prints its full architecture, EXL3 bit-width histogram, Vision status,
//! Velo-Fabric TP split, and DFlash / DFlash2 drafter summary right at boot.

use crate::gemma4::config::Gemma4Config;
use crate::gemma4::pack::{bits_label, Gemma4Pack};
use crate::gemma4::spec::DFlashConfig;
use crate::gemma4::tp::shard::{Rank, SUPPORTED_WORLDS};
use std::path::Path;

pub fn config_rows(dir: &Path, tp_world: Option<usize>) -> Option<Vec<(String, String)>> {
    if !Gemma4Config::is_gemma4_dir(dir) {
        return None;
    }
    let mut rows = Vec::new();
    let cfg = match Gemma4Config::load(dir) {
        Ok(c) => c,
        Err(e) => {
            rows.push(("gemma4 config".into(), format!("UNREADABLE: {e:#}")));
            return Some(rows);
        }
    };
    rows.push(("gemma4 model".into(), cfg.summary()));
    if let Ok(pack) = Gemma4Pack::open(dir) {
        if let Ok(c) = pack.census() {
            let mut text_parts = Vec::new();
            if !c.text_exl3_bits.is_empty() {
                let bits_s: Vec<String> = c
                    .text_exl3_bits
                    .iter()
                    .map(|(&b, &n)| format!("{}:{n}", bits_label(b)))
                    .collect();
                text_parts.push(format!("EXL3 [{}]", bits_s.join(" ")));
            }
            if c.text_nvfp4 > 0 {
                text_parts.push(format!("NVFP4:{}", c.text_nvfp4));
            }
            if c.text_plain > 0 {
                text_parts.push(format!("BF16:{}", c.text_plain));
            }
            let head_s = if let Some(b) = c.head_bits {
                bits_label(b)
            } else if c.head_nvfp4 {
                "nvfp4".into()
            } else {
                "bf16".into()
            };
            let vis_s = if c.has_vision {
                if !c.vision_exl3_bits.is_empty() {
                    let vb: Vec<String> = c.vision_exl3_bits.iter().map(|(&b, &n)| format!("{}:{n}", bits_label(b))).collect();
                    format!(", vision [{}]", vb.join(" "))
                } else {
                    format!(", vision BF16:{}", c.vision_plain)
                }
            } else {
                String::new()
            };
            rows.push((
                "weight formats".into(),
                format!(
                    "{:.2} GiB ({} tensors); text {}, lm_head {head_s}{vis_s}",
                    c.total_bytes as f64 / (1u64 << 30) as f64,
                    c.total_tensors,
                    text_parts.join(" + "),
                ),
            ));
        }
    }
    if let Some(vc) = &cfg.vision {
        rows.push((
            "vision".into(),
            format!(
                "ViT {}L H={} {}H HD={} patch={} pool={}×{} (rank 0, default {} soft tokens/image)",
                vc.num_hidden_layers, vc.hidden_size, vc.num_attention_heads, vc.head_dim,
                vc.patch_size, vc.pooling_kernel_size, vc.pooling_kernel_size, vc.default_output_length,
            ),
        ));
    }
    if let Some(w) = tp_world.filter(|&w| w >= 2 && SUPPORTED_WORLDS.contains(&w)) {
        if let Ok(r0) = Rank::new(0, w, &cfg.text) {
            rows.push((
                "gemma4 split".into(),
                format!("TP={w} Velo-Fabric (per-rank shard shipping): {}", r0.describe()),
            ));
        }
    }
    Some(rows)
}

pub fn speculation_row(dir: &Path, mtp: Option<&str>, draft_dir: Option<&str>) -> Option<String> {
    if !Gemma4Config::is_gemma4_dir(dir) {
        return None;
    }
    let copy_s = match crate::opts::var(crate::opt!("copy-span")).as_deref() {
        Ok("0") => "copy-span off",
        _ => {
            if crate::opts::on(crate::opt!("copy-span-prefill")) {
                "copy-span ON + prefill stretch (Tier 1+2)"
            } else {
                "copy-span ON (Tier 1; pass --copy-span-prefill on for Tier 2)"
            }
        }
    };
    if matches!(mtp, Some("off" | "0" | "false" | "none")) {
        return Some(format!("DFlash off (--mtp off); {copy_s}"));
    }
    if let Some(dd) = draft_dir.filter(|s| !s.is_empty() && *s != "unset") {
        let p = Path::new(dd);
        return Some(match DFlashConfig::load(p) {
            Ok(dc) => format!("{} (from {dd}); {copy_s}", dc.describe()),
            Err(e) => format!("--draft-dir {dd} UNREADABLE ({e:#}); {copy_s}"),
        });
    }
    Some(format!("{copy_s} (pass --draft-dir <DFlash/DFlash2 dir> to add neural drafting)"))
}
