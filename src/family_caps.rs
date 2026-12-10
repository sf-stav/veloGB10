//! Machine-checked Cross-Family Capability Matrix & Anti-Drift Governance Registry.
//!
//! Keeps separate per-family hot-path engines (zero GPU abstraction penalty) while mechanically
//! preventing cross-cutting features, safety guards, and optimizations from getting silently
//! confined to a single model family:
//!
//! 1. **New-Module Registration Gate:** Every top-level shared capability module in `src/` must
//!    either have a row in [`CAPABILITIES`] or be listed in `INFRA_MODULES` (plumbing / model
//!    trees / legacy modules).
//! 2. **Anti-Lie Anchor Verification:** Every cell marked [`Support::Wired`] names one or more
//!    source anchor tokens verified to appear in non-test code under that family's tree. Multi-anchor
//!    entries (e.g. `["cpu_affinity::resolve", "pin_worker"]`) catch silent no-op half-wiring.
//! 3. **Ratcheted Gap Ceiling:** `MAX_PLANNED` caps total [`Support::Planned`] cells so new
//!    single-family shortcuts cannot silently accumulate; closing parity gaps shrinks the ratchet.
//!
//! Run `cargo test --lib family_caps::` to verify all invariants, or
//! `cargo test --lib family_caps::tests::print_parity_report -- --ignored --nocapture` to view
//! the full matrix and open backlog.

/// The 8 active production serving model families.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Family {
    Exl3Fp4l,
    Naive,
    Dsv41,
    Gemma4,
    Ling32,
    Inkling2,
    Flint,
    Kimi31,
}

impl Family {
    pub const ALL: [Family; 8] = [
        Family::Exl3Fp4l,
        Family::Naive,
        Family::Dsv41,
        Family::Gemma4,
        Family::Ling32,
        Family::Inkling2,
        Family::Flint,
        Family::Kimi31,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            Family::Exl3Fp4l => "exl3/fp4l",
            Family::Naive => "naive",
            Family::Dsv41 => "dsv41",
            Family::Gemma4 => "gemma4",
            Family::Ling32 => "ling32",
            Family::Inkling2 => "inkling2",
            Family::Flint => "flint",
            Family::Kimi31 => "kimi31",
        }
    }

    /// Source roots scanned when verifying [`Support::Wired`] anchors for this family.
    pub const fn source_roots(self) -> &'static [&'static str] {
        match self {
            Family::Exl3Fp4l => &[
                "src/exl3_serve",
                "src/exl3_forward",
                "src/fp4l",
                "src/exl3.rs",
                "src/batch",
                "src/gpu",
                "src/server",
            ],
            Family::Naive => &["src/naive"],
            Family::Dsv41 => &["src/dsv41"],
            Family::Gemma4 => &["src/gemma4"],
            Family::Ling32 => &["src/ling32"],
            Family::Inkling2 => &["src/inkling2"],
            Family::Flint => &["src/flint"],
            Family::Kimi31 => &["src/kimi31"],
        }
    }
}

/// Support state of one cross-family capability in one model family.
#[derive(Clone, Copy, Debug)]
pub enum Support {
    /// Actively wired; every anchor token must appear in non-test source under the family's tree.
    Wired { anchors: &'static [&'static str] },
    /// Explicitly tracked parity gap (counted against `MAX_PLANNED` ratchet).
    Planned { reason: &'static str },
    /// Architecturally inapplicable to this model family.
    NotApplicable { reason: &'static str },
}

/// One row of the cross-family capability matrix.
#[derive(Clone, Copy, Debug)]
pub struct CapabilityRow {
    /// Logical capability identifier.
    pub name: &'static str,
    /// Shared module(s) in `src/` registered by this row (without `.rs` extension).
    pub modules: &'static [&'static str],
    pub exl3_fp4l: Support,
    pub naive: Support,
    pub dsv41: Support,
    pub gemma4: Support,
    pub ling32: Support,
    pub inkling2: Support,
    pub flint: Support,
    pub kimi31: Support,
}

impl CapabilityRow {
    pub const fn for_family(&self, f: Family) -> Support {
        match f {
            Family::Exl3Fp4l => self.exl3_fp4l,
            Family::Naive => self.naive,
            Family::Dsv41 => self.dsv41,
            Family::Gemma4 => self.gemma4,
            Family::Ling32 => self.ling32,
            Family::Inkling2 => self.inkling2,
            Family::Flint => self.flint,
            Family::Kimi31 => self.kimi31,
        }
    }
}

const fn w(anchors: &'static [&'static str]) -> Support {
    Support::Wired { anchors }
}

const fn p(reason: &'static str) -> Support {
    Support::Planned { reason }
}

const fn na(reason: &'static str) -> Support {
    Support::NotApplicable { reason }
}

/// Complete cross-family capability matrix across all 8 active serving families.
///
/// Order: Serving/HTTP/Ops -> Scheduling/Hardware Hygiene -> KV/Prefix -> Speculation/Sampling -> I/O/Transport/Graphs.
pub const CAPABILITIES: &[CapabilityRow] = &[
    // ---- 1. Serving, HTTP API & Observability ----
    CapabilityRow {
        name: "shared_http_server",
        modules: &["server"],
        exl3_fp4l: w(&["crate::server::"]),
        naive: w(&["crate::server::"]),
        dsv41: w(&["crate::server::apply_common_shell", "crate::server::health_response", "crate::server::model_one_response"]),
        gemma4: w(&["crate::server::apply_common_shell", "crate::server::health_response", "crate::server::model_one_response"]),
        ling32: w(&["crate::server::apply_common_shell", "crate::server::health_response", "crate::server::model_one_response"]),
        inkling2: w(&["crate::server::apply_common_shell", "crate::server::health_response", "crate::server::model_one_response"]),
        flint: w(&["crate::server::apply_common_shell", "crate::server::health_response", "crate::server::model_one_response"]),
        kimi31: w(&["crate::server::apply_common_shell", "crate::server::health_response", "crate::server::model_one_response"]),
    },
    CapabilityRow {
        name: "completions_endpoint",
        modules: &[],
        exl3_fp4l: w(&["v1/completions"]),
        naive: w(&["crate::server::"]),
        dsv41: w(&["v1/completions"]),
        gemma4: w(&["v1/completions"]),
        ling32: w(&["v1/completions"]),
        inkling2: w(&["v1/completions"]),
        flint: w(&["v1/completions"]),
        kimi31: w(&["v1/completions"]),
    },
    CapabilityRow {
        name: "stop_sequences",
        modules: &[],
        exl3_fp4l: w(&["crate::server::"]),
        naive: w(&["crate::server::"]),
        dsv41: w(&["stop"]),
        gemma4: w(&["StopMatcher"]),
        ling32: w(&["StopMatcher"]),
        inkling2: w(&["StopMatcher"]),
        flint: w(&["StopMatcher"]),
        kimi31: w(&["StopMatcher"]),
    },
    CapabilityRow {
        name: "prometheus_metrics_render",
        modules: &["metrics"],
        exl3_fp4l: w(&["metrics::render"]),
        naive: w(&["crate::server::"]),
        dsv41: w(&["metrics::render"]),
        gemma4: w(&["metrics::render"]),
        ling32: w(&["metrics::render"]),
        inkling2: w(&["metrics::render"]),
        flint: w(&["metrics::render"]),
        kimi31: w(&["metrics::render"]),
    },
    CapabilityRow {
        name: "health_worker_liveness",
        modules: &[],
        exl3_fp4l: w(&["crate::server::"]),
        naive: w(&["crate::server::"]),
        dsv41: w(&["engine.alive()", "crate::server::health_response"]),
        gemma4: w(&["worker_alive", "crate::server::health_response"]),
        ling32: w(&["forward.alive()", "crate::server::health_response"]),
        inkling2: w(&["forward.alive()", "crate::server::health_response"]),
        flint: w(&["forward.alive()", "crate::server::health_response"]),
        kimi31: w(&["check_alive", "crate::server::health_response"]),
    },
    CapabilityRow {
        name: "tool_scrub_and_trace",
        modules: &["tool_scrub", "tool_trace", "tools"],
        exl3_fp4l: w(&["crate::server::"]),
        naive: w(&["crate::server::"]),
        dsv41: w(&["tool_scrub::", "tool_trace::"]),
        gemma4: w(&["tool_scrub::", "tool_trace::"]),
        ling32: w(&["tool_scrub::", "tool_trace::"]),
        inkling2: w(&["tool_scrub::", "tool_trace::"]),
        flint: w(&["tool_scrub::", "tool_trace::"]),
        kimi31: w(&["tool_scrub::", "tool_trace::"]),
    },
    CapabilityRow {
        name: "loop_detect",
        modules: &["loop_detect"],
        exl3_fp4l: w(&["loop_detect::"]),
        naive: w(&["loop_detect::"]),
        dsv41: w(&["loop_detect::"]),
        gemma4: w(&["loop_detect::"]),
        ling32: w(&["loop_detect::"]),
        inkling2: w(&["loop_detect::"]),
        flint: w(&["loop_detect::"]),
        kimi31: w(&["loop_detect::"]),
    },
    CapabilityRow {
        name: "think_budget",
        modules: &["think_budget"],
        exl3_fp4l: w(&["think_budget::"]),
        naive: w(&["think_budget::ThinkBudget", "think_budget::filter_tok"]),
        dsv41: w(&["think_budget::"]),
        gemma4: w(&["think_budget::ThinkBudget", "think_budget::filter_tok"]),
        ling32: w(&["think_budget::ThinkBudget", "think_budget::filter_tok"]),
        inkling2: w(&["think_budget::ThinkBudget", "think_budget::filter_tok"]),
        flint: w(&["think_budget::ThinkBudget", "think_budget::filter_tok"]),
        kimi31: w(&["think_budget::ThinkBudget", "think_budget::filter_tok"]),
    },
    CapabilityRow {
        name: "json_schema_masking",
        modules: &["json_schema"],
        exl3_fp4l: w(&["json_schema::"]),
        naive: w(&["json_schema::SchemaTracker", "nv_vmask_f16"]),
        dsv41: w(&["json_schema::compile_request_schema", "json_schema::SchemaTracker", "d41se_schema_mask"]),
        gemma4: w(&["json_schema::compile_request_schema", "json_schema::SchemaTracker", "g4_apply_schema_mask"]),
        ling32: w(&["json_schema::compile_request_schema", "json_schema::SchemaTracker", "ling32_apply_schema_mask"]),
        inkling2: w(&["json_schema::compile_request_schema", "json_schema::SchemaTracker", "ink2_apply_schema_mask"]),
        flint: w(&["json_schema::compile_request_schema", "json_schema::SchemaTracker", "flint_apply_schema_mask"]),
        kimi31: w(&["json_schema::compile_request_schema_for_vocab", "SchemaTracker", "k31_apply_schema_mask"]),
    },
    CapabilityRow {
        name: "otel_tracing",
        modules: &["otel"],
        exl3_fp4l: w(&["otel::"]),
        naive: w(&["otel::sink_from_args", "otel::run_sender"]),
        dsv41: w(&["otel::sink_from_args", "otel::run_sender", "open_from_json"]),
        gemma4: w(&["otel::sink_from_args", "otel::run_sender", "open_from_json"]),
        ling32: w(&["otel::sink_from_args", "otel::run_sender", "open_from_json"]),
        inkling2: w(&["otel::sink_from_args", "otel::run_sender", "open_from_json"]),
        flint: w(&["otel::sink_from_args", "otel::run_sender", "open_from_json"]),
        kimi31: w(&["otel::sink_from_args", "otel::run_sender", "open_from_json"]),
    },
    CapabilityRow {
        name: "boot_report_vocabulary",
        modules: &["boot_report"],
        exl3_fp4l: w(&["boot_report::"]),
        naive: w(&["boot_report::"]),
        dsv41: w(&["boot_report::"]),
        gemma4: w(&["boot_report::"]),
        ling32: w(&["boot_report::"]),
        inkling2: w(&["boot_report::"]),
        flint: w(&["boot_report::"]),
        kimi31: w(&["boot_report::"]),
    },
    CapabilityRow {
        name: "family_defaults_registry",
        modules: &["family_defaults"],
        exl3_fp4l: w(&["family_defaults::"]),
        naive: w(&["family_defaults::record_family"]),
        dsv41: w(&["family_defaults::record_family"]),
        gemma4: w(&["family_defaults::record_family"]),
        ling32: w(&["family_defaults::record_family"]),
        inkling2: w(&["family_defaults::record_family"]),
        flint: w(&["family_defaults::record_family"]),
        kimi31: w(&["family_defaults::record_family"]),
    },
    // ---- 2. Scheduling, Operations & Hardware Hygiene ----
    CapabilityRow {
        name: "thermal_guard",
        modules: &["thermal"],
        exl3_fp4l: w(&["thermal::"]),
        naive: w(&["thermal::start", "thermal::pace", "thermal::pace_pass"]),
        dsv41: w(&["thermal::"]),
        gemma4: w(&["thermal::start", "thermal::pace", "thermal::pace_pass"]),
        ling32: w(&["thermal::start", "thermal::pace", "thermal::pace_pass"]),
        inkling2: w(&["thermal::start", "thermal::pace", "thermal::pace_pass"]),
        flint: w(&["thermal::start", "thermal::pace", "thermal::pace_pass"]),
        kimi31: w(&["thermal::start", "thermal::pace", "thermal::pace_pass"]),
    },
    CapabilityRow {
        name: "host_wait_hybrid",
        modules: &["host_wait"],
        exl3_fp4l: w(&["host_wait::"]),
        naive: w(&["host_wait::"]),
        dsv41: w(&["host_wait::"]),
        gemma4: w(&["host_wait::"]),
        ling32: w(&["host_wait::"]),
        inkling2: w(&["host_wait::"]),
        flint: w(&["host_wait::"]),
        kimi31: w(&["host_wait::"]),
    },
    CapabilityRow {
        name: "cpu_affinity_big_cores",
        modules: &["cpu_affinity"],
        exl3_fp4l: w(&["cpu_affinity::resolve", "set_worker_mask"]),
        naive: w(&["cpu_affinity::apply_for_serve"]),
        dsv41: w(&["cpu_affinity::apply_for_serve", "cpu_affinity::ensure_worker_mask", "pin_worker"]),
        gemma4: w(&["cpu_affinity::apply_for_serve", "cpu_affinity::ensure_worker_mask"]),
        ling32: w(&["cpu_affinity::apply_for_serve", "cpu_affinity::ensure_worker_mask"]),
        inkling2: w(&["cpu_affinity::apply_for_serve", "cpu_affinity::ensure_worker_mask"]),
        flint: w(&["cpu_affinity::apply_for_serve", "cpu_affinity::ensure_worker_mask"]),
        kimi31: w(&["cpu_affinity::apply_for_serve", "cpu_affinity::ensure_worker_mask"]),
    },
    CapabilityRow {
        name: "uma_mem_trim",
        modules: &["uma_mem", "memwatch"],
        exl3_fp4l: w(&["uma_mem::trim"]),
        naive: w(&["uma_mem::trim"]),
        dsv41: w(&["uma_mem::trim"]),
        gemma4: w(&["uma_mem::trim"]),
        ling32: w(&["uma_mem::trim"]),
        inkling2: w(&["uma_mem::trim"]),
        flint: w(&["uma_mem::trim"]),
        kimi31: w(&["uma_mem::trim"]),
    },
    CapabilityRow {
        name: "cuda_graph_lru_cap",
        modules: &["cuda_graph"],
        exl3_fp4l: w(&["BoundedGraphMap"]),
        naive: na("fixed-slot per-width m=1..7 graph array (bounded by construction)"),
        dsv41: w(&["GRAPH_CAP"]),
        gemma4: w(&["GraphCache"]),
        ling32: w(&["GraphCache"]),
        inkling2: na("fixed-slot per-width decode/verify/draft graph slots (bounded by construction)"),
        flint: w(&["GraphCache"]),
        kimi31: w(&["DecodeGraphCache", "GRAPH_CAP"]),
    },
    CapabilityRow {
        name: "kelly_sched_and_sarathi",
        modules: &["kelly_sched"],
        exl3_fp4l: w(&["kelly_sched::pick_admission_idx", "kelly_sched::prefill_chunk_size"]),
        naive: w(&["kelly_sched::pick_admission_idx", "kelly_sched::prefill_chunk_size"]),
        dsv41: w(&["kelly_sched::pick_admission_idx", "kelly_sched::prefill_chunk_size"]),
        gemma4: w(&["kelly_sched::"]),
        ling32: w(&["kelly_sched::"]),
        inkling2: w(&["kelly_sched::"]),
        flint: w(&["kelly_sched::"]),
        kimi31: w(&["kelly_sched::pick_admission_idx", "kelly_sched::prefill_chunk_size"]),
    },
    CapabilityRow {
        name: "elastic_pool",
        modules: &["elastic_pool"],
        exl3_fp4l: w(&["elastic_pool::supports_family"]),
        naive: w(&["elastic_pool::supports_family"]),
        dsv41: w(&["elastic_pool::supports_family"]),
        gemma4: w(&["elastic_pool::supports_family"]),
        ling32: w(&["elastic_pool::supports_family"]),
        inkling2: w(&["elastic_pool::supports_family"]),
        flint: w(&["elastic_pool::supports_family"]),
        kimi31: w(&["elastic_pool::supports_family"]),
    },
    CapabilityRow {
        name: "lane_pack_reserve_wide",
        modules: &["lane_pack", "lane_reserve", "lane_wide"],
        exl3_fp4l: w(&["lane_pack::", "lane_reserve::", "lane_wide::"]),
        naive: na("fixed multilane verify scheduler"),
        dsv41: na("batched multi-lane row-key verify scheduler"),
        gemma4: na("packed multi-lane DFlash scheduler"),
        ling32: na("packed multi-lane NextN scheduler"),
        inkling2: na("ragged-spec-budget multi-lane scheduler"),
        flint: na("unified KvSlab CUDA-graphed multi-lane scheduler"),
        kimi31: na("single-lane KDA+DSA+DSpark CUDA-graphed verify scheduler"),
    },
    CapabilityRow {
        name: "dispatch_assert_guards",
        modules: &["dispatch_assert"],
        exl3_fp4l: w(&["dispatch_assert::"]),
        naive: w(&["dispatch_assert::record", "dispatch_assert::init_from_opts"]),
        dsv41: w(&["dispatch_assert::record", "dispatch_assert::init_from_opts"]),
        gemma4: w(&["dispatch_assert::record", "dispatch_assert::init_from_opts"]),
        ling32: w(&["dispatch_assert::record", "dispatch_assert::init_from_opts"]),
        inkling2: w(&["dispatch_assert::record", "dispatch_assert::init_from_opts"]),
        flint: w(&["dispatch_assert::record", "dispatch_assert::init_from_opts"]),
        kimi31: w(&["dispatch_assert::record", "dispatch_assert::init_from_opts"]),
    },
    // ---- 3. KV Cache, Prefix Caching & L2 Pinning ----
    CapabilityRow {
        name: "bf12_lossless_kv",
        modules: &["bf12"],
        exl3_fp4l: na("EXL3 uses q8/q4k/fp8/f16 KV and Trunk uses k8v8/tq/q4"),
        naive: na("FP16 (__half) KV cache (10-bit mantissa; lossless 12-bit BF12 only applies to 8e7m BF16)"),
        dsv41: na("native compressed MLA FP4 + SWA FP8 KV format"),
        gemma4: w(&["bf12"]),
        ling32: w(&["bf12"]),
        inkling2: na("FP16 (__half) + FP8 E4M3 KV cache; lossless crate::bf12 already active by default on BF16 QKV/Wo/LM-head"),
        flint: w(&["bf12"]),
        kimi31: w(&["bf12"]),
    },
    CapabilityRow {
        name: "l2_pin_persisting_window",
        modules: &["l2_pin"],
        exl3_fp4l: w(&["l2_pin::"]),
        naive: w(&["l2_pin::"]),
        dsv41: w(&["l2_pin::"]),
        gemma4: w(&["l2_pin::"]),
        ling32: w(&["l2_pin::"]),
        inkling2: w(&["l2_pin::"]),
        flint: w(&["l2_pin::"]),
        kimi31: w(&["l2_pin::"]),
    },
    CapabilityRow {
        name: "kv_vmm_and_spill_pool",
        modules: &["kv_vmm", "kv_spill", "prefix_pool", "turn_resume"],
        exl3_fp4l: w(&["kv_vmm::", "kv_spill::", "prefix_pool::", "turn_resume::"]),
        naive: w(&["prefix_pool::", "uma_pressure_deficit_live", "kv_vmm::bind_notice", "kv_vmm::note_tp_role"]),
        dsv41: w(&["PrefixPool", "uma_pressure_deficit_live", "kv_vmm::bind_notice", "kv_vmm::note_tp_role"]),
        gemma4: w(&["prefix_pool::", "hash_vl_tag", "uma_pressure_deficit_live", "kv_vmm::bind_notice", "kv_vmm::note_tp_role"]),
        ling32: w(&["hash_vis_splices", "pick_cost_weighted_victim", "uma_pressure_deficit_live", "kv_vmm::bind_notice", "kv_vmm::note_tp_role"]),
        inkling2: w(&["prefix_pool::", "save_full_kv", "uma_pressure_deficit_live", "kv_vmm::bind_notice", "kv_vmm::note_tp_role"]),
        flint: w(&["pick_cost_weighted_victim", "uma_pressure_deficit_live", "kv_vmm::bind_notice", "kv_vmm::note_tp_role"]),
        kimi31: w(&["hash_vis_splices", "pick_cost_weighted_victim", "uma_pressure_deficit_live", "kv_vmm::bind_notice", "kv_vmm::note_tp_role"]),
    },
    // ---- 4. Speculative Decoding & Sampling ----
    CapabilityRow {
        name: "copy_span_and_record",
        modules: &["copy_span", "copy_record", "copy_prefill", "copy_lanes"],
        exl3_fp4l: w(&["copy_span::", "copy_record::", "copy_prefill::", "copy_lanes::"]),
        naive: w(&["copy_span::", "copy_record::"]),
        dsv41: w(&["copy_span::", "copy_record::", "copy_prefill::", "copy_lanes::"]),
        gemma4: w(&["copy_span::", "copy_record::", "copy_prefill::"]),
        ling32: w(&["copy_span::", "copy_record::"]),
        inkling2: w(&["copy_span::", "copy_record::"]),
        flint: w(&["copy_span::", "copy_record::", "copy_prefill::"]),
        kimi31: w(&["copy_span::", "copy_record::"]),
    },
    CapabilityRow {
        name: "suffix_draft_automaton",
        modules: &["suffix_draft"],
        exl3_fp4l: w(&["suffix_draft::"]),
        naive: w(&["suffix_draft::"]),
        dsv41: w(&["suffix_draft::"]),
        gemma4: w(&["suffix_draft::"]),
        ling32: w(&["suffix_draft::"]),
        inkling2: w(&["suffix_draft::"]),
        flint: w(&["suffix_draft::"]),
        kimi31: w(&["suffix_draft::"]),
    },
    CapabilityRow {
        name: "sampling_penalties_and_min_p",
        modules: &["sampler"],
        exl3_fp4l: w(&["minp_dev", "sample_with_min_p"]),
        naive: w(&["min_p", "presence_penalty"]),
        dsv41: w(&["min_p", "presence_penalty"]),
        gemma4: w(&["min_p", "apply_penalties_sparse", "parse_min_p_and_penalties"]),
        ling32: w(&["min_p", "apply_penalties_sparse", "parse_min_p_and_penalties"]),
        inkling2: w(&["min_p", "apply_penalties_sparse", "parse_min_p_and_penalties"]),
        flint: w(&["min_p", "apply_penalties_sparse", "parse_min_p_and_penalties"]),
        kimi31: w(&["min_p", "apply_penalties_sparse", "parse_min_p_and_penalties"]),
    },
    CapabilityRow {
        name: "mtp_reprobe_backoff",
        modules: &["mtp_reprobe"],
        exl3_fp4l: w(&["mtp_reprobe::"]),
        naive: w(&["SpecGuard"]),
        dsv41: w(&["PROBE_EVERY", "Policy"]),
        gemma4: w(&["mtp_reprobe::"]),
        ling32: w(&["Ling32DdsCal"]),
        inkling2: w(&["Policy"]),
        flint: w(&["mtp_reprobe::"]),
        kimi31: w(&["mtp_reprobe::"]),
    },
    // ---- 5. Transport, Weight Loading & Fast Startup ----
    CapabilityRow {
        name: "io_uring_shard_reader",
        modules: &["exl3"],
        exl3_fp4l: w(&["ShardReader"]),
        naive: w(&["ShardReader"]),
        dsv41: w(&["ShardReader"]),
        gemma4: w(&["ShardReader"]),
        ling32: w(&["StDir::open"]),
        inkling2: w(&["ShardReader"]),
        flint: w(&["ShardReader"]),
        kimi31: w(&["ShardReader"]),
    },
    CapabilityRow {
        name: "nvme_fast_reboot_stage_cache",
        modules: &["stage_cache"],
        exl3_fp4l: w(&["stage_cache", "MoeStageReader"]),
        naive: w(&["stage::"]),
        dsv41: w(&["stage"]),
        gemma4: w(&["stage_cache", "stage::try_load"]),
        ling32: w(&["stage_cache", "stage::try_load"]),
        inkling2: w(&["stage_cache"]),
        flint: w(&["stage_cache", "stage::try_load"]),
        kimi31: w(&["stage_cache", "stage::try_load"]),
    },
    CapabilityRow {
        name: "quantize_nvfp4_46mse_drafter",
        modules: &["quant", "mxfp4", "w4a4"],
        exl3_fp4l: w(&["quantize_nvfp4_46mse"]),
        naive: w(&["quantize_nvfp4_46mse"]),
        dsv41: na("DSpark stages (mtp.0..2) ship native MXFP4/FP8 or EXL3 on disk; Markov head is rank-64 bias-cached"),
        gemma4: w(&["quantize_nvfp4_46mse"]),
        ling32: na("Layer-42 NextN already ships native NVFP4/MXFP8"),
        inkling2: w(&["quantize_nvfp4_46mse"]),
        flint: w(&["quantize_nvfp4_46mse"]),
        kimi31: na("Kimi-K3.1 DSpark ships native EXL3-K6 / BF16 checkpoints with rank-0 shortlist Markov"),
    },
    CapabilityRow {
        name: "velo_fabric_rdma",
        modules: &["dist", "net", "tp", "cluster", "shard_plan"],
        exl3_fp4l: w(&["RdmaXport"]),
        naive: w(&["RdmaXport"]),
        dsv41: w(&["RdmaXport"]),
        gemma4: w(&["RdmaXport"]),
        ling32: w(&["RdmaXport"]),
        inkling2: w(&["RdmaXport"]),
        flint: w(&["RdmaXport"]),
        kimi31: w(&["RdmaXport"]),
    },
];

/// Count of [`Support::Planned`] cells currently in [`CAPABILITIES`].
pub fn planned_count() -> usize {
    CAPABILITIES
        .iter()
        .flat_map(|row| Family::ALL.iter().map(|&f| row.for_family(f)))
        .filter(|s| matches!(s, Support::Planned { .. }))
        .count()
}

/// Ratchet ceiling on [`Support::Planned`] cells across [`CAPABILITIES`].
/// Every parity gap we close shrinks this ceiling; adding a single-family shortcut without
/// fanning it out fails `planned_gap_count_ratchet` unless explicitly reviewed and raised.
pub const MAX_PLANNED: usize = 0;

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    use std::path::{Path, PathBuf};

    /// Top-level `src/` entries that are infrastructure, entrypoints, model-family trees, or
    /// legacy/probe modules rather than cross-family capabilities.
    const INFRA_AND_FAMILY_MODULES: &[&str] = &[
        // Crate roots & CLI / build plumbing
        "bin",
        "ple_cache", // cross-family automatic local-NVMe PLE streaming cache (--ple-local-cache, --ple-cache-dir)
        "cli",
        "family_caps",
        "hf_cache",
        "kv_cache",
        "lib",
        "logq",
        "main",
        "memory",
        "model",
        "opts",
        "opts_table",
        "parity_guards",
        "podread",
        "pp",
        "ptx",
        "ptx_embed",
        "self_update",
        "src_text",
        "startup",
        "tel",
        "tokenizer",
        "tp_bench",
        "tp_lockstep",
        "tp_serve",
        "tp_vpgather",
        "tp_xport",
        "tq_consts",
        "wp24",
        // Family trees & family-specific support modules
        "batch",
        "dflash",
        "dflash2",
        "dspark",
        "dsv41",
        "dsv4_attn",
        "dsv4_chat",
        "dsv4_comp",
        "dsv4_convert",
        "dsv4_cpu",
        "dsv4_dspark",
        "dsv4_gpu",
        "dsv4_graph",
        "dsv4_load",
        "dsv4_model",
        "dsv4_moe",
        "dsv4_sse",
        "engine",
        "ergo",
        "exl3_autotune",
        "exl3_bench",
        "exl3_forward",
        "exl3_kvnll",
        "exl3_ngram_embed",
        "exl3_ppl",
        "exl3_regime",
        "exl3_serve",
        "exl3_tune",
        "exl3_wp27",
        "flint",
        "fp4l",
        "gemma4",
        "gptq",
        "gpu",
        "inkling2",
        "kimi31",
        "ling32",
        "minicpm5",
        "naive",
        "ple",
        "qwen",
        "tfq5",
        "vision_encoder",
        "vision_gpu",
        "vision_preproc",
        "vision_tower",
    ];

    fn collect_rs_files(path: &Path, out: &mut Vec<PathBuf>) {
        if path.is_file() {
            if path.extension().and_then(|e| e.to_str()) == Some("rs") {
                out.push(path.to_path_buf());
            }
            return;
        }
        let Ok(rd) = std::fs::read_dir(path) else {
            return;
        };
        for ent in rd.flatten() {
            let p = ent.path();
            if p.is_dir() {
                collect_rs_files(&p, out);
            } else if p.extension().and_then(|e| e.to_str()) == Some("rs") {
                let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if name == "tests.rs" || name.ends_with("_tests.rs") {
                    continue;
                }
                out.push(p);
            }
        }
    }

    /// Strips `#[cfg(test)]` items (both `#[cfg(test)] mod foo;` declarations and
    /// brace-delimited `#[cfg(test)] mod tests { ... }` / `fn` blocks) and `//` comments.
    fn strip_cfg_test_and_comments(src: &str) -> String {
        let mut out = String::with_capacity(src.len());
        let mut skipping_item = false;
        let mut brace_depth: usize = 0;
        let mut saw_open_brace = false;
        for line in src.lines() {
            let trimmed = line.trim();
            if skipping_item {
                if trimmed.starts_with("//") {
                    continue;
                }
                for ch in line.chars() {
                    match ch {
                        '{' => {
                            brace_depth += 1;
                            saw_open_brace = true;
                        }
                        '}' => {
                            brace_depth = brace_depth.saturating_sub(1);
                        }
                        ';' if !saw_open_brace => {
                            skipping_item = false;
                        }
                        _ => {}
                    }
                }
                if saw_open_brace && brace_depth == 0 {
                    skipping_item = false;
                    saw_open_brace = false;
                }
                continue;
            }
            if trimmed.starts_with("//") {
                continue;
            }
            if trimmed.starts_with("#[cfg(test)]") {
                skipping_item = true;
                brace_depth = 0;
                saw_open_brace = false;
                // Handle single-line `#[cfg(test)] mod tests;` or `#[cfg(test)] fn t() {}`
                let rest = trimmed.trim_start_matches("#[cfg(test)]").trim();
                if !rest.is_empty() {
                    for ch in rest.chars() {
                        match ch {
                            '{' => {
                                brace_depth += 1;
                                saw_open_brace = true;
                            }
                            '}' => {
                                brace_depth = brace_depth.saturating_sub(1);
                            }
                            ';' if !saw_open_brace => {
                                skipping_item = false;
                            }
                            _ => {}
                        }
                    }
                    if saw_open_brace && brace_depth == 0 {
                        skipping_item = false;
                        saw_open_brace = false;
                    }
                }
                continue;
            }
            out.push_str(line);
            out.push('\n');
        }
        out
    }

    fn family_corpus(f: Family) -> String {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let mut files = Vec::new();
        for rel in f.source_roots() {
            collect_rs_files(&root.join(rel), &mut files);
        }
        files.sort();
        let mut corpus = String::new();
        for p in files {
            if let Ok(txt) = std::fs::read_to_string(&p) {
                corpus.push_str(&strip_cfg_test_and_comments(&txt));
            }
        }
        corpus
    }

    /// Layer 1 Gate 1: Every top-level module in `src/` must either be registered in
    /// `CAPABILITIES` (with explicit support states for all 6 families) or appear in
    /// `INFRA_AND_FAMILY_MODULES`. Prevents adding `src/new_feature.rs` for one family silently.
    #[test]
    fn every_shared_capability_module_is_registered() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut registered: BTreeSet<&str> = BTreeSet::new();
        for row in CAPABILITIES {
            for &m in row.modules {
                registered.insert(m);
            }
        }
        let infra: BTreeSet<&str> = INFRA_AND_FAMILY_MODULES.iter().copied().collect();

        let mut unregistered = Vec::new();
        for ent in std::fs::read_dir(&root).expect("read src/").flatten() {
            let name = ent.file_name().to_string_lossy().to_string();
            let stem = name.strip_suffix(".rs").unwrap_or(&name);
            if !registered.contains(stem) && !infra.contains(stem) {
                unregistered.push(stem.to_string());
            }
        }
        unregistered.sort();
        assert!(
            unregistered.is_empty(),
            "Unregistered top-level src/ modules found: {unregistered:?}.\n\
             Register every new cross-family capability in src/family_caps.rs::CAPABILITIES \
             (covering all 6 families) or add pure plumbing/family trees to INFRA_AND_FAMILY_MODULES."
        );
    }

    /// Layer 1 Gate 2: Anti-lie anchor verification — every `Support::Wired { anchors }` cell must
    /// actually reference ALL listed anchor tokens in non-test, non-comment code under that family's
    /// source tree. Catches dead code and silent no-ops (e.g. calling `pin_worker` without `resolve`).
    #[test]
    fn wired_anchors_exist_in_family_trees() {
        let mut failures = Vec::new();
        for f in Family::ALL {
            let corpus = family_corpus(f);
            assert!(
                !corpus.is_empty(),
                "empty source corpus for family {}",
                f.name()
            );
            for row in CAPABILITIES {
                if let Support::Wired { anchors } = row.for_family(f) {
                    assert!(
                        !anchors.is_empty(),
                        "capability {} / {} marked Wired with empty anchors",
                        row.name,
                        f.name()
                    );
                    for &anchor in anchors {
                        if !corpus.contains(anchor) {
                            failures.push(format!(
                                "{} [{}]: missing anchor `{anchor}`",
                                row.name,
                                f.name()
                            ));
                        }
                    }
                }
            }
        }
        assert!(
            failures.is_empty(),
            "CapabilityMatrix anti-lie check failed:\n  {}",
            failures.join("\n  ")
        );
    }

    /// Layer 1 Gate 3: Ratchet on `Support::Planned` gaps. Must equal `MAX_PLANNED` (or be
    /// tightened immediately when closing gaps — never silently allowed to grow).
    #[test]
    fn planned_gap_count_ratchet() {
        let got = planned_count();
        assert!(
            got <= MAX_PLANNED,
            "Planned parity gap count grew to {got} (MAX_PLANNED={MAX_PLANNED}). \
             Wire the new feature across applicable families or consciously update MAX_PLANNED."
        );
        assert_eq!(
            got, MAX_PLANNED,
            "Nice! Planned parity gaps dropped to {got} (was MAX_PLANNED={MAX_PLANNED}). \
             Tighten MAX_PLANNED in src/family_caps.rs to {got} to lock in the progress."
        );
    }

    /// Run with `cargo test --lib family_caps::tests::print_parity_report -- --ignored --nocapture`
    /// to print the full capability matrix and live `Planned` backlog.
    #[test]
    #[ignore]
    fn print_parity_report() {
        let mut wired = 0usize;
        let mut planned = 0usize;
        let mut na_cnt = 0usize;
        for row in CAPABILITIES {
            for f in Family::ALL {
                match row.for_family(f) {
                    Support::Wired { .. } => wired += 1,
                    Support::Planned { .. } => planned += 1,
                    Support::NotApplicable { .. } => na_cnt += 1,
                }
            }
        }
        let mut out = format!(
            "\n=== Cross-Family Capability Matrix ({} rows: {wired} wired, {planned} planned, {na_cnt} n/a) ===\n",
            CAPABILITIES.len()
        );
        for row in CAPABILITIES {
            for f in Family::ALL {
                if let Support::Planned { reason } = row.for_family(f) {
                    out.push_str(&format!("  [PLANNED] {:28} {:10} -> {reason}\n", row.name, f.name()));
                }
            }
        }
        assert!(!out.is_empty(), "{out}");
        let _ = std::io::Write::write_all(&mut std::io::stdout(), out.as_bytes());
    }
}
