//! Decode log probabilities for the batch scheduler (Qwen4 and the other non-EXL3 families at TP=1).
//!
//! A one-shot, thread-local capture of the logits a forward is about to select from. The scheduler arms it
//! (`lp_capture_arm`) right before an EAGER forward of a batch that holds a lane that asked for
//! `logprobs`, the forward stores a host copy (`lp_capture_store_*`) of its `[B][vocab]` logits block at the
//! point the selection kernel reads it (after the penalties and the JSON-schema mask, before
//! temperature / top-k / top-p / min-p), and the scheduler takes it (`lp_capture_take`) after the forward.
//!
//! Never armed = nothing runs (one thread-local read per forward). Never armed under graph capture: such
//! batches take the eager core (`batched_decode`), and a dtoh that fails stores nothing. The forward's
//! arithmetic is unchanged either way, so a logprobs request emits exactly the bytes it would without them.

use std::cell::RefCell;

thread_local! {
    /// None = disarmed; Some(empty) = armed, waiting; Some(rows) = captured `[B][vocab]` f32.
    static LP_CAPTURE: RefCell<Option<Vec<f32>>> = const { RefCell::new(None) };
}

/// Arm the capture for the next logits block a forward selects from (replaces any untaken capture).
pub fn lp_capture_arm() { LP_CAPTURE.with(|c| *c.borrow_mut() = Some(Vec::new())); }

/// Disarm and return the captured `[B][vocab]` logits (None = not armed or nothing was captured).
pub fn lp_capture_take() -> Option<Vec<f32>> {
    LP_CAPTURE.with(|c| c.borrow_mut().take()).filter(|v| !v.is_empty())
}

fn armed_empty() -> bool { LP_CAPTURE.with(|c| c.borrow().as_ref().is_some_and(|v| v.is_empty())) }

/// Store the first `n` values of a bf16 logits buffer if the capture is armed and still empty.
pub(super) fn lp_capture_store_bf16(dev: &std::sync::Arc<cudarc::driver::CudaDevice>,
                                    logits: &cudarc::driver::CudaSlice<half::bf16>, n: usize) {
    if !armed_empty() { return; }
    if let Ok(mut h) = dev.dtoh_sync_copy(logits) {
        h.truncate(n);
        let v: Vec<f32> = h.iter().map(|b| b.to_f32()).collect();
        LP_CAPTURE.with(|c| *c.borrow_mut() = Some(v));
    }
}

/// Store the first `n` values of an f32 logits buffer if the capture is armed and still empty.
pub(super) fn lp_capture_store_f32(dev: &std::sync::Arc<cudarc::driver::CudaDevice>,
                                   logits: &cudarc::driver::CudaSlice<f32>, n: usize) {
    if !armed_empty() { return; }
    if let Ok(mut h) = dev.dtoh_sync_copy(logits) {
        h.truncate(n);
        LP_CAPTURE.with(|c| *c.borrow_mut() = Some(h));
    }
}

/// Store an already host-side logits block (the CPU-sampling decode path reads its penalized logits back
/// anyway) if the capture is armed and still empty. `make` runs only when armed.
pub(super) fn lp_capture_store_host(make: impl FnOnce() -> Vec<f32>) {
    if !armed_empty() { return; }
    let v = make();
    LP_CAPTURE.with(|c| *c.borrow_mut() = Some(v));
}

/// The natural log probability of `tok` in one logits row (log-softmax in f64) and the `n` most likely
/// tokens with theirs, most likely first; ties broken by the lower token id. None = `tok` is out of range
/// or its logit is not finite (e.g. masked away). Same contract as the EXL3 path's `token_logprobs`.
pub fn row_logprobs(row: &[f32], tok: u32, n: usize) -> Option<(f32, Vec<(u32, f32)>)> {
    let xt = *row.get(tok as usize)?;
    if !xt.is_finite() { return None; }
    let lmax = row.iter().copied().filter(|x| x.is_finite()).fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum: f64 = row.iter().filter(|x| x.is_finite()).map(|&x| (x as f64 - lmax).exp()).sum();
    let lse = lmax + sum.ln();
    let lp = |x: f32| (x as f64 - lse) as f32;
    let mut top: Vec<(u32, f32)> = Vec::new();
    if n > 0 {
        let mut cand: Vec<(u32, f32)> = row.iter().enumerate()
            .filter(|(_, x)| x.is_finite()).map(|(i, &x)| (i as u32, x)).collect();
        let k = n.min(cand.len());
        if k > 0 {
            let cmp = |a: &(u32, f32), b: &(u32, f32)| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0));
            if k < cand.len() { cand.select_nth_unstable_by(k - 1, cmp); cand.truncate(k); }
            cand.sort_by(cmp);
            top = cand.into_iter().map(|(i, x)| (i, lp(x))).collect();
        }
    }
    Some((lp(xt), top))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_logprobs_softmax_top_and_ties() {
        let row = [1.0f32, 3.0, 3.0, f32::NEG_INFINITY, 0.5];
        let (lp, top) = row_logprobs(&row, 1, 3).unwrap();
        let z: f64 = [1.0f64, 3.0, 3.0, 0.5].iter().map(|x| x.exp()).sum();
        assert!((lp as f64 - (3.0 - z.ln())).abs() < 1e-6);
        // ties: lower id first; masked (-inf) never listed
        assert_eq!(top.iter().map(|t| t.0).collect::<Vec<_>>(), vec![1, 2, 0]);
        assert!(row_logprobs(&row, 3, 2).is_none(), "masked token has no logprob");
        assert!(row_logprobs(&row, 9, 2).is_none(), "out-of-range token");
        let (_, none) = row_logprobs(&row, 0, 0).unwrap();
        assert!(none.is_empty());
        let (_, all) = row_logprobs(&row, 0, 20).unwrap();
        assert_eq!(all.len(), 4);
        let s: f64 = all.iter().map(|t| (t.1 as f64).exp()).sum();
        assert!((s - 1.0).abs() < 1e-6);
    }

    #[test]
    fn capture_arm_take() {
        assert!(lp_capture_take().is_none());
        lp_capture_arm();
        assert!(armed_empty());
        assert!(lp_capture_take().is_none(), "armed but nothing stored");
        assert!(!armed_empty(), "take disarms");
    }

    #[test]
    fn host_store_only_when_armed_and_once() {
        let mut ran = false;
        lp_capture_store_host(|| { ran = true; vec![1.0] });
        assert!(!ran, "disarmed: the host copy is never built");
        assert!(lp_capture_take().is_none());
        lp_capture_arm();
        lp_capture_store_host(|| vec![1.0, 2.0]);
        lp_capture_store_host(|| vec![9.0]); // the first block of the step wins
        assert_eq!(lp_capture_take(), Some(vec![1.0, 2.0]));
    }
}
