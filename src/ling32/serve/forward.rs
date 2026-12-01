//! Forward trait separating `ling32::serve::http` from the GPU engine (also allows stub/unit tests).

use crate::ling32::chat::request::Rendered;
use anyhow::Result;

pub struct Job<'a> {
    pub prompt: &'a [u32],
    pub vision: Option<std::sync::Arc<crate::ling32::vision::serve::VisionReq>>,
    pub max_new: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub seed: Option<u64>,
}

impl<'a> Job<'a> {
    pub fn from_rendered(r: &'a Rendered, max_new: usize, temperature: f32, top_p: f32, top_k: usize, seed: Option<u64>) -> Self {
        Self {
            prompt: &r.prompt_ids,
            vision: r.vision.clone(),
            max_new,
            temperature,
            top_p,
            top_k,
            seed,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum End {
    Stop,
    Length,
    LoopDetected,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpecStats {
    pub drafted: usize,
    pub accepted: usize,
    pub rounds: usize,
}

pub trait Forward: Send + Sync {
    fn name(&self) -> &'static str;
    fn vision(&self) -> bool {
        false
    }
    fn generate(&self, job: &Job<'_>, emit: &mut dyn FnMut(u32) -> bool) -> Result<End>;
    fn generate_stats(&self, job: &Job<'_>, emit: &mut dyn FnMut(u32) -> bool) -> Result<(End, SpecStats)> {
        let end = self.generate(job, emit)?;
        Ok((end, SpecStats::default()))
    }
}
