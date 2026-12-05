//! Neutral bounded LRU CUDA Graph execution cache (`GraphCache<K, M>`).
//!
//! Extracted from the `dsv41::tp::graph` reference design so every serving family can bound
//! resident `CUgraphExec` instantiations on GB10's 128 GiB unified memory without unbounded
//! growth on long sessions.
//!
//! Hot-path replay overhead is a single `HashMap::get_mut` + u64 clock bump (0.00 ms GPU tax).

use cudarc::driver::sys;
use std::collections::HashMap;
use std::hash::Hash;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

/// Default maximum live `CUgraphExec` handles retained per cache instance before LRU eviction.
pub const DEFAULT_GRAPH_CAP: usize = 64;
/// Higher default cap for EXL3's multi-family precaptured graph table (widths x regimes x draft/pack/reprime, greedy + sampled Rq).
pub const EXL3_GRAPH_CAP: usize = 640;

static LIVE_GRAPHS: AtomicU64 = AtomicU64::new(0);
static EVICTED_GRAPHS: AtomicU64 = AtomicU64::new(0);

/// Total live `CUgraphExec` handles currently managed by `GraphCache` across the process.
pub fn live_count() -> u64 {
    LIVE_GRAPHS.load(Relaxed)
}

/// Cumulative `CUgraphExec` handles destroyed by LRU eviction across the process.
pub fn evicted_count() -> u64 {
    EVICTED_GRAPHS.load(Relaxed)
}

fn destroy_cuda_exec(exec: sys::CUgraphExec) {
    if !exec.is_null() {
        unsafe {
            sys::cuGraphExecDestroy(exec);
        }
    }
}

struct Entry<M> {
    exec: sys::CUgraphExec,
    meta: M,
    used: u64,
    replays: u64,
    bytes: u64,
}

/// Bounded LRU cache mapping family-specific graph keys `K` to `(CUgraphExec, M)`.
///
/// Automatically destroys evicted handles (and all remaining handles on `Drop`) via
/// `cuGraphExecDestroy`.
pub struct GraphCache<K: Eq + Hash + Clone, M = ()> {
    map: HashMap<K, Entry<M>>,
    cap: usize,
    clock: u64,
    replays: u64,
    evictions: u64,
    destroy: fn(sys::CUgraphExec),
}

// SAFETY: CUDA graph exec handles (`CUgraphExec`) are opaque context-bound handles guarded by the
// owning engine's exclusive `&mut` access (same Send/Sync contract as every engine's graph table).
unsafe impl<K: Eq + Hash + Clone + Send, M: Send> Send for GraphCache<K, M> {}

impl<K: Eq + Hash + Clone, M> Default for GraphCache<K, M> {
    fn default() -> Self {
        Self::new(DEFAULT_GRAPH_CAP)
    }
}

impl<K: Eq + Hash + Clone, M> GraphCache<K, M> {
    /// Create a bounded LRU graph cache retaining at most `cap` (clamped to `>= 1`) exec handles.
    pub fn new(cap: usize) -> Self {
        Self {
            map: HashMap::new(),
            cap: cap.max(1),
            clock: 0,
            replays: 0,
            evictions: 0,
            destroy: destroy_cuda_exec,
        }
    }

    #[cfg(test)]
    fn with_destroy(cap: usize, destroy: fn(sys::CUgraphExec)) -> Self {
        Self {
            map: HashMap::new(),
            cap: cap.max(1),
            clock: 0,
            replays: 0,
            evictions: 0,
            destroy,
        }
    }

    pub fn cap(&self) -> usize {
        self.cap
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    pub fn replays(&self) -> u64 {
        self.replays
    }

    pub fn evictions(&self) -> u64 {
        self.evictions
    }

    pub fn bytes(&self) -> u64 {
        self.map.values().map(|e| e.bytes).sum()
    }

    pub fn contains_key(&self, key: &K) -> bool {
        self.map.contains_key(key)
    }

    /// Look up `key` for replay, advancing its LRU recency timestamp and replay counters.
    pub fn get_for_replay(&mut self, key: &K) -> Option<(sys::CUgraphExec, &mut M)> {
        let e = self.map.get_mut(key)?;
        self.clock += 1;
        e.used = self.clock;
        e.replays += 1;
        self.replays += 1;
        Some((e.exec, &mut e.meta))
    }

    /// Evict least-recently-used entries until at least `room` new entries fit within `self.cap`.
    /// Returns the number of evicted entries.
    pub fn make_room(&mut self, room: usize) -> usize {
        let mut evicted = 0usize;
        while self.map.len() + room > self.cap {
            let Some(oldest_key) = self
                .map
                .iter()
                .min_by_key(|(_, e)| e.used)
                .map(|(k, _)| k.clone())
            else {
                break;
            };
            if let Some(e) = self.map.remove(&oldest_key) {
                (self.destroy)(e.exec);
                LIVE_GRAPHS.fetch_sub(1, Relaxed);
                EVICTED_GRAPHS.fetch_add(1, Relaxed);
                self.evictions += 1;
                evicted += 1;
            }
        }
        evicted
    }

    /// Insert a freshly instantiated `CUgraphExec` under `key`, evicting LRU entries if needed.
    /// If `key` already existed, destroys the replaced handle cleanly. Returns evicted count.
    pub fn insert(&mut self, key: K, exec: sys::CUgraphExec, meta: M, bytes: u64) -> usize {
        let mut evicted = 0usize;
        if let Some(old) = self.map.remove(&key) {
            (self.destroy)(old.exec);
            LIVE_GRAPHS.fetch_sub(1, Relaxed);
        } else {
            evicted = self.make_room(1);
        }
        self.clock += 1;
        self.map.insert(
            key,
            Entry {
                exec,
                meta,
                used: self.clock,
                replays: 0,
                bytes,
            },
        );
        LIVE_GRAPHS.fetch_add(1, Relaxed);
        evicted
    }

    /// Destroy all live cached `CUgraphExec` handles immediately.
    pub fn clear(&mut self) {
        for (_, e) in self.map.drain() {
            (self.destroy)(e.exec);
            LIVE_GRAPHS.fetch_sub(1, Relaxed);
        }
    }

    /// Format a compact one-line summary for boot/shutdown diagnostics.
    pub fn summary(&self) -> String {
        format!(
            "graphs: {} live (cap {}, {} evicted, {} replays)",
            self.map.len(),
            self.cap,
            self.evictions,
            self.replays
        )
    }
}

impl<K: Eq + Hash + Clone, M> Drop for GraphCache<K, M> {
    fn drop(&mut self) {
        self.clear();
    }
}

/// Read free device memory (`cuMemGetInfo_v2`), returning 0 if unavailable.
pub fn free_device_mem() -> u64 {
    let (mut f, mut t) = (0usize, 0usize);
    if unsafe { sys::cuMemGetInfo_v2(&mut f, &mut t) } == sys::CUresult::CUDA_SUCCESS {
        f as u64
    } else {
        0
    }
}

/// Bounded LRU map for RAII graph wrappers (such as `crate::gpu::CudaGraph`) whose `Drop`
/// destroys the underlying `CUgraphExec`. Uses an atomic clock so immutable `&self` `.get(&k)`
/// lookups still update LRU recency with zero caller friction.
pub struct BoundedGraphMap<K: Eq + Hash + Clone, V> {
    map: HashMap<K, (V, AtomicU64)>,
    cap: usize,
    clock: AtomicU64,
    evictions: u64,
}

impl<K: Eq + Hash + Clone, V> Default for BoundedGraphMap<K, V> {
    fn default() -> Self {
        Self::new(DEFAULT_GRAPH_CAP)
    }
}

impl<K: Eq + Hash + Clone, V> BoundedGraphMap<K, V> {
    pub fn new(cap: usize) -> Self {
        Self {
            map: HashMap::new(),
            cap: cap.max(1),
            clock: AtomicU64::new(0),
            evictions: 0,
        }
    }

    pub fn cap(&self) -> usize {
        self.cap
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    pub fn evictions(&self) -> u64 {
        self.evictions
    }

    pub fn contains_key(&self, key: &K) -> bool {
        self.map.contains_key(key)
    }

    pub fn get(&self, key: &K) -> Option<&V> {
        let (v, used) = self.map.get(key)?;
        if used.load(Relaxed) != u64::MAX {
            let tick = self.clock.fetch_add(1, Relaxed) + 1;
            used.store(tick, Relaxed);
        }
        Some(v)
    }

    pub fn keys(&self) -> std::collections::hash_map::Keys<'_, K, (V, AtomicU64)> {
        self.map.keys()
    }

    pub fn clear(&mut self) {
        let n = self.map.len() as u64;
        self.map.clear();
        if n > 0 {
            LIVE_GRAPHS.fetch_sub(n, Relaxed);
        }
    }

    fn evict_for_room(&mut self) {
        while self.map.len() >= self.cap {
            let Some(oldest) = self
                .map
                .iter()
                .filter(|(_, (_, u))| u.load(Relaxed) != u64::MAX)
                .min_by_key(|(_, (_, u))| u.load(Relaxed))
                .map(|(k, _)| k.clone())
            else {
                break;
            };
            if self.map.remove(&oldest).is_some() {
                LIVE_GRAPHS.fetch_sub(1, Relaxed);
                EVICTED_GRAPHS.fetch_add(1, Relaxed);
                self.evictions += 1;
            }
        }
    }

    pub fn insert(&mut self, key: K, val: V) -> Option<V> {
        let replaced = self.map.remove(&key).map(|(v, _)| {
            LIVE_GRAPHS.fetch_sub(1, Relaxed);
            v
        });
        self.evict_for_room();
        let tick = self.clock.fetch_add(1, Relaxed) + 1;
        self.map.insert(key, (val, AtomicU64::new(tick)));
        LIVE_GRAPHS.fetch_add(1, Relaxed);
        replaced
    }

    /// Insert a pinned entry (e.g. boot-precaptured packed verify graphs) that LRU eviction skips.
    pub fn insert_pinned(&mut self, key: K, val: V) -> Option<V> {
        let replaced = self.map.remove(&key).map(|(v, _)| {
            LIVE_GRAPHS.fetch_sub(1, Relaxed);
            v
        });
        self.evict_for_room();
        self.map.insert(key, (val, AtomicU64::new(u64::MAX)));
        LIVE_GRAPHS.fetch_add(1, Relaxed);
        replaced
    }
}

impl<K: Eq + Hash + Clone, V> Drop for BoundedGraphMap<K, V> {
    fn drop(&mut self) {
        self.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;

    thread_local! {
        static DESTROYED: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
    }

    fn fake_exec(id: usize) -> sys::CUgraphExec {
        id as *mut sys::CUgraphExec_st
    }

    fn record_destroy(exec: sys::CUgraphExec) {
        DESTROYED.with(|v| v.borrow_mut().push(exec as usize));
    }

    fn take_destroyed() -> Vec<usize> {
        DESTROYED.with(|v| std::mem::take(&mut *v.borrow_mut()))
    }

    #[test]
    fn lru_eviction_respects_cap_and_replay_recency() {
        let _ = take_destroyed();
        {
            let mut cache: GraphCache<u32, &'static str> = GraphCache::with_destroy(3, record_destroy);
            assert_eq!(cache.insert(1, fake_exec(101), "a", 1000), 0);
            assert_eq!(cache.insert(2, fake_exec(102), "b", 2000), 0);
            assert_eq!(cache.insert(3, fake_exec(103), "c", 3000), 0);
            assert_eq!(cache.len(), 3);
            assert_eq!(cache.bytes(), 6000);

            // Touch key 1 so key 2 becomes the least recently used.
            let (ex, meta) = cache.get_for_replay(&1).expect("key 1 present");
            assert_eq!(ex as usize, 101);
            assert_eq!(*meta, "a");
            assert_eq!(cache.replays(), 1);

            // Inserting key 4 must evict key 2 (id 102), NOT key 1.
            assert_eq!(cache.insert(4, fake_exec(104), "d", 4000), 1);
            assert!(!cache.contains_key(&2));
            assert!(cache.contains_key(&1));
            assert!(cache.contains_key(&3));
            assert!(cache.contains_key(&4));
            assert_eq!(cache.evictions(), 1);
            assert_eq!(take_destroyed(), vec![102]);

            // Overwriting key 3 destroys old handle 103 without growing len.
            assert_eq!(cache.insert(3, fake_exec(133), "c2", 3500), 0);
            assert_eq!(cache.len(), 3);
            assert_eq!(take_destroyed(), vec![103]);
        }
        // Drop destroys remaining 3 handles (101, 104, 133).
        let mut dropped = take_destroyed();
        dropped.sort_unstable();
        assert_eq!(dropped, vec![101, 104, 133]);
    }

    #[test]
    fn bounded_graph_map_lru_eviction() {
        let mut m: BoundedGraphMap<u32, String> = BoundedGraphMap::new(2);
        m.insert(1, "one".into());
        m.insert(2, "two".into());
        // Touch key 1 via immutable &self get -> key 2 becomes LRU.
        assert_eq!(m.get(&1).map(String::as_str), Some("one"));
        m.insert(3, "three".into());
        assert_eq!(m.len(), 2);
        assert_eq!(m.evictions(), 1);
        assert!(m.contains_key(&1));
        assert!(!m.contains_key(&2));
        assert!(m.contains_key(&3));
    }
}
