//! Whole-file reads that keep several I/Os in flight, with io_uring.
//!
//! WHY (load-speed, 2026-12-15): `read_to_end` (and a one-pread-at-a-time loop) keeps a single read
//! in flight, so how fast it goes is decided by the block layer's read-ahead. At the stock 128 KB a
//! 6.7 GB shard loop took 5.4 s on a device whose `dd` reads the same bytes in 1.6 s; at 4 MB it
//! took 2.0 s. Queueing `DEPTH` reads on the shard's own fd (`Ring`, the primitive EIO's reader
//! pool already uses) reaches the device's rate either way, and reading straight into the caller's
//! buffer skips the extra pass a "warm the page cache, then read it again" prefetch would cost.
//!
//! Nothing here interprets the file. If `io_uring_setup` fails (old kernel, seccomp), the read
//! falls back to `std::fs::read`: same bytes, just the old speed.
//!
//! Not the same reader as `exl3::ShardReader`, and deliberately so. `ShardReader` streams an EXL3
//! shard into the PAGE CACHE ahead of a loader that preads 300k tensors out of it; the loader needs
//! random access to cached pages. Here the whole shard is consumed once, so reading into the
//! caller's buffer skips a second full pass (on UMA that pass costs memory bandwidth, not just
//! time). Both use the same `dsv41::engram::uring::Ring`; only the access pattern differs.

use std::path::Path;
use std::os::unix::io::AsRawFd;
use std::sync::mpsc::{channel, Receiver};

/// One queued read. 4 MiB keeps the queue long enough to cover the device's latency.
const CHUNK: usize = 4 << 20;
/// Reads kept in flight. 8 is where EIO's measurements stopped improving on this class of device.
const DEPTH: usize = 8;

/// Read `len` bytes at `off` of `file` into `dst` with up to `DEPTH` reads in flight.
///
/// Equivalent to `dst[..len]` filled by `read_exact_at(file, off)`; only the queue depth differs.
fn read_into_at(file: &std::fs::File, off: u64, dst: &mut [u8]) -> std::io::Result<()> {
    let len = dst.len();
    if len == 0 {
        return Ok(());
    }
    use std::os::unix::fs::FileExt;
    let mut ring = match crate::dsv41::engram::uring::Ring::new(DEPTH as u32) {
        Ok(r) => r,
        Err(_) => return file.read_exact_at(dst, off),
    };
    let base = dst.as_mut_ptr();
    let mut queued = 0usize;
    let mut inflight = 0usize;
    let mut done = 0usize;
    while done < len {
        while inflight < DEPTH && queued < len {
            let n = CHUNK.min(len - queued);
            // SAFETY: every queued range is `[queued, queued + n)` inside `dst`; ranges are disjoint
            // and the slice outlives the ring (drained below, and on the error paths).
            if !ring.push_read(file.as_raw_fd(), unsafe { base.add(queued) }, n as u32, off + queued as u64, 0) {
                break;
            }
            queued += n;
            inflight += 1;
        }
        if inflight == 0 {
            break;
        }
        ring.submit_and_wait(1)?;
        while let Some((_, res)) = ring.pop() {
            if res < 0 {
                while inflight > 0 {
                    let _ = ring.submit_and_wait(1);
                    while ring.pop().is_some() { inflight -= 1; }
                }
                return Err(std::io::Error::from_raw_os_error(-res));
            }
            if res == 0 {
                while inflight > 0 {
                    let _ = ring.submit_and_wait(1);
                    while ring.pop().is_some() { inflight -= 1; }
                }
                return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof,
                    format!("short read at offset {}", off + done as u64)));
            }
            inflight -= 1;
            done += res as usize;
        }
    }
    if done != len {
        return Err(std::io::Error::new(std::io::ErrorKind::UnexpectedEof,
            format!("short read: {done} of {len} bytes at offset {off}")));
    }
    Ok(())
}

/// Read a whole file into memory with up to `DEPTH` reads in flight.
pub fn read_file(path: &Path) -> std::io::Result<Vec<u8>> {
    let file = std::fs::File::open(path)?;
    let len = file.metadata()?.len() as usize;
    // A zeroed buffer: the pages are first-touched here rather than by the read, and it keeps the
    // io_uring path free of `set_len` on uninitialised memory.
    let mut buf = vec![0u8; len];
    if len > 0 {
        unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_SEQUENTIAL); }
        read_into_at(&file, 0, &mut buf)?;
    }
    Ok(buf)
}

/// A `read_file` running on its own thread: start it for the next shard and collect it later.
pub fn spawn_read(path: std::path::PathBuf) -> Receiver<std::io::Result<Vec<u8>>> {
    let (tx, rx) = channel();
    let _ = std::thread::Builder::new().name("load-read".into()).spawn(move || {
        let _ = tx.send(read_file(&path));
    });
    rx
}

#[cfg(test)]
mod tests {
    /// Same bytes as `std::fs::read`, including the short tail chunk.
    #[test]
    fn read_file_is_byte_identical() {
        let dir = std::env::temp_dir().join(format!("load_pf_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("blob.bin");
        let want: Vec<u8> = (0..3 * (1 << 20) + 777).map(|i| (i % 251) as u8).collect();
        std::fs::write(&p, &want).unwrap();
        assert_eq!(super::read_file(&p).unwrap(), want);
        assert_eq!(super::spawn_read(p.clone()).recv().unwrap().unwrap(), want);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
