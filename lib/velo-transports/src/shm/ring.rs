// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! SPSC ring backed by an mmap'd file under /dev/shm.
//!
//! Layout (see `VELO_SHM_SPEC.md` section 3):
//!
//!   offset  size  field
//!     0      8    capacity (u64, power of 2)
//!     8      8    slot_size (u64)
//!    16      1    schema_version (u8)
//!    17     16    producer_instance_id (u128)
//!    33     95    reserved
//!   128      8    head (AtomicU64)
//!   136    120    pad
//!   256      8    tail (AtomicU64)
//!   264    120    pad
//!   384    .      slots[capacity], each = [u32 len][payload...]

use std::fs::OpenOptions;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result, bail};
use memmap2::{MmapMut, MmapOptions};

pub(crate) const SCHEMA_V1: u8 = 1;
pub(crate) const HEADER_SIZE: usize = 384;
pub(crate) const SLOT_LEN_PREFIX: usize = 4;

/// InstanceId matches `velo_common::InstanceId` (Uuid). Stored as raw
/// `u128` bytes at offset 17 so the reader can sanity-check the producer
/// without linking against velo-common at the ring layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RingPeerId(pub u128);

/// SPSC ring on shared memory. One producer, one consumer.
#[derive(Debug)]
pub(crate) struct Ring {
    _mmap: MmapMut,
    capacity: u64,
    mask: u64,
    slot_size: usize,
    base: *mut u8,
    head: *const AtomicU64,
    tail: *const AtomicU64,
    peer_id: RingPeerId,
}

// SAFETY: the pointers into the mmap are valid for the Ring's lifetime;
// all shared-state access goes through the AtomicU64 head/tail.
unsafe impl Send for Ring {}
unsafe impl Sync for Ring {}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub(crate) enum RingError {
    #[error("ring full (tail={tail}, head={head}, capacity={capacity})")]
    Full { tail: u64, head: u64, capacity: u64 },
    #[error("payload {bytes}B exceeds slot max payload {max}B")]
    SlotTooSmall { bytes: usize, max: usize },
}

impl Ring {
    /// Create a new ring backed by `path`. File is created and truncated.
    pub(crate) fn create(
        path: &Path,
        capacity: u64,
        slot_size: usize,
        producer_id: RingPeerId,
    ) -> Result<Self> {
        assert!(capacity.is_power_of_two(), "capacity must be power of 2");
        assert!(
            slot_size > SLOT_LEN_PREFIX,
            "slot_size must exceed len prefix"
        );
        let total = HEADER_SIZE + (capacity as usize) * slot_size;

        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .with_context(|| format!("create_dir_all {}", parent.display()))?;
            }
        }
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)
            .with_context(|| format!("create ring file {}", path.display()))?;
        file.set_len(total as u64)?;
        let mut mmap = unsafe { MmapOptions::new().len(total).map_mut(&file)? };

        // Init header before reading it back.
        unsafe {
            let p = mmap.as_mut_ptr();
            (p as *mut u64).write_unaligned(capacity);
            (p.add(8) as *mut u64).write_unaligned(slot_size as u64);
            p.add(16).write(SCHEMA_V1);
            (p.add(17) as *mut u128).write_unaligned(producer_id.0);
        }

        let ring = Self::from_mmap(mmap, producer_id);
        (unsafe { &*ring.head }).store(0, Ordering::Relaxed);
        (unsafe { &*ring.tail }).store(0, Ordering::Relaxed);
        Ok(ring)
    }

    /// Open an existing ring file. Validates schema version + producer_id.
    pub(crate) fn open(path: &Path, expect_producer: RingPeerId) -> Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .with_context(|| format!("open ring file {}", path.display()))?;
        let len = file.metadata()?.len() as usize;
        if len < HEADER_SIZE {
            bail!("ring file too small: {}", len);
        }
        let mmap = unsafe { MmapOptions::new().len(len).map_mut(&file)? };

        let ptr = mmap.as_ptr();
        let version = unsafe { ptr.add(16).read() };
        if version != SCHEMA_V1 {
            bail!(
                "ring schema mismatch: got {}, expected {}",
                version,
                SCHEMA_V1
            );
        }
        let found_id = RingPeerId(unsafe { (ptr.add(17) as *const u128).read_unaligned() });
        if found_id != expect_producer {
            bail!(
                "ring producer mismatch: got {:x}, expected {:x}",
                found_id.0,
                expect_producer.0
            );
        }
        Ok(Self::from_mmap(mmap, expect_producer))
    }

    fn from_mmap(mmap: MmapMut, peer_id: RingPeerId) -> Self {
        let ptr = mmap.as_ptr() as *mut u8;
        let capacity = unsafe { (ptr as *const u64).read_unaligned() };
        let slot_size = unsafe { (ptr.add(8) as *const u64).read_unaligned() } as usize;
        let head = unsafe { ptr.add(128) as *const AtomicU64 };
        let tail = unsafe { ptr.add(256) as *const AtomicU64 };
        let base = unsafe { ptr.add(HEADER_SIZE) };
        Self {
            _mmap: mmap,
            capacity,
            mask: capacity.wrapping_sub(1),
            slot_size,
            base,
            head,
            tail,
            peer_id,
        }
    }

    pub(crate) fn capacity(&self) -> u64 {
        self.capacity
    }
    pub(crate) fn slot_size(&self) -> usize {
        self.slot_size
    }
    pub(crate) fn max_payload(&self) -> usize {
        self.slot_size - SLOT_LEN_PREFIX
    }

    /// Non-blocking push. Returns `Full` if no slot available, or
    /// `SlotTooSmall` if `bytes` exceeds `max_payload()`.
    #[inline]
    pub(crate) fn try_push(&self, bytes: &[u8]) -> std::result::Result<(), RingError> {
        let max = self.max_payload();
        if bytes.len() > max {
            return Err(RingError::SlotTooSmall {
                bytes: bytes.len(),
                max,
            });
        }
        let tail_atom = unsafe { &*self.tail };
        let head_atom = unsafe { &*self.head };
        let tail = tail_atom.load(Ordering::Relaxed);
        let head = head_atom.load(Ordering::Acquire);
        if tail.wrapping_sub(head) >= self.capacity {
            return Err(RingError::Full {
                tail,
                head,
                capacity: self.capacity,
            });
        }
        let idx = (tail & self.mask) as usize;
        let slot_ptr = unsafe { self.base.add(idx * self.slot_size) };
        unsafe {
            (slot_ptr as *mut u32).write_unaligned(bytes.len() as u32);
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                slot_ptr.add(SLOT_LEN_PREFIX),
                bytes.len(),
            );
        }
        tail_atom.store(tail.wrapping_add(1), Ordering::Release);
        Ok(())
    }

    /// Non-blocking pop. Overwrites `dst` with the next message, or returns
    /// `None` when empty.
    #[inline]
    pub(crate) fn try_pop_into(&self, dst: &mut Vec<u8>) -> Option<usize> {
        let tail_atom = unsafe { &*self.tail };
        let head_atom = unsafe { &*self.head };
        let head = head_atom.load(Ordering::Relaxed);
        let tail = tail_atom.load(Ordering::Acquire);
        if head == tail {
            return None;
        }
        let idx = (head & self.mask) as usize;
        let slot_ptr = unsafe { self.base.add(idx * self.slot_size) };
        let len = unsafe { (slot_ptr as *const u32).read_unaligned() } as usize;
        dst.clear();
        dst.reserve(len);
        unsafe {
            std::ptr::copy_nonoverlapping(slot_ptr.add(SLOT_LEN_PREFIX), dst.as_mut_ptr(), len);
            dst.set_len(len);
        }
        head_atom.store(head.wrapping_add(1), Ordering::Release);
        Some(len)
    }

    /// Spin-then-yield loop around `try_push`. Phase 1 hot-spins for up to
    /// 10µs, phase 2 yields the thread, overall bounded by `timeout`. On
    /// timeout returns `RingError::Full` with the last observed head/tail.
    pub(crate) fn push_spin(
        &self,
        bytes: &[u8],
        timeout: std::time::Duration,
    ) -> std::result::Result<(), RingError> {
        let deadline = std::time::Instant::now() + timeout;
        let hot_spin_until = std::time::Instant::now() + std::time::Duration::from_micros(10);
        loop {
            match self.try_push(bytes) {
                Ok(()) => return Ok(()),
                Err(e @ RingError::SlotTooSmall { .. }) => return Err(e),
                Err(e @ RingError::Full { .. }) => {
                    let now = std::time::Instant::now();
                    if now >= deadline {
                        return Err(e);
                    }
                    if now < hot_spin_until {
                        std::hint::spin_loop();
                    } else {
                        std::thread::yield_now();
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;
    use std::time::Duration;
    use tempfile::TempDir;

    #[test]
    fn create_and_open_round_trip_header() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("ring.shm");
        let id = RingPeerId(0xDEAD_BEEF_CAFE_F00D_0011_2233_4455_6677u128);

        let r = Ring::create(&path, 64, 128, id).expect("create");
        assert_eq!(r.capacity(), 64);
        assert_eq!(r.slot_size(), 128);
        drop(r);

        let r2 = Ring::open(&path, id).expect("open");
        assert_eq!(r2.capacity(), 64);
        assert_eq!(r2.slot_size(), 128);
    }

    #[test]
    fn open_rejects_wrong_producer_id() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("ring.shm");
        Ring::create(&path, 16, 64, RingPeerId(1)).unwrap();
        let err = Ring::open(&path, RingPeerId(2)).unwrap_err();
        assert!(err.to_string().contains("producer mismatch"));
    }

    #[test]
    fn try_push_then_try_pop_round_trips() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("ring.shm");
        let r = Ring::create(&path, 16, 128, RingPeerId(42)).unwrap();

        assert!(r.try_push(b"hello").is_ok());
        assert!(r.try_push(b"world").is_ok());

        let mut out = Vec::with_capacity(128);
        assert_eq!(r.try_pop_into(&mut out), Some(5));
        assert_eq!(&out[..], b"hello");
        assert_eq!(r.try_pop_into(&mut out), Some(5));
        assert_eq!(&out[..], b"world");
        assert_eq!(r.try_pop_into(&mut out), None);
    }

    #[test]
    fn try_push_rejects_oversized_payload() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("ring.shm");
        let r = Ring::create(&path, 16, 64, RingPeerId(1)).unwrap();
        // slot_size=64, so max_payload = 60.
        let too_big = vec![0u8; 61];
        assert!(matches!(
            r.try_push(&too_big),
            Err(RingError::SlotTooSmall { .. })
        ));
    }

    #[test]
    fn push_spin_blocks_until_consumer_drains() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("ring.shm");
        let r = std::sync::Arc::new(Ring::create(&path, 2, 64, RingPeerId(1)).unwrap());
        // Fill the 2-slot ring.
        r.try_push(b"a").unwrap();
        r.try_push(b"b").unwrap();

        let r2 = r.clone();
        let consumer = thread::spawn(move || {
            thread::sleep(Duration::from_millis(50));
            let mut buf = Vec::new();
            r2.try_pop_into(&mut buf);
        });

        // Should block ~50ms, succeed.
        let start = std::time::Instant::now();
        r.push_spin(b"c", Duration::from_secs(1))
            .expect("push should eventually succeed");
        assert!(start.elapsed() >= Duration::from_millis(40));
        consumer.join().unwrap();
    }

    #[test]
    fn push_spin_times_out() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("ring.shm");
        let r = Ring::create(&path, 1, 64, RingPeerId(1)).unwrap();
        r.try_push(b"a").unwrap();
        let err = r.push_spin(b"b", Duration::from_millis(30)).unwrap_err();
        assert!(matches!(err, RingError::Full { .. }));
    }

    #[cfg(feature = "shm-loom")]
    mod loom_tests {
        // loom substitutes its own AtomicU64; we can't use the mmap path
        // under loom, so we exercise only the head/tail protocol on a
        // fixed-size array.
        use loom::sync::atomic::{AtomicU64, Ordering};
        use loom::thread;
        use std::sync::Arc;

        #[test]
        fn spsc_head_tail_never_skips_a_slot() {
            loom::model(|| {
                const CAP: u64 = 4;
                let head = Arc::new(AtomicU64::new(0));
                let tail = Arc::new(AtomicU64::new(0));
                let produced = Arc::new(loom::sync::Mutex::new(Vec::<u64>::new()));
                let consumed = Arc::new(loom::sync::Mutex::new(Vec::<u64>::new()));

                let (h, t, p) = (head.clone(), tail.clone(), produced.clone());
                let prod = thread::spawn(move || {
                    for v in 0..3u64 {
                        loop {
                            let tv = t.load(Ordering::Relaxed);
                            let hv = h.load(Ordering::Acquire);
                            if tv.wrapping_sub(hv) < CAP {
                                p.lock().unwrap().push(v);
                                t.store(tv.wrapping_add(1), Ordering::Release);
                                break;
                            }
                            loom::thread::yield_now();
                        }
                    }
                });

                let (h, t, c) = (head.clone(), tail.clone(), consumed.clone());
                let cons = thread::spawn(move || {
                    let mut got = 0;
                    while got < 3 {
                        let hv = h.load(Ordering::Relaxed);
                        let tv = t.load(Ordering::Acquire);
                        if hv != tv {
                            c.lock().unwrap().push(got as u64);
                            h.store(hv.wrapping_add(1), Ordering::Release);
                            got += 1;
                        } else {
                            loom::thread::yield_now();
                        }
                    }
                });

                prod.join().unwrap();
                cons.join().unwrap();
                assert_eq!(*produced.lock().unwrap(), vec![0, 1, 2]);
                assert_eq!(consumed.lock().unwrap().len(), 3);
            });
        }
    }
}
