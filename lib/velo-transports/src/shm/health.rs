// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Heartbeat + crash detection for ShmTransport.
//!
//! Every `interval` seconds, the sender writes a single Heartbeat byte
//! over the bootstrap UDS. The receiver's read-loop updates
//! `last_heartbeat_ns` on any frame (Hello / Heartbeat / Bye). A
//! separate watchdog task checks periodically that last_heartbeat_ns is
//! within `stale_after` of now; if not, cancels the connection's
//! CancellationToken so writer+reader tasks exit.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use tokio_util::sync::CancellationToken;
use tracing::{debug, warn};

#[derive(Debug)]
pub(crate) struct ConnHealth {
    pub last_heartbeat_ns: AtomicU64,
}

impl ConnHealth {
    pub fn new() -> Self {
        Self {
            last_heartbeat_ns: AtomicU64::new(now_ns()),
        }
    }
    pub fn touch(&self) {
        self.last_heartbeat_ns.store(now_ns(), Ordering::Relaxed);
    }
    pub fn seconds_since_heartbeat(&self) -> f64 {
        let then = self.last_heartbeat_ns.load(Ordering::Relaxed);
        let now = now_ns();
        now.saturating_sub(then) as f64 / 1e9
    }
}

fn now_ns() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
}

/// Periodically send Heartbeat over the write half of the bootstrap UDS.
pub(crate) async fn heartbeat_sender(
    mut write: tokio::net::unix::OwnedWriteHalf,
    interval: Duration,
    cancel: CancellationToken,
) {
    use tokio::io::AsyncWriteExt;
    let mut ticker = tokio::time::interval(interval);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    loop {
        tokio::select! {
            _ = cancel.cancelled() => return,
            _ = ticker.tick() => {
                // Write a single Heartbeat byte. Flush to push it out.
                if let Err(e) = write.write_all(&[super::bootstrap::FRAME_HEARTBEAT]).await {
                    warn!("heartbeat write failed, cancelling: {}", e);
                    cancel.cancel();
                    return;
                }
                if let Err(e) = write.flush().await {
                    warn!("heartbeat flush failed, cancelling: {}", e);
                    cancel.cancel();
                    return;
                }
            }
        }
    }
}

/// Read Heartbeat/Bye frames on the read half of the bootstrap UDS,
/// updating `ConnHealth` and/or cancelling the connection as appropriate.
pub(crate) async fn heartbeat_receiver(
    mut read: tokio::net::unix::OwnedReadHalf,
    health: Arc<ConnHealth>,
    cancel: CancellationToken,
) {
    use tokio::io::AsyncReadExt;
    use super::bootstrap::{FRAME_BYE, FRAME_HEARTBEAT};

    let mut byte = [0u8; 1];
    loop {
        let read_res = tokio::select! {
            _ = cancel.cancelled() => return,
            res = read.read_exact(&mut byte) => res,
        };
        match read_res {
            Ok(_) => match byte[0] {
                FRAME_HEARTBEAT => {
                    health.touch();
                    debug!("peer heartbeat received");
                }
                FRAME_BYE => {
                    debug!("peer sent Bye, cancelling connection");
                    cancel.cancel();
                    return;
                }
                other => {
                    warn!("unexpected control frame 0x{:02x}, cancelling", other);
                    cancel.cancel();
                    return;
                }
            },
            Err(e) => {
                debug!("UDS read ended: {} — cancelling connection", e);
                cancel.cancel();
                return;
            }
        }
    }
}

/// Watchdog: if we haven't seen a Heartbeat in `stale_after`, cancel.
pub(crate) async fn heartbeat_watchdog(
    health: Arc<ConnHealth>,
    stale_after: Duration,
    cancel: CancellationToken,
) {
    let mut ticker = tokio::time::interval(stale_after / 4);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    let deadline_secs = stale_after.as_secs_f64();
    loop {
        tokio::select! {
            _ = cancel.cancelled() => return,
            _ = ticker.tick() => {
                let elapsed = health.seconds_since_heartbeat();
                if elapsed > deadline_secs {
                    warn!("peer unresponsive for {:.1}s, cancelling connection", elapsed);
                    cancel.cancel();
                    return;
                }
                debug!("peer heartbeat {:.1}s ago (deadline {:.1}s)", elapsed, deadline_secs);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[tokio::test]
    async fn watchdog_cancels_when_stale() {
        let health = Arc::new(ConnHealth::new());
        let cancel = CancellationToken::new();
        let c = cancel.clone();
        let h = health.clone();
        tokio::spawn(heartbeat_watchdog(h, Duration::from_millis(100), c));

        // Don't call touch — allow it to go stale.
        let start = Instant::now();
        cancel.cancelled().await;
        assert!(start.elapsed() >= Duration::from_millis(80));
        assert!(start.elapsed() <= Duration::from_millis(500));
    }

    #[tokio::test]
    async fn watchdog_stays_alive_when_touched() {
        let health = Arc::new(ConnHealth::new());
        let cancel = CancellationToken::new();
        let c = cancel.clone();
        let h = health.clone();
        tokio::spawn(heartbeat_watchdog(h.clone(), Duration::from_millis(200), c));

        // Touch every 50ms for 500ms.
        for _ in 0..10 {
            tokio::time::sleep(Duration::from_millis(50)).await;
            h.touch();
        }
        assert!(!cancel.is_cancelled());
    }
}
