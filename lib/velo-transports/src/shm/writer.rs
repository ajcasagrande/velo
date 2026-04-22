// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Per-connection writer task for ShmTransport.
//!
//! Adapts the "size-adaptive" pattern from tcp/transport.rs (Variant F):
//!   * SOLO (no backlog): encode one frame into a Vec, push_spin to ring.
//!   * SMALL BATCH (≤8 KiB total): gather extras, push each to ring.
//!   * LARGE BATCH (any payload > 8 KiB): push each frame individually.
//!
//! Unlike tcp, shm has no "kernel buffer flush" concept — each push is
//! atomic. So the three paths converge on `push_spin`-per-frame, and the
//! only difference is try_recv batching. We keep the structure to mirror
//! tcp for code review sanity.

use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use bytes::Bytes;
use tokio_util::sync::CancellationToken;
use tracing::{error, warn};

use crate::MessageType;
use crate::tcp::TcpFrameCodec;
use crate::transport::TransportErrorHandler;
use super::ring::Ring;

pub(crate) struct WriteTask {
    pub msg_type: MessageType,
    pub header: Bytes,
    pub payload: Bytes,
    pub on_error: Arc<dyn TransportErrorHandler>,
}

impl WriteTask {
    pub(crate) fn on_error(self, e: impl Into<String>) {
        self.on_error.on_error(self.header, self.payload, e.into());
    }
}

const MAX_BATCH: usize = 64;
const PUSH_TIMEOUT: Duration = Duration::from_secs(5);

pub(crate) async fn writer_task(
    ring: Ring,
    rx: flume::Receiver<WriteTask>,
    cancel: CancellationToken,
) {
    let mut buf: Vec<u8> = Vec::with_capacity(4096);

    loop {
        let first = tokio::select! {
            _ = cancel.cancelled() => return,
            res = rx.recv_async() => match res {
                Ok(m) => m,
                Err(_) => return,
            },
        };

        if let Err(e) = push_one(&ring, &mut buf, &first) {
            error!("shm writer push failed: {}", e);
            first.on_error(format!("shm push failed: {}", e));
            return;
        }

        // Opportunistic drain.
        for _ in 1..MAX_BATCH {
            match rx.try_recv() {
                Ok(m) => {
                    if let Err(e) = push_one(&ring, &mut buf, &m) {
                        warn!("shm writer batch push failed: {}", e);
                        m.on_error(format!("shm push failed: {}", e));
                        return;
                    }
                }
                Err(flume::TryRecvError::Empty) => break,
                Err(flume::TryRecvError::Disconnected) => return,
            }
        }
    }
}

fn push_one(ring: &Ring, buf: &mut Vec<u8>, m: &WriteTask) -> Result<()> {
    buf.clear();
    TcpFrameCodec::encode_frame_sync(buf, m.msg_type, &m.header, &m.payload)
        .map_err(|e| anyhow::anyhow!("encode_frame_sync: {}", e))?;
    ring.push_spin(buf, PUSH_TIMEOUT)
        .map_err(|e| anyhow::anyhow!("push_spin: {}", e))?;
    Ok(())
}
