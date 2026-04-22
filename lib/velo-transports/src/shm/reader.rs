// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Per-connection reader task for ShmTransport.
//!
//! Pops whole frames out of the peer-owned ring (each ring slot already
//! contains one complete, length-prefixed frame), feeds the bytes through
//! `TcpFrameCodec::decode` to split into (MessageType, header, payload),
//! and forwards via a channel to the transport backend.

use std::time::Duration;

use bytes::{Bytes, BytesMut};
use tokio::sync::mpsc;
use tokio_util::codec::Decoder;
use tokio_util::sync::CancellationToken;
use tracing::error;

use super::ring::Ring;
use crate::MessageType;
use crate::tcp::TcpFrameCodec;

pub(crate) type DecodedFrame = (MessageType, Bytes, Bytes);

const IDLE_SLEEP: Duration = Duration::from_micros(500);

pub(crate) async fn reader_task(
    ring: Ring,
    frame_sink: mpsc::Sender<DecodedFrame>,
    cancel: CancellationToken,
) {
    let mut codec = TcpFrameCodec::new();
    let mut scratch: Vec<u8> = Vec::with_capacity(4096);
    let mut buf = BytesMut::with_capacity(8192);

    loop {
        if cancel.is_cancelled() {
            return;
        }
        match ring.try_pop_into(&mut scratch) {
            Some(_n) => {
                buf.extend_from_slice(&scratch);
                loop {
                    match codec.decode(&mut buf) {
                        Ok(Some(frame)) => {
                            if frame_sink.send(frame).await.is_err() {
                                return;
                            }
                        }
                        Ok(None) => break,
                        Err(e) => {
                            error!("shm reader decode error: {}", e);
                            return;
                        }
                    }
                }
            }
            None => {
                // Ring empty — brief async sleep to avoid pegging CPU. In
                // a hot workload this rarely fires because the next pop
                // will find data. For idle periods this keeps us polite.
                tokio::select! {
                    _ = cancel.cancelled() => return,
                    _ = tokio::time::sleep(IDLE_SLEEP) => {}
                }
            }
        }
    }
}
