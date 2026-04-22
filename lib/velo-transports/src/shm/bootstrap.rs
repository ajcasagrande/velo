// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! UDS bootstrap protocol for the shm transport.
//!
//! Each ShmTransport instance owns one UnixListener. First time peer A
//! wants to send to peer B, A connects to B's UDS, sends a `Hello`
//! message carrying A's InstanceId + ring file path, and receives B's
//! `Hello` back with B's ring path. Both then pass FDs via SCM_RIGHTS and
//! mmap each other's rings.
//!
//! Wire format on the UDS (not related to the data-plane TcpFrameCodec):
//!
//!   [u8 frame_type][u32 BE len][payload u8*len]
//!
//! Frame types:
//!   0x01 = Hello { instance_id: u128, ring_path: String }
//!   0x02 = Bye (no payload)
//!   0x03 = Heartbeat (no payload)

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};

pub(crate) const FRAME_HELLO: u8 = 0x01;
pub(crate) const FRAME_BYE: u8 = 0x02;
pub(crate) const FRAME_HEARTBEAT: u8 = 0x03;
pub(crate) const MAX_FRAME_LEN: u32 = 64 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub(crate) struct HelloFrame {
    /// Instance ID of the sender.
    pub instance_id: u128,
    /// Path to sender's ring file (absolute).
    pub ring_path: String,
    /// Ring capacity (slot count).
    pub ring_capacity: u64,
    /// Ring slot size in bytes.
    pub ring_slot_size: u64,
}

pub(crate) fn encode_hello(h: &HelloFrame) -> Result<Vec<u8>> {
    let body = rmp_serde::to_vec(h).context("serialize HelloFrame")?;
    if body.len() as u32 > MAX_FRAME_LEN {
        bail!("HelloFrame too large: {}", body.len());
    }
    let mut out = Vec::with_capacity(1 + 4 + body.len());
    out.push(FRAME_HELLO);
    out.extend_from_slice(&(body.len() as u32).to_be_bytes());
    out.extend_from_slice(&body);
    Ok(out)
}

pub(crate) fn decode_hello(bytes: &[u8]) -> Result<HelloFrame> {
    rmp_serde::from_slice(bytes).context("deserialize HelloFrame")
}

use tokio::io::{AsyncReadExt, AsyncWriteExt};

/// Write one Hello frame to a UDS or duplex stream.
pub(crate) async fn write_hello<W: AsyncWriteExt + Unpin>(
    writer: &mut W,
    hello: &HelloFrame,
) -> Result<()> {
    let bytes = encode_hello(hello)?;
    writer.write_all(&bytes).await.context("write Hello")?;
    writer.flush().await.context("flush Hello")?;
    Ok(())
}

/// Read one Hello frame. Validates frame type + length before decoding.
pub(crate) async fn read_hello<R: AsyncReadExt + Unpin>(
    reader: &mut R,
) -> Result<HelloFrame> {
    let ty = reader.read_u8().await.context("read frame type")?;
    if ty != FRAME_HELLO {
        bail!("expected Hello (0x01), got 0x{:02x}", ty);
    }
    let len = reader.read_u32().await.context("read frame len")?;
    if len > MAX_FRAME_LEN {
        bail!("Hello body too large: {}", len);
    }
    let mut body = vec![0u8; len as usize];
    reader.read_exact(&mut body).await.context("read Hello body")?;
    decode_hello(&body)
}

/// Write a single-byte control frame (Heartbeat or Bye, no body).
pub(crate) async fn write_control<W: AsyncWriteExt + Unpin>(
    writer: &mut W,
    frame_type: u8,
) -> Result<()> {
    writer.write_all(&[frame_type]).await.context("write control")?;
    writer.flush().await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hello_frame_round_trips() {
        let h = HelloFrame {
            instance_id: 0xDEADBEEF,
            ring_path: "/dev/shm/velo-shm-1000/abc.ring".into(),
            ring_capacity: 4096,
            ring_slot_size: 4096,
        };
        let bytes = encode_hello(&h).unwrap();
        assert_eq!(bytes[0], FRAME_HELLO);
        let body_len = u32::from_be_bytes([bytes[1], bytes[2], bytes[3], bytes[4]]);
        let body = &bytes[5..5 + body_len as usize];
        let back = decode_hello(body).unwrap();
        assert_eq!(back, h);
    }

    #[tokio::test]
    async fn read_write_hello_over_pipe() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let (mut a, mut b) = tokio::io::duplex(8192);

        let h = HelloFrame {
            instance_id: 42,
            ring_path: "/tmp/x.ring".into(),
            ring_capacity: 128,
            ring_slot_size: 256,
        };

        write_hello(&mut a, &h).await.unwrap();
        a.shutdown().await.unwrap();

        let back = read_hello(&mut b).await.unwrap();
        assert_eq!(back, h);
    }
}
