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
pub(crate) async fn read_hello<R: AsyncReadExt + Unpin>(reader: &mut R) -> Result<HelloFrame> {
    let ty = reader.read_u8().await.context("read frame type")?;
    if ty != FRAME_HELLO {
        bail!("expected Hello (0x01), got 0x{:02x}", ty);
    }
    let len = reader.read_u32().await.context("read frame len")?;
    if len > MAX_FRAME_LEN {
        bail!("Hello body too large: {}", len);
    }
    let mut body = vec![0u8; len as usize];
    reader
        .read_exact(&mut body)
        .await
        .context("read Hello body")?;
    decode_hello(&body)
}

/// Write a single-byte control frame (Heartbeat or Bye, no body).
pub(crate) async fn write_control<W: AsyncWriteExt + Unpin>(
    writer: &mut W,
    frame_type: u8,
) -> Result<()> {
    writer
        .write_all(&[frame_type])
        .await
        .context("write control")?;
    writer.flush().await?;
    Ok(())
}

use nix::sys::socket::{ControlMessage, ControlMessageOwned, MsgFlags, recvmsg, sendmsg};
use std::io::{IoSlice, IoSliceMut};
use std::os::fd::RawFd;
/// Send one file descriptor over a UDS via SCM_RIGHTS. The UDS must be
/// SOCK_STREAM or SOCK_SEQPACKET. Sends one dummy byte (required by
/// SCM_RIGHTS — can't send a zero-byte message with ancillary data).
pub(crate) fn send_fd(sock_fd: RawFd, payload_fd: RawFd) -> Result<()> {
    let dummy = [0u8; 1];
    let iov = [IoSlice::new(&dummy)];
    let fds = [payload_fd];
    let cmsg = ControlMessage::ScmRights(&fds);
    sendmsg::<()>(sock_fd, &iov, &[cmsg], MsgFlags::empty(), None).context("sendmsg SCM_RIGHTS")?;
    Ok(())
}

/// Receive one file descriptor via SCM_RIGHTS. Consumes one dummy byte.
pub(crate) fn recv_fd(sock_fd: RawFd) -> Result<RawFd> {
    let mut dummy = [0u8; 1];
    let mut iov = [IoSliceMut::new(&mut dummy)];
    let mut cmsg_buf = nix::cmsg_space!(RawFd);
    let msg = recvmsg::<()>(sock_fd, &mut iov, Some(&mut cmsg_buf), MsgFlags::empty())
        .context("recvmsg SCM_RIGHTS")?;
    for cm in msg.cmsgs()? {
        if let ControlMessageOwned::ScmRights(fds) = cm {
            if let Some(&fd) = fds.first() {
                return Ok(fd);
            }
        }
    }
    bail!("no SCM_RIGHTS received");
}

use std::path::{Path, PathBuf};
use tokio::net::UnixStream;

use super::ring::{Ring, RingPeerId};
use crate::InstanceId;

/// Outgoing handshake: connect UDS, send Hello, receive Hello.
///
/// Each side creates its own "producer" ring file and opens the peer's.
/// Returns `(outbound, inbound, bootstrap_uds_stream, peer_id)`.
pub(crate) async fn connect_and_handshake(
    bootstrap_path: &Path,
    our_id: InstanceId,
    runtime_dir: &Path,
    ring_capacity: u64,
    ring_slot_size: usize,
) -> Result<(Ring, Ring, UnixStream, InstanceId)> {
    let mut uds = UnixStream::connect(bootstrap_path)
        .await
        .with_context(|| format!("connect bootstrap {}", bootstrap_path.display()))?;

    // Create our producer ring file. Use a unique path so concurrent
    // outbound handshakes don't collide.
    let our_ring_path = runtime_dir.join(format!(
        "{}-out-{}.ring",
        our_id,
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    let outbound = Ring::create(
        &our_ring_path,
        ring_capacity,
        ring_slot_size,
        RingPeerId(our_id.as_u128()),
    )?;

    // Send Hello.
    let hello = HelloFrame {
        instance_id: our_id.as_u128(),
        ring_path: our_ring_path.to_string_lossy().to_string(),
        ring_capacity,
        ring_slot_size: ring_slot_size as u64,
    };
    write_hello(&mut uds, &hello).await?;

    // Read peer's Hello.
    let peer_hello = read_hello(&mut uds).await?;
    let peer_id = InstanceId::from(uuid::Uuid::from_u128(peer_hello.instance_id));

    // Open the ring at peer's path for consumption.
    let inbound_path = PathBuf::from(&peer_hello.ring_path);
    let inbound = Ring::open(&inbound_path, RingPeerId(peer_hello.instance_id))?;

    Ok((outbound, inbound, uds, peer_id))
}

/// Incoming handshake (UDS already accepted by caller).
/// Returns `(outbound, inbound, bootstrap_uds_stream, peer_id)`.
pub(crate) async fn accept_and_handshake(
    mut uds: UnixStream,
    our_id: InstanceId,
    runtime_dir: &Path,
    ring_capacity: u64,
    ring_slot_size: usize,
) -> Result<(Ring, Ring, UnixStream, InstanceId)> {
    let peer_hello = read_hello(&mut uds).await?;
    let peer_id = InstanceId::from(uuid::Uuid::from_u128(peer_hello.instance_id));

    // Unique per-handshake path. A deterministic `{our_id}-to-{peer_id}.ring`
    // is unsafe under concurrent accepts from the same peer: the second
    // `Ring::create` truncates the file (OpenOptions::truncate(true) +
    // set_len(total)) while the previous connection's writer_task and the
    // peer's reader_task still hold mmaps into it — any slot access after
    // that point SIGBUSes. Matching the connect side's nanosecond-unique
    // suffix closes the race at the cost of one extra stale file on peer
    // reconnect (cleaned up with the runtime_dir).
    let our_ring_path = runtime_dir.join(format!(
        "{}-to-{}-{}.ring",
        our_id,
        peer_id,
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    let outbound = Ring::create(
        &our_ring_path,
        ring_capacity,
        ring_slot_size,
        RingPeerId(our_id.as_u128()),
    )?;

    let hello = HelloFrame {
        instance_id: our_id.as_u128(),
        ring_path: our_ring_path.to_string_lossy().to_string(),
        ring_capacity,
        ring_slot_size: ring_slot_size as u64,
    };
    write_hello(&mut uds, &hello).await?;

    let inbound = Ring::open(
        &PathBuf::from(&peer_hello.ring_path),
        RingPeerId(peer_hello.instance_id),
    )?;

    Ok((outbound, inbound, uds, peer_id))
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

    #[tokio::test]
    async fn scm_rights_fd_passes_across_uds_pair() {
        use std::os::fd::{AsRawFd, FromRawFd};
        use tokio::net::UnixStream;

        let (a, b) = UnixStream::pair().unwrap();

        let file = tempfile::NamedTempFile::new().unwrap();
        std::fs::write(file.path(), b"hello fd").unwrap();
        let sent_file = std::fs::File::open(file.path()).unwrap();
        let sent_fd = sent_file.as_raw_fd();

        let a_std = a.into_std().unwrap();
        tokio::task::spawn_blocking(move || {
            send_fd(a_std.as_raw_fd(), sent_fd).unwrap();
        })
        .await
        .unwrap();
        drop(sent_file);

        let b_std = b.into_std().unwrap();
        let received_fd = tokio::task::spawn_blocking(move || recv_fd(b_std.as_raw_fd()))
            .await
            .unwrap()
            .unwrap();

        // Read through the received FD to confirm it points to the same file.
        let mut f = unsafe { std::fs::File::from_raw_fd(received_fd) };
        let mut contents = String::new();
        std::io::Read::read_to_string(&mut f, &mut contents).unwrap();
        assert_eq!(contents, "hello fd");
    }
}
