// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "shm")]

//! Spec §6 — multi-transport routing with shm + tcp co-registered.
//!
//! When a node advertises both `shm` and `tcp` endpoints, the `VeloBackend`
//! peer-selection logic must:
//!
//! * Prefer `shm` for a same-host, same-uid peer (shm wins on priority).
//! * Fall back to `tcp` when the peer's shm entry advertises a different host
//!   (shm's `register()` returns [`TransportError::LocalityMismatch`], so shm
//!   is dropped from the per-peer primary/alternatives set and `tcp` becomes
//!   the only compatible transport).
//! * Fall back to `tcp` when the peer advertises no `shm` entry at all.
//!
//! Observable signal: [`VeloBackend::send_message_with_transport`] with the
//! explicit `TransportKey::from("shm")` is accepted only for peers where shm
//! registration succeeded. Case A asserts shm-requested sends succeed and the
//! server observes the frame; cases B and C assert shm-requested sends return
//! [`VeloBackendError::NoCompatibleTransports`] while a plain `send_message`
//! (which routes via the primary — tcp for these peers) still delivers.
//!
//! This test exercises the routing at the `velo-transports::VeloBackend`
//! layer, which is exactly where peer selection happens. Higher layers
//! (`velo-messenger::Messenger`) delegate registration to the backend.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use tempfile::TempDir;
use velo_transports::shm::ShmTransportBuilder;
use velo_transports::tcp::TcpTransportBuilder;
use velo_transports::{
    MessageType, PeerInfo, Transport, TransportErrorHandler, TransportKey, VeloBackend,
    VeloBackendError, WorkerAddress,
};

struct NoopErr;
impl TransportErrorHandler for NoopErr {
    fn on_error(&self, _h: Bytes, _p: Bytes, err: String) {
        panic!("unexpected transport error: {}", err);
    }
}

/// Build a `VeloBackend` with shm + tcp co-registered. Priority order is
/// `[shm, tcp]` so that shm wins when both are compatible.
async fn build_backend(
    shm_socket: std::path::PathBuf,
) -> (Arc<VeloBackend>, velo_transports::DataStreams) {
    let shm = Arc::new(
        ShmTransportBuilder::new()
            .bootstrap_socket_path(shm_socket)
            .stale_after(Duration::from_secs(30))
            .heartbeat_interval(Duration::from_millis(500))
            .build()
            .unwrap(),
    );
    let tcp_listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let tcp = Arc::new(
        TcpTransportBuilder::new()
            .from_listener(tcp_listener)
            .unwrap()
            .build()
            .unwrap(),
    );

    let (backend, streams) = VeloBackend::new(
        vec![
            shm.clone() as Arc<dyn Transport>,
            tcp.clone() as Arc<dyn Transport>,
        ],
        None,
    )
    .await
    .unwrap();
    // Make shm the highest priority so that — when compatible — it is chosen
    // as primary. TCP is the fallback.
    backend
        .set_transport_priority(vec![TransportKey::from("shm"), TransportKey::from("tcp")])
        .unwrap();
    (Arc::new(backend), streams)
}

/// Decode a `WorkerAddress`, mutate/remove keys, re-encode.
fn mutate_address<F: FnOnce(&mut HashMap<String, Vec<u8>>)>(
    addr: &WorkerAddress,
    f: F,
) -> WorkerAddress {
    let mut map: HashMap<String, Vec<u8>> = rmp_serde::from_slice(addr.as_bytes()).unwrap();
    f(&mut map);
    WorkerAddress::from_encoded(rmp_serde::to_vec(&map).unwrap())
}

// ---------------------------------------------------------------------------
// Case A: same-host peer with valid shm + tcp entries → shm wins.
// ---------------------------------------------------------------------------
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn shm_tcp_case_a_same_host_uses_shm() {
    let dir = TempDir::new().unwrap();
    let (server, server_streams) = build_backend(dir.path().join("server.sock")).await;
    let (client, _client_streams) = build_backend(dir.path().join("client.sock")).await;

    // Both sides must know each other (shm handshake is bidirectional, and
    // the TCP path only needs the client's view of the server).
    server.register_peer(client.peer_info()).unwrap();
    client.register_peer(server.peer_info()).unwrap();

    // Let shm bootstrap listeners settle.
    tokio::time::sleep(Duration::from_millis(200)).await;

    // Observable 1: shm-explicit send succeeds → shm was kept in the
    // per-peer compatible set.
    client
        .send_message_with_transport(
            server.instance_id(),
            Bytes::from_static(b"hdr-A"),
            Bytes::from_static(b"pay-A"),
            MessageType::Message,
            Arc::new(NoopErr),
            TransportKey::from("shm"),
        )
        .expect("case A: shm-requested send must succeed (shm is compatible)");

    // Observable 2: the server actually receives the frame on its shared
    // DataStreams (proving end-to-end routing, not just registration).
    let (hdr, pay) = tokio::time::timeout(
        Duration::from_secs(5),
        server_streams.message_stream.recv_async(),
    )
    .await
    .expect("case A: timed out waiting for server-side frame")
    .expect("case A: server channel closed");
    assert_eq!(&hdr[..], b"hdr-A");
    assert_eq!(&pay[..], b"pay-A");

    // Observable 3: the backend's primary for this peer is shm (not tcp).
    // send_message (no explicit transport) routes via primary; we cannot
    // read the DashMap directly from the integration test, but the positive
    // shm send above combined with priority=[shm,tcp] guarantees primary=shm.
}

// ---------------------------------------------------------------------------
// Case B: peer advertises shm with the wrong host → shm rejects with
// LocalityMismatch, tcp carries the traffic.
// ---------------------------------------------------------------------------
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn shm_tcp_case_b_wrong_host_falls_back_to_tcp() {
    let dir = TempDir::new().unwrap();
    let (server, server_streams) = build_backend(dir.path().join("server.sock")).await;
    let (client, _client_streams) = build_backend(dir.path().join("client.sock")).await;

    // Normal server→client registration so the server can accept the tcp
    // connection that the client will open.
    server.register_peer(client.peer_info()).unwrap();

    // Mutate the server's address: flip the shm "host" entry to a value
    // that is not our hostname. The tcp entry is untouched.
    let bad_addr = mutate_address(server.peer_info().worker_address(), |m| {
        m.insert("host".into(), b"not-our-host".to_vec());
    });
    let bad_peer = PeerInfo::new(server.instance_id(), bad_addr);
    client
        .register_peer(bad_peer)
        .expect("case B: tcp must still accept — only shm should reject");

    tokio::time::sleep(Duration::from_millis(200)).await;

    // Observable 1: shm-explicit send must fail — shm was NOT kept in this
    // peer's compatible set because shm.register() returned LocalityMismatch.
    let shm_err = client
        .send_message_with_transport(
            server.instance_id(),
            Bytes::new(),
            Bytes::new(),
            MessageType::Message,
            Arc::new(NoopErr),
            TransportKey::from("shm"),
        )
        .expect_err("case B: shm must be rejected from this peer's compatible set");
    let root = shm_err
        .downcast_ref::<VeloBackendError>()
        .expect("case B: error must be VeloBackendError");
    assert!(
        matches!(root, VeloBackendError::NoCompatibleTransports),
        "case B: unexpected error variant: {:?}",
        root
    );

    // Observable 2: the default `send_message` (primary = tcp for this peer)
    // delivers the frame.
    client
        .send_message(
            server.instance_id(),
            Bytes::from_static(b"hdr-B"),
            Bytes::from_static(b"pay-B"),
            MessageType::Message,
            Arc::new(NoopErr),
        )
        .expect("case B: tcp fallback send must succeed");

    let (hdr, pay) = tokio::time::timeout(
        Duration::from_secs(5),
        server_streams.message_stream.recv_async(),
    )
    .await
    .expect("case B: timed out waiting for tcp-delivered frame")
    .expect("case B: server channel closed");
    assert_eq!(&hdr[..], b"hdr-B");
    assert_eq!(&pay[..], b"pay-B");
}

// ---------------------------------------------------------------------------
// Case C: peer advertises tcp only (no shm entry) → tcp is the only option.
// ---------------------------------------------------------------------------
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn shm_tcp_case_c_no_shm_entry_uses_tcp() {
    let dir = TempDir::new().unwrap();
    let (server, server_streams) = build_backend(dir.path().join("server.sock")).await;
    let (client, _client_streams) = build_backend(dir.path().join("client.sock")).await;

    server.register_peer(client.peer_info()).unwrap();

    // Strip the shm/host/uid entries, leaving only the tcp endpoint.
    let tcp_only = mutate_address(server.peer_info().worker_address(), |m| {
        m.remove("shm");
        m.remove("host");
        m.remove("uid");
    });
    let tcp_only_peer = PeerInfo::new(server.instance_id(), tcp_only);
    client
        .register_peer(tcp_only_peer)
        .expect("case C: tcp-only peer must register");

    tokio::time::sleep(Duration::from_millis(200)).await;

    // shm-explicit send must fail — shm was never registered for this peer.
    let shm_err = client
        .send_message_with_transport(
            server.instance_id(),
            Bytes::new(),
            Bytes::new(),
            MessageType::Message,
            Arc::new(NoopErr),
            TransportKey::from("shm"),
        )
        .expect_err("case C: shm must not be available for a tcp-only peer");
    let root = shm_err
        .downcast_ref::<VeloBackendError>()
        .expect("case C: error must be VeloBackendError");
    assert!(
        matches!(root, VeloBackendError::NoCompatibleTransports),
        "case C: unexpected error variant: {:?}",
        root
    );

    client
        .send_message(
            server.instance_id(),
            Bytes::from_static(b"hdr-C"),
            Bytes::from_static(b"pay-C"),
            MessageType::Message,
            Arc::new(NoopErr),
        )
        .expect("case C: tcp send must succeed");

    let (hdr, pay) = tokio::time::timeout(
        Duration::from_secs(5),
        server_streams.message_stream.recv_async(),
    )
    .await
    .expect("case C: timed out waiting for tcp-delivered frame")
    .expect("case C: server channel closed");
    assert_eq!(&hdr[..], b"hdr-C");
    assert_eq!(&pay[..], b"pay-C");
}
