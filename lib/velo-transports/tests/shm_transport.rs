// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "shm")]

//! Integration tests for ShmTransport: two transports in one process.

use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use tempfile::TempDir;
use velo_transports::shm::ShmTransportBuilder;
use velo_transports::{
    MessageType, PeerInfo, ShutdownState, Transport, TransportAdapter, TransportError,
    TransportErrorHandler,
};

/// Build a `PeerInfo` from an ShmTransport's advertised address and its
/// builder-assigned `our_instance_id`. ShmTransport doesn't expose
/// `peer_info()` (unlike VeloBackend); its `start()` asserts the supplied
/// instance_id equals `our_instance_id()`, so we must thread that through.
fn shm_peer_info(t: &velo_transports::shm::ShmTransport) -> PeerInfo {
    PeerInfo::new(t.our_instance_id(), t.address())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn shm_send_round_trip() {
    let dir = TempDir::new().unwrap();

    let a = Arc::new(
        ShmTransportBuilder::new()
            .bootstrap_socket_path(dir.path().join("a.sock"))
            .ring_capacity(64)
            .ring_slot_size(1024)
            .stale_after(Duration::from_secs(30))
            .heartbeat_interval(Duration::from_millis(200))
            .build()
            .unwrap(),
    );
    let b = Arc::new(
        ShmTransportBuilder::new()
            .bootstrap_socket_path(dir.path().join("b.sock"))
            .ring_capacity(64)
            .ring_slot_size(1024)
            .stale_after(Duration::from_secs(30))
            .heartbeat_interval(Duration::from_millis(200))
            .build()
            .unwrap(),
    );

    let a_peer = shm_peer_info(&a);
    let b_peer = shm_peer_info(&b);

    a.register(b_peer.clone()).unwrap();
    b.register(a_peer.clone()).unwrap();

    // TransportAdapter uses flume::Sender<(Bytes, Bytes)> — the router
    // inside shm::transport::start() fans frames out by MessageType into
    // these three streams.
    let (a_msg_tx, _a_msg_rx) = flume::bounded::<(Bytes, Bytes)>(64);
    let (a_resp_tx, _a_resp_rx) = flume::bounded::<(Bytes, Bytes)>(64);
    let (a_evt_tx, _a_evt_rx) = flume::bounded::<(Bytes, Bytes)>(64);
    let (b_msg_tx, b_msg_rx) = flume::bounded::<(Bytes, Bytes)>(64);
    let (b_resp_tx, _b_resp_rx) = flume::bounded::<(Bytes, Bytes)>(64);
    let (b_evt_tx, _b_evt_rx) = flume::bounded::<(Bytes, Bytes)>(64);

    let ss_a = ShutdownState::new();
    let ss_b = ShutdownState::new();
    let a_adapter = TransportAdapter {
        message_stream: a_msg_tx,
        response_stream: a_resp_tx,
        event_stream: a_evt_tx,
        shutdown_state: ss_a,
    };
    let b_adapter = TransportAdapter {
        message_stream: b_msg_tx,
        response_stream: b_resp_tx,
        event_stream: b_evt_tx,
        shutdown_state: ss_b,
    };

    let rt = tokio::runtime::Handle::current();
    let a_start = a.clone();
    let b_start = b.clone();
    let a_instance = a.our_instance_id();
    let b_instance = b.our_instance_id();
    let rt1 = rt.clone();
    let rt2 = rt.clone();
    tokio::spawn(async move {
        let _ = a_start.start(a_instance, a_adapter, rt1).await;
    });
    tokio::spawn(async move {
        let _ = b_start.start(b_instance, b_adapter, rt2).await;
    });

    // Let accept loops come up.
    tokio::time::sleep(Duration::from_millis(200)).await;

    struct PanicOnErr;
    impl TransportErrorHandler for PanicOnErr {
        fn on_error(&self, _h: Bytes, _p: Bytes, err: String) {
            panic!("transport error: {}", err);
        }
    }
    let handler: Arc<dyn TransportErrorHandler> = Arc::new(PanicOnErr);

    a.send_message(
        b.our_instance_id(),
        Bytes::from_static(b"hdr"),
        Bytes::from_static(b"payload"),
        MessageType::Message,
        handler.clone(),
    );

    let received =
        tokio::time::timeout(Duration::from_secs(5), b_msg_rx.recv_async())
            .await
            .expect("timeout waiting for frame");
    let (hdr, pl) = received.expect("channel closed");
    assert_eq!(&hdr[..], b"hdr");
    assert_eq!(&pl[..], b"payload");
}

#[tokio::test(flavor = "multi_thread")]
async fn shm_register_rejects_wrong_host() {
    let dir = TempDir::new().unwrap();
    let t = ShmTransportBuilder::new()
        .bootstrap_socket_path(dir.path().join("t.sock"))
        .build()
        .unwrap();

    use std::collections::HashMap;
    let mut entries: HashMap<String, Vec<u8>> = HashMap::new();
    entries.insert("shm".into(), b"/tmp/fake".to_vec());
    entries.insert("host".into(), b"SOMEONE-ELSE".to_vec());
    entries.insert("uid".into(), b"99999".to_vec());
    let bad_addr = velo_transports::WorkerAddress::from_encoded(
        rmp_serde::to_vec(&entries).unwrap(),
    );
    let peer = PeerInfo::new(velo_transports::InstanceId::new_v4(), bad_addr);

    let err = t.register(peer).unwrap_err();
    assert!(matches!(err, TransportError::LocalityMismatch));
}
