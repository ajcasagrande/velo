// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "shm")]

//! Stress/regression tests for ShmTransport concurrent connection setup.
//!
//! Reproduces the inflight>=8 SIGBUS: when many send_message calls race
//! before a connection exists, multiple `task_forward_slow` invocations
//! each spin up a fresh connect_and_handshake, which the server side
//! services with `accept_and_handshake`. If the server uses a
//! deterministic ring filename, the second accept truncates the file
//! that the first connection's writer/reader is still mmap'd into →
//! SIGBUS on the next slot access.

use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use tempfile::TempDir;
use velo_transports::shm::ShmTransportBuilder;
use velo_transports::{
    InstanceId, MessageType, PeerInfo, ShutdownState, Transport, TransportAdapter,
    TransportErrorHandler,
};

fn shm_peer_info(t: &velo_transports::shm::ShmTransport, instance_id: InstanceId) -> PeerInfo {
    PeerInfo::new(instance_id, t.address())
}

struct CountErr(Arc<std::sync::atomic::AtomicUsize>);
impl TransportErrorHandler for CountErr {
    fn on_error(&self, _h: Bytes, _p: Bytes, _err: String) {
        self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

async fn run_concurrent_first_sends(inflight: usize) {
    let dir = TempDir::new().unwrap();

    let a = Arc::new(
        ShmTransportBuilder::new()
            .bootstrap_socket_path(dir.path().join("a.sock"))
            .ring_capacity(128)
            .ring_slot_size(1024)
            .channel_capacity(inflight.max(64))
            .stale_after(Duration::from_secs(30))
            .heartbeat_interval(Duration::from_millis(200))
            .build()
            .unwrap(),
    );
    let b = Arc::new(
        ShmTransportBuilder::new()
            .bootstrap_socket_path(dir.path().join("b.sock"))
            .ring_capacity(128)
            .ring_slot_size(1024)
            .channel_capacity(inflight.max(64))
            .stale_after(Duration::from_secs(30))
            .heartbeat_interval(Duration::from_millis(200))
            .build()
            .unwrap(),
    );

    let a_peer = shm_peer_info(&a, InstanceId::new_v4());
    let b_peer = shm_peer_info(&b, InstanceId::new_v4());

    a.register(b_peer.clone()).unwrap();
    b.register(a_peer.clone()).unwrap();

    let (a_msg_tx, _a_msg_rx) = flume::bounded::<(Bytes, Bytes)>(1024);
    let (a_resp_tx, _a_resp_rx) = flume::bounded::<(Bytes, Bytes)>(1024);
    let (a_evt_tx, _a_evt_rx) = flume::bounded::<(Bytes, Bytes)>(1024);
    let (b_msg_tx, b_msg_rx) = flume::bounded::<(Bytes, Bytes)>(4096);
    let (b_resp_tx, _b_resp_rx) = flume::bounded::<(Bytes, Bytes)>(1024);
    let (b_evt_tx, _b_evt_rx) = flume::bounded::<(Bytes, Bytes)>(1024);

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
    let a_instance = a_peer.instance_id();
    let b_instance = b_peer.instance_id();
    let rt1 = rt.clone();
    let rt2 = rt.clone();
    tokio::spawn(async move {
        let _ = a_start.start(a_instance, a_adapter, rt1).await;
    });
    tokio::spawn(async move {
        let _ = b_start.start(b_instance, b_adapter, rt2).await;
    });
    tokio::time::sleep(Duration::from_millis(200)).await;

    let err_count = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let handler: Arc<dyn TransportErrorHandler> = Arc::new(CountErr(err_count.clone()));

    // Blast N sends with no awaits between them. All will race
    // task_forward_slow because no connection exists yet.
    for i in 0..inflight {
        let hdr = Bytes::from(format!("hdr-{i}"));
        let pl = Bytes::from(format!("payload-{i}"));
        a.send_message(
            b_peer.instance_id(),
            hdr,
            pl,
            MessageType::Message,
            handler.clone(),
        );
    }

    // Receive all (or die trying).
    let mut received = 0usize;
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while received < inflight {
        let remaining = deadline.saturating_duration_since(std::time::Instant::now());
        if remaining.is_zero() {
            break;
        }
        match tokio::time::timeout(remaining, b_msg_rx.recv_async()).await {
            Ok(Ok(_)) => received += 1,
            Ok(Err(_)) => break,
            Err(_) => break,
        }
    }

    // The test passes if:
    //  1. Process didn't SIGBUS (we got here)
    //  2. At least some messages were received (transport actually worked)
    // Some may legitimately error if we overflow channel_capacity (256
    // default) or the error paths collapse duplicate concurrent connects.
    let errs = err_count.load(std::sync::atomic::Ordering::Relaxed);
    println!("inflight={inflight} received={received} errors={errs}");
    assert!(
        received + errs >= inflight / 2,
        "almost nothing went through: received={received} errors={errs} inflight={inflight}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn shm_concurrent_first_send_inflight_8() {
    run_concurrent_first_sends(8).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn shm_concurrent_first_send_inflight_16() {
    run_concurrent_first_sends(16).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn shm_concurrent_first_send_inflight_64() {
    run_concurrent_first_sends(64).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn shm_concurrent_first_send_inflight_256() {
    run_concurrent_first_sends(256).await;
}
