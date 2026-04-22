// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(all(feature = "shm", feature = "integration-messenger"))]

//! End-to-end: two `Messenger` instances talking over `ShmTransport` only.

use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use tempfile::TempDir;
use velo_messenger::{Handler, Messenger};
use velo_transports::shm::ShmTransportBuilder;

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn shm_messenger_unary_round_trip() {
    let dir = TempDir::new().unwrap();

    let server_t = Arc::new(
        ShmTransportBuilder::new()
            .bootstrap_socket_path(dir.path().join("server.sock"))
            .stale_after(Duration::from_secs(30))
            .build()
            .unwrap(),
    );
    let server = Messenger::builder()
        .add_transport(server_t.clone())
        .build()
        .await
        .unwrap();

    let ping = Handler::unary_handler("ping", |_ctx| Ok(Some(Bytes::from_static(b"pong")))).build();
    server.register_handler(ping).unwrap();

    tokio::time::sleep(Duration::from_millis(200)).await;

    let client_t = Arc::new(
        ShmTransportBuilder::new()
            .bootstrap_socket_path(dir.path().join("client.sock"))
            .stale_after(Duration::from_secs(30))
            .build()
            .unwrap(),
    );
    let client = Messenger::builder()
        .add_transport(client_t.clone())
        .build()
        .await
        .unwrap();

    client.register_peer(server.peer_info()).unwrap();
    // Server must also know the client so it can route the response back.
    // (Normal Messenger deployments use a discovery backend or the
    // `_register_peer` system handler; with raw transports we wire both
    // directions explicitly.)
    server.register_peer(client.peer_info()).unwrap();
    tokio::time::sleep(Duration::from_millis(300)).await;

    let resp = client
        .unary("ping")
        .unwrap()
        .raw_payload(Bytes::new())
        .instance(server.peer_info().instance_id())
        .send()
        .await
        .unwrap();
    assert_eq!(&resp[..], b"pong");
}
