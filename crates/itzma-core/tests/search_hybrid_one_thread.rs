//! The hybrid determinism case under a pool of 1 thread(s):
//! the same answers, bit for bit, whatever the pool size.

#[path = "search_hybrid/cases.rs"]
mod cases;
mod common;

use std::sync::Once;

use itzma_core::{CpuThreads, configure_cpu};

/// Size the pools before any test starts them.
fn pools() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let mut threads = CpuThreads::default();
        threads.query = 1;
        threads.maintenance = 1;
        configure_cpu(threads).expect("the pools are not started yet");
    });
}

#[tokio::test]
async fn hybrid_is_the_same_on_every_pool_size_and_source_order() {
    pools();
    cases::hybrid_is_the_same_on_every_pool_size_and_source_order().await;
}
