//! The tie rule on every search path, with eight query threads and two maintenance threads.

#[path = "search_ties/cases.rs"]
mod cases;
mod common;

use std::sync::Once;

use itzma_core::{CpuThreads, configure_cpu};

/// Size the pools before any test starts them.
fn pools() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        let mut threads = CpuThreads::default();
        threads.query = 8;
        threads.maintenance = 2;
        configure_cpu(threads).expect("the pools are not started yet");
    });
}

#[tokio::test]
async fn ties_come_back_in_id_order_on_every_path() {
    pools();
    cases::ties_come_back_in_id_order_on_every_path().await;
}

#[tokio::test]
async fn a_tie_at_the_page_edge_cuts_by_id_across_sources() {
    pools();
    cases::a_tie_at_the_page_edge_cuts_by_id_across_sources().await;
}

#[tokio::test]
async fn a_tie_at_a_cursor_edge_pages_by_id_across_sources() {
    pools();
    cases::a_tie_at_a_cursor_edge_pages_by_id_across_sources().await;
}
