//! The bridge's scan driver: one core scan per range,
//! each polled to the end by its own runtime task, handed out in id order.
//!
//! A task that polls its stream continuously never leaves a read half done
//! while it holds `GatedStore` permits, the deadlock a read-ahead of its own
//! would bring back. Read-ahead here is each range's bounded channel.

use std::collections::VecDeque;
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use arrow_array::{RecordBatch, RecordBatchReader};
use arrow_schema::{ArrowError, SchemaRef};
use futures::StreamExt;
use itzma_core::scan::{Columns, MAX_SCAN_SPLITS, ScanOptions, ScanStream};
use itzma_core::{ItzmaError, Namespace};
use pyo3::prelude::*;
use pyo3_arrow::{PyRecordBatch, PyRecordBatchReader, PySchema};
use tokio::sync::{Notify, mpsc};
use tokio::task::{AbortHandle, JoinHandle};

use crate::convert::layout::ArrowLayout;
use crate::{error, runtime};

pub(crate) const DEFAULT_PARALLEL: usize = 4;
pub(crate) const DEFAULT_READ_AHEAD: usize = 2;

/// Why a scan stopped.
#[derive(Debug)]
pub(crate) enum Failure {
    Core(ItzmaError),
    /// The bridge's own failure: a batch it could not convert, or a task it
    /// could not start.
    Bridge(String),
}

impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Failure::Core(e) => write!(f, "{e}"),
            Failure::Bridge(s) => f.write_str(s),
        }
    }
}

impl std::error::Error for Failure {}

impl Failure {
    pub(crate) fn into_py(self) -> PyErr {
        match self {
            Failure::Core(e) => error::to_py(e),
            Failure::Bridge(s) => error::itzma_error(s),
        }
    }
}

/// The first failure of any range task, and a wake-up for the consumer.
#[derive(Default)]
struct FirstFailure {
    slot: Mutex<Option<Failure>>,
    wake: Notify,
}

impl FirstFailure {
    fn set(&self, failure: Failure) {
        if let Ok(mut slot) = self.slot.lock()
            && slot.is_none()
        {
            *slot = Some(failure);
            self.wake.notify_one();
        }
    }

    fn take(&self) -> Option<Failure> {
        self.slot.lock().ok().and_then(|mut s| s.take())
    }
}

/// `[range_after, range_until]` intersected with the caller's bounds, or
/// `None` when nothing is left. `None` bounds are open; `after` is exclusive
/// and `until` inclusive, so the range is empty when `after >= until`.
pub(crate) fn clip(
    range_after: Option<String>,
    range_until: Option<String>,
    after: Option<String>,
    until: Option<String>,
) -> Option<(Option<String>, Option<String>)> {
    let after = match (range_after, after) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (a, b) => a.or(b),
    };
    let until = match (range_until, until) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    match (&after, &until) {
        (Some(a), Some(u)) if a >= u => None,
        _ => Some((after, until)),
    }
}

fn check(parallel: usize, read_ahead: usize) -> Result<(), ItzmaError> {
    if !(1..=MAX_SCAN_SPLITS).contains(&parallel) {
        return Err(ItzmaError::InvalidQuery(
            "scan parallel must be between 1 and 1024",
        ));
    }
    if read_ahead == 0 {
        return Err(ItzmaError::InvalidQuery(
            "scan read_ahead must be at least 1",
        ));
    }
    Ok(())
}

/// One range: poll its stream to the end, convert each batch, and send it on.
async fn pump(
    mut stream: ScanStream,
    layout: Arc<ArrowLayout>,
    columns: Columns,
    tx: mpsc::Sender<RecordBatch>,
    failure: Arc<FirstFailure>,
) {
    loop {
        let item = tokio::select! {
            _ = tx.closed() => return,
            item = stream.next() => item,
        };
        let batch = match item {
            None => return,
            Some(Ok(batch)) => layout.scan_batch(batch, &columns).map_err(Failure::Bridge),
            Some(Err(e)) => Err(Failure::Core(e)),
        };
        match batch {
            Ok(batch) => {
                if tx.send(batch).await.is_err() {
                    return;
                }
            }
            Err(f) => {
                failure.set(f);
                return;
            }
        }
    }
}

/// Stops a driver's range tasks from outside the lock that guards the driver,
/// so a reader can be closed while a batch is still being waited for.
#[derive(Clone)]
pub(crate) struct Canceller {
    handles: Arc<Vec<AbortHandle>>,
    cancelled: Arc<AtomicBool>,
    /// The process whose runtime runs the tasks.
    pid: u32,
}

impl Canceller {
    /// Abort every range task. A batch being awaited then ends the scan with
    /// `None`, and so does every later call.
    pub(crate) fn cancel(&self) {
        self.cancel_in(std::process::id());
    }

    /// `cancel`, called from process `now`. A forked child does nothing: the
    /// tasks belong to the parent's runtime, whose threads the child does not
    /// have, so aborting would touch a scheduler nobody runs.
    fn cancel_in(&self, now: u32) {
        if now != self.pid {
            return;
        }
        self.cancelled.store(true, Ordering::SeqCst);
        self.handles.iter().for_each(AbortHandle::abort);
    }
}

pub(crate) struct ScanDriver {
    canceller: Canceller,
    ranges: VecDeque<mpsc::Receiver<RecordBatch>>,
    tasks: Vec<JoinHandle<()>>,
    failure: Arc<FirstFailure>,
    remaining: Option<u64>,
    done: bool,
    /// The process whose runtime runs the tasks and owns the channels.
    pid: u32,
}

impl ScanDriver {
    /// Validate, cut ranges when `parallel > 1`, and start one task per range.
    /// A bad request fails before any storage call: the first `ns.scan` only
    /// validates (a stream reads nothing until polled).
    pub(crate) async fn open(
        ns: Arc<Namespace>,
        layout: Arc<ArrowLayout>,
        options: ScanOptions,
        parallel: usize,
        read_ahead: usize,
    ) -> Result<Self, Failure> {
        check(parallel, read_ahead).map_err(Failure::Core)?;
        let whole = ns.scan(options.clone()).map_err(Failure::Core)?;
        // Bounds that leave nothing make the core stream end without a read,
        // so cutting ranges for them would only cost storage calls.
        let nothing = options.limit == Some(0)
            || clip(None, None, options.after.clone(), options.until.clone()).is_none();
        let streams = if parallel == 1 || nothing {
            vec![whole]
        } else {
            drop(whole);
            let mut streams = Vec::new();
            for range in ns.scan_splits(parallel).await.map_err(Failure::Core)? {
                let Some((after, until)) = clip(
                    range.after,
                    range.until,
                    options.after.clone(),
                    options.until.clone(),
                ) else {
                    continue;
                };
                let mut o = options.clone();
                o.after = after;
                o.until = until;
                streams.push(ns.scan(o).map_err(Failure::Core)?);
            }
            streams
        };
        let failure = Arc::new(FirstFailure::default());
        let mut ranges = VecDeque::with_capacity(streams.len());
        let mut tasks = Vec::with_capacity(streams.len());
        for stream in streams {
            let (tx, rx) = mpsc::channel(read_ahead);
            let task = pump(
                stream,
                layout.clone(),
                options.columns.clone(),
                tx,
                failure.clone(),
            );
            tasks.push(runtime::spawn_task(task).map_err(Failure::Bridge)?);
            ranges.push_back(rx);
        }
        let pid = std::process::id();
        let canceller = Canceller {
            handles: Arc::new(tasks.iter().map(JoinHandle::abort_handle).collect()),
            cancelled: Arc::new(AtomicBool::new(false)),
            pid,
        };
        Ok(Self {
            canceller,
            ranges,
            tasks,
            failure,
            remaining: options.limit,
            done: false,
            pid,
        })
    }

    pub(crate) fn canceller(&self) -> Canceller {
        self.canceller.clone()
    }

    fn is_cancelled(&self) -> bool {
        self.canceller.cancelled.load(Ordering::SeqCst)
    }

    /// The next batch in id order, the first failure of any range, or `None`
    /// once every range is done, the limit is reached or a failure was
    /// returned.
    pub(crate) async fn next_batch(&mut self) -> Option<Result<RecordBatch, Failure>> {
        loop {
            if self.done {
                return None;
            }
            if self.is_cancelled() {
                self.finish();
                return None;
            }
            if let Some(f) = self.failure.take() {
                self.finish();
                return Some(Err(f));
            }
            let Some(rx) = self.ranges.front_mut() else {
                self.finish();
                return None;
            };
            let wake = self.failure.clone();
            let got = tokio::select! {
                _ = wake.wake.notified() => continue,
                got = rx.recv() => got,
            };
            match got {
                None => {
                    self.ranges.pop_front();
                }
                Some(_) if self.is_cancelled() => continue,
                Some(batch) => return Some(Ok(self.cut(batch))),
            }
        }
    }

    fn cut(&mut self, batch: RecordBatch) -> RecordBatch {
        let Some(left) = self.remaining else {
            return batch;
        };
        let rows = batch.num_rows() as u64;
        if rows < left {
            self.remaining = Some(left - rows);
            return batch;
        }
        self.finish();
        batch.slice(0, left as usize)
    }

    fn finish(&mut self) {
        self.done = true;
        self.ranges.clear();
        self.tasks.iter().for_each(JoinHandle::abort);
    }
}

impl ScanDriver {
    /// Let go of the range tasks and channels from process `now`. The process
    /// that started them aborts the tasks. A forked child leaks both instead:
    /// they belong to the parent's runtime, whose threads the child does not
    /// have, and aborting a task or closing a channel wakes that scheduler.
    fn release(&mut self, now: u32) {
        let tasks = std::mem::take(&mut self.tasks);
        if now == self.pid {
            tasks.iter().for_each(JoinHandle::abort);
        } else {
            std::mem::forget(tasks);
            std::mem::forget(std::mem::take(&mut self.ranges));
        }
    }
}

impl Drop for ScanDriver {
    fn drop(&mut self) {
        self.release(std::process::id());
    }
}

/// Where a reader's driver is.
enum Slot {
    Running(ScanDriver),
    /// Handed to an Arrow C stream by `to_stream`.
    Streamed,
    Closed,
}

/// A running scan, consumed batch by batch from Python.
#[pyclass(frozen, name = "ScanReader", module = "itzma._itzma")]
pub(crate) struct PyScanReader {
    slot: Arc<tokio::sync::Mutex<Slot>>,
    canceller: Canceller,
    /// Set once `to_stream` hands the driver away: `close` must then leave
    /// the stream running.
    streamed: AtomicBool,
    schema: SchemaRef,
    pid: u32,
}

impl PyScanReader {
    pub(crate) fn new(driver: ScanDriver, schema: SchemaRef) -> Self {
        Self {
            canceller: driver.canceller(),
            streamed: AtomicBool::new(false),
            slot: Arc::new(tokio::sync::Mutex::new(Slot::Running(driver))),
            schema,
            pid: std::process::id(),
        }
    }

    fn check_fork(&self) -> PyResult<()> {
        match runtime::fork_error(self.pid, std::process::id()) {
            Some(message) => Err(error::itzma_error(message)),
            None => Ok(()),
        }
    }
}

async fn next_of(slot: Arc<tokio::sync::Mutex<Slot>>) -> PyResult<Option<PyRecordBatch>> {
    let mut slot = slot.lock().await;
    match &mut *slot {
        Slot::Running(driver) => match driver.next_batch().await {
            Some(Ok(batch)) => Ok(Some(PyRecordBatch::new(batch))),
            Some(Err(f)) => Err(f.into_py()),
            None => Ok(None),
        },
        Slot::Streamed => Err(error::itzma_error(
            "this scan was handed to an Arrow stream".into(),
        )),
        Slot::Closed => Ok(None),
    }
}

#[pymethods]
impl PyScanReader {
    #[getter]
    fn schema(&self) -> PySchema {
        PySchema::new(self.schema.clone())
    }

    fn next_batch(&self, py: Python<'_>) -> PyResult<Option<PyRecordBatch>> {
        self.check_fork()?;
        runtime::block_on(py, next_of(self.slot.clone()))
    }

    fn next_batch_async<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.check_fork()?;
        runtime::spawn(py, next_of(self.slot.clone()))
    }

    /// The rest of the scan as an Arrow C stream; the reader is used up. A
    /// `close` from another thread that takes the lock first leaves a stream
    /// that ends at once, with no error.
    fn to_stream(&self, py: Python<'_>) -> PyResult<PyRecordBatchReader> {
        self.check_fork()?;
        // These methods run on Python threads, never on the runtime, so a
        // blocking lock cannot panic here.
        let mut slot = py.detach(|| self.slot.blocking_lock());
        let driver = match std::mem::replace(&mut *slot, Slot::Streamed) {
            Slot::Running(driver) => Some(driver),
            Slot::Streamed => {
                return Err(error::itzma_error(
                    "this scan was already handed to an Arrow stream".into(),
                ));
            }
            Slot::Closed => None,
        };
        self.streamed.store(true, Ordering::SeqCst);
        Ok(PyRecordBatchReader::new(Box::new(DriverReader {
            driver,
            schema: self.schema.clone(),
            pid: std::process::id(),
        })))
    }

    /// Stop the scan: its range tasks and their reads are dropped, even those
    /// a batch in flight is waiting on. Racing `to_stream` from another
    /// thread, a close that lands first ends the stream it hands out at once.
    fn close(&self, py: Python<'_>) {
        self.close_in(py, std::process::id());
    }
}

impl PyScanReader {
    /// `close`, called from process `now`. In a forked child it does nothing:
    /// the tasks belong to the parent's runtime (see `ScanDriver::release`),
    /// and the slot's lock may have been held by a parent thread at the fork.
    fn close_in(&self, py: Python<'_>, now: u32) {
        if now != self.pid {
            return;
        }
        if !self.streamed.load(Ordering::SeqCst) {
            self.canceller.cancel();
        }
        let mut slot = py.detach(|| self.slot.blocking_lock());
        if matches!(*slot, Slot::Running(_)) {
            *slot = Slot::Closed;
        }
    }
}

/// A driver read through Arrow's C stream interface, on the consumer's thread.
struct DriverReader {
    driver: Option<ScanDriver>,
    schema: SchemaRef,
    /// The process that made the stream: its channels belong to that
    /// process's runtime, which a forked child does not have.
    pid: u32,
}

impl DriverReader {
    fn next_in(&mut self, pid: u32) -> Option<Result<RecordBatch, ArrowError>> {
        if let Some(message) = runtime::fork_error(self.pid, pid) {
            return Some(Err(ArrowError::ExternalError(message.into())));
        }
        let driver = self.driver.as_mut()?;
        let runtime = match runtime::current() {
            Ok(r) => r,
            Err(e) => return Some(Err(ArrowError::ExternalError(e.into()))),
        };
        let got = if holds_gil() {
            // The range tasks never need the GIL, but other Python threads
            // should run while this waits.
            Python::attach(|py| py.detach(|| runtime.block_on(driver.next_batch())))
        } else {
            // A native consumer thread: attaching here could deadlock with a
            // GIL holder that is waiting for this very read.
            runtime.block_on(driver.next_batch())
        };
        got.map(|r| r.map_err(|f| ArrowError::ExternalError(Box::new(f))))
    }
}

/// Whether this thread holds the GIL. `pyo3::ffi` leaves
/// `PyGILState_Check` out under `abi3`, so it is declared here; it exists in
/// every CPython and is resolved from the host process like the rest.
#[cfg(not(windows))]
fn holds_gil() -> bool {
    unsafe extern "C" {
        fn PyGILState_Check() -> std::ffi::c_int;
    }
    // SAFETY: `PyGILState_Check` only reads the calling thread's state and is
    // safe to call from any thread, attached or not.
    unsafe { PyGILState_Check() == 1 }
}

/// `python3.dll` does not export it, so Windows keeps attaching.
#[cfg(windows)]
fn holds_gil() -> bool {
    true
}

impl Iterator for DriverReader {
    type Item = Result<RecordBatch, ArrowError>;

    fn next(&mut self) -> Option<Self::Item> {
        self.next_in(std::process::id())
    }
}

impl RecordBatchReader for DriverReader {
    fn schema(&self) -> SchemaRef {
        self.schema.clone()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use arrow_array::cast::AsArray;
    use itzma_core::scan::ScanOptions;
    use itzma_core::{
        AttrSchema, AttrType, CompactionOptions, Document, GateOptions, GatedStore, Metric,
        Namespace, Schema,
    };
    use object_store::ObjectStore;
    use object_store::memory::InMemory;
    use serde_json::json;

    use super::*;
    use crate::convert::layout::ArrowLayout;
    use crate::runtime;

    const ROWS: usize = 2_400;

    fn docs(from: usize, to: usize) -> Vec<Document> {
        (from..to)
            .map(|i| Document {
                id: format!("d{i:06}"),
                vector: vec![i as f32, 1.0],
                attrs: Some(json!({"year": (i % 30) as f64})),
                sparse: None,
                payload: None,
                named: Default::default(),
            })
            .collect()
    }

    /// Four segments of 600 rows, so `scan_splits(4)` has blocks to cut at.
    async fn namespace(store: Arc<dyn ObjectStore>) -> Arc<Namespace> {
        let schema = Schema::new(2, Metric::L2)
            .with_attrs(AttrSchema::new().field("year", AttrType::Number));
        let ns = Namespace::create(store, "docs", schema)
            .await
            .expect("create");
        for part in 0..4 {
            ns.upsert(docs(part * 600, (part + 1) * 600))
                .await
                .expect("upsert");
            ns.compact(&CompactionOptions::default())
                .await
                .expect("compact");
        }
        Arc::new(ns)
    }

    fn run<T>(fut: impl std::future::Future<Output = T>) -> T {
        runtime::current().expect("runtime").block_on(fut)
    }

    async fn ids(mut driver: ScanDriver) -> Vec<String> {
        let mut out = Vec::new();
        while let Some(batch) = driver.next_batch().await {
            let batch = batch.expect("batch");
            let col = batch
                .column_by_name("id")
                .expect("id")
                .as_string::<i32>()
                .clone();
            out.extend(col.iter().map(|s| s.expect("id").to_string()));
        }
        out
    }

    async fn open(ns: &Arc<Namespace>, options: ScanOptions, parallel: usize) -> ScanDriver {
        let layout = Arc::new(ArrowLayout::new(ns.schema()));
        ScanDriver::open(ns.clone(), layout, options, parallel, 2)
            .await
            .expect("open")
    }

    #[test]
    fn ranges_come_out_in_order_and_equal_one_scan() {
        run(async {
            let ns = namespace(Arc::new(InMemory::new())).await;
            let small = ScanOptions::default().batch_rows(100);
            let one = ids(open(&ns, small.clone(), 1).await).await;
            let four = ids(open(&ns, small, 4).await).await;
            assert_eq!(one.len(), ROWS);
            assert_eq!(one, four);
        });
    }

    #[test]
    fn limit_across_ranges() {
        run(async {
            let ns = namespace(Arc::new(InMemory::new())).await;
            let got =
                ids(open(&ns, ScanOptions::default().batch_rows(64).limit(1_000), 4).await).await;
            assert_eq!(got.len(), 1_000);
            assert_eq!(got.first().map(String::as_str), Some("d000000"));
            assert_eq!(got.last().map(String::as_str), Some("d000999"));
        });
    }

    #[test]
    fn user_bounds_clip_every_range() {
        run(async {
            let ns = namespace(Arc::new(InMemory::new())).await;
            let options = ScanOptions::default().after("d000100").until("d001900");
            let got = ids(open(&ns, options, 4).await).await;
            assert_eq!(got.len(), 1_800);
            assert_eq!(got[0], "d000101");
        });
    }

    #[test]
    fn clip_cases() {
        let s = |v: &str| Some(v.to_string());
        assert_eq!(clip(None, None, None, None), Some((None, None)));
        assert_eq!(clip(s("b"), s("m"), s("a"), s("z")), Some((s("b"), s("m"))));
        assert_eq!(clip(s("b"), s("m"), s("c"), s("k")), Some((s("c"), s("k"))));
        assert_eq!(clip(None, s("m"), s("m"), None), None);
        assert_eq!(clip(s("m"), None, None, s("c")), None);
    }

    /// Whether any of a driver's range tasks is still running.
    fn running(canceller: &Canceller) -> bool {
        canceller.handles.iter().any(|h| !h.is_finished())
    }

    /// Wait up to ten seconds for every range task to end.
    fn wait_ended(canceller: &Canceller) {
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        while running(canceller) {
            assert!(
                std::time::Instant::now() < deadline,
                "range tasks still running"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn dropping_the_driver_ends_its_tasks() {
        let canceller = run(async {
            let ns = namespace(Arc::new(InMemory::new())).await;
            let mut driver = open(&ns, ScanOptions::default().batch_rows(10), 4).await;
            driver.next_batch().await.expect("one").expect("batch");
            let canceller = driver.canceller();
            assert!(running(&canceller), "the ranges ended before the drop");
            drop(driver);
            canceller
        });
        wait_ended(&canceller);
    }

    #[test]
    fn a_live_driver_does_not_hold_up_drain() {
        let _counter = runtime::COUNTER_TESTS
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let driver = run(async {
            let ns = namespace(Arc::new(InMemory::new())).await;
            let mut driver = open(&ns, ScanOptions::default().batch_rows(10), 4).await;
            driver.next_batch().await.expect("one").expect("batch");
            driver
        });
        assert!(running(&driver.canceller()), "no range task left to test");
        assert!(
            runtime::background_tasks() > 0,
            "range tasks are not counted"
        );
        assert!(
            runtime::drain(Duration::from_millis(50)),
            "parked range tasks held the exit drain"
        );
        drop(driver);
    }

    #[test]
    fn a_forked_child_leaves_the_parents_tasks_alone() {
        let canceller = run(async {
            let ns = namespace(Arc::new(InMemory::new())).await;
            let mut driver = open(&ns, ScanOptions::default().batch_rows(10), 4).await;
            driver.next_batch().await.expect("one").expect("batch");
            let canceller = driver.canceller();
            let child = std::process::id().wrapping_add(1);
            canceller.cancel_in(child);
            driver.release(child);
            drop(driver);
            tokio::time::sleep(Duration::from_millis(100)).await;
            canceller
        });
        assert!(
            running(&canceller),
            "a stop in another process aborted the range tasks"
        );
        canceller.cancel();
        wait_ended(&canceller);
    }

    #[test]
    fn bounds_that_leave_nothing_cut_no_ranges() {
        use object_store::ObjectStoreExt;
        use object_store::path::Path;
        run(async {
            let inner = Arc::new(InMemory::new());
            let ns = namespace(inner.clone()).await;
            // Any storage call now fails, so cutting ranges would too.
            inner
                .delete(&Path::from("docs/manifest/current.json"))
                .await
                .expect("delete");
            let options = ScanOptions::default().after("d001000").until("d000500");
            let got = ids(open(&ns, options, 4).await).await;
            assert!(got.is_empty());
        });
    }

    #[test]
    fn a_reader_handed_to_a_stream_refuses_and_a_closed_one_ends() {
        Python::initialize();
        let ns = run(namespace(Arc::new(InMemory::new())));
        let reader = || {
            let driver = run(open(&ns, ScanOptions::default().batch_rows(10), 2));
            PyScanReader::new(driver, Arc::new(arrow_schema::Schema::empty()))
        };
        Python::attach(|py| {
            let streamed = reader();
            streamed.to_stream(py).expect("a stream");
            assert!(matches!(*streamed.slot.blocking_lock(), Slot::Streamed));
            assert!(
                run(next_of(streamed.slot.clone())).is_err(),
                "a streamed reader handed out a batch"
            );
            assert!(streamed.to_stream(py).is_err(), "streamed twice");

            let closed = reader();
            let canceller = closed.canceller.clone();
            closed.close(py);
            assert!(matches!(*closed.slot.blocking_lock(), Slot::Closed));
            assert!(
                run(next_of(closed.slot.clone()))
                    .expect("no error")
                    .is_none()
            );
            wait_ended(&canceller);
        });
    }

    #[test]
    fn closing_in_a_forked_child_leaves_the_reader_alone() {
        Python::initialize();
        let ns = run(namespace(Arc::new(InMemory::new())));
        let driver = run(open(&ns, ScanOptions::default().batch_rows(10), 2));
        let reader = PyScanReader::new(driver, Arc::new(arrow_schema::Schema::empty()));
        Python::attach(|py| reader.close_in(py, std::process::id().wrapping_add(1)));
        std::thread::sleep(Duration::from_millis(100));
        assert!(running(&reader.canceller), "the child aborted the tasks");
        assert!(matches!(*reader.slot.blocking_lock(), Slot::Running(_)));
        Python::attach(|py| reader.close(py));
        wait_ended(&reader.canceller);
    }

    #[cfg(not(windows))]
    #[test]
    fn holds_gil_tells_an_attached_thread_from_a_plain_one() {
        Python::initialize();
        let plain = std::thread::spawn(holds_gil).join().expect("thread");
        assert!(!plain, "a plain thread seemed to hold the GIL");
        assert!(Python::attach(|_| holds_gil()));
    }

    #[test]
    fn cancelling_ends_a_batch_in_flight() {
        use object_store::throttle::{ThrottleConfig, ThrottledStore};
        run(async {
            let store = Arc::new(ThrottledStore::new(
                InMemory::new(),
                ThrottleConfig::default(),
            ));
            let ns = namespace(store.clone()).await;
            store.config_mut(|c| c.wait_get_per_call = Duration::from_secs(30));
            let mut driver = open(&ns, ScanOptions::default().batch_rows(10), 1).await;
            let canceller = driver.canceller();
            let pending = tokio::spawn(async move { driver.next_batch().await.is_none() });
            tokio::time::sleep(Duration::from_millis(100)).await;
            canceller.cancel();
            let ended = tokio::time::timeout(Duration::from_secs(2), pending)
                .await
                .expect("a cancelled scan kept waiting on its read")
                .expect("join");
            assert!(ended, "a cancelled scan returned a batch or an error");
        });
    }

    #[test]
    fn a_stream_used_after_a_fork_is_refused() {
        let mut reader = DriverReader {
            driver: None,
            schema: Arc::new(arrow_schema::Schema::empty()),
            pid: 1,
        };
        assert!(reader.next_in(1).is_none());
        let err = reader.next_in(2).expect("an error").expect_err("refused");
        assert!(err.to_string().contains("after a fork"), "{err}");
    }

    #[test]
    fn a_one_request_gate_finishes() {
        run(async {
            let inner: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
            namespace(inner.clone()).await;
            let gate = GateOptions::default().max_requests(1).max_bytes(1);
            let gated: Arc<dyn ObjectStore> = Arc::new(GatedStore::new(inner, gate).expect("gate"));
            let ns = Arc::new(Namespace::open(gated, "docs").await.expect("open"));
            let got = tokio::time::timeout(Duration::from_secs(60), async {
                ids(open(&ns, ScanOptions::default().batch_rows(100), 4).await).await
            })
            .await
            .expect("a one-request gate hung the parallel scan");
            assert_eq!(got.len(), ROWS);
        });
    }

    #[test]
    fn an_error_in_a_later_range_stops_the_scan() {
        use futures::TryStreamExt;
        use object_store::ObjectStoreExt;
        use object_store::path::Path;
        use object_store::throttle::{ThrottleConfig, ThrottledStore};
        run(async {
            let inner = Arc::new(InMemory::new());
            let store = Arc::new(ThrottledStore::new(
                inner.clone(),
                ThrottleConfig::default(),
            ));
            let ns = namespace(store.clone()).await;
            let listed: Vec<_> = inner
                .list(Some(&Path::from("docs/segments")))
                .try_collect()
                .await
                .expect("list");
            let newest = listed
                .iter()
                .filter(|m| m.location.as_ref().ends_with("/data.bin"))
                .map(|m| m.location.clone())
                .max()
                .expect("a segment");
            // Every read waits, so the last range's first read is still
            // waiting when its segment goes, and range 0 needs many reads.
            store.config_mut(|c| c.wait_get_per_call = Duration::from_millis(100));
            let layout = Arc::new(ArrowLayout::new(ns.schema()));
            let options = ScanOptions::default().batch_rows(10);
            let mut driver = ScanDriver::open(ns.clone(), layout, options, 4, 1)
                .await
                .expect("open");
            inner.delete(&newest).await.expect("delete");
            let mut rows = 0;
            let mut failed = false;
            while let Some(item) = driver.next_batch().await {
                match item {
                    Ok(batch) => rows += batch.num_rows(),
                    Err(_) => {
                        failed = true;
                        break;
                    }
                }
            }
            assert!(
                failed,
                "the scan ended without reporting the missing segment"
            );
            assert!(
                rows < 600,
                "the error waited for range 0 to be read: {rows} rows first"
            );
            assert!(
                driver.next_batch().await.is_none(),
                "a failed driver is finished"
            );
        });
    }

    #[test]
    fn a_one_request_gate_over_a_slow_store_finishes() {
        use object_store::throttle::{ThrottleConfig, ThrottledStore};
        run(async {
            let inner: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
            namespace(inner.clone()).await;
            let config = ThrottleConfig {
                wait_get_per_call: Duration::from_millis(1),
                wait_list_per_call: Duration::from_millis(1),
                ..ThrottleConfig::default()
            };
            let slow: Arc<dyn ObjectStore> = Arc::new(ThrottledStore::new(inner, config));
            let gate = GateOptions::default().max_requests(1).max_bytes(1);
            let gated: Arc<dyn ObjectStore> = Arc::new(GatedStore::new(slow, gate).expect("gate"));
            let ns = Arc::new(Namespace::open(gated, "docs").await.expect("open"));
            let got = tokio::time::timeout(Duration::from_secs(60), async {
                let layout = Arc::new(ArrowLayout::new(ns.schema()));
                let options = ScanOptions::default().batch_rows(100);
                let mut driver = ScanDriver::open(ns.clone(), layout, options, 4, 1)
                    .await
                    .expect("open");
                let mut out = Vec::new();
                while let Some(batch) = driver.next_batch().await {
                    let batch = batch.expect("batch");
                    let col = batch
                        .column_by_name("id")
                        .expect("id")
                        .as_string::<i32>()
                        .clone();
                    out.extend(col.iter().map(|s| s.expect("id").to_string()));
                    tokio::time::sleep(Duration::from_millis(2)).await;
                }
                out
            })
            .await
            .expect("a one-request gate over a slow store hung the parallel scan");
            assert_eq!(got.len(), ROWS);
            assert!(got.windows(2).all(|w| w[0] < w[1]), "ids out of order");
        });
    }
}
