// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::env;
use std::fs::OpenOptions;
use std::future::Future;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

use futures::FutureExt;
use futures::channel::oneshot;
use futures::executor::block_on;
use futures::future::BoxFuture;
use futures::future::Either;
use futures::future::select;
use parking_lot::Mutex;
use vortex_array::buffer::BufferHandle;
use vortex_buffer::Alignment;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_io::VortexReadAt;
use vortex_io::runtime::BlockingRuntime;
use vortex_io::runtime::current::CurrentThreadRuntime;

use super::Native;
use super::RawIndex;
use crate::SpFreshBuildOptions;
use crate::SpFreshBundle;

// Hold one real posting batch. Other futures on the same source proceed.
struct GatedReader {
    file: Arc<dyn VortexReadAt>,
    next: Mutex<Option<HeldRead>>,
}

struct HeldRead {
    entered: oneshot::Sender<()>,
    release: oneshot::Receiver<()>,
}

impl GatedReader {
    fn gate(&self) -> (oneshot::Receiver<()>, oneshot::Sender<()>) {
        let (entered, started) = oneshot::channel();
        let (release, wait) = oneshot::channel();
        *self.next.lock() = Some(HeldRead {
            entered,
            release: wait,
        });
        (started, release)
    }
}

fn wait_for_posting(
    entered: oneshot::Receiver<()>,
    query: &mut (impl Future + Unpin),
) -> VortexResult<()> {
    match block_on(select(entered, query)) {
        Either::Left((started, _)) => started.map_err(|_| vortex_err!("posting read was dropped")),
        Either::Right(_) => Err(vortex_err!("query finished before its posting read")),
    }
}

impl VortexReadAt for GatedReader {
    fn concurrency(&self) -> usize {
        self.file.concurrency()
    }
    fn size(&self) -> BoxFuture<'static, VortexResult<u64>> {
        self.file.size()
    }
    fn read_at(
        &self,
        offset: u64,
        length: usize,
        alignment: Alignment,
    ) -> BoxFuture<'static, VortexResult<BufferHandle>> {
        self.file.read_at(offset, length, alignment)
    }
    fn read_many_at_size(
        &self,
        ranges: Vec<(u64, usize)>,
        alignment: Alignment,
        max_concurrency: usize,
        expected_size: u64,
    ) -> BoxFuture<'_, VortexResult<Vec<BufferHandle>>> {
        let gate = self.next.lock().take();
        async move {
            if let Some(gate) = gate {
                let _ = gate.entered.send(());
                gate.release
                    .await
                    .map_err(|_| vortex_err!("injected posting read failure"))?;
            }
            self.file
                .read_many_at_size(ranges, alignment, max_concurrency, expected_size)
                .await
        }
        .boxed()
    }
}

fn raw_fixture(root: &Path) -> VortexResult<(RawIndex, Vec<f32>)> {
    let path = root.join("native");
    let bundle = SpFreshBundle {
        dimension: 8,
        rows: 512,
        posting_page_limit: 4,
    };
    let options = SpFreshBuildOptions {
        format_version: crate::SPFRESH_FORMAT_VERSION,
        dimension: 8,
        head_count: 32,
        posting_page_limit: 4,
        replicas: 2,
        rabitq: None,
    };
    let data = (0..4096).map(|i| i as f32).collect::<Vec<_>>();
    Native::build(&path, &data, bundle, &options)?;
    Ok((RawIndex::open(&path, bundle)?, data))
}

#[test]
fn raw_query_from_single_blocking_worker() -> VortexResult<()> {
    // The smol pool reads its limit once per process. Isolate this case from other tests.
    if env::var("BLOCKING_MAX_THREADS").as_deref() != Ok("1") {
        let status = Command::new(env::current_exe()?)
            .args([
                "--exact",
                "ffi::tests::raw_query_from_single_blocking_worker",
            ])
            .env("BLOCKING_MAX_THREADS", "1")
            .status()?;
        assert!(status.success());
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let (native, data) = raw_fixture(dir.path())?;
    let runtime = CurrentThreadRuntime::new();
    let (send, recv) = mpsc::channel();
    let worker = runtime.handle().spawn_blocking(move || {
        let hits = block_on(native.search(&data[112..120], 1, 1024, 32, 4));
        drop(send.send(hits));
    });
    let hits = recv.recv_timeout(Duration::from_secs(5)).map_err(|e| {
        vortex_err!("posting I/O stalled inside the caller's blocking worker: {e}")
    })??;
    block_on(worker);
    assert_eq!(hits[0], [(14, 0.0)]);
    Ok(())
}

#[test]
fn raw_query_rejects_a_resized_posting_file() -> VortexResult<()> {
    let dir = tempfile::tempdir()?;
    let (native, data) = raw_fixture(dir.path())?;
    let file = OpenOptions::new()
        .write(true)
        .open(dir.path().join("native/postings.bin"))?;
    let size = file.metadata()?.len();
    let query = || block_on(native.search(&data[112..120], 1, 1024, 32, 4));
    assert_eq!(query()?[0], [(14, 0.0)]);
    for changed in [size + 1, size - 1] {
        file.set_len(changed)?;
        assert!(query().is_err());
    }
    Ok(())
}

#[test]
fn pending_read_allows_another_query_and_releases_plan_on_cancel() -> VortexResult<()> {
    let dir = tempfile::tempdir()?;
    let (mut native, data) = raw_fixture(dir.path())?;
    let source = Arc::new(GatedReader {
        file: Arc::clone(&native.postings),
        next: Mutex::new(None),
    });
    native.postings = Arc::<GatedReader>::clone(&source);
    let mask = vec![0x55; 64];
    let cold = || native.search_filtered(&data[56..64], 8, 4096, 64, 4, Some(&mask));
    let hot = || native.search_filtered(&data[112..120], 5, 1024, 32, 4, None);
    let cold_reference = block_on(cold())?;
    let hot_reference = block_on(hot())?;
    assert!(cold_reference[0].iter().all(|(id, _)| id % 2 == 0));
    assert_eq!(hot_reference[0][0], (14, 0.0));

    let (entered, release) = source.gate();
    let mut pending = Box::pin(cold());
    wait_for_posting(entered, &mut pending)?;
    thread::scope(|scope| -> VortexResult<()> {
        let (done, finished) = mpsc::channel();
        scope.spawn(move || {
            drop(done.send(block_on(hot())));
        });
        let during_read = finished.recv_timeout(Duration::from_secs(5));
        // Drive the held query to completion even if the peer times out.
        release
            .send(())
            .map_err(|()| vortex_err!("posting was not pending"))?;
        assert_eq!(block_on(pending)?, cold_reference);
        assert_eq!(
            during_read.map_err(|e| vortex_err!("hot query blocked: {e}"))??,
            hot_reference
        );
        Ok(())
    })?;

    let (entered, release) = source.gate();
    let mut cancelled = Box::pin(cold());
    wait_for_posting(entered, &mut cancelled)?;
    drop(cancelled);
    assert!(release.send(()).is_err());
    // A cancelled waiter and an error after prepare may both be followed by another query.
    drop(source.gate());
    assert!(block_on(cold()).is_err());
    assert_eq!(block_on(cold())?, cold_reference);
    assert_eq!(block_on(hot())?, hot_reference);
    Ok(())
}
