// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;
use std::sync::mpsc;
use std::task::Poll;
use std::thread;
use std::time::Duration;

use futures::FutureExt;
use futures::channel::oneshot;
use futures::executor::block_on;
use futures::future::BoxFuture;
use parking_lot::Mutex;
use vortex_array::buffer::BufferHandle;
use vortex_buffer::Alignment;
use vortex_error::VortexResult;
use vortex_error::vortex_err;
use vortex_io::VortexReadAt;

use super::Native;
use crate::SpFreshBuildOptions;
use crate::SpFreshBundle;

// Hold one real positional read. Other futures on the same source proceed.
struct GatedReader {
    file: Arc<dyn VortexReadAt>,
    next: Mutex<Option<oneshot::Receiver<()>>>,
}

impl GatedReader {
    fn gate(&self) -> oneshot::Sender<()> {
        let (tx, rx) = oneshot::channel();
        *self.next.lock() = Some(rx);
        tx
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
        let gate = self.next.lock().take();
        let file = Arc::clone(&self.file);
        async move {
            if let Some(gate) = gate {
                gate.await
                    .map_err(|_| vortex_err!("injected posting read failure"))?;
            }
            file.read_at(offset, length, alignment).await
        }
        .boxed()
    }
}

#[test]
fn pending_read_allows_another_query_and_releases_plan_on_cancel() -> VortexResult<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("native");
    let bundle = SpFreshBundle {
        dimension: 8,
        rows: 512,
        posting_page_limit: 4,
    };
    let options = SpFreshBuildOptions {
        format_version: 1,
        dimension: 8,
        head_count: 32,
        posting_page_limit: 4,
        replicas: 2,
        rabitq: None,
    };
    let data = (0..4096).map(|i| i as f32).collect::<Vec<_>>();
    Native::build(&path, &data, bundle, &options)?;
    let mut native = Native::open(&path, bundle)?;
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

    let release = source.gate();
    let mut pending = Box::pin(cold());
    assert!(matches!(
        block_on(async { futures::poll!(&mut pending) }),
        Poll::Pending
    ));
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

    let release = source.gate();
    let mut cancelled = Box::pin(cold());
    assert!(matches!(
        block_on(async { futures::poll!(&mut cancelled) }),
        Poll::Pending
    ));
    drop(cancelled);
    assert!(release.send(()).is_err());
    // A cancelled waiter and an error after prepare may both be followed by another query.
    drop(source.gate());
    assert!(block_on(cold()).is_err());
    assert_eq!(block_on(cold())?, cold_reference);
    assert_eq!(block_on(hot())?, hot_reference);
    Ok(())
}
