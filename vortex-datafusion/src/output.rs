// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::sync::Arc;

use datafusion_common::DataFusionError;
use datafusion_common::Result as DFResult;
use datafusion_common::arrow::array::RecordBatch;
use vortex::io::ReadAuthorization;

pub(crate) async fn deliver_batch(
    authorize: Option<Arc<ReadAuthorization>>,
    project: impl FnOnce() -> DFResult<RecordBatch>,
) -> DFResult<RecordBatch> {
    if let Some(authorize) = &authorize {
        authorize()
            .await
            .map_err(|error| DataFusionError::External(Box::new(error)))?;
    }
    let batch = project()?;
    if let Some(authorize) = authorize {
        authorize()
            .await
            .map_err(|error| DataFusionError::External(Box::new(error)))?;
    }
    Ok(batch)
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicBool;
    use std::sync::atomic::Ordering;

    use arrow_schema::Schema;
    use futures::FutureExt;
    use futures::StreamExt;
    use futures::future;
    use futures::stream;
    use vortex::error::vortex_err;

    use super::*;

    fn authorization(allowed: &Arc<AtomicBool>) -> Arc<ReadAuthorization> {
        let allowed = Arc::clone(allowed);
        Arc::new(move || {
            let result = if allowed.load(Ordering::Acquire) {
                Ok(())
            } else {
                Err(vortex_err!("DataFusion read view revoked"))
            };
            future::ready(result).boxed()
        })
    }

    #[tokio::test]
    async fn revoked_partition_cannot_deliver_buffered_arrow_batch() -> DFResult<()> {
        let allowed = Arc::new(AtomicBool::new(true));
        let authorize = authorization(&allowed);
        let batch = RecordBatch::new_empty(Arc::new(Schema::empty()));
        let stream = stream::iter([batch.clone(), batch])
            .map(future::ready)
            .buffered(2)
            .then(|batch| deliver_batch(Some(Arc::clone(&authorize)), move || Ok(batch)));
        futures::pin_mut!(stream);

        assert!(stream.next().await.transpose()?.is_some());
        allowed.store(false, Ordering::Release);
        let result = stream.next().await.transpose();
        assert!(
            result.is_err_and(|error| error.to_string().contains("DataFusion read view revoked"))
        );
        Ok(())
    }

    #[tokio::test]
    async fn revocation_during_residual_projection_blocks_delivery() {
        let allowed = Arc::new(AtomicBool::new(true));
        let batch = RecordBatch::new_empty(Arc::new(Schema::empty()));
        let result = deliver_batch(Some(authorization(&allowed)), || {
            allowed.store(false, Ordering::Release);
            Ok(batch)
        })
        .await;
        assert!(
            result.is_err_and(|error| error.to_string().contains("DataFusion read view revoked"))
        );
    }
}
