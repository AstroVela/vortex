// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Experimental, immutable Float32 squared-L2 SPFresh indexes.
//!
//! Native support is opt-in. See the crate README for the pinned build and format contract.
#![deny(missing_docs)]

/// Exact upstream revision defining this backend's native file format.
pub const SPFRESH_REVISION: &str = "5893eb61ee3b18610b6b00f1939be7dae1af8904";

pub mod rabitq;

mod bundle;
mod posting_manifest;
pub use bundle::SpFreshBundle;
pub use bundle::import_bundle;

/// Registry identifier for this backend, not the SPFresh source revision.
pub const SPFRESH_ID: &str = "spfresh.static";
/// Raw Float32 bundle with sealed posting routing and integrity pages.
pub const SPFRESH_FORMAT_VERSION: u32 = 3;
/// Static bundle version with a RaBitQ sidecar and lazy original-vector reranking.
pub const SPFRESH_RABITQ_FORMAT_VERSION: u32 = 2;

#[cfg(feature = "native")]
mod builder;
#[cfg(feature = "native")]
pub use builder::SpFreshBuildLimits;
#[cfg(feature = "native")]
pub use builder::SpFreshBuildOptions;
#[cfg(feature = "native")]
pub use builder::SpFreshIndexBuilder;
#[cfg(feature = "native")]
mod ffi;
#[cfg(feature = "native")]
mod postings;
#[cfg(feature = "native")]
mod provider;
mod validate;
#[cfg(feature = "native")]
pub use provider::SpFreshLimits;
#[cfg(feature = "native")]
pub use provider::SpFreshProvider;
#[cfg(feature = "tiered-cache")]
pub use provider::SpFreshRoutingCache;

#[cfg(test)]
mod tests;
