//! A transactional MD5 on every write the SDK sends, as a pipeline policy.
//!
//! `azure_storage_blob` 1.1's `upload` gives no way to send one: a body up to
//! 4 MiB goes up in one Put Blob that takes only the stored, unchecked
//! Content-MD5 property, and a larger one is staged in blocks without any
//!. A policy sees every request just before it leaves, body
//! included, so it adds the header the service checks, with no request of
//! its own.

use std::sync::Arc;

use async_trait::async_trait;
use azure_core::http::headers::HeaderName;
use azure_core::http::policies::{Policy, PolicyResult};
use azure_core::http::{Body, Context, Method, Request};

const CONTENT_MD5: HeaderName = HeaderName::from_static("content-md5");

/// Adds `Content-MD5` to every PUT whose body is in memory and not empty
/// and that carries none yet, so Azure refuses a body damaged on the way.
///
/// [`AzureStore::connect`](crate::AzureStore::connect) installs it. A
/// container client built by hand gets it by adding
/// `Arc::new(ContentMd5Policy)` to its options' `per_call_policies`.
///
/// It covers Put Blob, the blocks the SDK stages for a body over 4 MiB, and
/// Put Block List. An empty body (a copy, an empty object) is left alone:
/// a copy sends no content to check.
#[derive(Debug, Clone, Copy, Default)]
pub struct ContentMd5Policy;

#[async_trait]
impl Policy for ContentMd5Policy {
    async fn send(
        &self,
        ctx: &Context,
        request: &mut Request,
        next: &[Arc<dyn Policy>],
    ) -> PolicyResult {
        if request.method() == Method::Put
            && request.headers().get_optional_str(&CONTENT_MD5).is_none()
            && let Body::Bytes(body) = request.body()
            && !body.is_empty()
        {
            let md5 = azure_core::base64::encode(crate::store::md5_of(body));
            request.insert_header(CONTENT_MD5, md5);
        }
        next[0].send(ctx, request, &next[1..]).await
    }
}
