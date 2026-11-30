use super::ApiError;
use anyhow::{Result, ensure};
use axum::{
    extract::{Request, State},
    http::{HeaderMap, StatusCode, header},
    middleware::Next,
    response::{IntoResponse, Response},
};
use std::sync::Arc;
use subtle::ConstantTimeEq;

#[derive(Clone)]
pub(super) struct ApiKey(Arc<str>);

impl ApiKey {
    pub(super) fn new(value: String) -> Result<Self> {
        // RFC 6750 bearer tokens may have trailing base64 padding.
        let token = value.trim_end_matches('=');
        ensure!(
            !token.is_empty()
                && token
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"-._~+/".contains(&b)),
            "API key must be a nonempty bearer token (letters, digits, -._~+/, optional trailing =)"
        );
        Ok(Self(value.into()))
    }

    fn accepts(&self, headers: &HeaderMap) -> bool {
        let mut values = headers.get_all(header::AUTHORIZATION).iter();
        let Some((scheme, token)) = values
            .next()
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.split_once(' '))
        else {
            return false;
        };
        values.next().is_none()
            && scheme.eq_ignore_ascii_case("Bearer")
            && bool::from(
                self.0
                    .as_bytes()
                    .ct_eq(token.trim_start_matches(' ').as_bytes()),
            )
    }
}

pub(super) async fn authorize(State(key): State<ApiKey>, request: Request, next: Next) -> Response {
    if key.accepts(request.headers()) {
        return next.run(request).await;
    }
    (
        [(header::WWW_AUTHENTICATE, "Bearer")],
        ApiError(
            StatusCode::UNAUTHORIZED,
            "invalid_api_key",
            "Missing or invalid API key".into(),
        ),
    )
        .into_response()
}
