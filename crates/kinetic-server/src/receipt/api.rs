//! `POST /v1/receipts/verify`: checks a receipt against the model this
//! server holds.

use serde_json::{json, Value};

use super::{check, Check, Receipt, TOLERANCE};
use crate::api::ApiError;
use crate::Engine;

/// Answers a request holding a receipt, bare or as `receipt` beside
/// `check` (`auto`, `exact` or `across`) and `tolerance`.
pub(crate) fn verify(engine: &Engine, body: Value) -> Result<Value, ApiError> {
    let (receipt, options) = match body.get("receipt") {
        Some(r) if r.is_object() => (r.clone(), body),
        _ => (body, Value::Null),
    };
    let r = Receipt::parse(&receipt.to_string()).map_err(ApiError::invalid)?;
    let tolerance = match &options["tolerance"] {
        Value::Null => TOLERANCE,
        v => v
            .as_f64()
            .filter(|t| *t >= 0.0)
            .ok_or_else(|| ApiError::invalid("tolerance must be a number of nats, 0 or more"))?
            as f32,
    };
    let how = match options["check"].as_str().unwrap_or("auto") {
        "auto" => Check::Auto(tolerance),
        "exact" => Check::Exact,
        "across" => Check::Across(tolerance),
        other => {
            return Err(ApiError::invalid(format!(
                "check {other:?} is not one of auto, exact, across"
            )))
        }
    };
    let signer = r.check().map_err(ApiError::invalid)?.map(str::to_owned);
    let receipts = engine
        .receipts()
        .ok_or_else(|| ApiError::invalid("this server does not make receipts"))?;
    let here = receipts.model_file().map_err(|message| ApiError {
        status: 500,
        message,
    })?;
    if here.blake3 != r.model.blake3 {
        return Err(ApiError::invalid(format!(
            "this server holds {}, not the receipt's model file: BLAKE3 {} here, {} in the receipt",
            here.file, here.blake3, r.model.blake3
        )));
    }
    let verdicts = check(engine, &r, how).map_err(ApiError::invalid)?;
    let verified = verdicts.last().is_some_and(|v| v.holds());
    Ok(json!({
        "object": "receipt.verification",
        "verified": verified,
        "signature": signer.map(|key| json!({"valid": true, "public_key": key})),
        "model": {"file": here.file, "blake3": here.blake3},
        "verdicts": verdicts,
    }))
}
