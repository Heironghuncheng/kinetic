//! The console: a page at `/console` that shows the model, its speed and
//! the last requests, and the JSON it reads.

mod layout;
mod requests;
mod watch;

use std::io::Write;

use serde_json::{json, Map, Value};

pub use layout::{layout, Place};
pub use requests::Requests;
pub use watch::{Seen, Step, Watch};

use crate::api::ApiError;
use crate::engine::Engine;
use crate::http::{self, Head};
use crate::metrics::Live;
use crate::server::{expect, not_found, send_json};

const PAGE: &[u8] = include_bytes!("../../console/index.html");
const LOGO: &[u8] = include_bytes!("../../console/kinetic.svg");
const FONTS: &[(&str, &[u8])] = &[
    (
        "manrope.woff2",
        include_bytes!("../../console/fonts/manrope.woff2"),
    ),
    (
        "geistmono.woff2",
        include_bytes!("../../console/fonts/geistmono.woff2"),
    ),
    (
        "serif-italic.woff2",
        include_bytes!("../../console/fonts/serif-italic.woff2"),
    ),
];

/// Answers the console's paths; `None` for any other.
pub fn route(engine: &Engine, head: &Head, out: &mut impl Write) -> Option<Result<(), ApiError>> {
    let rest = head.path.strip_prefix("/console")?;
    if !rest.is_empty() && !rest.starts_with('/') {
        return None;
    }
    let answer = expect(head, "GET").and_then(|_| match rest {
        "" => {
            let _ = http::write_redirect(out, "/console/");
            Ok(())
        }
        "/" => file(out, "text/html; charset=utf-8", PAGE),
        "/kinetic.svg" => file(out, "image/svg+xml", LOGO),
        "/model" => match model(engine) {
            Some(m) => send_json(out, &m),
            None => Err(ApiError {
                status: 404,
                message: "this backend does not say where it keeps the weights".into(),
            }),
        },
        "/stats" => {
            let mut s = stats(&engine.live(), engine.slots());
            if let Some(watch) = engine.watch() {
                watch.seen().add_to(&mut s);
            }
            send_json(out, &s)
        }
        "/requests" => send_json(out, &json!(engine.finished().newest_first())),
        _ => match rest.strip_prefix("/fonts/").and_then(font) {
            Some(bytes) => file(out, "font/woff2", bytes),
            None => Err(not_found(head)),
        },
    });
    Some(answer)
}

fn font(name: &str) -> Option<&'static [u8]> {
    FONTS.iter().find(|(n, _)| *n == name).map(|(_, b)| *b)
}

fn file(out: &mut impl Write, content_type: &str, body: &[u8]) -> Result<(), ApiError> {
    let _ = http::write_response(out, 200, content_type, body);
    Ok(())
}

/// The layout with the model's name, context and device.
fn model(engine: &Engine) -> Option<Value> {
    let Value::Object(layout) = engine.layout()? else {
        return None;
    };
    let mut m = Map::new();
    m.insert("name".into(), engine.name().into());
    m.extend(layout.clone());
    if let Some(watch) = engine.watch() {
        watch.seen().place_experts(&mut m);
    }
    m.insert("context".into(), engine.context_length().into());
    m.insert("device".into(), engine.device().into());
    Some(m.into())
}

/// What the engine measures now. Expert hits, the experts each layer
/// picked and a step's time split come from the backend's [`Watch`].
fn stats(live: &Live, (slots, busy): (usize, usize)) -> Value {
    let mut s = json!({
        "decode_tps": live.decode_tps,
        "prompt_tps": live.prompt_tps,
        "busy": busy,
        "slots": slots,
        "reused_tokens": live.reused_tokens,
    });
    if let Some(n) = live.tokens_per_pass {
        s["tokens_per_pass"] = n.into();
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stats_leave_out_what_is_not_measured() {
        let live = Live {
            decode_tps: 12.5,
            prompt_tps: 0.0,
            tokens_per_pass: None,
            reused_tokens: 31,
        };
        let s = stats(&live, (2, 1));
        assert_eq!(
            s,
            json!({"decode_tps": 12.5, "prompt_tps": 0.0, "busy": 1, "slots": 2, "reused_tokens": 31})
        );
        let s = stats(
            &Live {
                tokens_per_pass: Some(1.5),
                ..live
            },
            (1, 0),
        );
        assert_eq!(s["tokens_per_pass"], 1.5);
        for absent in ["hit_rate", "active", "step"] {
            assert!(s.get(absent).is_none());
        }
    }

    #[test]
    fn every_font_the_page_names_is_embedded() {
        let page = std::str::from_utf8(PAGE).unwrap();
        let named: Vec<&str> = page
            .split("url(\"fonts/")
            .skip(1)
            .filter_map(|rest| rest.split('"').next())
            .collect();
        assert_eq!(named.len(), FONTS.len());
        for name in named {
            assert!(font(name).is_some_and(|b| b.starts_with(b"wOF2")), "{name}");
        }
        assert!(page.contains("src=\"kinetic.svg\""));
    }
}
