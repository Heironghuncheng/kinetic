//! Checking a receipt's output on a loaded model in passes as wide as
//! drafts are verified: token for token on the receipt's device class, or
//! by margin on any other.

use serde::Serialize;

pub use kinetic_models::speculative::FARTHEST;

use super::Receipt;
use crate::{Engine, Follow};

/// How to check a receipt's output.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Check {
    /// Every output token must be the one decoding chooses here, as it is
    /// with the receipt's build, device class and load settings.
    Exact,
    /// Every output token must be chosen here, or be the choice were the
    /// logits here off by at most this many nats each.
    Across(f32),
    /// [`Check::Exact`] on the receipt's device class, and
    /// [`Check::Across`] with this tolerance elsewhere or when the bits
    /// differ along with the build or the load settings.
    Auto(f32),
}

/// The tolerance [`Check::Across`] takes unless told otherwise, in nats
/// per logit.
pub const TOLERANCE: f32 = 0.5;

/// What a check found.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Verdict {
    /// `identical` or `differs` for an exact check, `consistent` or
    /// `inconsistent` for one across devices.
    pub verdict: &'static str,
    /// `exact` or `across`, for across devices.
    pub check: &'static str,
    /// The device class the check ran on.
    pub device: String,
    /// Output tokens in the receipt.
    pub tokens: usize,
    /// Output tokens chosen here as the receipt has them, up to where the
    /// check stopped.
    pub matched: usize,
    /// Where the output parts from the receipt, if it does.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub difference: Option<Difference>,
    /// Across devices: tokens not chosen here but within the tolerance.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub near_ties: Vec<NearTie>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tolerance: Option<f32>,
    /// What differs between the receipt and this engine besides the
    /// output, each a reason the bits may differ.
    pub reasons: Vec<String>,
    /// BLAKE3 of the output tokens when an exact check matched them all.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blake3: Option<String>,
}

impl Verdict {
    /// Whether the output checked out.
    pub fn holds(&self) -> bool {
        matches!(self.verdict, "identical" | "consistent")
    }
}

/// The first output token where a check parts from the receipt.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Difference {
    pub position: usize,
    /// The receipt's token; `None` when the receipt ends before.
    pub receipt: Option<u32>,
    /// The token chosen here; `None` when the output ends before.
    pub here: Option<u32>,
    /// Across devices: how far apart, in nats per logit, the logits must be
    /// for the receipt's token to be chosen.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub margin: Option<f32>,
}

/// A token chosen elsewhere that the logits here put just past a boundary.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct NearTie {
    pub position: usize,
    pub margin: f32,
}

/// Checks the output of `r` on `engine`, which must hold the receipt's
/// model file; the receipt's hashes and signature are the caller's to
/// check. An automatic check that runs both gives both verdicts, the one
/// that counts last.
pub fn check(engine: &Engine, r: &Receipt, how: Check) -> Result<Vec<Verdict>, String> {
    let device = &engine
        .receipts()
        .ok_or("this engine makes no receipts")?
        .device;
    match how {
        Check::Exact => Ok(vec![exact(engine, r)?]),
        Check::Across(tolerance) => Ok(vec![across(engine, r, tolerance)?]),
        Check::Auto(tolerance) if device.class != r.device.class => {
            Ok(vec![across(engine, r, tolerance)?])
        }
        Check::Auto(tolerance) => {
            let first = exact(engine, r)?;
            if first.holds() || first.reasons.is_empty() {
                return Ok(vec![first]);
            }
            Ok(vec![first, across(engine, r, tolerance)?])
        }
    }
}

fn exact(engine: &Engine, r: &Receipt) -> Result<Verdict, String> {
    let follow = Follow::exact(r.output.tokens.ids.clone());
    let here = run(engine, r, &follow)?;
    let cmp = r.compare(&here);
    let difference = cmp
        .first_difference
        .map(|(position, receipt, here)| Difference {
            position,
            receipt,
            here,
            margin: None,
        });
    Ok(Verdict {
        verdict: if difference.is_some() {
            "differs"
        } else {
            "identical"
        },
        check: "exact",
        matched: difference.map_or(r.output.tokens.count, |d| d.position),
        blake3: difference
            .is_none()
            .then(|| here.output.tokens.blake3.clone()),
        device: here.device.class,
        tokens: r.output.tokens.count,
        difference,
        near_ties: Vec::new(),
        tolerance: None,
        reasons: cmp.reasons,
    })
}

fn across(engine: &Engine, r: &Receipt, tolerance: f32) -> Result<Verdict, String> {
    let want = &r.output.tokens.ids;
    let follow = Follow::judged(want.clone(), tolerance);
    let here = run(engine, r, &follow)?;
    let judged = follow.judgements();
    let got = &here.output.tokens.ids;
    let far = (0..judged.len().min(want.len())).find(|&i| judged[i].margin > tolerance);
    let difference = match far {
        Some(i) => Some(Difference {
            position: i,
            receipt: Some(want[i]),
            here: Some(judged[i].chosen),
            margin: Some(judged[i].margin),
        }),
        None => (got.len() != want.len()).then(|| {
            let position = got.len().min(want.len());
            Difference {
                position,
                receipt: want.get(position).copied(),
                here: got.get(position).copied(),
                margin: None,
            }
        }),
    };
    let end = difference.map_or(want.len(), |d| d.position);
    let judged = &judged[..end.min(judged.len())];
    let near_ties = (0..judged.len())
        .filter(|&i| judged[i].chosen != want[i])
        .map(|i| NearTie {
            position: i,
            margin: judged[i].margin,
        })
        .collect();
    Ok(Verdict {
        verdict: match difference {
            Some(_) => "inconsistent",
            None => "consistent",
        },
        check: "across",
        device: here.device.class.clone(),
        tokens: want.len(),
        matched: (0..judged.len())
            .filter(|&i| judged[i].chosen == want[i])
            .count(),
        difference,
        near_ties,
        tolerance: Some(tolerance),
        reasons: r.compare(&here).reasons,
        blake3: None,
    })
}

/// Runs the receipt's prompt along `follow`, as a receipt of this engine.
fn run(engine: &Engine, r: &Receipt, follow: &Follow) -> Result<Receipt, String> {
    let request = r.request()?;
    let c = engine
        .complete_along(r.prompt.ids.clone(), &request, follow)
        .map_err(|e| e.0)?;
    let receipts = engine.receipts().ok_or("this engine makes no receipts")?;
    receipts.make(r.input.clone(), r.sampling.constraint.clone(), &request, &c)
}
