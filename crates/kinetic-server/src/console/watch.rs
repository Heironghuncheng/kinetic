//! What a backend shows of its work while requests run, kept for the
//! console to read from another thread.

use std::sync::{Mutex, PoisonError};
use std::time::Duration;

use serde_json::{json, Map, Value};

use super::Place;

/// The latest [`Seen`] of a backend, shared by its slots.
#[derive(Debug, Default)]
pub struct Watch(Mutex<Seen>);

/// What a backend last said about its experts and its steps.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Seen {
    /// Each layer with routed experts, by its number, and where each of
    /// its experts is now.
    pub experts: Vec<(usize, Vec<Place>)>,
    /// Share of picked experts found on the device, since load.
    pub hit_rate: Option<f64>,
    /// Each layer with routed experts, by its number, and the experts the
    /// latest token picked there.
    pub active: Option<Vec<(usize, Vec<u32>)>>,
    /// Where the time of one token went, over the latest request.
    pub step: Option<Step>,
}

/// One token's time and the parts of it the backend times.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Step {
    pub total: Duration,
    /// Running routed experts on the host.
    pub host: Duration,
    /// Waiting for the device to hand the host a layer's routing.
    pub wait: Duration,
    /// Copying experts to the device.
    pub copy: Duration,
}

impl Watch {
    pub fn seen(&self) -> Seen {
        self.0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    pub fn update(&self, change: impl FnOnce(&mut Seen)) {
        change(&mut self.0.lock().unwrap_or_else(PoisonError::into_inner));
    }
}

impl Seen {
    /// The expert places of `layout`'s layers replaced by those seen.
    pub(super) fn place_experts(&self, layout: &mut Map<String, Value>) {
        let Some(Value::Array(layers)) = layout.get_mut("layers") else {
            return;
        };
        for (block, places) in &self.experts {
            if let Some(experts) = layers.get_mut(*block).and_then(|l| l.get_mut("experts")) {
                experts["place"] = places.iter().map(|p| p.letter()).collect::<String>().into();
            }
        }
    }

    /// Adds what was seen to the console's `stats`.
    pub(super) fn add_to(&self, stats: &mut Value) {
        if let Some(rate) = self.hit_rate {
            stats["hit_rate"] = rate.into();
        }
        if let Some(active) = &self.active {
            let by_layer = active.iter().map(|(n, e)| (n.to_string(), json!(e)));
            stats["active"] = Value::Object(by_layer.collect());
        }
        if let Some(step) = &self.step {
            stats["step"] = step.parts();
        }
    }
}

impl Step {
    /// The parts the console draws, in milliseconds, with what is not
    /// timed as the rest.
    fn parts(&self) -> Value {
        let timed = self.host + self.wait + self.copy;
        let parts = [
            ("experts in memory", self.host, "ram"),
            ("waiting on the GPU", self.wait, "wait"),
            ("copies to the GPU", self.copy, "gpu"),
            ("everything else", self.total.saturating_sub(timed), "rest"),
        ];
        let ms = |d: Duration| d.as_secs_f64() * 1e3;
        let parts = parts.into_iter().filter(|(_, d, _)| !d.is_zero());
        json!(parts
            .map(|(name, d, place)| json!({"name": name, "ms": ms(d), "place": place}))
            .collect::<Vec<_>>())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seen_experts_replace_the_static_places() {
        let mut layout = json!({"layers": [
            {"kind": "attention"},
            {"kind": "attention", "experts": {"count": 4, "place": "rrrr"}},
        ]});
        let seen = Seen {
            experts: vec![(1, vec![Place::Gpu, Place::Ram, Place::Gpu, Place::Ram])],
            ..Seen::default()
        };
        seen.place_experts(layout.as_object_mut().unwrap());
        assert_eq!(layout["layers"][1]["experts"]["place"], "grgr");
        assert!(layout["layers"][0].get("experts").is_none());
    }

    #[test]
    fn stats_get_what_was_seen() {
        let ms = Duration::from_millis;
        let seen = Seen {
            hit_rate: Some(0.75),
            active: Some(vec![(3, vec![7, 1]), (4, vec![2, 9])]),
            step: Some(Step {
                total: ms(60),
                host: ms(30),
                wait: ms(20),
                copy: Duration::ZERO,
            }),
            ..Seen::default()
        };
        let mut stats = json!({"busy": 1});
        seen.add_to(&mut stats);
        assert_eq!(stats["hit_rate"], 0.75);
        assert_eq!(stats["active"], json!({"3": [7, 1], "4": [2, 9]}));
        let step = stats["step"].as_array().unwrap();
        let names: Vec<_> = step.iter().map(|p| p["name"].as_str().unwrap()).collect();
        assert_eq!(
            names,
            ["experts in memory", "waiting on the GPU", "everything else"]
        );
        assert!((step[2]["ms"].as_f64().unwrap() - 10.0).abs() < 1e-9);
        let mut bare = json!({});
        Seen::default().add_to(&mut bare);
        assert_eq!(bare, json!({}));
    }
}
