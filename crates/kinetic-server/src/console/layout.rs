//! The model as the console draws it: its layers and their tensors, and
//! where each tensor lives.

use std::collections::BTreeMap;

use kinetic_gguf::{Gguf, TensorInfo};
use serde_json::{json, Value};

/// Where a backend keeps a weight.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Place {
    /// In the memory of the device the model runs on.
    Gpu,
    /// In host memory.
    Ram,
    /// On disk, read in when it is used.
    Disk,
}

impl Place {
    fn name(self) -> &'static str {
        match self {
            Place::Gpu => "gpu",
            Place::Ram => "ram",
            Place::Disk => "disk",
        }
    }

    pub(super) fn letter(self) -> char {
        match self {
            Place::Gpu => 'g',
            Place::Ram => 'r',
            Place::Disk => 'd',
        }
    }
}

/// The layers and global tensors of the model in `gguf`, each tensor placed
/// by `place`; `None` when `place` does not know some tensor.
pub fn layout(gguf: &Gguf, place: impl Fn(&str) -> Option<Place>) -> Option<Value> {
    let key = |k: &str| gguf.arch_key(k).and_then(|v| v.as_u64());
    let mut layers: BTreeMap<u64, Vec<&TensorInfo>> = BTreeMap::new();
    let mut globals = Vec::new();
    for t in &gguf.tensors {
        match block_of(&t.name) {
            Some(n) => layers.entry(n).or_default().push(t),
            None => globals.push(t),
        }
    }
    let count = key("block_count").unwrap_or_else(|| layers.keys().last().map_or(0, |n| n + 1));
    let extra = layers.split_off(&count);
    let experts = Experts {
        count: key("expert_count"),
        used: key("expert_used_count"),
    };
    let layers = (0..count)
        .map(|n| {
            layer(
                layers.get(&n).map_or(&[][..], Vec::as_slice),
                &experts,
                &place,
            )
        })
        .collect::<Option<Vec<_>>>()?;
    let mut global = globals
        .iter()
        .map(|t| tensor(t, global_role(&t.name), &place))
        .collect::<Option<Vec<_>>>()?;
    for t in extra.into_values().flatten() {
        global.push(tensor(t, "draft", &place)?);
    }
    let end = gguf.tensors.iter().map(|t| t.offset + t.size).max();
    Some(json!({
        "architecture": gguf.architecture(),
        "parameters": gguf.tensors.iter().map(TensorInfo::elements).sum::<u64>(),
        "bytes": end.unwrap_or(gguf.data_offset),
        "layers": layers,
        "globals": global,
    }))
}

/// The expert counts the header gives, if any.
struct Experts {
    count: Option<u64>,
    used: Option<u64>,
}

fn block_of(name: &str) -> Option<u64> {
    name.strip_prefix("blk.")?.split('.').next()?.parse().ok()
}

fn layer(
    tensors: &[&TensorInfo],
    experts: &Experts,
    place: &impl Fn(&str) -> Option<Place>,
) -> Option<Value> {
    let (routed, blocks): (Vec<&TensorInfo>, Vec<&TensorInfo>) = tensors
        .iter()
        .copied()
        .partition(|t| t.name.contains("_exps"));
    let blocks = blocks
        .iter()
        .map(|t| tensor(t, block_role(local(&t.name)), place))
        .collect::<Option<Vec<_>>>()?;
    let mut out = json!({"kind": kind(tensors), "blocks": blocks});
    if !routed.is_empty() {
        out["experts"] = routed_experts(&routed, experts, place)?;
    }
    Some(out)
}

fn routed_experts(
    tensors: &[&TensorInfo],
    experts: &Experts,
    place: &impl Fn(&str) -> Option<Place>,
) -> Option<Value> {
    let largest = tensors.iter().max_by_key(|t| t.size)?;
    let count = experts
        .count
        .or_else(|| largest.dims.last().copied())
        .filter(|&n| n > 0)?;
    let bytes: u64 = tensors.iter().map(|t| t.size).sum();
    let at = place(&largest.name)?.letter();
    Some(json!({
        "count": count,
        "used": experts.used,
        "bytes": bytes / count,
        "type": largest.ty.name(),
        "place": std::iter::repeat_n(at, count as usize).collect::<String>(),
    }))
}

fn tensor(t: &TensorInfo, role: &str, place: &impl Fn(&str) -> Option<Place>) -> Option<Value> {
    Some(json!({
        "name": t.name,
        "role": role,
        "type": t.ty.name(),
        "dims": t.dims,
        "bytes": t.size,
        "place": place(&t.name)?.name(),
    }))
}

/// A layer tensor's name without `blk.<n>.`.
fn local(name: &str) -> &str {
    name.splitn(3, '.').nth(2).unwrap_or(name)
}

fn kind(tensors: &[&TensorInfo]) -> &'static str {
    let has = |prefix: &str| tensors.iter().any(|t| local(&t.name).starts_with(prefix));
    let attention = has("attn_q.") || has("attn_k.") || has("attn_q_a");
    match (
        has("ssm_"),
        has("shortconv."),
        attention || has("attn_qkv."),
    ) {
        (true, _, _) if attention => "hybrid",
        (true, _, _) => "recurrent",
        (_, true, _) => "convolution",
        (_, _, true) => "attention",
        _ => "feed-forward",
    }
}

fn block_role(name: &str) -> &'static str {
    if name.contains("norm") {
        "norm"
    } else if name.starts_with("ffn_gate_inp") {
        "router"
    } else if name.contains("_shexp") {
        "shared"
    } else if name.starts_with("ffn") {
        "ffn"
    } else {
        "mixer"
    }
}

fn global_role(name: &str) -> &'static str {
    if name.contains("norm") {
        "norm"
    } else if name.starts_with("per_layer_token_embd") {
        "table"
    } else if name.starts_with("token_embd") {
        "embedding"
    } else if name.starts_with("output.") {
        "head"
    } else {
        "other"
    }
}

#[cfg(test)]
mod tests {
    use kinetic_gguf::{TensorType, Value as Meta};

    use super::*;

    fn gguf(keys: &[(&str, u32)], tensors: &[(&str, &[u64], TensorType, u64)]) -> Gguf {
        let mut offset = 4096;
        let tensors = tensors
            .iter()
            .map(|&(name, dims, ty, size)| {
                let t = TensorInfo {
                    name: name.into(),
                    dims: dims.to_vec(),
                    ty,
                    offset,
                    size,
                };
                offset += size;
                t
            })
            .collect();
        let mut metadata = vec![("general.architecture".into(), Meta::String("moe".into()))];
        metadata.extend(
            keys.iter()
                .map(|&(k, v)| (format!("moe.{k}"), Meta::U32(v))),
        );
        Gguf {
            version: 3,
            alignment: 32,
            data_offset: 4096,
            metadata,
            tensors,
        }
    }

    #[test]
    fn layers_experts_and_globals() {
        use TensorType::{F32, Q4K, Q8_0};
        let g = gguf(
            &[
                ("block_count", 2),
                ("expert_count", 4),
                ("expert_used_count", 2),
            ],
            &[
                ("token_embd.weight", &[64, 100], Q8_0, 6800),
                ("blk.0.attn_norm.weight", &[64], F32, 256),
                ("blk.0.attn_q.weight", &[64, 64], Q8_0, 4352),
                ("blk.0.ffn_gate_inp.weight", &[64, 4], F32, 1024),
                ("blk.0.ffn_up_exps.weight", &[64, 32, 4], Q4K, 4000),
                ("blk.0.ffn_down_exps.weight", &[32, 64, 4], Q8_0, 4400),
                ("blk.1.ssm_in.weight", &[64, 128], Q8_0, 8704),
                ("blk.1.ffn_up.weight", &[64, 32], Q8_0, 2176),
                ("blk.2.nextn.eh_proj.weight", &[128, 64], Q8_0, 8704),
                ("output_norm.weight", &[64], F32, 256),
                ("output.weight", &[64, 100], Q8_0, 6800),
            ],
        );
        let m = layout(&g, |_| Some(Place::Ram)).unwrap();
        assert_eq!(m["bytes"], 4096 + 47472);
        assert_eq!(
            m["parameters"],
            6400 + 64 + 4096 + 256 + 8192 + 8192 + 8192 + 2048 + 8192 + 64 + 6400
        );
        let layers = m["layers"].as_array().unwrap();
        assert_eq!(layers.len(), 2);
        assert_eq!(layers[0]["kind"], "attention");
        assert_eq!(layers[1]["kind"], "recurrent");
        let roles: Vec<&str> = layers[0]["blocks"]
            .as_array()
            .unwrap()
            .iter()
            .map(|b| b["role"].as_str().unwrap())
            .collect();
        assert_eq!(roles, ["norm", "mixer", "router"]);
        let e = &layers[0]["experts"];
        assert_eq!(e["count"], 4);
        assert_eq!(e["used"], 2);
        assert_eq!(e["bytes"], 2100);
        assert_eq!(e["type"], "Q8_0");
        assert_eq!(e["place"], "rrrr");
        assert!(layers[1].get("experts").is_none());
        let globals: Vec<(&str, &str)> = m["globals"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| (t["name"].as_str().unwrap(), t["role"].as_str().unwrap()))
            .collect();
        assert_eq!(
            globals,
            [
                ("token_embd.weight", "embedding"),
                ("output_norm.weight", "norm"),
                ("output.weight", "head"),
                ("blk.2.nextn.eh_proj.weight", "draft"),
            ]
        );
        assert_eq!(m["globals"][0]["dims"], json!([64, 100]));
        assert_eq!(m["globals"][0]["place"], "ram");
    }

    #[test]
    fn places_come_from_the_backend() {
        let g = gguf(
            &[("block_count", 1)],
            &[
                ("token_embd.weight", &[64, 100], TensorType::Q8_0, 6800),
                (
                    "blk.0.shortconv.in_proj.weight",
                    &[64, 192],
                    TensorType::Q8_0,
                    13056,
                ),
            ],
        );
        let gpu_layers = |name: &str| {
            Some(if name.starts_with("blk.") {
                Place::Gpu
            } else {
                Place::Disk
            })
        };
        let m = layout(&g, gpu_layers).unwrap();
        assert_eq!(m["layers"][0]["kind"], "convolution");
        assert_eq!(m["layers"][0]["blocks"][0]["place"], "gpu");
        assert_eq!(m["globals"][0]["place"], "disk");
        assert!(layout(&g, |_| None).is_none());
    }

    #[test]
    fn experts_count_from_the_tensor_without_a_key() {
        let g = gguf(
            &[],
            &[(
                "blk.0.ffn_gate_up_exps.weight",
                &[64, 64, 8],
                TensorType::Q8_0,
                8000,
            )],
        );
        let m = layout(&g, |_| Some(Place::Gpu)).unwrap();
        assert_eq!(m["layers"][0]["experts"]["count"], 8);
        assert_eq!(m["layers"][0]["experts"]["used"], Value::Null);
        assert_eq!(m["layers"][0]["experts"]["place"], "gggggggg");
        assert_eq!(m["layers"][0]["kind"], "feed-forward");
    }
}
