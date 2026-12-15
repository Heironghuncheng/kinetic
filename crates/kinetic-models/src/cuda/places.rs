//! Where the weights of the uploaded model live, for a view of the model.

use super::{CudaModel, Embeddings};
use crate::blocks::Mixer;
use crate::loader::block_of;

impl CudaModel<'_> {
    /// Whether the weight called `tensor` lives on a device. A table of
    /// per-layer inputs stays on the host, which copies only the rows a pass
    /// reads. Routed experts count as there only when every one of them
    /// always is; see [`CudaModel::experts_on_device`] for where they are now.
    pub fn on_device(&self, tensor: &str) -> bool {
        let Some(block) = block_of(tensor) else {
            return match tensor {
                "token_embd.weight" => matches!(self.embd, Embeddings::Device(_)),
                "per_layer_token_embd.weight" => false,
                _ => true,
            };
        };
        let Some(first) = self.blocks().position(|b| b == block) else {
            return self.mtp.is_some();
        };
        if first < self.front {
            return false;
        }
        let resident = || {
            self.offload
                .as_ref()
                .is_none_or(|o| o.borrow().is_resident())
        };
        !tensor.contains("_exps") || resident()
    }

    /// Each layer with routed experts, by its number, and whether each of
    /// its experts is on the device now; `None` in a model without them.
    pub fn experts_on_device(&self) -> Option<Vec<(usize, Vec<bool>)>> {
        let off = self.offload.as_ref()?.borrow();
        let layers = self.routed_blocks().enumerate();
        let placed = layers.map(|(l, block)| {
            let here = (0..off.n_experts()).map(|e| off.on_device(l, e)).collect();
            (block, here)
        });
        Some(placed.collect())
    }

    /// Each layer with routed experts, by its number, and the experts the
    /// latest token picked there; `None` when the routing never leaves the
    /// device, and so is not read here, before the first token, or in a
    /// model without experts.
    pub fn latest_picks(&self) -> Option<Vec<(usize, Vec<u32>)>> {
        let off = self.offload.as_ref()?.borrow();
        if off.is_resident() || off.latest.iter().all(Vec::is_empty) {
            return None;
        }
        let picks = self.routed_blocks().zip(&off.latest);
        Some(picks.map(|(block, p)| (block, p.clone())).collect())
    }

    /// The number of the block each layer comes from: a layer that adds
    /// n-gram inputs shares the block of the layer it feeds.
    fn blocks(&self) -> impl Iterator<Item = usize> + '_ {
        let mut next = 0;
        self.host.layers.iter().map(move |l| {
            let block = next;
            if !matches!(l.mixer, Mixer::Ngram(_)) {
                next += 1;
            }
            block
        })
    }

    /// The blocks of the layers with routed experts, in the order of the
    /// expert cache's layers.
    fn routed_blocks(&self) -> impl Iterator<Item = usize> + '_ {
        let layers = self.host.layers.iter().zip(self.blocks());
        layers.filter_map(|(l, block)| l.experts.as_ref().map(|_| block))
    }
}
