//! Where the weights of the uploaded model live, for a view of the model.

use super::VulkanModel;
use crate::loader::block_of;

impl VulkanModel<'_> {
    /// Whether the weight called `tensor` lives on the device. The token
    /// table is read on the host, a row per token; routed experts are on
    /// the device or not a whole layer at a time.
    pub fn on_device(&self, tensor: &str) -> bool {
        if tensor == "token_embd.weight" {
            return false;
        }
        let Some(block) = block_of(tensor) else {
            return true;
        };
        if block >= self.layers.len() {
            return self.mtp.is_some();
        }
        let on_host = |o: &super::VulkanOffload| o.on_host(block);
        !tensor.contains("_exps") || !self.offload.as_ref().is_some_and(on_host)
    }
}
