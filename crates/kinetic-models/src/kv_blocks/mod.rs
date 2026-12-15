//! Keys and values kept in blocks across tiers: a device cache of the
//! blocks in use, host memory, and a file.
//!
//! Attention that selects whole blocks of positions, such as Qwen Sparse
//! Attention, reads only the blocks it picks, the way a mixture-of-experts
//! layer reads only the experts it routes to. Its keys and values can then
//! live off the device, which keeps the small per-block keys the selection
//! scores and a cache of recently picked blocks; picked blocks that are not
//! there are copied in before attention runs. The selection is the model's
//! own, so attention reads exactly the values it would read with every
//! block on the device.
//!
//! [`BlockCache`] decides which blocks a fixed number of slots holds;
//! [`BlockStore`] keeps records of blocks in host memory up to a budget and
//! the rest in a file.

mod cache;
mod codec;
mod lossy;
mod store;
#[cfg(test)]
mod tests;

pub use cache::{BlockCache, Full, Miss, Plan, MOST_GRACE};
pub use codec::{Rounding, TileCodec};
pub use lossy::{KvRounding, LossyTiles};
pub use store::{BlockStore, StoreStats};
