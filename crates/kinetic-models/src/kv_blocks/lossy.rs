use std::io;
use std::path::PathBuf;

use half::f16;

use super::codec::{Rounding, TileCodec};

/// How keys and values are rounded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvRounding {
    pub k: Rounding,
    pub v: Rounding,
}
use super::store::{BlockStore, StoreStats};

/// Keys and values kept rounded by a [`TileCodec`], a tile of positions at
/// a time and each head of keys and of values apart, the tiles from the
/// first on, in a [`BlockStore`].
pub struct LossyTiles {
    /// For keys, then for values.
    codecs: [TileCodec; 2],
    heads: usize,
    store: BlockStore,
    tiles: usize,
}

/// Values per rounding group, as in KVarN.
const GROUP: usize = 128;

impl LossyTiles {
    /// Tiles of `rows` positions of `heads` heads of `dim` values each,
    /// keys and values rounded as `rounding` says, as many as `ram_bytes`
    /// holds in memory and the rest in a file at `path`.
    pub fn new(
        rounding: KvRounding,
        rows: usize,
        dim: usize,
        heads: usize,
        ram_bytes: usize,
        path: PathBuf,
    ) -> LossyTiles {
        let codec = |rounding| TileCodec {
            rounding,
            rows,
            dim,
            group: GROUP.min(dim),
        };
        let codecs = [codec(rounding.k), codec(rounding.v)];
        let record = heads * (codecs[0].tile_bytes() + codecs[1].tile_bytes());
        LossyTiles {
            codecs,
            heads,
            store: BlockStore::new(record, ram_bytes, path),
            tiles: 0,
        }
    }

    /// Positions per tile.
    pub fn rows(&self) -> usize {
        self.codecs[0].rows
    }

    /// Positions held, those of the first tiles.
    pub fn positions(&self) -> usize {
        self.tiles * self.rows()
    }

    /// Where head `h` of keys (`i` 0) or values (1) starts in a record, and
    /// its codec.
    fn part(&self, i: usize, h: usize) -> (usize, &TileCodec) {
        let k = self.codecs[0].tile_bytes();
        let at = match i {
            0 => h * k,
            _ => self.heads * k + h * self.codecs[1].tile_bytes(),
        };
        (at, &self.codecs[i])
    }

    pub fn stats(&self) -> StoreStats {
        self.store.stats()
    }

    /// Bytes per position, keys and values of every head.
    pub fn bytes_per_position(&self) -> f64 {
        self.store.record() as f64 / self.rows() as f64
    }

    /// Rounds the next tile from its keys and values, f16 bits, a row of
    /// every head per position.
    pub fn push(&mut self, k: &[u16], v: &[u16]) -> io::Result<()> {
        let (dim, rows) = (self.codecs[0].dim, self.rows());
        let width = self.heads * dim;
        let mut record = vec![0; self.store.record()];
        let mut tile = vec![0.0; rows * dim];
        for (i, x) in [k, v].into_iter().enumerate() {
            for h in 0..self.heads {
                for (r, row) in tile.chunks_exact_mut(dim).enumerate() {
                    let src = &x[r * width + h * dim..][..dim];
                    row.iter_mut()
                        .zip(src)
                        .for_each(|(o, &b)| *o = f16::from_bits(b).to_f32());
                }
                let (at, codec) = self.part(i, h);
                codec.encode(&tile, &mut record[at..at + codec.tile_bytes()]);
            }
        }
        self.store.write(self.tiles, 0, &record)?;
        self.tiles += 1;
        Ok(())
    }

    /// The keys and values of position `pos`, held, as f16 bits.
    pub fn row(&mut self, pos: usize, k: &mut [u16], v: &mut [u16]) -> io::Result<()> {
        let (dim, rows) = (self.codecs[0].dim, self.rows());
        let slot = self.store.fetch(&[pos / rows])?[0];
        let mut row = vec![0.0; dim];
        for (i, out) in [k, v].into_iter().enumerate() {
            for h in 0..self.heads {
                let (at, codec) = self.part(i, h);
                let record = self.store.slot(slot);
                codec.decode_row(&record[at..at + codec.tile_bytes()], pos % rows, &mut row);
                for (o, x) in out[h * dim..][..dim].iter_mut().zip(&row) {
                    *o = f16::from_f32(*x).to_bits();
                }
            }
        }
        Ok(())
    }

    /// Drops the tiles from the one holding `pos` on.
    pub fn forget_from(&mut self, pos: usize) {
        self.tiles = self.tiles.min(pos / self.rows());
        self.store.forget_from(self.tiles);
    }
}
