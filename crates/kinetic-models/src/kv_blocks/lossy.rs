use std::io;
use std::path::PathBuf;

use half::f16;
use kinetic_cpu::pool;

use super::codec::{Rounding, TileCodec};
use super::store::{BlockStore, StoreStats};

/// How keys and values are rounded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvRounding {
    pub k: Rounding,
    pub v: Rounding,
}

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

    /// Rounds the next tiles from their keys and values, f16 bits, a row of
    /// every head per position, whole tiles only.
    pub fn push(&mut self, k: &[u16], v: &[u16]) -> io::Result<()> {
        let (dim, rows) = (self.codecs[0].dim, self.rows());
        let width = self.heads * dim;
        let tiles = k.len() / (rows * width);
        let parts = 2 * self.heads;
        let encoded = pool::map(tiles * parts, |j| {
            let (t, i, h) = (j / parts, j % parts / self.heads, j % self.heads);
            let x = [k, v][i];
            let tile: Vec<f32> = (0..rows)
                .flat_map(|r| &x[(t * rows + r) * width + h * dim..][..dim])
                .map(|&b| f16::from_bits(b).to_f32())
                .collect();
            let codec = &self.codecs[i];
            let mut out = vec![0; codec.tile_bytes()];
            codec.encode(&tile, &mut out);
            out
        });
        for parts in encoded.chunks_exact(parts) {
            let record: Vec<u8> = parts.concat();
            self.store.write(self.tiles, 0, &record)?;
            self.tiles += 1;
        }
        Ok(())
    }

    /// Decodes `len` positions from `firsts[i]` into chunk `i` of `k` and of
    /// `v`, f16 bits, a row of every head per position, for each position
    /// given; the chunks of `None` stay as they are. Each run of positions
    /// lies in one tile.
    pub fn decode(
        &mut self,
        firsts: &[Option<usize>],
        len: usize,
        k: &mut [u16],
        v: &mut [u16],
    ) -> io::Result<()> {
        let rows = self.rows();
        let chunk = len * self.heads * self.codecs[0].dim;
        let mut from = 0;
        while from < firsts.len() {
            let mut tiles: Vec<usize> = Vec::new();
            let mut to = from;
            while to < firsts.len() {
                if let Some(p) = firsts[to] {
                    if !tiles.contains(&(p / rows)) {
                        if tiles.len() == self.store.ram_records() {
                            break;
                        }
                        tiles.push(p / rows);
                    }
                }
                to += 1;
            }
            let slots = self.store.fetch(&tiles)?;
            let this = &*self;
            pool::for_each_chunk_pair(
                &mut k[from * chunk..to * chunk],
                chunk,
                &mut v[from * chunk..to * chunk],
                chunk,
                |i, k, v| {
                    if let Some(p) = firsts[from + i] {
                        let at = tiles.iter().position(|&t| t == p / rows).expect("fetched");
                        this.decode_run(slots[at], p % rows, k, v);
                    }
                },
            );
            from = to;
        }
        Ok(())
    }

    /// Decodes rows `row..` of the tile in memory slot `slot`, as many as
    /// `k` and `v` hold.
    fn decode_run(&self, slot: usize, row: usize, k: &mut [u16], v: &mut [u16]) {
        let dim = self.codecs[0].dim;
        let width = self.heads * dim;
        let record = self.store.slot(slot);
        let mut values = vec![0.0; dim];
        for (i, out) in [k, v].into_iter().enumerate() {
            for (r, out) in out.chunks_exact_mut(width).enumerate() {
                for h in 0..self.heads {
                    let (at, codec) = self.part(i, h);
                    codec.decode_row(&record[at..at + codec.tile_bytes()], row + r, &mut values);
                    for (o, x) in out[h * dim..][..dim].iter_mut().zip(&values) {
                        *o = f16::from_f32(*x).to_bits();
                    }
                }
            }
        }
    }

    /// Drops the tiles from the one holding `pos` on.
    pub fn forget_from(&mut self, pos: usize) {
        self.tiles = self.tiles.min(pos / self.rows());
        self.store.forget_from(self.tiles);
    }
}
