use super::*;

#[test]
fn hits_keep_their_slots_and_misses_take_free_ones() {
    let mut c = BlockCache::new(3);
    let p = c.request(&[7, 2]).unwrap();
    assert_eq!(p.slots.len(), 2);
    assert_eq!(p.misses.len(), 2);
    let q = c.request(&[2, 9]).unwrap();
    assert_eq!(q.slots[0], p.slots[1]);
    assert_eq!(
        q.misses,
        vec![Miss {
            block: 9,
            slot: q.slots[1],
            evicted: None
        }]
    );
}

#[test]
fn the_block_used_longest_ago_goes_first() {
    let mut c = BlockCache::new(2);
    c.request(&[1]).unwrap();
    c.request(&[2]).unwrap();
    let p = c.request(&[3]).unwrap();
    assert_eq!(p.misses[0].evicted, Some(1));
    assert_eq!(c.slot(1), None);
    assert!(c.slot(2).is_some());
}

#[test]
fn blocks_used_often_get_grace() {
    let mut c = BlockCache::new(2);
    for _ in 0..4 {
        c.request(&[1]).unwrap();
    }
    c.request(&[2]).unwrap();
    // block 1 was last used before block 2, but four uses outrank one
    let p = c.request(&[3]).unwrap();
    assert_eq!(p.misses[0].evicted, Some(2));
}

#[test]
fn a_request_never_evicts_its_own_blocks() {
    let mut c = BlockCache::new(4);
    c.request(&[0, 1, 2, 3]).unwrap();
    let p = c.request(&[3, 4, 2, 5]).unwrap();
    let evicted: Vec<usize> = p.misses.iter().filter_map(|m| m.evicted).collect();
    assert!(evicted.iter().all(|b| ![3, 4, 2, 5].contains(b)));
    for (i, &b) in [3, 4, 2, 5].iter().enumerate() {
        assert_eq!(c.slot(b), Some(p.slots[i]));
    }
}

#[test]
fn a_request_too_large_changes_nothing() {
    let mut c = BlockCache::new(2);
    c.request(&[1, 2]).unwrap();
    assert_eq!(c.request(&[3, 4, 3, 5]), Err(Full { asked: 3, slots: 2 }));
    assert!(c.slot(1).is_some() && c.slot(2).is_some());
    assert_eq!(c.request(&[4, 4]).unwrap().misses.len(), 1);
}

#[test]
fn forgotten_blocks_free_their_slots() {
    let mut c = BlockCache::new(3);
    c.request(&[1, 5, 6]).unwrap();
    c.forget_from(5);
    assert_eq!(c.held().count(), 1);
    let p = c.request(&[2, 3]).unwrap();
    assert!(p.misses.iter().all(|m| m.evicted.is_none()));
}

fn temp_path(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("kinetic-test-{}-{name}", std::process::id()))
}

#[test]
fn records_come_back_from_the_file_unchanged() {
    let path = temp_path("store");
    let mut s = BlockStore::new(4, 8, path.clone());
    for b in 0..10u8 {
        s.write(b as usize, 0, &[b, b + 1, b + 2, b + 3]).unwrap();
    }
    assert!(path.exists());
    for b in (0..10u8).rev() {
        let slot = s.fetch(&[b as usize]).unwrap()[0];
        assert_eq!(s.slot(slot), [b, b + 1, b + 2, b + 3]);
    }
    let stats = s.stats();
    assert!(stats.reads > 0 && stats.writes > 0);
    drop(s);
    assert!(!path.exists());
}

#[test]
fn unwritten_records_read_as_zeros_and_writes_land_in_place() {
    let mut s = BlockStore::new(4, 64, temp_path("zeros"));
    s.write(3, 2, &[9, 9]).unwrap();
    let slots = s.fetch(&[3, 4]).unwrap();
    assert_eq!(s.slot(slots[0]), [0, 0, 9, 9]);
    assert_eq!(s.slot(slots[1]), [0; 4]);
    assert_eq!(s.disk_bytes(), 0);
}

#[test]
fn flushing_puts_every_record_in_the_file() {
    let path = temp_path("flush");
    let mut s = BlockStore::new(2, 4, path.clone());
    for b in 0..5u8 {
        s.write(b as usize, 0, &[b, 7]).unwrap();
    }
    s.flush(5).unwrap();
    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(bytes, [0, 7, 1, 7, 2, 7, 3, 7, 4, 7]);
}

/// A tile whose columns differ wildly in size, with an outlier column.
fn skewed_tile(rows: usize, dim: usize) -> Vec<f32> {
    let mut seed = 7u32;
    (0..rows * dim)
        .map(|i| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let x = (seed >> 8) as f32 / (1 << 24) as f32 - 0.5;
            let c = i % dim;
            x * (1.0 + c as f32 / 8.0) + if c == 3 { 20.0 } else { 0.0 }
        })
        .collect()
}

fn relative_error(codec: &TileCodec, tile: &[f32]) -> f32 {
    let mut enc = vec![0; codec.tile_bytes()];
    codec.encode(tile, &mut enc);
    let mut row = vec![0.0; codec.dim];
    let (mut err, mut norm) = (0.0, 0.0);
    for r in 0..codec.rows {
        codec.decode_row(&enc, r, &mut row);
        for (a, b) in row.iter().zip(&tile[r * codec.dim..]) {
            err += (a - b) * (a - b);
            norm += b * b;
        }
    }
    (err / norm).sqrt()
}

#[test]
fn two_bit_tiles_decode_close_and_small() {
    let codec = TileCodec {
        rounding: Rounding::TwoBit,
        rows: 32,
        dim: 64,
        group: 32,
    };
    let tile = skewed_tile(32, 64);
    // uniform noise is the worst case: four levels leave about a third
    assert!(relative_error(&codec, &tile) < 0.4);
}

/// Bits per value at the shape keys and values are stored in: tiles of
/// 128 positions, heads of 256, groups of 128.
fn bits_per_value(rounding: Rounding) -> f64 {
    let codec = TileCodec {
        rounding,
        rows: 128,
        dim: 256,
        group: 128,
    };
    8.0 * codec.tile_bytes() as f64 / (128.0 * 256.0)
}

#[test]
fn rounded_formats_take_what_they_promise() {
    assert!(bits_per_value(Rounding::TwoBit) < 2.5);
    assert!(bits_per_value(Rounding::Ternary) < 2.0);
    assert!(bits_per_value(Rounding::Q8) < 8.5);
}

#[test]
fn ternary_tiles_decode_roughly_and_smaller() {
    let codec = TileCodec {
        rounding: Rounding::Ternary,
        rows: 32,
        dim: 64,
        group: 32,
    };
    let tile = skewed_tile(32, 64);
    assert!(relative_error(&codec, &tile) < 0.5);
    let two = TileCodec {
        rounding: Rounding::TwoBit,
        ..codec
    };
    assert!(codec.tile_bytes() < two.tile_bytes());
}

#[test]
fn q8_tiles_decode_almost_exactly() {
    let codec = TileCodec {
        rounding: Rounding::Q8,
        rows: 32,
        dim: 64,
        group: 32,
    };
    assert!(relative_error(&codec, &skewed_tile(32, 64)) < 0.02);
}

#[test]
fn rounded_tiles_come_back_by_position() {
    let path = temp_path("lossy");
    let (rows, dim, heads) = (8, 16, 2);
    let rounding = KvRounding {
        k: Rounding::Q8,
        v: Rounding::Ternary,
    };
    let mut tiles = LossyTiles::new(rounding, rows, dim, heads, 1, path);
    let row = |p: usize, i: usize| half::f16::from_f32((p * 7 + i) as f32 / 50.0 - 1.0).to_bits();
    let tile = |t: usize| -> Vec<u16> {
        (0..rows * heads * dim)
            .map(|j| row(t * rows + j / (heads * dim), j % (heads * dim)))
            .collect()
    };
    tiles.push(&tile(0), &tile(0)).unwrap();
    let two = [tile(1), tile(2)].concat();
    tiles.push(&two, &two).unwrap();
    assert_eq!(tiles.positions(), 24);
    let width = heads * dim;
    let (mut k, mut v) = (vec![0; 3 * 2 * width], vec![0; 3 * 2 * width]);
    tiles
        .decode(&[Some(13), None, Some(2)], 2, &mut k, &mut v)
        .unwrap();
    assert!(k[2 * width..4 * width].iter().all(|&b| b == 0));
    for (chunk, first) in [(0, 13), (2, 2)] {
        for (i, &b) in k[chunk * 2 * width..][..2 * width].iter().enumerate() {
            let want = half::f16::from_bits(row(first + i / width, i % width)).to_f32();
            assert!((half::f16::from_bits(b).to_f32() - want).abs() < 0.02);
        }
    }
    tiles.forget_from(13);
    assert_eq!(tiles.positions(), 8);
}
