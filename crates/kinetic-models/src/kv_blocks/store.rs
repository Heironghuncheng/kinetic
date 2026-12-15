use std::fs::{File, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};

use super::cache::BlockCache;

/// Fixed-size records of a sequence's blocks in host memory, as many as a
/// byte budget holds, and the rest in a file, read back when asked for.
/// The file is made on the first record that leaves memory and removed
/// with the store.
pub struct BlockStore {
    record: usize,
    ram: BlockCache,
    slab: Vec<u8>,
    dirty: Vec<bool>,
    path: PathBuf,
    file: Option<File>,
    on_disk: Vec<bool>,
    stats: StoreStats,
}

/// What a [`BlockStore`] has done since it was made.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StoreStats {
    /// Records asked for that were in memory.
    pub hits: u64,
    /// Records read back from the file.
    pub reads: u64,
    /// Records written to the file.
    pub writes: u64,
}

impl BlockStore {
    /// A store of records of `record` bytes keeping up to `ram_bytes` of
    /// them in memory and the rest in a file at `path`.
    pub fn new(record: usize, ram_bytes: usize, path: PathBuf) -> BlockStore {
        let slots = (ram_bytes / record.max(1)).max(1);
        BlockStore {
            record,
            ram: BlockCache::new(slots),
            slab: vec![0; slots * record],
            dirty: vec![false; slots],
            path,
            file: None,
            on_disk: Vec::new(),
            stats: StoreStats::default(),
        }
    }

    pub fn record(&self) -> usize {
        self.record
    }

    /// Most records fetched at once.
    pub fn ram_records(&self) -> usize {
        self.ram.slots()
    }

    pub fn stats(&self) -> StoreStats {
        self.stats
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Bytes of host memory held.
    pub fn ram_bytes(&self) -> usize {
        self.slab.len()
    }

    /// Bytes in the file.
    pub fn disk_bytes(&self) -> u64 {
        self.file
            .as_ref()
            .and_then(|f| f.metadata().ok())
            .map_or(0, |m| m.len())
    }

    /// Brings `blocks` into memory, all at once, and returns the memory
    /// slot of each; a block never written reads as zeros.
    pub fn fetch(&mut self, blocks: &[usize]) -> io::Result<Vec<usize>> {
        let plan = self.ram.request(blocks).map_err(|full| {
            io::Error::other(format!(
                "{} records at once in a store of {}",
                full.asked, full.slots
            ))
        })?;
        self.stats.hits += (blocks.len() - plan.misses.len()) as u64;
        for miss in &plan.misses {
            if let Some(old) = miss.evicted {
                if self.dirty[miss.slot] {
                    self.write_back(old, miss.slot)?;
                }
            }
            self.dirty[miss.slot] = false;
            let at = miss.slot * self.record;
            if self.on_disk.get(miss.block) == Some(&true) {
                let offset = self.offset(miss.block);
                let file = self.file.as_ref().expect("a record on disk has a file");
                read_at(file, &mut self.slab[at..at + self.record], offset)?;
                self.stats.reads += 1;
            } else {
                self.slab[at..at + self.record].fill(0);
            }
        }
        Ok(plan.slots)
    }

    /// The record in memory slot `slot`.
    pub fn slot(&self, slot: usize) -> &[u8] {
        &self.slab[slot * self.record..][..self.record]
    }

    /// The record in memory slot `slot`, to change.
    pub fn slot_mut(&mut self, slot: usize) -> &mut [u8] {
        self.dirty[slot] = true;
        &mut self.slab[slot * self.record..][..self.record]
    }

    /// Writes `bytes` into block `block`'s record from byte `at`.
    pub fn write(&mut self, block: usize, at: usize, bytes: &[u8]) -> io::Result<()> {
        let slot = self.fetch(&[block])?[0];
        self.slot_mut(slot)[at..at + bytes.len()].copy_from_slice(bytes);
        Ok(())
    }

    /// Drops block `block` without writing it anywhere.
    pub fn discard(&mut self, block: usize) {
        if let Some(slot) = self.ram.slot(block) {
            self.dirty[slot] = false;
        }
        self.ram.forget(block);
        if let Some(on) = self.on_disk.get_mut(block) {
            *on = false;
        }
    }

    /// Drops every block from `first` on.
    pub fn forget_from(&mut self, first: usize) {
        self.ram.forget_from(first);
        self.on_disk.truncate(first);
    }

    /// Writes every record changed in memory to the file, so that the file
    /// alone holds blocks `0..blocks`.
    pub fn flush(&mut self, blocks: usize) -> io::Result<()> {
        let held: Vec<(usize, usize)> = self.ram.held().filter(|&(b, _)| b < blocks).collect();
        for (b, slot) in held {
            if self.dirty[slot] || self.on_disk.get(b) != Some(&true) {
                self.write_back(b, slot)?;
                self.dirty[slot] = false;
            }
        }
        Ok(())
    }

    fn offset(&self, block: usize) -> u64 {
        (block * self.record) as u64
    }

    fn write_back(&mut self, block: usize, slot: usize) -> io::Result<()> {
        if self.file.is_none() {
            let file = OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(true)
                .open(&self.path)?;
            self.file = Some(file);
        }
        let file = self.file.as_ref().expect("made above");
        write_at(
            file,
            &self.slab[slot * self.record..][..self.record],
            self.offset(block),
        )?;
        if self.on_disk.len() <= block {
            self.on_disk.resize(block + 1, false);
        }
        self.on_disk[block] = true;
        self.stats.writes += 1;
        Ok(())
    }
}

impl Drop for BlockStore {
    fn drop(&mut self) {
        if self.file.take().is_some() {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

#[cfg(unix)]
fn read_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<()> {
    std::os::unix::fs::FileExt::read_exact_at(file, buf, offset)
}

#[cfg(unix)]
fn write_at(file: &File, buf: &[u8], offset: u64) -> io::Result<()> {
    std::os::unix::fs::FileExt::write_all_at(file, buf, offset)
}

#[cfg(windows)]
fn read_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        match file.seek_read(buf, offset)? {
            0 => return Err(io::ErrorKind::UnexpectedEof.into()),
            n => {
                buf = &mut buf[n..];
                offset += n as u64;
            }
        }
    }
    Ok(())
}

#[cfg(windows)]
fn write_at(file: &File, mut buf: &[u8], mut offset: u64) -> io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        let n = file.seek_write(buf, offset)?;
        buf = &buf[n..];
        offset += n as u64;
    }
    Ok(())
}
