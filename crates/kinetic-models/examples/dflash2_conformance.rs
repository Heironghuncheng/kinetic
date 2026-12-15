//! Runs a DFlash2 drafter on inputs written by `scripts/dflash2_reference.py`
//! and writes what it drafts, for the script to compare with its own port of
//! the reference implementation. A case directory holds `features.f32`, the
//! target's hidden states of every committed position, `anchor.f32` and
//! `mask.f32`, the two embeddings a block reads, and `meta.txt`, the anchor
//! token. The head is a stand-in both sides share: the selector's
//! predecessor codes times its projection of the hidden state.
//!
//! cargo run --release -p kinetic-models --example dflash2_conformance -- drafter.gguf case-dir...

use std::fs;
use std::path::Path;

use kinetic_cpu::matmul;
use kinetic_gguf::GgufFile;
use kinetic_models::Dflash2;
use kinetic_quant::Matrix;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let path = args
        .next()
        .ok_or("usage: dflash2_conformance <drafter.gguf> <case-dir>...")?;
    let file = GgufFile::open(&path)?;
    let drafter = Dflash2::load(&file)?;
    let matrix = |name: &str| -> Result<Matrix, String> {
        let t = file.header().tensor(name).ok_or(format!("no {name}"))?;
        let (cols, rows) = (t.dims[0] as usize, t.dims[1] as usize);
        Ok(Matrix::new(t.ty, file.tensor_data(t), rows, cols))
    };
    let (proj, pred) = (
        matrix("selector_proj.weight")?,
        matrix("selector_pred.weight")?,
    );
    let head = |rows: &[f32]| {
        let n = rows.len() / proj.cols;
        let mut low = vec![0.0; n * proj.rows];
        matmul(&proj, rows, &mut low);
        let mut logits = vec![0.0; n * pred.rows];
        matmul(&pred, &low, &mut logits);
        logits
    };

    for dir in args {
        let dir = Path::new(&dir);
        let features = read_f32(&dir.join("features.f32"))?;
        let anchor_embedding = read_f32(&dir.join("anchor.f32"))?;
        let mask_embedding = read_f32(&dir.join("mask.f32"))?;
        let anchor: u32 = fs::read_to_string(dir.join("meta.txt"))?.trim().parse()?;

        let width = drafter.n_embd() * drafter.target_layers().len();
        let half = features.len() / width / 2 * width;
        let mut state = drafter.new_state();
        drafter.commit(&mut state, &features[..half]);
        drafter.commit(&mut state, &features[half..]);

        let hidden = std::cell::RefCell::new(Vec::new());
        let embed = |t: u32| match t == anchor {
            true => anchor_embedding.clone(),
            false => mask_embedding.clone(),
        };
        let draft = drafter.draft(
            &mut state,
            anchor,
            drafter.max_draft(),
            embed,
            |rows: &[f32]| {
                hidden.borrow_mut().extend_from_slice(rows);
                head(rows)
            },
        );
        let bytes: Vec<u8> = hidden.take().iter().flat_map(|v| v.to_le_bytes()).collect();
        fs::write(dir.join("kinetic_hidden.f32"), bytes)?;
        let tokens: Vec<String> = draft.iter().map(|(t, _)| t.to_string()).collect();
        fs::write(dir.join("kinetic_draft.txt"), tokens.join(" "))?;
        println!("{}: {}", dir.display(), tokens.join(" "));
    }
    Ok(())
}

fn read_f32(path: &Path) -> std::io::Result<Vec<f32>> {
    let bytes = fs::read(path)?;
    Ok(bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().expect("four bytes")))
        .collect())
}
