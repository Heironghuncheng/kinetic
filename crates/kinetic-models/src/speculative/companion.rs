use std::path::{Path, PathBuf};

use kinetic_gguf::{Gguf, GgufFile, TensorSource};

use super::dflash2::Dflash2Companion;
use super::dspark::DsparkCompanion;
use super::{Draft, Drafter, Host, Lookup, Target};
use crate::{Dflash2, Dspark, LoadError};

/// A drafter that belongs to a target model: it reads hidden states the
/// target returns for every kept token and drafts the tokens after an
/// anchor, the token about to run.
pub trait Companion {
    /// The target's layer visits whose input hidden states it reads, in the
    /// order it reads them; the number of the target's layers stands for
    /// its normalized final hidden state. With
    /// [`Companion::reads_layer_outputs`], the target's layers after which
    /// it reads them instead.
    fn target_layers(&self) -> &[usize];

    /// Whether [`Companion::target_layers`] are layers whose outputs it
    /// reads, counted over the layers with blocks of their own, rather
    /// than layer visits whose inputs it reads.
    fn reads_layer_outputs(&self) -> bool {
        false
    }

    /// The width of the target's hidden states.
    fn n_embd(&self) -> usize;

    /// Tokens of the target's vocabulary it scores.
    fn vocab(&self) -> usize;

    /// Most tokens one draft proposes.
    fn max_draft(&self) -> usize;

    /// Positions committed so far.
    fn committed(&self) -> usize;

    /// Commits the positions after those committed: per position, the
    /// target's hidden states at [`Companion::target_layers`].
    fn commit(&mut self, features: &[f32]);

    /// Up to `n` tokens after `anchor`, at the position after those
    /// committed, each with its chance given the ones before. `embed` gives
    /// a token's embedding as the target's first layer reads it, and `head`
    /// the target's logits for rows of hidden states.
    fn draft(
        &mut self,
        anchor: u32,
        n: usize,
        embed: &dyn Fn(u32) -> Vec<f32>,
        head: &dyn Fn(&[f32]) -> Vec<f32>,
    ) -> Vec<(u32, f32)>;

    /// Forgets the sequence.
    fn reset(&mut self);
}

impl<C: Companion + ?Sized> Companion for Box<C> {
    fn target_layers(&self) -> &[usize] {
        (**self).target_layers()
    }

    fn reads_layer_outputs(&self) -> bool {
        (**self).reads_layer_outputs()
    }

    fn n_embd(&self) -> usize {
        (**self).n_embd()
    }

    fn vocab(&self) -> usize {
        (**self).vocab()
    }

    fn max_draft(&self) -> usize {
        (**self).max_draft()
    }

    fn committed(&self) -> usize {
        (**self).committed()
    }

    fn commit(&mut self, features: &[f32]) {
        (**self).commit(features);
    }

    fn draft(
        &mut self,
        anchor: u32,
        n: usize,
        embed: &dyn Fn(u32) -> Vec<f32>,
        head: &dyn Fn(&[f32]) -> Vec<f32>,
    ) -> Vec<(u32, f32)> {
        (**self).draft(anchor, n, embed, head)
    }

    fn reset(&mut self) {
        (**self).reset();
    }
}

/// Drafts with a target's [`Companion`]. A context lookup is tried first,
/// since a match there is free and usually long; the companion fills in
/// where there is nothing to copy.
pub struct CompanionDrafter<C> {
    companion: C,
    /// Where each of the companion's target layers sits in a row of the
    /// target's hidden states, in units of its width.
    slots: Vec<usize>,
    pub lookup: Option<Lookup>,
}

impl<C: Companion> CompanionDrafter<C> {
    /// Makes `model` return the hidden states `companion` reads with every
    /// run; fails when the companion was not made for the model.
    pub fn new<M: Host>(companion: C, model: &mut M) -> Result<Self, LoadError> {
        model.set_taps(companion_taps(&companion, model)?)?;
        CompanionDrafter::tapped(companion, model)
    }

    /// Drafts with `companion` on `model`, which must already return the
    /// hidden states [`companion_taps`] gives.
    pub fn tapped<M: Host>(companion: C, model: &M) -> Result<Self, LoadError> {
        let taps = companion_taps(&companion, model)?;
        if model.taps() != taps.as_slice() {
            return Err(LoadError(
                "the model does not return the hidden states the drafter reads".into(),
            ));
        }
        let slots = visits(&companion, model)?
            .iter()
            .map(|l| taps.iter().position(|i| i == l).map_or(0, |i| i + 1))
            .collect();
        Ok(CompanionDrafter {
            companion,
            slots,
            // Only long matches: they beat the drafter on repeated text and
            // rarely misfire on new text.
            lookup: Some(Lookup::new(3, 4)),
        })
    }

    /// The companion's tokens after the last of `context` and their
    /// chances, when every token before it is committed.
    fn draft<M: Host>(&mut self, model: &M, context: &[u32], limit: usize) -> Vec<(u32, f32)> {
        let c = &mut self.companion;
        match context.last() {
            Some(&anchor) if c.committed() > 0 && c.committed() + 1 == context.len() => {
                let n = limit.min(c.max_draft());
                c.draft(anchor, n, &|t| model.embedding(t), &|h| {
                    model.head_logits(h)
                })
            }
            _ => Vec::new(),
        }
    }

    fn lookup<M: Target>(&mut self, model: &M, context: &[u32], limit: usize) -> Vec<u32> {
        self.lookup.as_mut().map_or_else(Vec::new, |l| {
            Drafter::<M>::propose(l, model, context, limit)
        })
    }
}

/// The layer visits of `model` whose input hidden states `companion` reads,
/// in its order, the number of layers standing for the final state.
fn visits(companion: &dyn Companion, model: &impl Host) -> Result<Vec<usize>, LoadError> {
    let unfit = || LoadError("the drafter was not made for this model".into());
    let final_state = model.n_layers();
    let layers: Vec<usize> = match companion.reads_layer_outputs() {
        true => companion
            .target_layers()
            .iter()
            .map(|&l| model.visit_after(l).ok_or_else(unfit))
            .collect::<Result<_, _>>()?,
        false => companion.target_layers().to_vec(),
    };
    if companion.n_embd() != model.n_embd()
        || companion.vocab() != model.n_vocab()
        || layers.iter().any(|&l| l > final_state)
    {
        return Err(unfit());
    }
    Ok(layers)
}

/// The taps `model` needs for `companion`: the visits it reads besides the
/// final state.
pub fn companion_taps(
    companion: &dyn Companion,
    model: &impl Host,
) -> Result<Vec<usize>, LoadError> {
    let final_state = model.n_layers();
    let mut taps: Vec<usize> = visits(companion, model)?
        .into_iter()
        .filter(|&l| l < final_state)
        .collect();
    taps.dedup();
    Ok(taps)
}

impl<M: Host, C: Companion> Drafter<M> for CompanionDrafter<C> {
    fn observe(&mut self, model: &M, tokens: &[u32], hidden: &[f32]) {
        if tokens.is_empty() {
            return;
        }
        let d = model.n_embd();
        let width = hidden.len() / tokens.len();
        let features: Vec<f32> = hidden
            .chunks_exact(width)
            .flat_map(|row| self.slots.iter().flat_map(move |&s| &row[s * d..][..d]))
            .copied()
            .collect();
        self.companion.commit(&features);
    }

    fn propose(&mut self, model: &M, context: &[u32], limit: usize) -> Vec<u32> {
        let copied = self.lookup(model, context, limit);
        if !copied.is_empty() {
            return copied;
        }
        self.draft(model, context, limit)
            .into_iter()
            .map(|(t, _)| t)
            .collect()
    }

    fn propose_tree(&mut self, model: &M, context: &[u32], limit: usize) -> Draft {
        let copied = self.lookup(model, context, limit);
        if !copied.is_empty() {
            return Draft::chain(copied);
        }
        let mut draft = Draft::default();
        let mut chance = 1.0;
        for (token, p) in self.draft(model, context, limit) {
            chance *= p;
            let parent = draft.len().checked_sub(1);
            draft.push(token, parent, chance);
        }
        draft
    }

    fn reset(&mut self, _model: &M) {
        self.companion.reset();
    }
}

type LoadCompanion =
    for<'a> fn(&'a dyn TensorSource) -> Result<Box<dyn Companion + Send + 'a>, LoadError>;

/// Drafters published beside their targets: the target architectures, how
/// the drafter's file name in the target's folder looks, the drafter's
/// architecture, the keys its header must share with the target's, each
/// under its own architecture, and how to load it.
struct Pairing {
    targets: &'static [&'static str],
    name: fn(&str) -> bool,
    arch: &'static str,
    matching: &'static [&'static str],
    load: LoadCompanion,
}

const PAIRINGS: &[Pairing] = &[
    Pairing {
        targets: &["inkling2", "inkling2_loop"],
        name: |n| n.starts_with("dspark-") && n.ends_with(".gguf"),
        arch: "dflash",
        matching: &["embedding_length", "vocab_size_unpadded"],
        load: |file| Ok(Box::new(DsparkCompanion::new(Dspark::load(file)?))),
    },
    Pairing {
        targets: &["qwen4exp"],
        name: |n| n.to_ascii_lowercase().contains("dflash2") && n.ends_with(".gguf"),
        arch: "dflash2",
        matching: &["embedding_length"],
        load: |file| Ok(Box::new(Dflash2Companion::new(Dflash2::load(file)?))),
    },
];

/// The companion drafter of the model file at `target`, whose header is
/// `header`: `explicit` when given, otherwise the first file beside it
/// whose name a pairing gives. `None` when there is none; an error when the
/// drafter found does not fit the target.
pub fn find_companion(
    target: &Path,
    header: &Gguf,
    explicit: Option<&Path>,
) -> Result<Option<PathBuf>, LoadError> {
    let arch = header.architecture().unwrap_or_default();
    let path = match explicit {
        Some(path) => path.to_path_buf(),
        None => {
            let Some(pairing) = PAIRINGS.iter().find(|p| p.targets.contains(&arch)) else {
                return Ok(None);
            };
            let folder = target.parent().unwrap_or(Path::new("."));
            let Ok(entries) = std::fs::read_dir(folder) else {
                return Ok(None);
            };
            let mut found: Vec<PathBuf> = entries
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| {
                    p.file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(pairing.name)
                })
                .collect();
            found.sort();
            match found.into_iter().next() {
                Some(path) => path,
                None => return Ok(None),
            }
        }
    };
    let file =
        GgufFile::open(&path).map_err(|e| LoadError(format!("drafter {}: {e}", path.display())))?;
    let drafter = file.header();
    let drafter_arch = drafter.architecture().unwrap_or_default();
    let Some(pairing) = PAIRINGS
        .iter()
        .find(|p| p.targets.contains(&arch) && p.arch == drafter_arch)
    else {
        return Err(LoadError(format!(
            "{} is not a drafter for this {arch} model",
            path.display()
        )));
    };
    let fits = pairing.matching.iter().all(|k| {
        let value = |h: &Gguf, a: &str| h.get(&format!("{a}.{k}")).and_then(|v| v.as_u64());
        value(drafter, drafter_arch).is_some()
            && value(drafter, drafter_arch) == value(header, arch)
    });
    if !fits {
        return Err(LoadError(format!(
            "{} is not a drafter for this {arch} model",
            path.display()
        )));
    }
    Ok(Some(path))
}

/// Loads the companion drafter in `file`, found by [`find_companion`].
pub fn load_companion(
    file: &dyn TensorSource,
) -> Result<Box<dyn Companion + Send + '_>, LoadError> {
    let arch = file.header().architecture().unwrap_or_default();
    let pairing = PAIRINGS
        .iter()
        .find(|p| p.arch == arch)
        .ok_or_else(|| LoadError(format!("{arch} is not a drafter Kinetic runs")))?;
    (pairing.load)(file)
}
