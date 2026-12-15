//! The drafts every backend decodes with.

use kinetic_models::speculative::{
    Decoder, Draft, Drafter, Ensemble, Lookup, MtpDrafter, Predictor, SessionIndex,
};

/// A drafter published for the model on a backend that may move between
/// threads.
pub type SendDrafter<'a, M> = Box<dyn Drafter<M> + Send + 'a>;

/// One of the drafters a backend lets compete; `X` is how it holds a
/// drafter published for the model.
pub enum Source<M: Predictor, X> {
    /// Repeats from the context.
    Lookup(Lookup),
    /// Repeats from everything earlier requests saw.
    Session(SessionIndex),
    /// The model's own prediction block.
    Mtp(MtpDrafter<M>),
    /// A drafter published for the model, reading its hidden states.
    Companion(X),
}

impl<M: Predictor, X: Drafter<M>> Drafter<M> for Source<M, X> {
    fn observe(&mut self, model: &M, tokens: &[u32], hidden: &[f32]) {
        match self {
            Source::Lookup(d) => Drafter::<M>::observe(d, model, tokens, hidden),
            Source::Session(d) => Drafter::<M>::observe(d, model, tokens, hidden),
            Source::Mtp(d) => d.observe(model, tokens, hidden),
            Source::Companion(d) => d.observe(model, tokens, hidden),
        }
    }

    fn propose(&mut self, model: &M, context: &[u32], limit: usize) -> Vec<u32> {
        match self {
            Source::Lookup(d) => Drafter::<M>::propose(d, model, context, limit),
            Source::Session(d) => Drafter::<M>::propose(d, model, context, limit),
            Source::Mtp(d) => d.propose(model, context, limit),
            Source::Companion(d) => d.propose(model, context, limit),
        }
    }

    fn propose_tree(&mut self, model: &M, context: &[u32], limit: usize) -> Draft {
        match self {
            Source::Companion(d) => d.propose_tree(model, context, limit),
            _ => Draft::chain(self.propose(model, context, limit)),
        }
    }

    fn reset(&mut self, model: &M) {
        match self {
            Source::Lookup(d) => Drafter::<M>::reset(d, model),
            Source::Session(d) => Drafter::<M>::reset(d, model),
            Source::Mtp(d) => d.reset(model),
            Source::Companion(d) => d.reset(model),
        }
    }
}

/// A decoder whose drafts come from the context, from everything earlier
/// requests saw and from the model's prediction block when it has one,
/// whichever has lately been right most. A block left on the host beside a
/// model on a GPU is not used: its drafts cost about a step each, and
/// feeding it a long prompt takes seconds.
pub fn decoder<M: Predictor, X: Drafter<M>>(model: &M) -> Decoder<Ensemble<Source<M, X>>> {
    decoder_with(model, None)
}

/// [`decoder`] with `companion`, a drafter published for the model, among
/// the drafters.
pub fn decoder_with<M: Predictor, X: Drafter<M>>(
    model: &M,
    companion: Option<X>,
) -> Decoder<Ensemble<Source<M, X>>> {
    let mut sources = vec![
        Source::Lookup(Lookup::default()),
        Source::Session(SessionIndex::default()),
    ];
    let block = (!model.mtp_on_host()).then(|| MtpDrafter::new(model));
    let mtp = block.flatten().map(|mut d| {
        d.lookup = None;
        Source::Mtp(d)
    });
    let has_mtp = mtp.is_some();
    sources.extend(mtp);
    sources.extend(companion.map(Source::Companion));
    let mut decoder = Decoder::new(Ensemble::new(sources));
    if has_mtp {
        // The block's drafts are cheap and usually right.
        decoder.max_pause = 0;
    }
    decoder
}
