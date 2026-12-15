//! Audio input for language models.
//!
//! [`AudioEncoder::load`] reads the audio tower of a projector file (the
//! `mmproj` GGUF that ships beside a multimodal model), [`decode`] reads a
//! WAV file, [`AudioEncoder::prepare`] turns its samples into the
//! spectrogram the model was trained on, and [`AudioEncoder::encode`] turns
//! that into rows of language-model embeddings that take the place of the
//! sound's placeholder token in a prompt.
//!
//! Each projector type lives in its own module and is listed in
//! `PROJECTORS` under its `clip.audio.projector_type`.

mod lfm3a;
mod loader;
mod mel;
mod ops;
mod wav;

use std::fmt;

use kinetic_gguf::TensorSource;

pub use mel::Mel;
pub use wav::{decode, resample, Samples};

use loader::Loader;

/// Encoded sound: `len` rows of the language model's embedding width, in
/// time order.
pub struct Embeddings {
    pub rows: Vec<f32>,
    pub len: usize,
}

#[derive(Debug)]
pub struct Error(pub String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

/// One projector type: the audio tower and projection of a model family.
trait Encoder: Send + Sync {
    /// Width of the embeddings it produces.
    fn n_embd_out(&self) -> usize;

    /// Samples per second it takes.
    fn sample_rate(&self) -> u32;

    /// The spectrogram of mono samples at [`Encoder::sample_rate`].
    fn prepare(&self, samples: &[f32]) -> Mel;

    /// Encodes a spectrogram made by [`Encoder::prepare`].
    fn encode(&self, mel: &Mel) -> Result<Embeddings, Error>;
}

type Load = for<'a> fn(&Loader<'a>) -> Result<Box<dyn Encoder + 'a>, Error>;

/// Every supported `clip.audio.projector_type` and its loader.
const PROJECTORS: &[(&str, Load)] = &[("lfm3a", lfm3a::load)];

/// An audio encoder with weights borrowed from its projector file.
pub struct AudioEncoder<'a> {
    encoder: Box<dyn Encoder + 'a>,
}

impl<'a> AudioEncoder<'a> {
    /// Reads the encoder from a projector file, or `None` when the file has
    /// no audio tower.
    pub fn load(file: &'a dyn TensorSource) -> Result<Option<Self>, Error> {
        let l = Loader(file);
        let Ok(ty) = l.value("clip.audio.projector_type") else {
            return Ok(None);
        };
        let ty = ty.as_str().unwrap_or_default();
        let (_, load) = PROJECTORS
            .iter()
            .find(|(name, _)| *name == ty)
            .ok_or_else(|| Error(format!("audio projector {ty:?} is not supported yet")))?;
        Ok(Some(AudioEncoder { encoder: load(&l)? }))
    }

    /// Width of the embeddings [`AudioEncoder::encode`] produces, which is
    /// the language model's embedding width.
    pub fn n_embd_out(&self) -> usize {
        self.encoder.n_embd_out()
    }

    /// Samples per second [`AudioEncoder::prepare`] takes.
    pub fn sample_rate(&self) -> u32 {
        self.encoder.sample_rate()
    }

    /// The spectrogram of `samples`, resampled to the encoder's rate first
    /// when they come at another.
    pub fn prepare(&self, samples: &Samples) -> Mel {
        self.encoder.prepare(&resample(samples, self.sample_rate()))
    }

    /// Encodes a spectrogram from [`AudioEncoder::prepare`].
    pub fn encode(&self, mel: &Mel) -> Result<Embeddings, Error> {
        self.encoder.encode(mel)
    }

    /// Decodes, prepares and encodes a WAV file.
    pub fn encode_wav(&self, bytes: &[u8]) -> Result<Embeddings, Error> {
        self.encode(&self.prepare(&decode(bytes)?))
    }
}
