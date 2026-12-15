use super::Target;
use crate::{LoadError, Model};

/// A target a [`super::Companion`] drafts for: it returns the hidden states
/// at the layer visits the companion reads with every run and gives token
/// embeddings and logits for the companion's rows.
pub trait Host: Target {
    fn n_layers(&self) -> usize;

    /// See [`Model::visit_after`].
    fn visit_after(&self, layer: usize) -> Option<usize>;

    /// The layer visits whose input hidden states every run returns after
    /// the final one; see [`Model::set_taps`].
    fn taps(&self) -> &[usize];

    /// Makes every run return the input hidden states of `visits`; fails
    /// where the target cannot.
    fn set_taps(&mut self, visits: Vec<usize>) -> Result<(), LoadError>;

    /// The embedding of `token` as the first layer reads it.
    fn embedding(&self, token: u32) -> Vec<f32>;

    /// The output head's logits for rows of normalized hidden states.
    fn head_logits(&self, rows: &[f32]) -> Vec<f32>;
}

impl Host for Model<'_> {
    fn n_layers(&self) -> usize {
        Model::n_layers(self)
    }

    fn visit_after(&self, layer: usize) -> Option<usize> {
        Model::visit_after(self, layer)
    }

    fn taps(&self) -> &[usize] {
        &self.taps
    }

    fn set_taps(&mut self, visits: Vec<usize>) -> Result<(), LoadError> {
        Model::set_taps(self, visits);
        Ok(())
    }

    fn embedding(&self, token: u32) -> Vec<f32> {
        self.first_layer_input(&[token])
    }

    fn head_logits(&self, rows: &[f32]) -> Vec<f32> {
        self.draft_logits(rows, Model::n_vocab(self))
    }
}
