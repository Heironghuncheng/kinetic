use super::Companion;
use crate::{Dflash2, Dflash2State};

/// A [`Dflash2`] drafter and the sequence it drafts for.
pub struct Dflash2Companion<'a> {
    drafter: Dflash2<'a>,
    state: Dflash2State,
}

impl<'a> Dflash2Companion<'a> {
    pub fn new(drafter: Dflash2<'a>) -> Self {
        Dflash2Companion {
            state: drafter.new_state(),
            drafter,
        }
    }
}

impl Companion for Dflash2Companion<'_> {
    fn target_layers(&self) -> &[usize] {
        self.drafter.target_layers()
    }

    fn reads_layer_outputs(&self) -> bool {
        true
    }

    fn n_embd(&self) -> usize {
        self.drafter.n_embd()
    }

    fn vocab(&self) -> usize {
        self.drafter.vocab()
    }

    fn max_draft(&self) -> usize {
        self.drafter.max_draft()
    }

    fn committed(&self) -> usize {
        self.state.len()
    }

    fn commit(&mut self, features: &[f32]) {
        self.drafter.commit(&mut self.state, features);
    }

    fn draft(
        &mut self,
        anchor: u32,
        n: usize,
        embed: &dyn Fn(u32) -> Vec<f32>,
        head: &dyn Fn(&[f32]) -> Vec<f32>,
    ) -> Vec<(u32, f32)> {
        self.drafter.draft(&mut self.state, anchor, n, embed, head)
    }

    fn reset(&mut self) {
        self.state = self.drafter.new_state();
    }
}
