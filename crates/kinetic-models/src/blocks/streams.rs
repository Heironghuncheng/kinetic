use kinetic_cpu::{matmul, matmul_many, pool, rms_norm, sigmoid, silu};
use kinetic_quant::Matrix;

use super::{Mixer, MixerState, Tree};
use crate::model::Layer;

/// A residual kept as several streams instead of one (hyper-connections
/// with a low-rank gate, as in Qwen4). Each block reads a gated mean of the
/// normalized streams and its output is added back to every stream with a
/// weight of its own; the norm inside the mix is the model's only norm.
pub struct Streams<'a> {
    pub count: usize,
    /// For each layer, the mixes before its token mixer and before its
    /// feed-forward; `None` for a layer that adds an input to the streams.
    pub mixes: Vec<Option<[StreamMix<'a>; 2]>>,
    /// The mix whose output goes to the output head.
    pub head: StreamMix<'a>,
    pub eps: f32,
}

/// Takes a layer's index and the mean of the streams before it.
pub type Tap<'t> = dyn FnMut(usize, &[f32]) + 't;

/// One mix of the streams into a block's input.
pub struct StreamMix<'a> {
    /// RMS norm weights of every stream, each normalized on its own.
    pub norm: Vec<f32>,
    /// The normalized streams to the gate's low rank.
    pub down: Matrix<'a>,
    /// The low rank, after SiLU, to a gate for every value of every stream.
    pub up: Matrix<'a>,
    /// The normalized streams to the weight of the block's output in each
    /// stream; the head has none.
    pub inject: Option<Matrix<'a>>,
}

impl StreamMix<'_> {
    /// The block input of every row of `x`, `count` streams of `d` values
    /// each, and when the mix has them the weights of the block's output in
    /// each stream.
    fn mix(&self, x: &[f32], count: usize, eps: f32) -> (Vec<f32>, Vec<f32>) {
        let width = self.norm.len();
        let (n, d) = (x.len() / width, width / count);
        let mut normed = x.to_vec();
        pool::for_each_chunk(&mut normed, d, |i, s| {
            rms_norm(s, &self.norm[i % count * d..][..d], eps)
        });
        let mut low = vec![0.0; n * self.down.rows];
        let mut weights = Vec::new();
        match &self.inject {
            Some(inject) => {
                weights = vec![0.0; n * inject.rows];
                matmul_many(
                    &[&self.down, inject],
                    &normed,
                    &mut [&mut low, &mut weights],
                );
            }
            None => matmul(&self.down, &normed, &mut low),
        }
        let share = 1.0 / count as f32;
        low.iter_mut().for_each(|v| *v = silu(*v * share));
        weights
            .iter_mut()
            .for_each(|w| *w = 2.0 * sigmoid(*w * share));
        let mut gate = vec![0.0; n * width];
        matmul(&self.up, &low, &mut gate);
        let mut h = vec![0.0; n * d];
        pool::for_each_chunk(&mut h, d, |t, h| {
            for s in 0..count {
                let at = t * width + s * d;
                h.iter_mut()
                    .zip(&normed[at..at + d])
                    .zip(&gate[at..at + d])
                    .for_each(|((h, x), g)| *h += x * sigmoid(*g));
            }
            h.iter_mut().for_each(|h| *h *= share);
        });
        (h, weights)
    }
}

impl Streams<'_> {
    /// Runs the embeddings `x` of `tokens`, one row of `d` per token, from
    /// position `pos0`, or at the rotary positions `grid`, through `layers`
    /// and returns the streams after the last one. With `tap`, the mean of
    /// the streams before each layer goes to it.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward(
        &self,
        layers: &[Layer],
        x: &[f32],
        tokens: &[u32],
        pos0: usize,
        grid: Option<&[[usize; 3]]>,
        tree: Option<&Tree>,
        states: &mut [MixerState],
        mut tap: Option<&mut Tap>,
    ) -> Vec<f32> {
        let count = self.count;
        let d = x.len() / tokens.len();
        let mut wide: Vec<f32> = x
            .chunks_exact(d)
            .flat_map(|row| std::iter::repeat_n(row, count).flatten())
            .copied()
            .collect();
        for (i, (layer, state)) in layers.iter().zip(states).enumerate() {
            if let Some(tap) = tap.as_mut() {
                tap(i, &self.mean(&wide, d));
            }
            if let (Mixer::Ngram(input), MixerState::Ngram(s)) = (&layer.mixer, &mut *state) {
                input.forward(&mut wide, tokens, tree, s);
                continue;
            }
            let mixes = self.mixes[i]
                .as_ref()
                .expect("every layer but an input has its mixes");
            self.layer(mixes, layer, &mut wide, pos0, grid, tree, state);
        }
        wide
    }

    /// Runs `layer`, whose mixes are `mixes`, on the streams `wide` of
    /// tokens from position `pos0`, or at the rotary positions `grid`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn layer(
        &self,
        [before_mixer, before_ffn]: &[StreamMix; 2],
        layer: &Layer,
        wide: &mut [f32],
        pos0: usize,
        grid: Option<&[[usize; 3]]>,
        tree: Option<&Tree>,
        state: &mut MixerState,
    ) {
        let (count, eps) = (self.count, self.eps);
        let (h, w) = before_mixer.mix(wide, count, eps);
        let y = layer.mixer.forward(&h, pos0, grid, tree, state);
        add(wide, &y, &w, count);
        let (h, w) = before_ffn.mix(wide, count, eps);
        let y = layer.feed_forward(&h, &h, eps);
        add(wide, &y, &w, count);
    }

    /// The output head's input from the streams `wide`.
    pub(crate) fn head(&self, wide: &[f32]) -> Vec<f32> {
        self.head.mix(wide, self.count, self.eps).0
    }

    /// The output head's input from the streams `wide` through `head`.
    pub(crate) fn head_with(&self, head: &StreamMix, wide: &[f32]) -> Vec<f32> {
        head.mix(wide, self.count, self.eps).0
    }

    /// The mean of the streams of every row.
    fn mean(&self, wide: &[f32], d: usize) -> Vec<f32> {
        wide.chunks_exact(d * self.count)
            .flat_map(|row| {
                (0..d).map(move |j| {
                    (0..self.count).map(|s| row[s * d + j]).sum::<f32>() / self.count as f32
                })
            })
            .collect()
    }
}

/// Adds each row of `y` to every one of the `count` streams of its row of
/// `wide`, times that stream's weight in `w`.
fn add(wide: &mut [f32], y: &[f32], w: &[f32], count: usize) {
    let d = y.len() / (w.len() / count);
    pool::for_each_chunk(wide, d, |i, s| {
        let (t, stream) = (i / count, i % count);
        let weight = w[t * count + stream];
        s.iter_mut()
            .zip(&y[t * d..][..d])
            .for_each(|(x, y)| *x += y * weight);
    });
}
