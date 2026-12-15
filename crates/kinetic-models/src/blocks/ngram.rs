use kinetic_cpu::{dot, matmul_many, pool, rms_norm, sigmoid, silu};
use kinetic_quant::{dequantize_row, Matrix};

use super::conv_window::ConvWindow;
use super::tree::Tree;

/// Hashed n-gram embeddings added to every stream of a multi-stream
/// residual (Qwen4's per-layer embedding): each token and the tokens before
/// it pick rows of a large table, whose projection is gated by its match
/// with each stream and passed through a dilated causal convolution.
pub struct NgramInput<'a> {
    pub hash: NgramHash,
    /// `head_dim` values per row.
    pub table: Matrix<'a>,
    /// Embedding to one key per stream, and to one value shared by all.
    pub key: Matrix<'a>,
    pub value: Matrix<'a>,
    /// RMS norms of each stream's key, of the stream itself as the query,
    /// and of the gated value before the convolution; one weight per value
    /// of all streams.
    pub key_norm: Vec<f32>,
    pub query_norm: Vec<f32>,
    pub conv_norm: Vec<f32>,
    /// `taps` per channel, oldest input first.
    pub conv: Vec<f32>,
    pub taps: usize,
    /// Tokens between two taps.
    pub dilation: usize,
    pub streams: usize,
    pub eps: f32,
}

/// Which table rows a token's n-grams pick.
pub struct NgramHash {
    /// The longest n-gram, counting the token itself.
    pub n: usize,
    /// Table heads each n-gram length picks a row for; lengths from two up.
    pub heads_per_ngram: usize,
    /// One per position in the n-gram, the token's own first.
    pub multipliers: Vec<u64>,
    /// First row and number of rows of each head's range of the table.
    pub head_offsets: Vec<u64>,
    pub head_rows: Vec<u64>,
    /// Ends the context: it and every token before it hash as this token.
    pub eos: u32,
}

impl NgramHash {
    /// The table row of every head for a token whose context is `context`:
    /// the token itself, then the tokens before it, nearest first, with
    /// `None` past the start of the sequence.
    pub fn rows(&self, context: &[Option<u32>]) -> Vec<u64> {
        let mut ids = Vec::with_capacity(self.n);
        let mut cut = false;
        for (s, &t) in context.iter().enumerate() {
            cut |= s > 0 && t.is_none_or(|t| t == self.eos);
            ids.push(if cut { self.eos } else { t.unwrap_or(self.eos) });
        }
        let mut rows = Vec::with_capacity((self.n - 1) * self.heads_per_ngram);
        for len in 2..=self.n {
            let mixed = ids[..len]
                .iter()
                .zip(&self.multipliers)
                .map(|(&t, &m)| u64::from(t).wrapping_mul(m))
                .fold(0, |a, b| a ^ b);
            let heads = (len - 2) * self.heads_per_ngram..(len - 1) * self.heads_per_ngram;
            rows.extend(heads.map(|h| mixed % self.head_rows[h] + self.head_offsets[h]));
        }
        rows
    }
}

/// The tokens before the next and the convolution's past inputs.
#[derive(Clone)]
pub struct NgramState {
    /// Token ids plus one, zero where the sequence had not started.
    pub(super) tokens: ConvWindow,
    pub(super) conv: ConvWindow,
}

impl NgramState {
    pub fn checkpoint(&mut self) {
        self.tokens.checkpoint();
        self.conv.checkpoint();
    }

    pub(super) fn rollback(&mut self, rows: &[usize]) {
        self.tokens.rollback(rows);
        self.conv.rollback(rows);
    }
}

impl NgramInput<'_> {
    fn width(&self) -> usize {
        self.key.rows
    }

    fn reach(&self) -> usize {
        (self.taps - 1) * self.dilation + 1
    }

    pub fn new_state(&self) -> NgramState {
        NgramState {
            tokens: ConvWindow::new(1, self.hash.n),
            conv: ConvWindow::new(self.width(), self.reach()),
        }
    }

    pub fn state_floats(&self) -> usize {
        self.hash.n - 1 + self.width() * (self.reach() - 1)
    }

    /// Adds the input of `tokens` to `x`, their rows of all streams; with
    /// `tree`, each token follows its parent row.
    pub fn forward(
        &self,
        x: &mut [f32],
        tokens: &[u32],
        tree: Option<&Tree>,
        state: &mut NgramState,
    ) {
        let (n, width) = (tokens.len(), self.width());
        let d = width / self.streams;
        let head_dim = self.table.cols;
        let mut rows = Vec::with_capacity(n);
        state.tokens.run(n, tree, |t, window| {
            let past = window.past(0);
            let before = past
                .iter()
                .rev()
                .map(|&id| (id > 0.0).then(|| id as u32 - 1));
            let context: Vec<Option<u32>> =
                std::iter::once(Some(tokens[t])).chain(before).collect();
            rows.push(self.hash.rows(&context));
            vec![(tokens[t] + 1) as f32]
        });
        let heads = rows[0].len();
        let mut e = vec![0.0; n * heads * head_dim];
        pool::for_each_chunk(&mut e, heads * head_dim, |t, e| {
            for (row, out) in rows[t].iter().zip(e.chunks_exact_mut(head_dim)) {
                dequantize_row(self.table.ty, self.table.data, *row as usize, out)
                    .expect("n-gram table type");
            }
        });
        let mut key = vec![0.0; n * width];
        let mut value = vec![0.0; n * d];
        matmul_many(&[&self.key, &self.value], &e, &mut [&mut key, &mut value]);

        // the gated value of each stream, then its normalized copy
        let mut gated = vec![0.0; n * width];
        let mut normed = vec![0.0; n * width];
        pool::for_each_chunk_pair(&mut gated, width, &mut normed, width, |t, g, c| {
            for s in 0..self.streams {
                let span = s * d..(s + 1) * d;
                let mut k = key[t * width..][span.clone()].to_vec();
                rms_norm(&mut k, &self.key_norm[span.clone()], self.eps);
                let mut q = x[t * width..][span.clone()].to_vec();
                rms_norm(&mut q, &self.query_norm[span.clone()], self.eps);
                let a = dot(&k, &q) / (d as f32).sqrt();
                let gate = sigmoid(a.signum() * a.abs().max(1e-6).sqrt());
                g[span.clone()]
                    .iter_mut()
                    .zip(&value[t * d..][..d])
                    .for_each(|(g, v)| *g = v * gate);
                c[span.clone()].copy_from_slice(&g[span.clone()]);
                rms_norm(&mut c[span.clone()], &self.conv_norm[span], self.eps);
            }
        });

        let reach = self.reach();
        state.conv.run(n, tree, |t, window| {
            let row = &mut x[t * width..][..width];
            let input = &normed[t * width..][..width];
            for (ch, x) in row.iter_mut().enumerate() {
                let w = &self.conv[ch * self.taps..][..self.taps];
                let past = window.past(ch);
                let mut y = w[self.taps - 1] * input[ch];
                for (k, w) in w[..self.taps - 1].iter().enumerate() {
                    y += w * past[reach - 1 - (self.taps - 1 - k) * self.dilation];
                }
                *x += gated[t * width + ch] + silu(y);
            }
            input.to_vec()
        });
    }
}

#[cfg(test)]
mod tests {
    use super::NgramHash;

    fn hash() -> NgramHash {
        NgramHash {
            n: 3,
            heads_per_ngram: 2,
            multipliers: vec![3, 5, 7],
            head_offsets: vec![0, 10, 20, 30],
            head_rows: vec![10, 9, 8, 7],
            eos: 2,
        }
    }

    #[test]
    fn rows_follow_the_xor_of_scaled_ids() {
        let rows = hash().rows(&[Some(4), Some(6), Some(1)]);
        let bi = (4 * 3) ^ (6 * 5);
        let tri = bi ^ 7;
        assert_eq!(rows, [bi % 10, bi % 9 + 10, tri % 8 + 20, tri % 7 + 30]);
    }

    #[test]
    fn an_end_of_text_or_the_start_cuts_the_context() {
        let h = hash();
        let eos = Some(2);
        assert_eq!(
            h.rows(&[Some(4), Some(2), Some(9)]),
            h.rows(&[Some(4), eos, eos])
        );
        assert_eq!(
            h.rows(&[Some(4), None, Some(9)]),
            h.rows(&[Some(4), eos, eos])
        );
        assert_eq!(
            h.rows(&[Some(2), Some(6), Some(1)])[0],
            ((2 * 3) ^ (6 * 5)) % 10
        );
    }
}
