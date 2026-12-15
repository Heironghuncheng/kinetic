//! The routed experts of mixture-of-experts layers, for models larger than
//! the device.
//!
//! Everything else of the model lives on the device; the rest of device
//! memory becomes a cache of routed experts ([`Plan`]). Every expert stays
//! in the memory-mapped file, so the operating system keeps the ones it has
//! room for in host memory and reads the rest from disk.
//!
//! Each layer reads its routing back from the device. Cached experts run
//! there; for the others the runtime weighs copying them over against
//! running them on the host, which mostly wins for a single token, and the
//! host runs its share while the device runs its own. The next layer's
//! router, applied to this layer's input, predicts which experts that layer
//! will pick, and those are copied into the cache on a second stream while
//! this layer finishes. The cache keeps the experts used most.
//!
//! Host and device compute an expert's output to the same bits (see
//! `blocks/moe/kernels.rs`), and outputs are mixed in pick order on the
//! device, so where an expert ran never changes a token's result.

mod exact;
mod form;
#[cfg(target_arch = "x86_64")]
mod grouped;
mod lend;
mod offload;
mod place;
mod ring;
#[cfg(test)]
mod ring_tests;
#[cfg(test)]
mod tests;
mod work;

use std::ops::Range;
use std::time::Instant;

use kinetic_cuda::{
    expert_block, DeviceBuffer, DeviceMatrix, ExpertArena, ExpertMix, ExpertProduct, GateLogits,
    GemvInput, Kernels, Q8kRows, Routing, Stream, EXPERT_GROUP, EXPERT_WIDE, Q8K_BLOCK,
};
use kinetic_quant::{Matrix, TensorType};

use super::{cuda_error, Gpu};
use crate::blocks::{Gating, Glu, Job, Moe, Pick};
use crate::offload::{cache, plan, stats};
use crate::LoadError;

pub(super) use offload::{Next, Offload};
pub(super) use plan::device_reserve;
pub use plan::Plan;
pub use plan::PoolPlan;
pub use stats::Stats;
use work::Span;
pub(super) use work::{ExpertDims, ExpertWork};

/// The device part of one layer's routed experts: one product scores this
/// layer's router, the next layer's router (if any) and the shared expert's
/// gate (if any).
pub(super) struct CudaExperts {
    gates: DeviceMatrix,
    n_experts: usize,
    predicts: bool,
    has_shared: bool,
    has_shared_gate: bool,
    bias: Option<DeviceBuffer<f32>>,
}

impl CudaExperts {
    /// Uploads the scores of `moe`; `next` is the following layer's router,
    /// and `shared` says whether the layer has a shared expert.
    pub fn upload(
        gpu: &Gpu,
        moe: &Moe,
        next: Option<&Matrix>,
        shared: bool,
    ) -> Result<CudaExperts, LoadError> {
        check_types(moe)?;
        for m in [&moe.gate, &moe.up, &moe.down] {
            if form::device_type(m.ty) != m.ty {
                let grown = form::matrix_bytes(m) as isize - m.expert_bytes() as isize;
                gpu.expanded.add(m.ty, grown * moe.n_experts() as isize);
            }
        }
        if moe.norms.is_some() || moe.glu == Glu::Gelu {
            return Err(LoadError(
                "expert norms and GELU experts do not run on CUDA yet".into(),
            ));
        }
        let routers = [Some(&moe.router), next];
        if routers.iter().flatten().any(|r| r.ty != TensorType::F32) {
            return Err(LoadError("expert routers must be f32 on CUDA".into()));
        }
        let mut bytes: Vec<u8> = routers
            .iter()
            .flatten()
            .flat_map(|r| r.data)
            .copied()
            .collect();
        if let Some(g) = &moe.shared_gate {
            bytes.extend(g.iter().flat_map(|v| v.to_le_bytes()));
        }
        let cols = moe.router.cols;
        let gates = Matrix::new(TensorType::F32, &bytes, bytes.len() / (4 * cols), cols);
        Ok(CudaExperts {
            gates: gpu.matrix(&gates).map_err(cuda_error)?,
            n_experts: moe.n_experts(),
            predicts: next.is_some(),
            has_shared: shared,
            has_shared_gate: moe.shared_gate.is_some(),
            bias: match &moe.gating {
                Gating::Sigmoid { bias } => Some(gpu.vector(bias).map_err(cuda_error)?),
                Gating::Softmax => None,
            },
        })
    }

    pub fn size_bytes(&self) -> usize {
        self.gates.size_bytes()
    }

    pub fn score_rows(&self) -> usize {
        self.gates.rows()
    }

    /// Queues the scores of the `n` tokens of `h` into `out`.
    pub fn score(
        &self,
        gpu: &Gpu,
        h: &GemvInput,
        n: usize,
        out: &mut DeviceBuffer<f32>,
    ) -> kinetic_cuda::Result<()> {
        let g = self.gates.rows();
        gpu.kernels
            .gemv_rows(&self.gates, g, h, 0..n, out, &gpu.stream)
    }

    /// Adds layer `l`'s routed experts for the `n` tokens whose feed-forward
    /// input is `h`, scored into `work.gates`, to the shared expert's output
    /// in `y`, after scaling it by its gate.
    #[allow(clippy::too_many_arguments)]
    pub fn mix(
        &self,
        l: usize,
        gpu: &Gpu,
        h: &DeviceBuffer<f32>,
        y: &mut DeviceBuffer<f32>,
        work: &mut ExpertWork,
        off: &mut Offload,
        n: usize,
    ) -> kinetic_cuda::Result<()> {
        self.send(l, gpu, h, work, off, n)?;
        self.finish(l, gpu, h, y, work, off, n)?;
        self.gather(l, gpu, y, work, off, n)
    }

    /// The part of [`CudaExperts::mix`] before the host reads the routing,
    /// which a graph can record: `h` quantized for the experts, and the
    /// scores and `h` queued to be read back. Nothing with every expert on
    /// the device.
    pub fn send(
        &self,
        l: usize,
        gpu: &Gpu,
        h: &DeviceBuffer<f32>,
        work: &mut ExpertWork,
        off: &Offload,
        n: usize,
    ) -> kinetic_cuda::Result<()> {
        if off.is_resident() {
            return Ok(());
        }
        let (k, stream) = (&gpu.kernels, &gpu.stream);
        let moe = &off.moes[l];
        let (d, g) = (moe.router.cols, self.gates.rows());
        quantize_input(k, moe, h, n, work, stream)?;
        // SAFETY: the host reads the buffer only after `work.ready`, which
        // [`CudaExperts::finish`] records next.
        unsafe {
            k.to_host(&mut work.down, 0, &work.gates, 0..n * g, stream)?;
            // no expert runs on the host while whole layers are lent
            match off.lent.is_some() {
                true => Ok(()),
                false => k.to_host(&mut work.down, n * g, h, 0..n * d, stream),
            }
        }
    }

    /// The part of [`CudaExperts::mix`] after [`CudaExperts::send`] that
    /// reads the routing: the experts run, and the host's outputs queued
    /// to be copied over.
    #[allow(clippy::too_many_arguments)]
    pub fn finish(
        &self,
        l: usize,
        gpu: &Gpu,
        h: &DeviceBuffer<f32>,
        y: &mut DeviceBuffer<f32>,
        work: &mut ExpertWork,
        off: &mut Offload,
        n: usize,
    ) -> kinetic_cuda::Result<()> {
        if off.is_resident() {
            return self.mix_resident(l, gpu, h, y, work, off, n);
        }
        let stream = &gpu.stream;
        let moe = &off.moes[l];
        let (d, n_exp, picks_per) = (moe.router.cols, self.n_experts, moe.n_used);
        let (gating, weight_scale) = (moe.gating.clone(), moe.weight_scale);
        let size = group_size(&gpu.kernels, moe, n);
        let g = self.gates.rows();
        let streams = n >= off.stream_from;
        if !streams {
            off.leave_ring(gpu)?;
        }
        work.ready.record(stream)?;
        let waiting = Instant::now();
        off.wait(&work.ready)?;
        off.stats.wait_seconds += waiting.elapsed().as_secs_f64();
        let down = work.down.as_slice();
        let gates = down[..n * g].to_vec();
        let h = match off.lent.is_some() {
            true => Vec::new(),
            false => down[n * g..n * g + n * d].to_vec(),
        };

        let picks: Vec<Pick> = gates
            .chunks_exact(g)
            .flat_map(|row| gating.pick(&mut row[..n_exp].to_vec(), picks_per))
            .map(|p| Pick {
                weight: p.weight * weight_scale,
                ..p
            })
            .collect();
        let place = match off.lent.is_some() {
            true => off.route_lent(l, &picks),
            false => off.route(l, &picks, streams, gpu)?,
        };
        let base = if streams { off.ring.base() } else { 0 };
        let assigned = work.assign(&picks, &place, size, base, stream)?;
        let most = n.min(size);
        // Cached groups come first, then transit groups.
        let arena = off.lent_arena(l).unwrap_or_else(|| off.arena(l));
        let cached = (arena, assigned.cached.clone());
        if streams {
            self.queue_device(l, gpu, work, off, most, &[cached])?;
            for (round, span) in &assigned.rounds {
                off.fill_round(*round, gpu)?;
                let part = (off.transit_arena(), span.clone());
                self.queue_device(l, gpu, work, off, most, &[part])?;
                off.read_round(l, *round, gpu)?;
            }
        } else {
            let transit = assigned.rounds.iter().map(|(_, s)| s.clone());
            let transit = transit.reduce(|a, b| a.join(&b)).unwrap_or_default();
            let parts = [cached, (off.transit_arena(), transit)];
            self.queue_device(l, gpu, work, off, most, &parts)?;
        }
        match off.next {
            _ if off.lent.is_some() => {}
            Next::Layer if self.predicts => {
                let counts = predict(&gates, &gating, n_exp, picks_per, g);
                match streams {
                    true => off.copy_ahead(l + 1, &counts, gpu)?,
                    false => off.admit_predicted(l + 1, &used(&counts)),
                }
            }
            // the next batch picks much as this one did
            Next::Batch if streams => off.copy_ahead(l, &tokens_of(&picks, n_exp), gpu)?,
            _ => {}
        }
        let outputs = off.run_jobs(l, &h, &assigned.host);
        if !assigned.host.is_empty() {
            let len = outputs.len();
            work.host_out.as_mut_slice()[..len].copy_from_slice(&outputs);
            // SAFETY: the region is rewritten only after the next layer's
            // event on this stream has passed.
            unsafe {
                work.host_out
                    .upload(0..len, &mut work.out, assigned.device * d, stream)?
            };
        }
        Ok(())
    }

    /// The rest of [`CudaExperts::mix`] after [`CudaExperts::finish`], which
    /// a graph can record: the picks' outputs weighted into `y`. Nothing
    /// with every expert on the device, whose finish does it.
    pub fn gather(
        &self,
        l: usize,
        gpu: &Gpu,
        y: &mut DeviceBuffer<f32>,
        work: &ExpertWork,
        off: &Offload,
        n: usize,
    ) -> kinetic_cuda::Result<()> {
        if off.is_resident() {
            return Ok(());
        }
        let moe = &off.moes[l];
        // SAFETY: finish pointed every row index at a device or host output,
        // inside the room for a full batch of assignments.
        unsafe { self.combine(gpu, work, y, n, moe.router.cols, moe.n_used) }
    }

    /// [`CudaExperts::mix`] with every expert on the device: the routing,
    /// the grouping of picks by expert and the products all queued on the
    /// stream, with nothing read back, so a step can be recorded in a graph.
    #[allow(clippy::too_many_arguments)]
    fn mix_resident(
        &self,
        l: usize,
        gpu: &Gpu,
        h: &DeviceBuffer<f32>,
        y: &mut DeviceBuffer<f32>,
        work: &mut ExpertWork,
        off: &mut Offload,
        n: usize,
    ) -> kinetic_cuda::Result<()> {
        let (k, stream) = (&gpu.kernels, &gpu.stream);
        let moe = &off.moes[l];
        let (d, picks_per) = (moe.router.cols, moe.n_used);
        let a = n * picks_per;
        quantize_input(k, moe, h, n, work, stream)?;
        let routing = Routing {
            gates: &work.gates,
            tokens: n,
            n_exp: self.n_experts,
            picks: picks_per,
            stride: self.gates.rows(),
            sigmoid: matches!(moe.gating, Gating::Sigmoid { .. }),
            bias: self.bias.as_ref(),
            scale: moe.weight_scale,
        };
        k.moe_route(&routing, &mut work.experts, &mut work.weights, stream)?;
        let slots = &off.resident.as_ref().expect("resident experts")[l];
        let size = group_size(k, moe, n);
        k.moe_assign(
            &work.experts,
            a,
            picks_per,
            slots,
            &mut work.groups,
            a,
            size,
            &mut work.inputs,
            &mut work.rows,
            stream,
        )?;
        // the device made at most one group per assignment
        let all = Span {
            groups: 0..a,
            rows: 0..a,
        };
        self.queue_device(l, gpu, work, off, n.min(size), &[(off.arena(l), all)])?;
        if l == 0 {
            off.stats.tokens += n as u64;
        }
        off.stats.picks += a as u64;
        off.stats.hits += a as u64;
        // SAFETY: the assignment gave every pick a row of the products.
        unsafe { self.combine(gpu, work, y, n, d, picks_per) }
    }

    /// Queues `y` = the shared expert's output in `y`, scaled by its gate,
    /// plus every token's picks, weighted, from the rows `work` names.
    ///
    /// # Safety
    ///
    /// Every row `work.rows` names must hold its pick's output.
    unsafe fn combine(
        &self,
        gpu: &Gpu,
        work: &ExpertWork,
        y: &mut DeviceBuffer<f32>,
        n: usize,
        d: usize,
        picks_per: usize,
    ) -> kinetic_cuda::Result<()> {
        let g = self.gates.rows();
        let mix = ExpertMix {
            experts: &work.out,
            rows: &work.rows,
            weights: &work.weights,
            picks: picks_per,
            shared: self.has_shared,
            gates: self.has_shared_gate.then_some(GateLogits {
                values: &work.gates,
                first: g - 1,
                stride: g,
            }),
            tokens: n,
            d,
        };
        // SAFETY: the caller vouches for the rows.
        unsafe { gpu.kernels.moe_combine(&mix, y, &gpu.stream) }
    }

    /// Queues the device's assignments in `parts`, consecutive spans of
    /// groups of at most `most` each reading its arena: gate and up
    /// products, their activation quantized again, and the down products
    /// into `work.out`.
    fn queue_device(
        &self,
        l: usize,
        gpu: &Gpu,
        work: &mut ExpertWork,
        off: &Offload,
        most: usize,
        parts: &[(ExpertArena, Span)],
    ) -> kinetic_cuda::Result<()> {
        let spans = || parts.iter().map(|(_, s)| &s.rows).filter(|r| !r.is_empty());
        let (Some(start), Some(end)) =
            (spans().map(|r| r.start).min(), spans().map(|r| r.end).max())
        else {
            return Ok(());
        };
        let rows = start..end;
        let (k, stream) = (&gpu.kernels, &gpu.stream);
        let moe = &off.moes[l];
        let layout = off.layouts[l];
        let situ = match moe.glu {
            Glu::Silu => None,
            Glu::Situ { beta, linear } => Some((beta, linear)),
            Glu::Gelu => unreachable!("GELU experts are refused at upload"),
        };
        let product = |groups: &Range<usize>, which: Product| {
            let (m, first, scale) = match which {
                Product::GateUp | Product::Gate => (&moe.gate, 0, 0),
                Product::Up => (&moe.up, layout.gate, 1),
                Product::Down => (&moe.down, layout.gate + layout.up, 2),
            };
            ExpertProduct {
                ty: form::device_type(m.ty),
                groups: &work.groups,
                first_group: groups.start,
                n_groups: groups.len(),
                assignments: rows.end,
                inputs: (which != Product::Down).then_some(&work.inputs),
                first,
                second: (which == Product::GateUp).then_some(layout.gate),
                rows: m.rows,
                cols: m.cols,
                situ,
                scales: (layout.scales > 0)
                    .then_some((layout.gate + layout.up + layout.down, scale)),
                most,
            }
        };
        let hq = Q8kRows {
            qs: &work.hq,
            ds: &work.hd,
        };
        let up_input = match reads_alike(moe) {
            true => &hq,
            false => &Q8kRows {
                qs: &work.upq,
                ds: &work.upd,
            },
        };
        let apart = runs_apart(moe);
        for (arena, span) in parts {
            let (arena, groups) = (*arena, &span.groups);
            // SAFETY: every group's slot, of this layer's pool or of the
            // transit slots, holds, or is queued earlier on this stream to
            // receive or to wait for, this layer's expert in `layout`;
            // inputs are tokens of the batch.
            unsafe {
                if apart {
                    let (gate, up) = (product(groups, Product::Gate), product(groups, Product::Up));
                    k.moe_product(&gate, arena, &off.tables, &hq, &mut work.act, stream)?;
                    k.moe_product(&up, arena, &off.tables, up_input, &mut work.up, stream)?;
                } else {
                    let p = product(groups, Product::GateUp);
                    k.moe_product(&p, arena, &off.tables, &hq, &mut work.act, stream)?;
                }
            }
        }
        if apart {
            let f = moe.gate.rows;
            let values = rows.start * f..rows.end * f;
            k.moe_glu(&mut work.act, &work.up, values, situ, stream)?;
        }
        quantize(
            k,
            form::device_type(moe.down.ty),
            &work.act,
            rows.clone(),
            moe.down.cols,
            &mut work.actq,
            &mut work.actd,
            stream,
        )?;
        let act = Q8kRows {
            qs: &work.actq,
            ds: &work.actd,
        };
        for (arena, span) in parts {
            let p = product(&span.groups, Product::Down);
            // SAFETY: as above; assignment `a` reads activation row `a`.
            unsafe { k.moe_product(&p, *arena, &off.tables, &act, &mut work.out, stream)? };
        }
        Ok(())
    }
}

/// The products of an expert, the gate's and up's in one where their types
/// are alike.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Product {
    GateUp,
    Gate,
    Up,
    Down,
}

/// Whether `moe`'s experts run their gate and up products apart, their
/// matrices being of different types on the device.
pub(super) fn runs_apart(moe: &Moe) -> bool {
    form::device_type(moe.gate.ty) != form::device_type(moe.up.ty)
}

/// Whether `moe`'s gate and up matrices read their input quantized alike.
fn reads_alike(moe: &Moe) -> bool {
    let block = |ty| expert_block(form::device_type(ty));
    block(moe.gate.ty) == block(moe.up.ty)
}

/// Queues quantizing the `n` rows of the experts' input `h` as the gate
/// matrices read it, and as the up matrices do when they read it otherwise.
fn quantize_input(
    k: &Kernels,
    moe: &Moe,
    h: &DeviceBuffer<f32>,
    n: usize,
    work: &mut ExpertWork,
    stream: &Stream,
) -> kinetic_cuda::Result<()> {
    let (d, gate) = (moe.router.cols, form::device_type(moe.gate.ty));
    quantize(k, gate, h, 0..n, d, &mut work.hq, &mut work.hd, stream)?;
    if reads_alike(moe) {
        return Ok(());
    }
    let up = form::device_type(moe.up.ty);
    quantize(k, up, h, 0..n, d, &mut work.upq, &mut work.upd, stream)
}

/// Assignments per group for a batch of `tokens` through `moe`'s experts:
/// wide groups, run on tensor cores, once the batch is large enough to give
/// experts many tokens each, if the device has forms for both types.
fn group_size(k: &Kernels, moe: &Moe, tokens: usize) -> usize {
    let wide = [moe.gate.ty, moe.up.ty, moe.down.ty]
        .into_iter()
        .all(|ty| k.moe_wide(form::device_type(ty)));
    match wide && tokens >= EXPERT_WIDE {
        true => EXPERT_WIDE,
        false => EXPERT_GROUP,
    }
}

/// Queues quantizing rows `rows` of `cols` values of `x` for experts of
/// type `ty`, in its blocks.
#[allow(clippy::too_many_arguments)]
fn quantize(
    k: &Kernels,
    ty: TensorType,
    x: &DeviceBuffer<f32>,
    rows: Range<usize>,
    cols: usize,
    qs: &mut DeviceBuffer<i8>,
    ds: &mut DeviceBuffer<f32>,
    stream: &Stream,
) -> kinetic_cuda::Result<()> {
    match expert_block(ty) {
        Q8K_BLOCK => k.quantize_q8k(x, rows, cols, qs, ds, stream),
        _ => k.quantize_q8(x, rows.start * cols..rows.end * cols, qs, ds, stream),
    }
}

/// [`Moe::run_experts`] as the device computes it, bit for bit.
fn run_host(moe: &Moe, h: &[f32], jobs: &[Job]) -> Vec<f32> {
    match exact::host_path_is_exact(moe) {
        true => moe.run_experts(h, jobs),
        false => exact::run_experts(moe, h, jobs),
    }
}

/// How many tokens the next layer's router picks each expert for, from the
/// scores after this layer's own in each row of `gates`; a guess, so this
/// layer's gating stands in for the next one's.
fn predict(gates: &[f32], gating: &Gating, n_exp: usize, k: usize, g: usize) -> Vec<usize> {
    let mut counts = vec![0; n_exp];
    for row in gates.chunks_exact(g) {
        for p in gating.pick(&mut row[n_exp..2 * n_exp].to_vec(), k) {
            counts[p.expert as usize] += 1;
        }
    }
    counts
}

/// How many of `picks` go to each of `n_exp` experts.
fn tokens_of(picks: &[Pick], n_exp: usize) -> Vec<usize> {
    let mut counts = vec![0; n_exp];
    for p in picks {
        counts[p.expert as usize] += 1;
    }
    counts
}

/// The experts of `counts` that some token picks, in order.
fn used(counts: &[usize]) -> Vec<u32> {
    (0..counts.len() as u32)
        .filter(|&e| counts[e as usize] > 0)
        .collect()
}

fn check_types(m: &Moe) -> Result<(), LoadError> {
    let ok = [m.gate.ty, m.up.ty, m.down.ty]
        .into_iter()
        .all(form::supported);
    if ok {
        Ok(())
    } else {
        Err(LoadError(format!(
            "experts of types {}/{}/{} are not supported on CUDA yet",
            m.gate.ty, m.up.ty, m.down.ty
        )))
    }
}
