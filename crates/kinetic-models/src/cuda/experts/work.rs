use std::ops::Range;

use kinetic_cuda::{DeviceBuffer, Event, ExpertGroup, PinnedBuffer, Stream, MAX_BATCH};

use super::offload::TRANSIT_SLOTS;
use super::place::Place;
use super::ring::ROUND;
use super::Gpu;
use crate::blocks::{Job, Pick};

/// Sizes the expert buffers of a state are made for.
pub(in crate::cuda) struct ExpertDims {
    pub d: usize,
    /// Most tokens per batch.
    pub rows: usize,
    pub picks: usize,
    pub n_ff: usize,
    /// Most scores per token, see [`super::CudaExperts::score_rows`].
    pub scores: usize,
    /// Whether some layer runs its gate and up products apart.
    pub apart: bool,
}

/// A state's buffers for running routed experts, on the device and pinned
/// on the host.
pub(in crate::cuda) struct ExpertWork {
    pub gates: DeviceBuffer<f32>,
    /// The scores of one batch of a pass.
    pub chunk_gates: DeviceBuffer<f32>,
    pub hq: DeviceBuffer<i8>,
    pub hd: DeviceBuffer<f32>,
    /// The input quantized for up matrices that read it otherwise than
    /// their gate matrices.
    pub upq: DeviceBuffer<i8>,
    pub upd: DeviceBuffer<f32>,
    pub groups: DeviceBuffer<u32>,
    pub inputs: DeviceBuffer<u32>,
    pub act: DeviceBuffer<f32>,
    /// The up products of experts that run them apart from the gate's.
    pub up: DeviceBuffer<f32>,
    pub actq: DeviceBuffer<i8>,
    pub actd: DeviceBuffer<f32>,
    /// Device outputs, then host outputs, one row per assignment.
    pub out: DeviceBuffer<f32>,
    /// Per token and pick, its row of `out` and its weight.
    pub rows: DeviceBuffer<u32>,
    pub weights: DeviceBuffer<f32>,
    /// Per token and pick, its expert, when routing stays on the device.
    pub experts: DeviceBuffer<u32>,
    /// Scores, then the feed-forward input, read back each layer, and the
    /// event after their copy.
    pub down: PinnedBuffer<f32>,
    pub ready: Event,
    /// Groups, inputs and rows on their way to the device.
    route: PinnedBuffer<u32>,
    route_weights: PinnedBuffer<f32>,
    pub host_out: PinnedBuffer<f32>,
    picks: usize,
}

/// How a batch's picks were assigned: `device` assignments in groups of
/// cache slots, then of transit slots in position order, then the host's
/// jobs.
pub(super) struct Assigned {
    pub device: usize,
    pub cached: Span,
    /// The transit groups of each round of positions, by round.
    pub rounds: Vec<(usize, Span)>,
    pub host: Vec<Job>,
}

/// Consecutive groups and the assignments they hold.
#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct Span {
    pub groups: Range<usize>,
    pub rows: Range<usize>,
}

impl Span {
    /// The groups and assignments of `self` and `other`, which follows it.
    pub fn join(&self, other: &Span) -> Span {
        Span {
            groups: self.groups.start..other.groups.end,
            rows: self.rows.start..other.rows.end,
        }
    }
}

impl ExpertWork {
    pub fn new(gpu: &Gpu, dims: &ExpertDims) -> kinetic_cuda::Result<ExpertWork> {
        let ctx = &gpu.ctx;
        let ExpertDims {
            d,
            rows,
            picks,
            n_ff,
            scores,
            apart,
        } = *dims;
        let assigned = rows * picks;
        let f32s = |len: usize| DeviceBuffer::<f32>::new(ctx, len.max(1));
        // two scales per 32 values, the most any expert type's inputs take
        let scales = |len: usize| f32s(len / 16);
        let u32s = |len: usize| DeviceBuffer::<u32>::new(ctx, len.max(1));
        let i8s = |len: usize| DeviceBuffer::<i8>::new(ctx, len.max(1));
        Ok(ExpertWork {
            gates: f32s(rows * scores)?,
            chunk_gates: f32s(MAX_BATCH * scores)?,
            hq: i8s(rows * d)?,
            hd: scales(rows * d)?,
            upq: i8s(if apart { rows * d } else { 0 })?,
            upd: scales(if apart { rows * d } else { 0 })?,
            groups: u32s(4 * assigned)?,
            inputs: u32s(assigned)?,
            act: f32s(assigned * n_ff)?,
            up: f32s(if apart { assigned * n_ff } else { 0 })?,
            actq: i8s(assigned * n_ff)?,
            actd: scales(assigned * n_ff)?,
            out: f32s(assigned * d)?,
            rows: u32s(assigned)?,
            weights: f32s(assigned)?,
            experts: u32s(assigned)?,
            down: PinnedBuffer::new(ctx, rows * (scores + d))?,
            ready: Event::new(ctx)?,
            route: PinnedBuffer::new(ctx, 6 * assigned)?,
            route_weights: PinnedBuffer::new(ctx, assigned)?,
            host_out: PinnedBuffer::new(ctx, assigned * d)?,
            picks,
        })
    }

    /// Device bytes held.
    pub fn size_bytes(&self) -> usize {
        let f32s = [
            &self.gates,
            &self.chunk_gates,
            &self.hd,
            &self.upd,
            &self.act,
            &self.up,
            &self.actd,
            &self.out,
            &self.weights,
        ];
        let u32s = [&self.groups, &self.inputs, &self.rows, &self.experts];
        4 * f32s.iter().map(|b| b.len()).sum::<usize>()
            + 4 * u32s.iter().map(|b| b.len()).sum::<usize>()
            + self.hq.len()
            + self.upq.len()
            + self.actq.len()
    }

    /// Assigns every pick, [`ExpertWork::picks`] per token, to a device
    /// group of at most `size` or a host job as `place` says, and uploads
    /// the groups, inputs and per-pick rows and weights. Transit position
    /// `p` takes the ring's slot `base + p`.
    pub(super) fn assign(
        &mut self,
        picks: &[Pick],
        place: &[Place],
        size: usize,
        base: usize,
        stream: &Stream,
    ) -> kinetic_cuda::Result<Assigned> {
        let k = self.picks;
        let mut cached: Vec<(u32, Vec<usize>)> = Vec::new();
        let mut transit: Vec<(u32, Vec<usize>)> = Vec::new();
        let mut host = Vec::new();
        // each expert's list, in the order experts first come
        let mut list_of: Vec<Option<usize>> = vec![None; place.len()];
        for (s, p) in picks.iter().enumerate() {
            let e = p.expert as usize;
            let (list, slot) = match place[e] {
                Place::Device(slot) => (&mut cached, slot),
                Place::Transit(at) => (&mut transit, at),
                Place::Host => {
                    host.push(s);
                    continue;
                }
                Place::Unused => unreachable!("a picked expert has a place"),
            };
            match list_of[e] {
                Some(i) => list[i].1.push(s),
                None => {
                    list_of[e] = Some(list.len());
                    list.push((slot, vec![s]));
                }
            }
        }
        transit.sort_unstable_by_key(|&(at, _)| at);
        let n = picks.len();
        let route = self.route.as_mut_slice();
        let (groups_at, inputs_at, rows_at) = (0, 4 * n, 5 * n);
        let mut groups = 0;
        let mut a = 0;
        let mut spans = Vec::new();
        let lists = cached.iter().map(|(slot, list)| (None, *slot, list));
        let transit = transit.iter().map(|(at, list)| {
            let slot = (base + *at as usize) % TRANSIT_SLOTS;
            (Some(*at as usize / ROUND), slot as u32, list)
        });
        for (round, slot, list) in lists.chain(transit) {
            if spans.last().is_none_or(|&(r, _)| r != round) {
                spans.push((round, Span::default()));
                let span = &mut spans.last_mut().expect("pushed").1;
                (span.groups, span.rows) = (groups..groups, a..a);
            }
            for chunk in list.chunks(size) {
                let group = ExpertGroup {
                    slot,
                    first: a as u32,
                    count: chunk.len() as u32,
                };
                route[groups_at + 4 * groups..][..4].copy_from_slice(&group.words());
                groups += 1;
                for &s in chunk {
                    route[inputs_at + a] = (s / k) as u32;
                    route[rows_at + s] = a as u32;
                    a += 1;
                }
            }
            let span = &mut spans.last_mut().expect("pushed").1;
            (span.groups.end, span.rows.end) = (groups, a);
        }
        let device = a;
        let jobs: Vec<Job> = host
            .iter()
            .enumerate()
            .map(|(j, &s)| {
                route[rows_at + s] = (device + j) as u32;
                Job {
                    row: (s / k) as u32,
                    expert: picks[s].expert,
                }
            })
            .collect();
        let weights = self.route_weights.as_mut_slice();
        for (w, p) in weights.iter_mut().zip(picks) {
            *w = p.weight;
        }
        // SAFETY (each upload): the regions are rewritten only after the
        // next layer's synchronization of this stream.
        unsafe {
            self.route
                .upload(rows_at..rows_at + n, &mut self.rows, 0, stream)?;
            self.route_weights
                .upload(0..n, &mut self.weights, 0, stream)?;
            if device > 0 {
                self.route.upload(
                    groups_at..groups_at + 4 * groups,
                    &mut self.groups,
                    0,
                    stream,
                )?;
                self.route
                    .upload(inputs_at..inputs_at + device, &mut self.inputs, 0, stream)?;
            }
        }
        let cached = match spans.first() {
            Some((None, _)) => spans.remove(0).1,
            _ => Span::default(),
        };
        let rounds = spans
            .into_iter()
            .map(|(round, span)| (round.expect("transit spans have rounds"), span))
            .collect();
        Ok(Assigned {
            device,
            cached,
            rounds,
            host: jobs,
        })
    }
}
