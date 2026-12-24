//! The Zapformer encoder, for whole recordings and for chunks of a stream.
//!
//! A sequence is a slice of rows, [frames, channels]. In a stream each layer keeps what its attention,
//! convolution, means and norm need of the past. A recording is a stream of one chunk.

use crate::fbank::BANDS;
use crate::kern::{self, F, Fuse, Lanes, NR, Number, Real, V, W, gemm, pack_columns, pack_rows, room};
use crate::linear::{self, Linear};
use crate::model::File;
use crate::team::{Shared, Team};
use std::sync::Arc;

const KEY: usize = 48; // of a query and a key, for each head
const POS: usize = 4; // of a position's query, for each head
const VALUE: usize = 64; // of a value, for each head
const WAVES: usize = 64; // that encode a distance, each a cosine and a sine
const FRAMES: usize = 48; // in a block of the feed forward modules and of the attention
const STRIP: usize = 48 / size_of::<Real>(); // frames whose attention weights are made at once
const SOME: usize = 8 * W; // channels that `kern::taps` takes

/// The buffers that every layer uses again.
#[derive(Default)]
struct Work {
    q: Vec<linear::Q>,
    a: Vec<Real>,
    b: Vec<Real>,
    c: Vec<Real>,
    keys: Vec<Real>,
    values: Vec<Real>,
    start: Vec<Real>,
    team: Arc<Team>,
    desks: Vec<Desk>,
}

/// The buffers that a thread's tasks use again.
#[derive(Default)]
struct Desk {
    q: Vec<linear::Q>,
    a: Vec<Real>,
}

/// The last rows of a sequence, for the next chunk.
#[derive(Default, Clone)]
struct Past(Vec<Real>);

impl Past {
    /// Gives `f` the rows of the past with the new ones, and keeps the last `keep`.
    fn with<T>(&mut self, new: &[Real], dim: usize, keep: usize, f: impl FnOnce(&[Real]) -> T) -> T {
        if keep == 0 {
            return f(new);
        }
        self.0.extend_from_slice(new);
        let result = f(&self.0);
        let extra = self.0.len().saturating_sub(keep * dim);
        self.0.drain(..extra);
        result
    }
}

#[derive(Default, Clone)]
struct LayerPast {
    keys: Past,
    values: Past,
    conv: Past,
    /// The sums, since the start, of the values, of the convolution's inputs, and of the rows' mean squares.
    all_values: Vec<f32>,
    all_conv: Vec<f32>,
    power: f32,
    /// What each number of each head's queries of positions gives at every distance, from -(`reach` - 1).
    near: Vec<Real>,
    reach: usize,
}

struct Feed {
    up: Linear,
    down: Linear,
}

struct Conv {
    up: Linear,
    down: Linear,
    /// [kernel, channels], and the weight of the mean of all frames so far.
    taps: Vec<Real>,
    mean: Vec<Real>,
}

struct Layer {
    dim: usize,
    heads: usize,
    feeds: Vec<Feed>,
    ask: Linear,
    values: Linear,
    mixed: Linear,
    places: Vec<Real>,
    mean: Vec<Real>,
    conv: Option<Conv>,
    /// The scale and floor of the attention's input, and the scale and offset of the layer's output.
    norm: [f32; 4],
    /// What the output's norm starts from: frames, and their mean squares' sum.
    ballast: [f32; 2],
}

fn feed(f: &File, name: &str) -> Feed {
    Feed { up: f.linear(&format!("{}.up", name)), down: f.linear(&format!("{}.down", name)) }
}

fn silu(x: &mut [Real]) {
    kern::each(x, |v| v * kern::sigmoid(v));
}

/// The sum of the squares.
fn power(x: &[Real]) -> f32 {
    let mut all = [F::splat(0.0); 2];
    for x in x.chunks_exact(2 * W) {
        for (all, i) in all.iter_mut().zip([0, W]) {
            // SAFETY: a part has two vectors.
            let v = unsafe { kern::ld(x.as_ptr().add(i)) }.wide();
            *all = v.fuse(v, *all);
        }
    }
    kern::sum(&(all[0] + all[1]).to_array())
}

/// Scales each row to a root mean square of `norm[0]`.
fn level(x: &mut [Real], dim: usize, norm: &[f32]) {
    for row in x.chunks_exact_mut(dim) {
        let scale = V::all(norm[0] / (power(row) / dim as f32 + norm[1]).sqrt());
        kern::each(row, |v| v * scale);
    }
}

/// Runs `f`, which is quick, for each block of `t` frames: its first one, and how many.
fn blocks(team: &Team, t: usize, f: impl Fn(usize, usize) + Sync) {
    team.run(t.div_ceil(FRAMES), &|i, _| f(i * FRAMES, FRAMES.min(t - i * FRAMES)));
}

impl Conv {
    /// Adds the module's output to `x`. `seen` frames came before.
    fn run(&self, x: &mut [Real], t: usize, seen: usize, streams: bool, past: &mut LayerPast, w: &mut Work) {
        let (dim, team) = (self.down.k, &*w.team);
        let (wide, before) = (2 * dim, self.taps.len() / dim - 1);
        // The inputs and their gates, after the inputs of the past.
        let all = room(&mut w.a, (before + t) * wide);
        self.up.run(x, t, &mut all[before * wide..], &mut w.q, team);
        if past.conv.0.is_empty() {
            all[..before * wide].fill(0.0);
        } else {
            all[..before * wide].copy_from_slice(&past.conv.0);
        }
        past.all_conv.resize(dim, 0.0);
        let out = room(&mut w.b, t * dim);
        let (all, to, sums) = (&*all, Shared::new(out), Shared::new(&mut past.all_conv));
        let zeros = [Real::default(); SOME];
        assert!(dim % SOME == 0);
        // Each task takes some channels over all frames, as their means go on from frame to frame.
        team.run(dim / SOME, &|task, _| {
            let c = task * SOME;
            // SAFETY: each channel has one task. The rows and the weights are there for `before` + 1 frames.
            let sums = unsafe { sums.part(c, SOME) };
            for i in 0..t {
                let mut o = [Real::default(); SOME];
                unsafe { kern::taps(zeros.as_ptr(), all.as_ptr().add(i * wide + c), wide, before + 1, 1, self.taps.as_ptr().add(c), dim, dim, o.as_mut_ptr()) };
                let new = &all[(before + i) * wide + c..];
                mean(sums, new, &self.mean[c..], seen + i + 1, &mut o);
                kern::zip(&mut o, &new[dim..][..SOME], |v, gate| {
                    let v = v * kern::sigmoid(gate);
                    v * kern::sigmoid(v)
                });
                unsafe { to.part(i * dim + c, SOME) }.copy_from_slice(&o);
            }
        });
        if streams {
            past.conv.0.clear();
            past.conv.0.extend_from_slice(&all[t * wide..]);
        }
        self.down.add(out, t, x, &mut w.q, team);
    }
}

/// Adds the row to the sums, and to `out` the mean of all `n` rows so far, times `weights`. As many channels as `out` has.
#[inline(always)]
fn mean(sums: &mut [f32], row: &[Real], weights: &[Real], n: usize, out: &mut [Real]) {
    let one = F::splat(1.0 / n as f32);
    assert!(sums.len() == out.len() && row.len() >= out.len() && weights.len() >= out.len());
    for c in (0..out.len()).step_by(W) {
        // SAFETY: each has a multiple of `W` channels, by the assertion.
        unsafe {
            let all = kern::ld(sums.as_ptr().add(c)) + kern::ld(row.as_ptr().add(c)).wide();
            kern::st(sums.as_mut_ptr().add(c), all);
            let to = out.as_mut_ptr().add(c);
            kern::st(to, V::narrow(all * one).fuse(kern::ld(weights.as_ptr().add(c)), kern::ld(to)));
        }
    }
}

impl Layer {
    fn new(f: &File, name: &str, dim: usize, heads: usize, kernel: bool) -> Layer {
        let part = |p: &str| format!("{}.{}", name, p);
        let norm = f.floats(&part("norm"));
        Layer {
            dim,
            heads,
            feeds: (1..=1 + kernel as usize).map(|i| feed(f, &part(&format!("feed{}", i)))).collect(),
            ask: f.linear(&part("ask")),
            values: f.linear(&part("values")),
            mixed: f.linear(&part("mixed")),
            places: f.reals(&part("places")),
            mean: f.reals(&part("mean")),
            conv: kernel.then(|| Conv {
                up: f.linear(&part("conv.up")),
                down: f.linear(&part("conv.down")),
                taps: f.reals(&part("conv.weight")),
                mean: f.reals(&part("conv.mean")),
            }),
            norm: [norm[0], norm[1], norm[2], norm[3]],
            ballast: [norm[4], norm[5]],
        }
    }

    /// Runs `t` frames through the layer, after `seen` others of which `left` may attend, or none if it is 0.
    /// Adds the output, times `share`, to `sum`.
    #[allow(clippy::too_many_arguments)]
    fn run(&self, x: &mut [Real], t: usize, seen: usize, left: usize, waves: &Waves, share: f32, sum: &mut [Real], past: &mut LayerPast, w: &mut Work) {
        let dim = self.dim;
        {
            let (from, to) = (&*x, Shared::new(room(&mut w.start, t * dim)));
            // SAFETY: each frame has one task, here and below.
            blocks(&w.team, t, |i, n| unsafe { to.part(i * dim, n * dim) }.copy_from_slice(&from[i * dim..][..n * dim]));
        }
        self.feed(0, x, t, w);
        self.attend(x, t, seen, left, waves, past, w);
        if let Some(conv) = &self.conv {
            conv.run(x, t, seen, left > 0, past, w);
            self.feed(1, x, t, w);
        }
        // A quarter of the way from the start, and then the norm, which counts all frames so far.
        let mut scales = vec![0f32; t];
        let (x, start, powers) = (Shared::new(x), &w.start, Shared::new(&mut scales));
        blocks(&w.team, t, |i, n| {
            let (x, powers) = unsafe { (x.part(i * dim, n * dim), powers.part(i, n)) };
            kern::zip(x, &start[i * dim..][..n * dim], |x, start| (x - start).fuse(V::all(0.25), start));
            for (row, to) in x.chunks_exact(dim).zip(powers) {
                *to = power(row) / dim as f32;
            }
        });
        if seen == 0 {
            past.power = self.ballast[1];
        }
        for (i, v) in scales.iter_mut().enumerate() {
            past.power += *v;
            *v = self.norm[2] * ((self.ballast[0] + (seen + i + 1) as f32) / past.power.max(1e-12)).sqrt() + self.norm[3];
        }
        let sum = Shared::new(sum);
        blocks(&w.team, t, |i, n| {
            let (x, sum) = unsafe { (x.part(i * dim, n * dim), sum.part(i * dim, n * dim)) };
            for ((x, sum), scale) in x.chunks_exact_mut(dim).zip(sum.chunks_exact_mut(dim)).zip(&scales[i..]) {
                kern::each(x, |v| (v * V::all(*scale)).smaller(V::all(5.0)).larger(V::all(-5.0)));
                kern::zip(sum, x, |all, v| v.fuse(V::all(share), all));
            }
        });
    }

    fn feed(&self, which: usize, x: &mut [Real], t: usize, w: &mut Work) {
        let Feed { up, down } = &self.feeds[which];
        // A block of frames at a time, so that the wide layer's output stays in the cache.
        let (dim, blocks) = (self.dim, t.div_ceil(FRAMES));
        let (x, desks) = (Shared::new(x), Shared::new(&mut w.desks));
        let one = |i: usize, me: usize, team: &Team| {
            let t = FRAMES.min(t - i * FRAMES);
            // SAFETY: each block has one task, and each thread its desk.
            let (x, desk) = unsafe { (x.part(i * FRAMES * dim, t * dim), &mut desks.part(me, 1)[0]) };
            let wide = room(&mut desk.a, t * up.n);
            up.run(x, t, wide, &mut desk.q, team);
            kern::share(wide, team, silu);
            down.add(wide, t, x, &mut desk.q, team);
        };
        // Each thread takes whole blocks, or a part of each block if they are few.
        if blocks < 4 {
            (0..blocks).for_each(|i| one(i, 0, &w.team));
        } else {
            w.team.run(blocks, &|i, me| one(i, me, &Team::new(1)));
        }
    }

    /// Attention, whose scores come from the layer's input, that is in `w.start`.
    #[allow(clippy::too_many_arguments)]
    fn attend(&self, x: &mut [Real], t: usize, seen: usize, left: usize, waves: &Waves, past: &mut LayerPast, w: &mut Work) {
        let (dim, heads, line, all) = (self.dim, self.heads, self.heads * VALUE, self.ask.n);
        let Work { q, a, b, c, keys, values, start, team, desks } = w;
        let LayerPast { keys: old_keys, values: old_values, all_values, near, reach, .. } = past;
        // The queries and the keys, from the input at one level.
        let level_to = Shared::new(room(a, t * dim));
        blocks(team, t, |i, n| {
            // SAFETY: each frame has one task, here and below.
            let to = unsafe { level_to.part(i * dim, n * dim) };
            to.copy_from_slice(&start[i * dim..][..n * dim]);
            level(to, dim, &self.norm);
        });
        let asked = room(b, t * all);
        self.ask.run(a, t, asked, q, team);
        // The values, that one part of the layer's output gates, and another part gates what comes of them.
        let made = room(a, t * 3 * line);
        self.values.run(x, t, made, q, team);
        let to = Shared::new(made);
        blocks(team, t, |i, n| {
            for row in unsafe { to.part(i * 3 * line, n * 3 * line) }.chunks_exact_mut(3 * line) {
                let (v, gate) = row.split_at_mut(line);
                kern::zip(v, &gate[..line], |v, gate| v * kern::sigmoid(gate));
            }
        });
        let (made, asked) = (&*made, &*asked);
        let mixed = room(c, t * line);
        all_values.resize(line, 0.0);
        let rows = |from: &[Real], step: usize, at: usize, n: usize| -> Vec<Real> {
            if left == 0 { Vec::new() } else { from.chunks_exact(step).flat_map(|row| &row[at..at + n]).copied().collect() }
        };
        let (new_keys, new_values) = (rows(asked, all, heads * KEY, heads * KEY), rows(made, 3 * line, 0, line));
        // Without a past the keys and values are packed from where they are.
        let s = old_keys.0.len() / (heads * KEY) + t;
        old_keys.with(&new_keys, heads * KEY, left, |k| old_values.with(&new_values, line, left, |v| {
            let (k, k_step) = if left == 0 { (&asked[heads * KEY..], all) } else { (k, heads * KEY) };
            let (v, v_step) = if left == 0 { (made, 3 * line) } else { (v, line) };
            let (k_size, v_size) = (s.next_multiple_of(NR) * KEY, s * VALUE);
            let (keys, values) = (Shared::new(room(keys, heads * k_size)), Shared::new(room(values, heads * v_size)));
            // SAFETY: each head has one task.
            team.run(2 * heads, &|i, _| {
                let h = i / 2;
                if i % 2 == 0 {
                    pack_columns(&k[h * KEY..], k_step, KEY, s, unsafe { keys.part(h * k_size, k_size) });
                } else {
                    pack_rows::<NR>(&v[h * VALUE..], v_step, s, VALUE, unsafe { values.part(h * v_size, v_size) });
                }
            });
            if *reach != s {
                *reach = s;
                waves.lines(&self.places, s, near);
            }
            let (mixed, desks, near) = (Shared::new(mixed), Shared::new(desks), &*near);
            let parts = t.div_ceil(FRAMES);
            team.run(heads * parts, &|i, me| {
                let (h, from) = (i / parts, i % parts * FRAMES);
                // SAFETY: each thread has its desk, and each task its part of `mixed`.
                let scores = room(unsafe { &mut desks.part(me, 1)[0].a }, STRIP * s);
                let near = &near[h * POS * (2 * s - 1)..][..POS * (2 * s - 1)];
                // Strips of rows that stay in the cache until they are used.
                for from in (from..t.min(from + FRAMES)).step_by(STRIP) {
                    let n = STRIP.min(t - from);
                    let asked = &asked[from * all..];
                    unsafe { gemm::<NR>(&asked[h * KEY..], all, n, keys.part(h * k_size, k_size), KEY, s, scores.as_mut_ptr(), s) };
                    for (i, row) in scores[..n * s].chunks_exact_mut(s).enumerate() {
                        let query = &asked[i * all + 2 * heads * KEY + h * POS..][..POS];
                        // The newest source is as far from the end as this frame is from the start.
                        nearness(row, query, near, 2 * s - 1, t - 1 - from - i);
                        kern::softmax(row);
                    }
                    unsafe { gemm::<NR>(scores, s, n, values.part(h * v_size, v_size), s, VALUE, mixed.at(from * line + h * VALUE), line) };
                }
            });
        }));
        // The means of all values so far, and the other gate.
        let (to, sums) = (Shared::new(mixed), Shared::new(all_values));
        team.run(line / SOME, &|task, _| {
            let c = task * SOME;
            // SAFETY: each channel has one task.
            let sums = unsafe { sums.part(c, SOME) };
            for i in 0..t {
                let (o, row) = (unsafe { to.part(i * line + c, SOME) }, &made[i * 3 * line + c..]);
                mean(sums, row, &self.mean[c..], seen + i + 1, o);
                kern::zip(o, &row[2 * line..][..SOME], |v, gate| v * kern::sigmoid(gate));
            }
        });
        self.mixed.add(mixed, t, x, q, team);
    }
}

/// Adds a frame's scores of the sources by their distance: a query times each distance's encoding.
#[inline(never)]
fn nearness(row: &mut [Real], query: &[Real], line: &[Real], distances: usize, from: usize) {
    let s = row.len();
    let of = |d: usize| &line[d * distances + from..][..s];
    let (l0, l1, l2, l3) = (of(0), of(1), of(2), of(3));
    let v = |d: usize| V::splat(query[d]);
    let (q0, q1, q2, q3) = (v(0), v(1), v(2), v(3));
    let mut i = 0;
    while i + W <= s {
        // SAFETY: every slice has `s` numbers.
        unsafe {
            let p = row.as_mut_ptr().add(i);
            let sum = q0.fuse(kern::ld(l0.as_ptr().add(i)), kern::ld(p));
            let sum = q1.fuse(kern::ld(l1.as_ptr().add(i)), sum);
            let sum = q2.fuse(kern::ld(l2.as_ptr().add(i)), sum);
            kern::st(p, q3.fuse(kern::ld(l3.as_ptr().add(i)), sum));
        }
        i += W;
    }
    while i < s {
        row[i] += query[0] * l0[i] + query[1] * l1[i] + query[2] * l2[i] + query[3] * l3[i];
        i += 1;
    }
}

/// The encodings of the distances from 0 up: each wave's cosine, and its sine, averaged over a band of frequencies.
/// Those of a distance to the other side have the sine's sign turned.
#[derive(Default)]
struct Waves {
    reach: usize,
    /// In columns for `gemm`, one for each distance.
    parts: [Vec<Real>; 2],
}

impl Waves {
    fn new(reach: usize) -> Waves {
        let reach = reach.next_multiple_of(NR);
        let (low, high) = (0.001f64.ln(), 1.001f64.ln());
        let at = |k: usize| if k == 0 { 0.0 } else { std::f64::consts::PI * ((low + (high - low) * k as f64 / (WAVES - 1) as f64).exp() - 0.001) };
        let mut parts = [vec![Real::default(); reach * WAVES], vec![Real::default(); reach * WAVES]];
        for k in 0..WAVES {
            // The steps to the neighbors, where the last ones stand for those that are missing.
            let (before, after) = (at(k.max(1)) - at(k.max(1) - 1), at((k + 1).min(WAVES - 1)) - at(k.min(WAVES - 2)));
            // The turn for one distance of the frequency, and of the band's two ends.
            let turns = [at(k), at(k) - after, at(k) + before].map(|a| (a.cos(), a.sin()));
            let mut now = [(1f64, 0f64); 3];
            for d in 0..reach {
                let to = d / NR * NR * WAVES + k * NR + d % NR;
                let (mut re, mut im) = (1.0, 0.0);
                if d > 0 {
                    for (now, (c, s)) in now.iter_mut().zip(turns) {
                        *now = (now.0 * c - now.1 * s, now.0 * s + now.1 * c);
                    }
                    let scale = 2.0 / ((before + after) * (d * d) as f64);
                    re = ((now[0].0 - now[1].0) / after + (now[0].0 - now[2].0) / before) * scale;
                    im = ((now[0].1 - now[1].1) / after + (now[0].1 - now[2].1) / before) * scale;
                }
                (parts[0][to], parts[1][to]) = (Real::of(re as f32), Real::of(im as f32));
            }
        }
        Waves { reach, parts }
    }

    /// For each row of `places`, its products with the encodings of the distances from -(s - 1) to s - 1.
    fn lines(&self, places: &[Real], s: usize, out: &mut Vec<Real>) {
        let (rows, all) = (places.len() / (2 * WAVES), 2 * s - 1);
        let mut halves = [vec![Real::default(); rows * s], vec![Real::default(); rows * s]];
        for (i, half) in halves.iter_mut().enumerate() {
            let size = s.next_multiple_of(NR) * WAVES;
            // SAFETY: `half` has `rows` rows of `s`.
            unsafe { gemm::<NR>(&places[i * WAVES..], 2 * WAVES, rows, &self.parts[i][..size], WAVES, s, half.as_mut_ptr(), s) };
        }
        out.resize(rows * all, 0.0);
        for (r, out) in out.chunks_exact_mut(all).enumerate() {
            for d in 0..s {
                let (even, odd) = (halves[0][r * s + d], halves[1][r * s + d]);
                (out[s - 1 + d], out[s - 1 - d]) = (even + odd, even - odd);
            }
        }
    }
}

/// The convolutions that halve the frame rate, on [frames, frequencies, channels].
struct Embed {
    /// In floats, by `kern::first`.
    first: Vec<Real>,
    first_bias: Vec<Real>,
    second: Linear,
    third: Linear,
    depth: Vec<Real>,
    depth_bias: Vec<Real>,
    wide: Linear,
    narrow: Linear,
    out: Linear,
}

const CHANNELS: usize = 128;
const PLACES: usize = 19; // that the convolutions leave of a frame's bands
const PART: usize = 16; // frames of the image between the threads' meetings

/// The first convolution, over 3 frames and 3 of the `BANDS`, with a zero on either side of them.
fn first(x: &[Real], t: usize, w: &[Real], bias: &[Real], team: &Team, desks: &mut [Desk], out: &mut Vec<Real>) -> (usize, usize) {
    const LINE: usize = BANDS + 2;
    let (rows, wide) = (t - 2, BANDS * bias.len());
    let (out, desks) = (Shared::new(room(out, rows * wide)), Shared::new(desks));
    team.run(rows.div_ceil(4), &|block, me| {
        let n = 4.min(rows - block * 4);
        // SAFETY: each block has one task, and each thread its desk.
        let (out, desk) = unsafe { (out.part(block * 4 * wide, n * wide), &mut desks.part(me, 1)[0]) };
        let lines = room(&mut desk.a, 3 * LINE);
        for (r, out) in out.chunks_exact_mut(wide).enumerate() {
            for (i, to) in lines.chunks_exact_mut(LINE).enumerate() {
                (to[0], to[LINE - 1]) = (0.0, 0.0);
                to[1..=BANDS].copy_from_slice(&x[(block * 4 + r + i) * BANDS..][..BANDS]);
            }
            kern::first(lines, w, bias, out);
        }
        kern::swoosh_r(out);
    });
    (rows, BANDS)
}

/// A convolution of 3 by 3 over [t, f, channels] with these strides, as a matrix product. Leaves the first `skip`
/// numbers of `out` to the caller.
#[allow(clippy::too_many_arguments)]
fn patches(w: &Linear, x: &[Real], t: usize, f: usize, stride: (usize, usize), team: &Team, desks: &mut [Desk], out: &mut Vec<Real>, skip: usize) -> (usize, usize) {
    let from = w.k / 9;
    let (rows, cols) = ((t - 3) / stride.0 + 1, (f - 3) / stride.1 + 1);
    let (line, wide) = (3 * from, f * from);
    let (out, desks) = (Shared::new(&mut room(out, skip + rows * cols * w.n)[skip..]), Shared::new(desks));
    // A few frames at a time, so that their patches stay in the cache.
    team.run(rows.div_ceil(4), &|block, me| {
        let n = 4.min(rows - block * 4);
        // SAFETY: each block has one task, and each thread its desk.
        let (out, desk) = unsafe { (out.part(block * 4 * cols * w.n, n * cols * w.n), &mut desks.part(me, 1)[0]) };
        let patches = room(&mut desk.a, n * cols * w.k);
        for (r, patches) in patches.chunks_exact_mut(cols * w.k).enumerate() {
            for i in 0..3 {
                let lines = &x[((block * 4 + r) * stride.0 + i) * wide..][..wide];
                for (c, to) in patches.chunks_exact_mut(w.k).enumerate() {
                    to[i * line..][..line].copy_from_slice(&lines[c * stride.1 * from..][..line]);
                }
            }
        }
        w.run(patches, n * cols, out, &mut desk.q, &Team::new(1));
        kern::swoosh_r(out);
    });
    (rows, cols)
}

impl Embed {
    fn new(f: &File) -> Embed {
        let (w, bias) = (f.reals("embed.first"), f.reals("embed.first.bias"));
        let mut first = vec![Real::default(); 9 * bias.len().next_multiple_of(NR)];
        pack_rows::<NR>(&w, bias.len(), 9, bias.len(), &mut first);
        Embed {
            first,
            first_bias: bias,
            second: f.linear("embed.second"),
            third: f.linear("embed.third"),
            depth: f.reals("embed.depth"),
            depth_bias: f.reals("embed.depth.bias"),
            wide: f.linear("embed.wide"),
            narrow: f.linear("embed.narrow"),
            out: f.linear("embed.out"),
        }
    }

    /// Gives the number of frames that it writes to `out`. A stream keeps three frames for later.
    fn run(&self, x: &[Real], t: usize, past: &mut Past, streams: bool, w: &mut Work, out: &mut Vec<Real>) -> usize {
        let Work { q, a, b, c, team, desks, .. } = w;
        let row = PLACES * CHANNELS;
        let (t, f) = first(x, t, &self.first, &self.first_bias, team, desks, a);
        let (t, f) = patches(&self.second, a, t, f, (2, 2), team, desks, b, 0);
        // The image has room for the stream's past before it.
        let (t, f) = patches(&self.third, b, t, f, (1, 2), team, desks, a, 3 * row);
        assert!(f == PLACES && self.third.n == CHANNELS);
        let made = if streams { t - 3 } else { t };
        let kept = if streams { a[made * row..(made + 3) * row].to_vec() } else { Vec::new() };
        let early = if past.0.len() == 3 * row { 0 } else { 3 };
        a[..past.0.len()].copy_from_slice(&past.0);
        assert!(self.depth.len() == 49 * CHANNELS && self.depth_bias.len() == CHANNELS);
        for from in (0..made).step_by(PART) {
            let n = (made - from).min(PART);
            let hidden = room(c, n * row);
            let (image, all, desks) = (&*a, Shared::new(hidden), Shared::new(&mut *desks));
            // So few frames in a task that the wide layer's output stays in the cache.
            team.run(n.div_ceil(4), &|task, me| {
                let (first, n) = (from + task * 4, (n - task * 4).min(4));
                // SAFETY: each frame has one task, and each thread its desk.
                let (hidden, desk) = unsafe { (all.part(task * 4 * row, n * row), &mut desks.part(me, 1)[0]) };
                for (i, o) in hidden.chunks_exact_mut(CHANNELS).enumerate() {
                    let (y, x) = (first + i / PLACES, i % PLACES);
                    // Seven frames by seven frequencies around this place, but for those that aren't there.
                    let (top, bottom) = (early.max(y) - y, 7.min(t + 3 - y));
                    let (left, right) = (3usize.saturating_sub(x), 7.min(PLACES + 3 - x));
                    let near = &image[((y + top) * PLACES + x + left - 3) * CHANNELS..][..((bottom - top - 1) * PLACES + right - left) * CHANNELS];
                    let w = &self.depth[(top * 7 + left) * CHANNELS..];
                    for c in (0..CHANNELS).step_by(SOME) {
                        // SAFETY: `near` ends with the last input, and the assertion covers the weights.
                        unsafe {
                            let (bias, w) = (self.depth_bias.as_ptr().add(c), w.as_ptr().add(c));
                            kern::taps(bias, near.as_ptr().add(c), row, bottom - top, right - left, w, CHANNELS, 7 * CHANNELS, o.as_mut_ptr().add(c));
                        }
                    }
                }
                let alone = Team::new(1);
                let wide = room(&mut desk.a, n * PLACES * self.wide.n);
                self.wide.run(hidden, n * PLACES, wide, &mut desk.q, &alone);
                kern::swoosh_r(wide);
                self.narrow.run(wide, n * PLACES, hidden, &mut desk.q, &alone);
            });
            // Each frame takes the place of the one three before it, which nothing needs any more.
            for i in 0..n {
                let (to, new) = a[(from + i) * row..].split_at_mut(row);
                to.copy_from_slice(&new[2 * row..][..row]);
                kern::zip(to, &hidden[i * row..][..row], |x, y| x + y);
            }
        }
        past.0 = kept;
        self.out.run(a, made, room(out, made * self.out.n), q, team);
        made
    }
}

struct Stack {
    layers: Vec<Layer>,
    /// How many frames become one, side by side.
    factor: usize,
    heads: usize,
    into: Linear,
    out: Linear,
    /// Of the input, and of what each layer and the input add to the output.
    scales: Vec<f32>,
}

pub struct Encoder {
    embed: Embed,
    stacks: Vec<Stack>,
    norm: Vec<f32>,
    /// The joiner's part of the encoder's output.
    out: Linear,
    /// The frames that one stack or another makes one of, and those that make a row of the output.
    most: usize,
    join: usize,
    /// The frames of features that a chunk of a stream moves on by, and the past that may attend, in frames of 20 ms.
    pub chunk: usize,
    left: usize,
}

/// The frames that a chunk reads past those that it moves on by.
pub const AHEAD: usize = 13;

/// What a stream keeps between its chunks, with the buffers.
#[derive(Default)]
pub struct State {
    embed: Past,
    /// For each stack, those of its layers.
    layers: Vec<Vec<LayerPast>>,
    /// Frames of 20 ms that went through.
    seen: usize,
    work: Work,
    x: Vec<Real>,
    y: Vec<Real>,
    sum: Vec<Real>,
    waves: Waves,
}

impl State {
    pub fn new(team: Arc<Team>) -> State {
        let desks = (0..team.threads).map(|_| Desk::default()).collect();
        State { work: Work { team, desks, ..Work::default() }, ..State::default() }
    }
}

impl Encoder {
    pub fn new(f: &File) -> Encoder {
        let c: Vec<usize> = f.words("config").iter().map(|v| *v as usize).collect();
        let stacks: Vec<Stack> = c[7..].chunks_exact(5).enumerate().map(|(s, c)| Stack {
            layers: (0..c[1]).map(|l| Layer::new(f, &format!("{}.{}", s, l), c[0], c[3], c[4] > 0)).collect(),
            factor: c[2],
            heads: c[3],
            into: f.linear(&format!("{}.in", s)),
            out: f.linear(&format!("{}.out", s)),
            scales: f.floats(&format!("{}.scales", s)),
        }).collect();
        let most = stacks.iter().map(|s| s.factor).max().unwrap_or(1);
        Encoder { embed: Embed::new(f), stacks, norm: f.floats("norm"), out: f.linear("joiner.encoder"), most, join: c[2], chunk: 2 * c[4], left: c[3] }
    }

    /// Encodes `t` frames of 80 features each, a chunk of a stream or a whole recording. Gives a row for each 40 ms.
    pub fn run(&self, features: &[f32], t: usize, streams: bool, state: &mut State) -> Vec<f32> {
        let State { embed, layers, seen, work, x, y, sum, waves } = state;
        if t < 7 {
            return Vec::new();
        }
        room(y, t * BANDS).iter_mut().zip(features).for_each(|(to, v)| *to = Real::of(*v));
        let made = self.embed.run(y, t, embed, streams, work, x);
        let dim = self.embed.out.n;
        // Every stack takes whole groups of frames, so the last frame may stand for more of them.
        let t = made.next_multiple_of(self.most);
        x.resize(x.len().max(t * dim), 0.0);
        for i in made..t {
            x.copy_within((made - 1) * dim..made * dim, i * dim);
        }
        let x = &mut x[..t * dim];
        if layers.is_empty() {
            *layers = self.stacks.iter().map(|s| vec![LayerPast::default(); s.layers.len()]).collect();
        }
        for (stack, pasts) in self.stacks.iter().zip(layers) {
            let (n, dim, left) = (t / stack.factor, stack.into.n, if streams { self.left / stack.factor } else { 0 });
            let y = room(y, n * dim);
            stack.into.run(x, n, y, &mut work.q, &work.team);
            let sum = room(sum, n * dim);
            {
                let (y, sum) = (Shared::new(&mut *y), Shared::new(&mut *sum));
                blocks(&work.team, n, |i, n| {
                    // SAFETY: each frame has one task.
                    let (y, sum) = unsafe { (y.part(i * dim, n * dim), sum.part(i * dim, n * dim)) };
                    sum.copy_from_slice(y);
                    kern::each(sum, |v| v * V::all(stack.scales[1]));
                    kern::each(y, |v| v * V::all(stack.scales[0]));
                });
            }
            let sources = pasts[0].keys.0.len() / (stack.heads * KEY) + n;
            if waves.reach < sources {
                *waves = Waves::new(sources.max(left + n));
            }
            for ((layer, past), share) in stack.layers.iter().zip(pasts).zip(&stack.scales[2..]) {
                layer.run(y, n, *seen / stack.factor, left, waves, *share, sum, past, work);
            }
            stack.out.add(sum, n, x, &mut work.q, &work.team);
        }
        *seen += t;
        let (wide, rows) = (dim * self.join, made.div_ceil(self.join));
        level(&mut x[..rows * wide], wide, &self.norm);
        let mut out = vec![0f32; rows * self.out.n];
        self.out.run(x, rows, &mut out, &mut work.q, &work.team);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The recurrence against each wave's definition, far out too.
    #[test]
    fn waves() {
        let waves = Waves::new(3000);
        let f = |k: usize| if k == 0 { 0.0 } else { std::f64::consts::PI * ((0.001f64.ln() + (1.001f64.ln() - 0.001f64.ln()) * k as f64 / 63.0).exp() - 0.001) };
        for (k, before, after) in [(0, f(1), f(1)), (1, f(1), f(2) - f(1)), (40, f(40) - f(39), f(41) - f(40)), (63, f(63) - f(62), f(63) - f(62))] {
            for d in [1usize, 2, 17, 500, 2999] {
                let (at, x) = (d / NR * NR * WAVES + k * NR + d % NR, d as f64);
                let part = |g: fn(f64) -> f64| {
                    let side = |to: f64, step: f64| (g(f(k) * x) - g(to * x)) / (step * x * x);
                    2.0 * (side(f(k) - after, after) + side(f(k) + before, before)) / (before + after)
                };
                assert!((waves.parts[0][at] as f64 - part(f64::cos)).abs() < 1e-6 && (waves.parts[1][at] as f64 - part(f64::sin)).abs() < 1e-6, "wave {k} at {d}");
            }
        }
    }

    /// The distances' lines are even in the cosines and odd in the sines, with 0 in the middle.
    #[test]
    fn lines() {
        let (waves, s) = (Waves::new(8), 5);
        let mut places = vec![0.0; 2 * 2 * WAVES];
        (places[3], places[2 * WAVES + WAVES + 3]) = (1.0, 1.0);
        let mut out = Vec::new();
        waves.lines(&places, s, &mut out);
        let (even, odd) = out.split_at(2 * s - 1);
        assert!(even[s - 1] == 1.0 && odd[s - 1] == 0.0);
        for d in 1..s {
            assert!(even[s - 1 + d] == even[s - 1 - d] && odd[s - 1 + d] == -odd[s - 1 - d] && odd[s - 1 + d] > 0.0);
        }
    }

    /// A running mean over two chunks is that of all rows.
    #[test]
    fn means() {
        let rows: Vec<Real> = (0..3 * W).map(|i| i as Real).collect();
        let (mut sums, weights, mut out) = (vec![0f32; W], vec![2.0; W], vec![1.0; W]);
        for (i, row) in rows.chunks(W).enumerate() {
            out.fill(1.0);
            mean(&mut sums, row, &weights, i + 1, &mut out);
        }
        assert!(out.iter().enumerate().all(|(c, v)| (*v - (1.0 + 2.0 * (c + W) as Real)).abs() < 1e-5));
    }
}
