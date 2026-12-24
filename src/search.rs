//! The decoder, the joiner and the beam search of a TDT transducer: with each token the model also gives how many
//! frames to move on by, so that most frames are never looked at.

use crate::kern::{self, F, W, room};
use crate::linear::{self, Linear};
use crate::model::File;
use crate::team::Team;
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

/// The paths that are this much less likely than the best one end, in natural logarithms.
const GAP: f32 = 8.0;
/// How often a path may stay at one frame.
const STAYS: usize = 5;
/// The decoder's outputs to keep, so that a stream of hours doesn't grow.
const KNOWN: usize = 256;

pub struct Transducer {
    /// [vocabulary, channels]
    embedding: Vec<f32>,
    dim: usize,
    /// The tokens that the decoder sees at once.
    context: usize,
    /// [tokens, groups, 4, 4]: four inputs of a group, for each of its four outputs.
    conv: Vec<f32>,
    kernel: usize,
    deep: Option<Deep>,
    lstm: Option<Lstm>,
    /// The joiner's part of the decoder's output, and what the joiner gives.
    decoder: Linear,
    out: Linear,
    lengths: Linear,
    pub tokens: Vec<String>,
}

/// A gated convolution over the last outputs of the first one.
struct Deep {
    taps: Vec<f32>,
    bias: Vec<f32>,
    up: Linear,
    down: Linear,
}

struct Lstm {
    token: Linear,
    state: Linear,
    down: Linear,
}

/// What the decoder made of a text.
#[derive(Clone)]
struct Text {
    last: Vec<u32>,
    /// The first convolution's last outputs, if there is a second one.
    before: Vec<f32>,
    /// The LSTM's output and memory.
    state: Vec<f32>,
    memory: Vec<f32>,
    out: Vec<f32>,
}

/// A token of a path, with the one before it.
struct Node {
    before: usize,
    token: u32,
    frame: u32,
}

#[derive(Clone)]
struct Path {
    /// 1 + the last token's place in `nodes`, or 0.
    node: usize,
    length: usize,
    hash: u64,
    score: f32,
    /// Of this path without its last token, if the decoder hasn't seen that one yet, and else of all of it.
    text: Arc<Text>,
    behind: bool,
}

pub struct Search {
    beam: usize,
    nodes: Vec<Node>,
    /// The paths that wait at the next frame, and at those after it.
    ahead: VecDeque<Vec<Path>>,
    frame: u32,
    known: HashMap<(u64, usize), Arc<Text>>,
    joined: Vec<f32>,
    logits: Vec<f32>,
    lengths: Vec<f32>,
    q: Vec<linear::Q>,
    team: Arc<Team>,
}

fn sigmoid(v: F) -> F {
    let half = F::splat(0.5);
    kern::tanh(v * half) * half + half
}

/// log(e^a + e^b)
fn log_add(a: f32, b: f32) -> f32 {
    a.max(b) + ((a.min(b) - a.max(b)) as f64).exp().ln_1p() as f32
}

/// log(sum of e^x)
fn log_sum(x: &[f32]) -> f32 {
    let top = kern::max(x);
    top + (kern::sum_exp(x, top) as f64).ln() as f32
}

/// Paths with the same text become one.
fn add(paths: &mut Vec<Path>, path: Path) {
    match paths.iter_mut().find(|o| (o.hash, o.length) == (path.hash, path.length)) {
        Some(same) => same.score = log_add(same.score, path.score),
        None => paths.push(path),
    }
}

/// Puts `new` into `best`, whose best come first, if it is one of the best `n`.
fn insert<T: Copy>(best: &mut Vec<(f32, T)>, n: usize, new: (f32, T)) {
    if best.len() < n || new.0 > best[n - 1].0 {
        best.truncate(n - 1);
        best.insert(best.partition_point(|b| b.0 >= new.0), new);
    }
}

impl Transducer {
    pub fn new(f: &File) -> Transducer {
        let c = f.words("config");
        let mut tokens: Vec<String> = String::from_utf8_lossy(f.bytes("tokens")).split('\0').map(|s| s.to_string()).collect();
        tokens.pop();
        let (dim, kernel) = (f.dims("embedding")[1], f.dims("decoder.conv")[2]);
        let conv = f.floats("decoder.conv");
        Transducer {
            embedding: f.floats("embedding"),
            dim,
            context: c[5] as usize,
            conv: (0..kernel * 4 * dim).map(|i| conv[(i % (4 * dim) / 16 * 4 + i % 4) * 4 * kernel + i % 16 / 4 * kernel + i / (4 * dim)]).collect(),
            kernel,
            deep: (c[6] > 0).then(|| Deep {
                taps: f.floats("decoder.deep"),
                bias: f.floats("decoder.deep.bias"),
                up: f.linear("decoder.deep.up"),
                down: f.linear("decoder.deep.down"),
            }),
            lstm: f.find("decoder.lstm.state.w").is_some().then(|| Lstm {
                token: f.linear("decoder.lstm.token"),
                state: f.linear("decoder.lstm.state"),
                down: f.linear("decoder.lstm.down"),
            }),
            decoder: f.linear("joiner.decoder"),
            out: f.linear("joiner.tokens"),
            lengths: f.linear("joiner.lengths"),
            tokens,
        }
    }

    /// `team` shares the work of the larger products.
    pub fn search(&self, beam: usize, team: Arc<Team>) -> Search {
        let mut q = Vec::new();
        let hidden = self.lstm.as_ref().map_or(0, |l| l.down.k);
        let mut none = Text { last: vec![0; self.context], before: Vec::new(), state: vec![0.0; hidden], memory: vec![0.0; hidden], out: Vec::new() };
        let mut out = vec![0f32; self.dim];
        self.first(&none.last[..self.kernel], &mut out);
        none.before = out.repeat(self.context - self.kernel + 1);
        // The LSTM saw one blank before each text.
        let text = Arc::new(self.read(&[(Arc::new(none), 0)], &mut q, &team).remove(0));
        Search {
            beam,
            nodes: Vec::new(),
            ahead: VecDeque::from([vec![Path { node: 0, length: 0, hash: 0, score: 0.0, text, behind: false }]]),
            frame: 0,
            known: HashMap::new(),
            joined: Vec::new(),
            logits: Vec::new(),
            lengths: Vec::new(),
            q,
            team,
        }
    }

    /// Each text with one more token.
    fn read(&self, texts: &[(Arc<Text>, u32)], q: &mut Vec<linear::Q>, team: &Team) -> Vec<Text> {
        let (dim, n) = (self.dim, texts.len());
        let mut new: Vec<Text> = texts.iter().map(|(t, _)| (**t).clone()).collect();
        let row = |token: u32| &self.embedding[token as usize * dim..][..dim];
        // The first convolution's outputs, and what the second one makes of the last of them.
        let (mut out, mut sum) = (vec![0f32; n * dim], vec![0f32; n * dim]);
        for (((new, (_, token)), out), sum) in new.iter_mut().zip(texts).zip(out.chunks_exact_mut(dim)).zip(sum.chunks_exact_mut(dim)) {
            new.last.rotate_left(1);
            *new.last.last_mut().unwrap() = *token;
            self.first(&new.last[self.context - self.kernel..], out);
            if let Some(d) = &self.deep {
                new.before.rotate_left(dim);
                let from = new.before.len() - dim;
                new.before[from..].copy_from_slice(out);
                sum.copy_from_slice(&d.bias);
                for (x, w) in new.before.chunks_exact(dim).zip(d.taps.chunks_exact(dim)) {
                    sum.iter_mut().zip(x).zip(w).for_each(|((sum, x), w)| *sum += x * w);
                }
            }
        }
        if let Some(d) = &self.deep {
            let half = d.up.n / 2;
            let (mut wide, mut gated) = (vec![0f32; n * 2 * half], vec![0f32; n * half]);
            d.up.run_each(&sum, n, &mut wide, q, team);
            for (to, from) in gated.chunks_exact_mut(half).zip(wide.chunks_exact(2 * half)) {
                to.copy_from_slice(&from[..half]);
                kern::zip(to, &from[half..], |v, gate| v * gate * sigmoid(gate));
            }
            d.down.run_each(&gated, n, &mut sum, q, team);
            kern::zip(&mut out, &sum, |a, b| a + b);
        }
        if let Some(l) = &self.lstm {
            let hidden = l.down.k;
            let (mut gates, mut more) = (vec![0f32; n * 4 * hidden], vec![0f32; n * 4 * hidden]);
            let rows: Vec<f32> = texts.iter().flat_map(|(_, token)| row(*token)).copied().collect();
            l.token.run_each(&rows, n, &mut gates, q, team);
            let states: Vec<f32> = new.iter().flat_map(|t| &t.state).copied().collect();
            l.state.run_each(&states, n, &mut more, q, team);
            kern::zip(&mut gates, &more, |a, b| a + b);
            for (new, gates) in new.iter_mut().zip(gates.chunks_exact_mut(4 * hidden)) {
                // What to take in, what to keep, what is new, and what to show.
                let (take, rest) = gates.split_at_mut(hidden);
                let (keep, rest) = rest.split_at_mut(hidden);
                let (fresh, show) = rest.split_at_mut(hidden);
                kern::zip(fresh, take, |v, gate| kern::tanh(v) * sigmoid(gate));
                kern::zip(&mut new.memory, keep, |v, gate| v * sigmoid(gate));
                kern::zip(&mut new.memory, fresh, |a, b| a + b);
                new.state.copy_from_slice(&new.memory);
                kern::zip(&mut new.state, show, |v, gate| kern::tanh(v) * sigmoid(gate));
            }
            let states: Vec<f32> = new.iter().flat_map(|t| &t.state).copied().collect();
            l.down.run_each(&states, n, &mut sum, q, team);
            kern::zip(&mut out, &sum, |a, b| a + b);
        }
        let mut made = vec![0f32; n * self.decoder.n];
        self.decoder.run_each(&out, n, &mut made, q, team);
        for (new, made) in new.iter_mut().zip(made.chunks_exact(self.decoder.n)) {
            new.out = made.to_vec();
        }
        new
    }

    /// The first convolution at one place.
    fn first(&self, tokens: &[u32], out: &mut [f32]) {
        out.fill(0.0);
        for (token, w) in tokens.iter().zip(self.conv.chunks_exact(4 * self.dim)) {
            let x = &self.embedding[*token as usize * self.dim..][..self.dim];
            for ((out, x), w) in out.chunks_exact_mut(4).zip(x.chunks_exact(4)).zip(w.chunks_exact(16)) {
                for (x, w) in x.iter().zip(w.chunks_exact(4)) {
                    out.iter_mut().zip(w).for_each(|(out, w)| *out += x * w);
                }
            }
        }
        out.iter_mut().for_each(|v| *v = v.max(0.0));
    }

    /// Gives these paths what the decoder makes of their last tokens. It reads them together, as its weights don't fit
    /// the cache.
    fn know(&self, paths: &mut [Path], s: &mut Search) {
        if s.known.len() > KNOWN {
            s.known.clear();
        }
        let new: Vec<&Path> = paths.iter().filter(|p| p.behind && !s.known.contains_key(&(p.hash, p.length))).collect();
        for some in new.chunks(linear::ROWS) {
            let texts: Vec<_> = some.iter().map(|p| (p.text.clone(), s.nodes[p.node - 1].token)).collect();
            let made = self.read(&texts, &mut s.q, &s.team);
            s.known.extend(some.iter().map(|p| (p.hash, p.length)).zip(made.into_iter().map(Arc::new)));
        }
        for p in paths.iter_mut().filter(|p| p.behind) {
            (p.text, p.behind) = (s.known[&(p.hash, p.length)].clone(), false);
        }
    }

    /// Moves the search over the encoder's rows.
    pub fn run(&self, rows: &[f32], s: &mut Search) {
        for row in rows.chunks_exact(self.out.k) {
            let mut paths = s.ahead.pop_front().unwrap_or_default();
            for _ in 0..=STAYS {
                paths.sort_by(|a, b| b.score.total_cmp(&a.score));
                paths.truncate(s.beam);
                // One that is already at a later frame can only have lost by that.
                let top = s.ahead.iter().flatten().chain(&paths).map(|p| p.score).fold(f32::NEG_INFINITY, f32::max);
                paths.retain(|p| p.score >= top - GAP);
                if paths.is_empty() {
                    break;
                }
                paths = self.step(row, paths, s);
            }
            // Those that still stay have to move on.
            paths.into_iter().for_each(|p| s.push(0, p));
            s.frame += 1;
        }
    }

    /// Takes paths at one frame one token further, or a blank. Gives those that stay there.
    fn step(&self, row: &[f32], mut paths: Vec<Path>, s: &mut Search) -> Vec<Path> {
        let (dim, n) = (self.out.k, paths.len());
        self.know(&mut paths, s);
        let joined = room(&mut s.joined, n * dim);
        for (to, p) in joined.chunks_exact_mut(dim).zip(&paths) {
            to.copy_from_slice(row);
            kern::zip(to, &p.text.out, |a, b| kern::tanh(a + b));
        }
        let mut logits = std::mem::take(&mut s.logits);
        let mut lengths = std::mem::take(&mut s.lengths);
        let (vocab, most) = (self.out.n, self.lengths.n);
        self.out.run(joined, n, room(&mut logits, n * vocab), &mut s.q, &s.team);
        self.lengths.run(joined, n, room(&mut lengths, n * most), &mut s.q, &s.team);
        let mut stay = Vec::new();
        for (p, (line, long)) in paths.iter().zip(logits.chunks_exact(vocab).zip(lengths.chunks_exact(most))) {
            let shift = p.score - log_sum(line) - log_sum(long);
            // The path's best tokens, and then the best pairs of those and lengths. A blank always moves on.
            let mut tokens: Vec<(f32, u32)> = Vec::with_capacity(s.beam + 1);
            for (c, chunk) in line.chunks(W).enumerate() {
                if chunk.len() == W && tokens.len() == s.beam && !std::simd::cmp::SimdPartialOrd::simd_gt(F::from_slice(chunk), F::splat(tokens[s.beam - 1].0)).any() {
                    continue;
                }
                chunk.iter().enumerate().for_each(|(i, v)| insert(&mut tokens, s.beam, (*v, (c * W + i) as u32)));
            }
            let mut ways: Vec<(f32, (u32, usize))> = Vec::with_capacity(s.beam + 1);
            for (v, token) in tokens {
                for (d, long) in long.iter().enumerate().skip((token == 0) as usize) {
                    insert(&mut ways, s.beam, (shift + v + long, (token, d)));
                }
            }
            for (score, (token, d)) in ways {
                let mut path = Path { score, ..p.clone() };
                if token > 0 {
                    s.nodes.push(Node { before: p.node, token, frame: s.frame });
                    path.node = s.nodes.len();
                    path.length += 1;
                    path.hash = (p.hash ^ token as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29);
                    path.behind = true;
                }
                if d == 0 { add(&mut stay, path) } else { s.push(d - 1, path) }
            }
        }
        (s.logits, s.lengths) = (logits, lengths);
        stay
    }

    /// The best path's tokens, each with the frame of 40 ms that emitted it.
    pub fn best(&self, s: &Search) -> Vec<(usize, u32)> {
        let mut all = Vec::new();
        s.ahead.iter().flatten().for_each(|p| add(&mut all, p.clone()));
        let top = all.iter().max_by(|a, b| a.score.total_cmp(&b.score)).map_or(0, |p| p.node);
        let mut out: Vec<(usize, u32)> =
            std::iter::successors(top.checked_sub(1), |at| s.nodes[*at].before.checked_sub(1)).map(|at| (s.nodes[at].token as usize, s.nodes[at].frame)).collect();
        out.reverse();
        out
    }

    /// Leaves out the tokens that aren't text, such as `<eou>`, the end of what a speaker says.
    pub fn text(&self, tokens: &[(usize, u32)]) -> String {
        let pieces = tokens.iter().map(|(t, _)| self.tokens[*t].as_str()).filter(|t| !(t.starts_with('<') && t.ends_with('>')));
        pieces.collect::<String>().replace('\u{2581}', " ").trim().to_string()
    }
}

impl Search {
    /// Lets the path wait `d` frames after the next one.
    fn push(&mut self, d: usize, path: Path) {
        if self.ahead.len() <= d {
            self.ahead.resize_with(d + 1, Vec::new);
        }
        add(&mut self.ahead[d], path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn best_come_first() {
        let mut best = Vec::new();
        for (i, v) in [1.0, 5.0, 3.0, 4.0, 5.0, 0.0].into_iter().enumerate() {
            insert(&mut best, 3, (v, i));
        }
        assert_eq!(best, [(5.0, 1), (5.0, 4), (4.0, 3)]);
    }

    #[test]
    fn equal_texts_become_one() {
        let text = Arc::new(Text { last: Vec::new(), before: Vec::new(), state: Vec::new(), memory: Vec::new(), out: Vec::new() });
        let path = |hash, score| Path { node: 0, length: 1, hash, score, text: text.clone(), behind: false };
        let mut paths = Vec::new();
        [path(1, 0.25f32.ln()), path(2, 0.0), path(1, 0.5f32.ln())].into_iter().for_each(|p| add(&mut paths, p));
        assert!(paths.len() == 2 && (paths[0].score - 0.75f32.ln()).abs() < 1e-6);
    }
}
