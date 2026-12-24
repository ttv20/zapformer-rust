//! A recognizer: samples in, text out. A stream decodes as the sound arrives, and otherwise the whole of it
//! waits for its end. The same weights serve both.

use crate::encoder::{AHEAD, Encoder, State};
use crate::fbank::{BANDS, Fbank};
use crate::model::{Bytes, File};
use crate::search::{Search, Transducer};
use crate::team::Team;
use std::sync::Arc;

pub struct Engine {
    encoder: Encoder,
    transducer: Transducer,
    fbank: Fbank,
}

pub struct Stream {
    /// The samples that later frames still need, which start at sample `base`.
    samples: Vec<f32>,
    base: usize,
    /// The features that no chunk has moved past, and how many frames there have been in all.
    features: Vec<f32>,
    frames: usize,
    live: bool,
    state: State,
    search: Search,
    team: Arc<Team>,
}

impl Engine {
    /// `threads` help to unpack a small file.
    pub fn new(model: Bytes, threads: usize) -> Result<Engine, String> {
        let f = File::new(model, threads)?;
        if f.find("0.0.places").is_none() {
            return Err("not a Zapformer model".to_string());
        }
        Ok(Engine { encoder: Encoder::new(&f), transducer: Transducer::new(&f), fbank: Fbank::new(7600.0) })
    }

    /// `live` gives text while the sound arrives. `threads` share the work of this stream. The text is the same for
    /// any number of them.
    pub fn stream(&self, beam: usize, threads: usize, live: bool) -> Stream {
        let team = Arc::new(Team::new(threads));
        Stream {
            samples: Vec::new(),
            base: 0,
            features: Vec::new(),
            frames: 0,
            live,
            state: State::new(team.clone()),
            search: self.transducer.search(beam.max(1), team.clone()),
            team,
        }
    }

    /// Takes samples at 16 kHz, in [-1, 1].
    pub fn push(&self, s: &mut Stream, samples: &[f32]) {
        s.samples.extend_from_slice(samples);
        if s.live {
            self.step(s, false);
        }
    }

    /// Ends the sound.
    pub fn finish(&self, s: &mut Stream) {
        if s.live {
            // Silence, for the chunks that the last words are in.
            self.push(s, &[0.0; 16000]);
        }
        self.step(s, true);
    }

    /// Turns samples into features.
    fn listen(&self, s: &mut Stream, done: bool) {
        let to = Fbank::count(s.base + s.samples.len(), done);
        if to > s.frames {
            self.fbank.run(&s.samples, s.base, s.frames, to, &mut s.features, &s.team);
            s.frames = to;
            let keep = Fbank::start(to).saturating_sub(s.base).min(s.samples.len());
            s.samples.drain(..keep);
            s.base += keep;
        }
    }

    fn step(&self, s: &mut Stream, done: bool) {
        let team = s.team.clone();
        if !s.live {
            team.gather(|| {
                self.listen(s, done);
                let rows = self.encoder.run(&s.features, s.features.len() / BANDS, false, &mut s.state);
                self.transducer.run(&rows, &mut s.search);
            });
            s.features.clear();
            return;
        }
        self.listen(s, done);
        let (chunk, reads) = (self.encoder.chunk, self.encoder.chunk + AHEAD);
        while s.features.len() / BANDS >= reads {
            team.gather(|| {
                let rows = self.encoder.run(&s.features[..reads * BANDS], reads, true, &mut s.state);
                self.transducer.run(&rows, &mut s.search);
            });
            s.features.drain(..chunk * BANDS);
        }
    }

    pub fn text(&self, s: &Stream) -> String {
        self.transducer.text(&self.transducer.best(&s.search))
    }

    /// Each token of the text with the time, in seconds, at which it was emitted.
    pub fn tokens(&self, s: &Stream) -> Vec<(String, f32)> {
        self.transducer.best(&s.search).iter().map(|(t, f)| (self.transducer.tokens[*t].clone(), *f as f32 * 0.04)).collect()
    }
}
