use crate::SAMPLE_RATE;

pub const SHORT: u8 = 1;
pub const QUALITY: u8 = 2;
pub const OVERLAP: u8 = 4;
pub const FEATURES: usize = 7;

#[derive(Clone, Copy)]
pub struct Evidence {
    pub score: f32,
    pub margin: Option<f32>,
    pub seconds: f32,
    pub quality: f32,
    pub overlap: bool,
}

impl Evidence {
    pub fn penalty(self, mask: u8) -> f32 {
        let mut penalty = 0.0;
        if mask & SHORT != 0 {
            penalty += 0.08 * ((2.0 - self.seconds) / 1.25).clamp(0.0, 1.0);
        }
        if mask & QUALITY != 0 {
            penalty += 0.1 * (1.0 - self.quality);
        }
        if mask & OVERLAP != 0 && self.overlap {
            penalty += 0.05;
        }
        penalty
    }

    pub fn features(self) -> [f64; FEATURES] {
        [
            1.0,
            f64::from(self.score - 0.4) * 5.0,
            f64::from(self.seconds).ln(),
            f64::from(self.quality - 0.5) * 2.0,
            f64::from(self.margin.unwrap_or(0.0)) * 3.0,
            f64::from(self.margin.is_none()),
            f64::from(self.overlap),
        ]
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Model(pub [f64; FEATURES]);

pub fn dot(left: &[f64; FEATURES], right: &[f64; FEATURES]) -> f64 {
    left.iter()
        .zip(right)
        .map(|(left, right)| left * right)
        .sum()
}

impl Model {
    pub fn score(self, evidence: Evidence) -> f32 {
        dot(&self.0, &evidence.features()) as f32
    }

    pub fn penalty_scale(self) -> f32 {
        (self.0[1] * 5.0).max(0.0) as f32
    }
}

const LIVE: Model = Model([
    0.7258182943382544,
    3.4845542922833492,
    -1.9537708506506173,
    -0.3897912674698597,
    2.1642172078170763,
    0.6776259179249821,
    0.1527608185977851,
]);
const CUTOFF: f32 = -0.48231384;
pub const MIN_MARGIN: f32 = 0.08;

impl Evidence {
    pub(super) fn accepted(self) -> bool {
        LIVE.score(self) - self.penalty(OVERLAP) * LIVE.penalty_scale() >= CUTOFF
    }
}

#[derive(Clone, Copy, Default)]
pub struct OverlapHistory(Option<u64>);

impl OverlapHistory {
    pub fn observe(&mut self, visible: std::ops::Range<u64>, overlap: bool) -> bool {
        if visible.is_empty() {
            return false;
        }
        if overlap {
            self.0 = Some(visible.end);
            return false;
        }
        self.0
            .is_some_and(|end| visible.start <= end + SAMPLE_RATE as u64 / 4)
    }
}

pub fn best_match(mut scores: impl Iterator<Item = f32>) -> Option<(usize, f32, Option<f32>)> {
    let mut best = scores.next()?;
    let mut winner = 0;
    let mut second = f32::NEG_INFINITY;
    for (index, score) in scores.enumerate() {
        if score > best {
            second = best;
            best = score;
            winner = index + 1;
        } else {
            second = second.max(score);
        }
    }
    Some((winner, best, second.is_finite().then_some(best - second)))
}

pub fn cosine(left: &[f32], right: &[f32]) -> f32 {
    assert_eq!(left.len(), right.len());
    left.iter()
        .zip(right)
        .map(|(left, right)| f64::from(*left) * f64::from(*right))
        .sum::<f64>() as f32
}
