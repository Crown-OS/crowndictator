//! Frame-synchronous RNN-T beam search whose settled words never change.
//!
//! Each hypothesis can emit up to `max_symbols` tokens per encoder frame. Every
//! future hypothesis extends one of the live ones, so the token prefix that all
//! live hypotheses share is final. [`BeamSearch::settle`] moves that prefix,
//! cut back to a whole word, out of the hypotheses. The rest of the best
//! hypothesis can still change.

use std::rc::Rc;

use crate::error::AsrError;
use crate::utils::log_add::log_add;

/// The prediction network's output and recurrent state after some tokens.
#[derive(Debug, PartialEq)]
pub struct DecoderState {
    pub prediction: Box<[f32]>,
    pub recurrent: Box<[f32]>,
}

pub trait Transducer {
    fn blank(&self) -> u32;
    fn vocab_size(&self) -> usize;
    /// The state before the first token.
    fn start_state(&mut self) -> Result<Rc<DecoderState>, AsrError>;
    /// Feeds each token to the prediction network from its state, in one batch.
    fn predict(
        &mut self,
        steps: &[(u32, &DecoderState)],
    ) -> Result<Vec<Rc<DecoderState>>, AsrError>;
    /// Writes `states.len()` rows of `vocab_size` log probabilities of one
    /// encoder frame against each state.
    fn joint(
        &mut self,
        frame: &[f32],
        states: &[&DecoderState],
        log_probs: &mut Vec<f32>,
    ) -> Result<(), AsrError>;
}

#[derive(Clone)]
struct Hypothesis {
    tokens: Vec<u32>,
    score: f32,
    state: Rc<DecoderState>,
}

struct Extension {
    parent: usize,
    token: u32,
    score: f32,
}

pub struct BeamSearch {
    beam: usize,
    max_symbols: usize,
    hypotheses: Vec<Hypothesis>,
    log_probs: Vec<f32>,
}

impl BeamSearch {
    #[must_use]
    pub fn new(beam: usize, max_symbols: usize) -> Self {
        Self {
            beam: beam.max(1),
            max_symbols: max_symbols.max(1),
            hypotheses: Vec::new(),
            log_probs: Vec::new(),
        }
    }

    pub fn reset(&mut self, transducer: &mut impl Transducer) -> Result<(), AsrError> {
        self.hypotheses = vec![Hypothesis {
            tokens: Vec::new(),
            score: 0.0,
            state: transducer.start_state()?,
        }];
        Ok(())
    }

    /// The tokens of the best hypothesis that are not settled yet.
    #[must_use]
    pub fn best_tokens(&self) -> &[u32] {
        self.hypotheses.first().map_or(&[], |best| &best.tokens)
    }

    pub fn advance(
        &mut self,
        transducer: &mut impl Transducer,
        frame: &[f32],
    ) -> Result<(), AsrError> {
        let blank = transducer.blank() as usize;
        let vocab_size = transducer.vocab_size();
        let mut consumed: Vec<Hypothesis> = Vec::with_capacity(self.beam * 2);
        let mut emitting = std::mem::take(&mut self.hypotheses);

        for round in 0..=self.max_symbols {
            if emitting.is_empty() {
                break;
            }
            let states: Vec<&DecoderState> = emitting
                .iter()
                .map(|hypothesis| &*hypothesis.state)
                .collect();
            transducer.joint(frame, &states, &mut self.log_probs)?;

            let may_emit = round < self.max_symbols;
            let mut extensions = Vec::new();
            for (parent, hypothesis) in emitting.iter().enumerate() {
                let row = &self.log_probs[parent * vocab_size..(parent + 1) * vocab_size];
                consumed.push(Hypothesis {
                    score: hypothesis.score + row[blank],
                    ..hypothesis.clone()
                });
                if may_emit {
                    for (token, log_prob) in top_tokens(row, blank, self.beam) {
                        extensions.push(Extension {
                            parent,
                            token,
                            score: hypothesis.score + log_prob,
                        });
                    }
                }
            }
            keep_best(&mut consumed, self.beam);

            let floor = if consumed.len() == self.beam {
                consumed[self.beam - 1].score
            } else {
                f32::NEG_INFINITY
            };
            extensions.retain(|extension| extension.score > floor);
            extensions.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
            extensions.truncate(self.beam);
            if extensions.is_empty() {
                emitting.clear();
                break;
            }

            let steps: Vec<(u32, &DecoderState)> = extensions
                .iter()
                .map(|extension| (extension.token, &*emitting[extension.parent].state))
                .collect();
            let states = transducer.predict(&steps)?;
            emitting = extensions
                .iter()
                .zip(states)
                .map(|(extension, state)| {
                    let mut tokens = emitting[extension.parent].tokens.clone();
                    tokens.push(extension.token);
                    Hypothesis {
                        tokens,
                        score: extension.score,
                        state,
                    }
                })
                .collect();
        }

        keep_best(&mut consumed, self.beam);
        self.hypotheses = consumed;
        Ok(())
    }

    /// Moves the whole words that every hypothesis shares to `settled`.
    pub fn settle(&mut self, starts_word: impl Fn(u32) -> bool, settled: &mut Vec<u32>) {
        let Some((best, others)) = self.hypotheses.split_first() else {
            return;
        };
        let shared = others.iter().fold(best.tokens.len(), |shared, other| {
            shared.min(common_prefix_len(&best.tokens, &other.tokens))
        });
        let next_word_starts_everywhere = shared > 0
            && self.hypotheses.iter().all(|hypothesis| {
                hypothesis
                    .tokens
                    .get(shared)
                    .is_some_and(|&token| starts_word(token))
            });
        let word_boundary = if next_word_starts_everywhere {
            shared
        } else {
            match (1..shared)
                .rev()
                .find(|&index| starts_word(best.tokens[index]))
            {
                Some(boundary) => boundary,
                None => return,
            }
        };
        settled.extend_from_slice(&best.tokens[..word_boundary]);
        for hypothesis in &mut self.hypotheses {
            hypothesis.tokens.drain(..word_boundary);
        }
    }

    /// Ends the utterance: the best hypothesis is the answer.
    pub fn settle_all(&mut self, settled: &mut Vec<u32>) {
        if let Some(best) = self.hypotheses.first_mut() {
            settled.append(&mut best.tokens);
        }
        self.hypotheses.truncate(1);
    }
}

/// Merges the hypotheses with the same tokens, then keeps the `beam` best. Two
/// alignments of the same tokens are one hypothesis, so their scores are added
/// before any of them is dropped.
fn keep_best(hypotheses: &mut Vec<Hypothesis>, beam: usize) {
    let mut merged: Vec<Hypothesis> = Vec::with_capacity(hypotheses.len());
    for hypothesis in hypotheses.drain(..) {
        if let Some(existing) = merged
            .iter_mut()
            .find(|existing| existing.tokens == hypothesis.tokens)
        {
            existing.score = log_add(existing.score, hypothesis.score);
        } else {
            merged.push(hypothesis);
        }
    }
    merged.sort_unstable_by(|a, b| b.score.total_cmp(&a.score));
    merged.truncate(beam);
    *hypotheses = merged;
}

/// The `count` most likely tokens of a row, blank left out.
fn top_tokens(row: &[f32], blank: usize, count: usize) -> Vec<(u32, f32)> {
    let mut top: Vec<(u32, f32)> = Vec::with_capacity(count + 1);
    for (token, &log_prob) in row.iter().enumerate() {
        if token == blank || (top.len() == count && log_prob <= top[count - 1].1) {
            continue;
        }
        let position = top.partition_point(|&(_, kept)| kept >= log_prob);
        top.insert(position, (token as u32, log_prob));
        top.truncate(count);
    }
    top
}

fn common_prefix_len(left: &[u32], right: &[u32]) -> usize {
    left.iter().zip(right).take_while(|(a, b)| a == b).count()
}

#[cfg(test)]
mod tests {
    use super::*;

    const BLANK: u32 = 4;
    const VOCAB: usize = 5;

    /// Scores each frame with a fixed table of log probabilities by the last
    /// emitted token, so a test can say what the "model" believes.
    struct ScriptedTransducer {
        frames: Vec<[[f32; VOCAB]; VOCAB + 1]>,
    }

    fn state_after(token: Option<u32>) -> Rc<DecoderState> {
        let last = token.map_or(VOCAB as f32, |token| token as f32);
        Rc::new(DecoderState {
            prediction: Box::new([last]),
            recurrent: Box::new([]),
        })
    }

    impl Transducer for ScriptedTransducer {
        fn blank(&self) -> u32 {
            BLANK
        }
        fn vocab_size(&self) -> usize {
            VOCAB
        }
        fn start_state(&mut self) -> Result<Rc<DecoderState>, AsrError> {
            Ok(state_after(None))
        }
        fn predict(
            &mut self,
            steps: &[(u32, &DecoderState)],
        ) -> Result<Vec<Rc<DecoderState>>, AsrError> {
            Ok(steps
                .iter()
                .map(|&(token, _)| state_after(Some(token)))
                .collect())
        }
        fn joint(
            &mut self,
            frame: &[f32],
            states: &[&DecoderState],
            log_probs: &mut Vec<f32>,
        ) -> Result<(), AsrError> {
            let table = &self.frames[frame[0] as usize];
            log_probs.clear();
            for state in states {
                log_probs.extend_from_slice(&table[state.prediction[0] as usize]);
            }
            Ok(())
        }
    }

    fn probabilities(pairs: &[(u32, f32)]) -> [f32; VOCAB] {
        let mut row = [1e-6f32; VOCAB];
        for &(token, probability) in pairs {
            row[token as usize] = probability;
        }
        let total: f32 = row.iter().sum();
        row.map(|probability| (probability / total).ln())
    }

    /// Every context gives the same distribution in this frame.
    fn frame(pairs: &[(u32, f32)]) -> [[f32; VOCAB]; VOCAB + 1] {
        [probabilities(pairs); VOCAB + 1]
    }

    /// The frame offers `token_pairs`, and a hypothesis that just emitted one
    /// of them most likely emits blank next.
    fn after_emission(token_pairs: &[(u32, f32)], blank_after: f32) -> [[f32; VOCAB]; VOCAB + 1] {
        let mut table = frame(token_pairs);
        for &(token, _) in token_pairs {
            if token != BLANK {
                table[token as usize] = probabilities(&[(BLANK, blank_after)]);
            }
        }
        table
    }

    fn run(transducer: &mut ScriptedTransducer, beam: usize) -> Result<BeamSearch, AsrError> {
        let mut search = BeamSearch::new(beam, 3);
        search.reset(transducer)?;
        for index in 0..transducer.frames.len() {
            search.advance(transducer, &[index as f32])?;
        }
        Ok(search)
    }

    #[test]
    fn a_later_frame_can_change_the_best_hypothesis() -> Result<(), AsrError> {
        let mut transducer = ScriptedTransducer {
            frames: vec![after_emission(&[(0, 0.55), (1, 0.45)], 1.0), {
                let mut table = frame(&[(BLANK, 1.0)]);
                table[0] = probabilities(&[(0, 0.2), (1, 0.2), (2, 0.2), (3, 0.2), (BLANK, 0.2)]);
                table[1] = probabilities(&[(BLANK, 0.95)]);
                table
            }],
        };
        let mut search = BeamSearch::new(2, 1);
        search.reset(&mut transducer)?;
        search.advance(&mut transducer, &[0.0])?;
        assert_eq!(search.best_tokens(), [0]);
        search.advance(&mut transducer, &[1.0])?;
        assert_eq!(
            search.best_tokens(),
            [1],
            "the second frame makes the first guess unlikely"
        );
        Ok(())
    }

    #[test]
    fn settles_only_whole_shared_words() -> Result<(), AsrError> {
        let mut transducer = ScriptedTransducer {
            frames: vec![
                after_emission(&[(0, 1.0)], 1.0),
                after_emission(&[(1, 1.0)], 1.0),
                after_emission(&[(2, 0.6), (3, 0.4)], 1.0),
            ],
        };
        let mut search = run(&mut transducer, 2)?;
        let starts_word = |token: u32| token != 1;
        let mut settled = Vec::new();
        search.settle(starts_word, &mut settled);
        assert_eq!(
            settled,
            [0, 1],
            "token 1 continues the word that token 0 starts"
        );
        assert_eq!(search.best_tokens(), [2]);

        search.settle_all(&mut settled);
        assert_eq!(settled, [0, 1, 2]);
        Ok(())
    }

    #[test]
    fn settling_does_not_change_the_answer() -> Result<(), AsrError> {
        let frames = (0..12)
            .map(|index| {
                let token = (index % 4) as u32;
                after_emission(&[(token, 0.5), ((token + 1) % 4, 0.3), (BLANK, 0.2)], 0.9)
            })
            .collect();
        let mut transducer = ScriptedTransducer { frames };

        let mut unsettled = run(&mut transducer, 4)?;
        let mut expected = Vec::new();
        unsettled.settle_all(&mut expected);

        let mut search = BeamSearch::new(4, 3);
        search.reset(&mut transducer)?;
        let mut settled = Vec::new();
        for index in 0..transducer.frames.len() {
            search.advance(&mut transducer, &[index as f32])?;
            search.settle(|_| true, &mut settled);
        }
        search.settle_all(&mut settled);
        assert_eq!(settled, expected);
        Ok(())
    }

    fn hypothesis(tokens: &[u32], score: f32) -> Hypothesis {
        Hypothesis {
            tokens: tokens.to_vec(),
            score,
            state: state_after(tokens.last().copied()),
        }
    }

    #[test]
    fn equal_tokens_merge_before_the_beam_is_cut() {
        let mut hypotheses = vec![
            hypothesis(&[0], -2.7),
            hypothesis(&[1, 2, 3], -2.8),
            hypothesis(&[1, 2], -2.9),
            hypothesis(&[1, 2], -2.9),
        ];
        keep_best(&mut hypotheses, 2);
        let kept: Vec<(&[u32], f32)> = hypotheses
            .iter()
            .map(|kept| (kept.tokens.as_slice(), kept.score))
            .collect();
        assert_eq!(kept.len(), 2);
        assert_eq!(kept[0].0, [1, 2], "two alignments of [1, 2] add up");
        assert!((kept[0].1 - log_add(-2.9, -2.9)).abs() < 1e-6);
        assert_eq!(kept[1].0, [0]);
    }

    #[test]
    fn top_tokens_skip_blank_and_keep_order() {
        let row = [-1.0, -0.1, -3.0, -0.5, -0.01];
        assert_eq!(top_tokens(&row, 4, 2), [(1, -0.1), (3, -0.5)]);
    }
}
