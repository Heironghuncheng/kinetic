use super::super::Sampling;
use super::*;

fn rows(n: usize, vocab: usize, seed: u64) -> Vec<Vec<f32>> {
    let mut rng = SplitMix64(seed);
    (0..n)
        .map(|_| (0..vocab).map(|_| 6.0 * rng.next_f32()).collect())
        .collect()
}

/// `rows` with every logit moved by up to `noise` either way.
fn apart(rows: &[Vec<f32>], noise: f32, seed: u64) -> Vec<Vec<f32>> {
    let mut rng = SplitMix64(seed);
    let mut shift = |x: &f32| x + noise * (2.0 * rng.next_f32() - 1.0);
    rows.iter()
        .map(|r| r.iter().map(&mut shift).collect())
        .collect()
}

fn sampled(seed: u64) -> Sampling {
    Sampling {
        temperature: 0.8,
        top_k: 20,
        top_p: 0.95,
        min_p: 0.05,
        repeat_penalty: 1.1,
        seed: Some(seed),
        ..Sampling::default()
    }
}

/// Tokens `params` picks from `rows`, each after the ones before.
fn picks(params: &Sampling, rows: &[Vec<f32>]) -> Vec<u32> {
    let mut s = Sampler::new(params.clone());
    let mut history = Vec::new();
    for row in rows {
        let t = s.sample(row, &history);
        history.push(t);
    }
    history
}

fn judge_all(params: &Sampling, rows: &[Vec<f32>], tokens: &[u32]) -> Vec<Judgement> {
    let mut s = Sampler::new(params.clone());
    (0..tokens.len())
        .map(|i| s.judge(&rows[i], &tokens[..i], tokens[i]))
        .collect()
}

fn worst(judged: &[Judgement]) -> f32 {
    judged.iter().map(|j| j.margin).fold(0.0, f32::max)
}

#[test]
fn the_same_logits_choose_every_token() {
    let rows = rows(200, 64, 1);
    let params = sampled(5);
    let tokens = picks(&params, &rows);
    let judged = judge_all(&params, &rows, &tokens);
    assert!(judged.iter().zip(&tokens).all(|(j, &t)| j.chosen == t));
    assert_eq!(worst(&judged), 0.0);
}

#[test]
fn greedy_margins_are_half_the_gap_to_the_top() {
    let params = Sampling {
        temperature: 0.0,
        ..Sampling::default()
    };
    let mut s = Sampler::new(params);
    let j = s.judge(&[1.0, 1.5, 0.0], &[], 0);
    assert_eq!(
        j,
        Judgement {
            chosen: 1,
            margin: 0.25
        }
    );
}

#[test]
fn logits_a_little_apart_judge_every_token_within_the_difference() {
    let rows = rows(400, 64, 2);
    let noise = 0.01;
    let elsewhere = apart(&rows, noise, 3);
    let settings = [
        sampled(9),
        Sampling {
            temperature: 0.0,
            ..sampled(9)
        },
        Sampling {
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            ..sampled(9)
        },
    ];
    for params in settings {
        let tokens = picks(&params, &elsewhere);
        let judged = judge_all(&params, &rows, &tokens);
        assert!(judged.iter().zip(&tokens).any(|(j, &t)| j.chosen != t));
        assert!(worst(&judged) <= noise, "{params:?}: {}", worst(&judged));
    }
}

#[test]
fn typical_sampling_judges_within_a_few_times_the_difference() {
    let rows = rows(300, 64, 6);
    let noise = 0.01;
    let elsewhere = apart(&rows, noise, 7);
    let params = Sampling {
        typical_p: 0.9,
        ..sampled(8)
    };
    let tokens = picks(&params, &elsewhere);
    let judged = judge_all(&params, &rows, &tokens);
    // its cut keeps the tokens nearest the entropy, not a prefix
    assert!(worst(&judged) <= 4.0 * noise, "{}", worst(&judged));
}

#[test]
fn xtc_and_mirostat_judge_the_same_logits_as_chosen() {
    let rows = rows(200, 64, 10);
    for params in [
        Sampling {
            xtc_probability: 0.5,
            ..sampled(12)
        },
        Sampling {
            mirostat: 2,
            ..sampled(12)
        },
    ] {
        let tokens = picks(&params, &rows);
        assert_eq!(worst(&judge_all(&params, &rows, &tokens)), 0.0);
    }
}

#[test]
fn a_token_far_outside_the_candidates_has_a_wide_margin() {
    let rows = rows(50, 64, 4);
    let params = sampled(11);
    let mut tokens = picks(&params, &rows);
    let low = |r: &[f32]| (0..r.len()).min_by(|&a, &b| r[a].total_cmp(&r[b])).unwrap();
    tokens[20] = low(&rows[20]) as u32;
    let judged = judge_all(&params, &rows, &tokens);
    assert_eq!(worst(&judged[..20]), 0.0);
    assert!(judged[20].margin > 1.0, "{:?}", judged[20]);
}

#[test]
fn a_token_the_grammar_rules_out_has_no_margin() {
    let mut s = Sampler::new(sampled(1));
    let j = s.judge(&[1.0, 0.5, f32::NEG_INFINITY], &[], 2);
    assert_eq!(j.margin, f32::INFINITY);
}
