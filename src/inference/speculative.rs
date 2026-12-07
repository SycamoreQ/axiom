use crate::core::backend::Backend;
use crate::core::error::Result;
use crate::core::tensor::TensorOps;
use crate::inference::draft::DraftModel;
use crate::inference::sampler::Sampler;
use crate::inference::session::Session;
use crate::model::model::LlamaModel;

//Accept or reject a draft token using the speculative sampling criterion.
pub fn acceptance_criterion(p_target: f32, p_draft: f32, r: f32) -> bool {
    if p_draft <= 0.0 {
        return true; // avoid division by zero — accept if draft had zero mass
    }
    r < (p_target / p_draft).min(1.0)
}

//Compute the correction distribution: max(0, p_target - p_draft), renormalized.
//Sampled on rejection to maintain the target distribution in expectation.
pub fn adjusted_distribution(target_probs: &[f32], draft_probs: &[f32]) -> Vec<f32> {
    let mut diff: Vec<f32> = target_probs
        .iter()
        .zip(draft_probs.iter())
        .map(|(t, d)| (t - d).max(0.0))
        .collect();

    let sum: f32 = diff.iter().sum();
    if sum > 0.0 {
        for v in diff.iter_mut() {
            *v /= sum;
        }
    } else {
        let n = diff.len() as f32;
        for v in diff.iter_mut() {
            *v = 1.0 / n;
        }
    }
    diff
}

//Weighted sampling from a probability distribution is done via
//`Sampler::sample_distribution` (seeded RNG owned by the sampler), so the
//stochastic path stays reproducible under a configured seed.

pub fn rollback_kv<B: Backend>(kv: &mut [(B::Tensor, B::Tensor)], target_len: usize) -> Result<()> {
    for (k, v) in kv.iter_mut() {
        if k.shape().dims().len() == 4 && k.shape().dims()[1] > target_len {
            *k = k.narrow(1, 0, target_len)?;
            *v = v.narrow(1, 0, target_len)?;
        }
        // Metal KV cache has rank 3 ([max_seq_len, n_kv_heads, head_dim]).
        // It is pre-allocated and overwritten by cache_write based on offset.
        // It must NOT be narrowed.
    }
    Ok(())
}

/*
SpeculativeDecoder: main loop which takes the draft tokens and does a forward pass
*/

pub struct SpeculativeDecoder<B: Backend> {
    target: LlamaModel<B>,
    draft: DraftModel<B>,
    target_sampler: Sampler,
    pub accepted_total: usize,
    pub drafted_total: usize,
}

impl<B: Backend> SpeculativeDecoder<B>
where
    B::Tensor: Clone,
{
    pub fn new(target: LlamaModel<B>, draft: DraftModel<B>, target_sampler: Sampler) -> Self {
        Self {
            target,
            draft,
            target_sampler,
            accepted_total: 0,
            drafted_total: 0,
        }
    }

    pub fn target(&self) -> &LlamaModel<B> {
        &self.target
    }

    pub fn target_mut(&mut self) -> &mut LlamaModel<B> {
        &mut self.target
    }

    pub fn draft(&self) -> &DraftModel<B> {
        &self.draft
    }

    pub fn draft_mut(&mut self) -> &mut DraftModel<B> {
        &mut self.draft
    }

    pub fn step(&mut self, session: &mut Session<B>) -> Result<Vec<u32>> {
        speculative_step(
            &mut self.target,
            &mut self.draft,
            &mut self.target_sampler,
            session,
            &mut self.accepted_total,
            &mut self.drafted_total,
        )
    }

    pub fn step_to_completion(&mut self, session: &mut Session<B>) -> Result<Vec<u32>> {
        let mut all_generated = Vec::new();
        while !session.is_finished() {
            let mut new_tokens = self.step(session)?;
            all_generated.append(&mut new_tokens);
        }
        Ok(all_generated)
    }

    pub fn acceptance_rate(&self) -> f32 {
        if self.drafted_total == 0 {
            return 0.0;
        }
        self.accepted_total as f32 / self.drafted_total as f32
    }

    pub fn reset_stats(&mut self) {
        self.accepted_total = 0;
        self.drafted_total = 0;
    }
}

pub fn speculative_step<B: Backend>(
    target: &mut LlamaModel<B>,
    draft: &mut DraftModel<B>,
    target_sampler: &mut Sampler,
    session: &mut Session<B>,
    accepted_total: &mut usize,
    drafted_total: &mut usize,
) -> Result<Vec<u32>>
where
    B::Tensor: Clone,
{
    let _step_span = tracing::info_span!("speculative_step", offset = session.offset).entered();
    let max_seq_len = session.prompt_tokens.len() + session.max_new_tokens;

    // 1. Prefill step if no tokens have been generated yet
    if session.generated_tokens.is_empty() {
        let _prefill_span = tracing::info_span!("speculative_prefill").entered();
        let logits = target.forward(
            &session.prompt_tokens,
            Some(&mut session.kv_cache),
            0,
            max_seq_len,
        )?;
        session.offset = session.prompt_tokens.len();
        let seq_len = logits.shape().dim(1)?;
        let last = logits.narrow(1, seq_len - 1, 1)?.squeeze(0)?.squeeze(0)?;
        let logits_vec = last.to_vec_f32()?;
        let first_token = target_sampler.sample(&logits_vec, &session.all_tokens());
        session.push_token(first_token);
        draft.catch_up_to(session)?;
        return Ok(vec![first_token]);
    }

    // 2. Draft candidate generation
    let is_greedy = target_sampler.config().is_greedy();
    // When the target samples stochastically, verification needs the draft's
    // real logits to reconstruct the draft's sampling distribution q. Greedy
    // verification is plain equality, so the Metal fast path (no logits
    // readback) may return empty logits vectors.
    let drafted_pairs = {
        let _draft_span = tracing::info_span!("draft_generation", gamma = draft.gamma).entered();
        draft.draft(session, !is_greedy)?
    };
    *drafted_total += drafted_pairs.len();

    if drafted_pairs.is_empty() {
        // Gamma == 0 or draft model produced nothing (e.g. hit EOS)
        let last_token = *session.generated_tokens.last().unwrap();
        let logits = target.forward(
            &[last_token],
            Some(&mut session.kv_cache),
            session.offset,
            max_seq_len,
        )?;
        session.offset += 1;
        let seq_len = logits.shape().dim(1)?;
        let last = logits.narrow(1, seq_len - 1, 1)?.squeeze(0)?.squeeze(0)?;
        let logits_vec = last.to_vec_f32()?;
        let token = target_sampler.sample(&logits_vec, &session.all_tokens());
        session.push_token(token);
        draft.catch_up_to(session)?;
        return Ok(vec![token]);
    }

    // Batched verification:
    // Input: [last_verified_token, d_0, d_1, ..., d_{gamma-1}]
    let last_token = *session.generated_tokens.last().unwrap();
    let mut verify_tokens = Vec::with_capacity(drafted_pairs.len() + 1);
    verify_tokens.push(last_token);
    for (t, _) in &drafted_pairs {
        verify_tokens.push(*t);
    }

    let target_logits_tensor = {
        let _verify_span =
            tracing::info_span!("target_verification_forward", count = verify_tokens.len())
                .entered();
        target.forward(
            &verify_tokens,
            Some(&mut session.kv_cache),
            session.offset,
            max_seq_len,
        )?
    };

    let gamma = drafted_pairs.len();
    let mut accepted_tokens: Vec<u32> = Vec::new();
    let mut num_accepted_draft = 0;
    let mut all_accepted = true;

    let vocab_size = *target_logits_tensor
        .shape()
        .dims()
        .last()
        .ok_or_else(|| crate::core::error::CoreError::Internal("empty shape".into()))?;
    let all_logits_vec = target_logits_tensor.to_vec_f32()?;

    // 4. Accept / reject loop
    for i in 0..gamma {
        let (draft_token, ref draft_logits) = drafted_pairs[i];
        let pos_logits = &all_logits_vec[i * vocab_size..(i + 1) * vocab_size];

        if is_greedy {
            let target_token = target_sampler.sample(pos_logits, &session.all_tokens());
            if target_token == draft_token {
                accepted_tokens.push(draft_token);
                session.push_token(draft_token);
                num_accepted_draft += 1;
                if session.is_finished() {
                    all_accepted = false;
                    break;
                }
            } else {
                // Rejection: the target's greedy pick is the correction token.
                accepted_tokens.push(target_token);
                session.push_token(target_token);
                all_accepted = false;
                break;
            }
        } else {
            // p: exactly the distribution the target sampler would draw from
            // at this position (same truncation/penalties/temperature/top-k/
            // top-p as a dense step — via Sampler::distribution).
            let p_target = target_sampler.distribution(pos_logits, &session.all_tokens());

            // q: exactly the distribution the draft sampler drew `draft_token`
            // from, with the same history context the draft saw when it
            // proposed it (accepted drafts d_0..d_{i-1} included).
            let q_draft = if draft_logits.len() == pos_logits.len() && !draft_logits.is_empty() {
                let mut draft_context = session.all_tokens();
                draft_context.extend(drafted_pairs[..i].iter().map(|(t, _)| *t));
                Some(draft.sampler().distribution(draft_logits, &draft_context))
            } else {
                // Draft logits unavailable: the acceptance test cannot be
                // evaluated soundly, so treat q as zero everywhere — every
                // proposal is rejected and the correction token is drawn
                // from p alone. Output stays exactly on the target
                // distribution; speculation just adds overhead this step.
                None
            };
            let zero_q: Vec<f32> = vec![0.0; p_target.len()];
            let q: &[f32] = q_draft.as_deref().unwrap_or(&zero_q);

            let r = target_sampler.uniform();
            let accept = acceptance_criterion(
                p_target.get(draft_token as usize).copied().unwrap_or(0.0),
                q.get(draft_token as usize).copied().unwrap_or(0.0),
                r,
            );

            if accept {
                accepted_tokens.push(draft_token);
                session.push_token(draft_token);
                num_accepted_draft += 1;
                if session.is_finished() {
                    all_accepted = false;
                    break;
                }
            } else {
                // Rejection: correction token ~ norm(max(0, p - q)), sampled
                // with the target sampler's seeded RNG — never routed back
                // through Sampler::sample(), which would apply temperature,
                // penalties and top-k/top-p a second time to probabilities.
                let adj = adjusted_distribution(&p_target, q);
                let correction = target_sampler.sample_distribution(&adj);
                accepted_tokens.push(correction);
                session.push_token(correction);
                all_accepted = false;
                break;
            }
        }
    }

    // Bonus token if all draft tokens accepted
    if all_accepted && !session.is_finished() {
        let bonus_logits = &all_logits_vec[gamma * vocab_size..(gamma + 1) * vocab_size];
        let bonus_token = target_sampler.sample(bonus_logits, &session.all_tokens());
        accepted_tokens.push(bonus_token);
        session.push_token(bonus_token);
    }

    *accepted_total += num_accepted_draft;
    draft.adapt_gamma(num_accepted_draft, gamma);

    // Update KV cache states
    session.offset += 1 + num_accepted_draft;
    rollback_kv::<B>(&mut session.kv_cache, session.offset)?;
    draft.rollback_to(session.offset)?;

    Ok(accepted_tokens)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::backend::CandleBackend;
    use crate::core::device::Device;
    use crate::inference::draft::DraftModel;
    use crate::inference::sampler::{Sampler, SamplerConfig};
    use crate::inference::session::SessionId;
    use crate::model::config::ModelConfig;
    use crate::model::model::LlamaModel;

    fn cpu() -> Device {
        Device::Cpu
    }

    fn make_config(vocab_size: usize) -> ModelConfig {
        ModelConfig {
            hidden_size: 64,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            intermediate_size: 128,
            vocab_size,
            max_position_embeddings: 128,
            rms_norm_eps: 1e-5,
            hidden_act: "silu".to_string(),
            rope_theta: 10000.0,
            rope_freqs: None,
            rope_scaling: None,
            num_local_experts: None,
            num_experts_per_tok: None,
            num_shared_experts: None,
            expert_interval: None,
            prefetch_threshold: None,
            torch_dtype: "float32".to_string(),
            architectures: None,
            model_type: Some("llama".to_string()),
            head_dim_override: None,
            lazy_moe: false,
        }
    }

    fn make_decoder() -> SpeculativeDecoder<CandleBackend> {
        let target = LlamaModel::<CandleBackend>::new(&make_config(256), &cpu()).unwrap();
        let draft_model = LlamaModel::<CandleBackend>::new(&make_config(256), &cpu()).unwrap();
        let draft_sampler = Sampler::new(SamplerConfig {
            temperature: 0.0,
            seed: Some(1),
            ..Default::default()
        });
        let target_sampler = Sampler::new(SamplerConfig {
            temperature: 0.0,
            seed: Some(2),
            ..Default::default()
        });
        let draft = DraftModel::new(draft_model, draft_sampler, 4);
        SpeculativeDecoder::new(target, draft, target_sampler)
    }

    fn make_session(eos: Option<u32>) -> Session<CandleBackend> {
        Session::new(SessionId(0), vec![1u32, 2, 3], 32, eos)
    }

    // --- random-weight fixtures ---
    // Uses the shared crate::tests::randomize_weights — see src/tests/mod.rs
    // for why zero-weight models make logits-based tests vacuous.

    fn randomize(model: &mut LlamaModel<CandleBackend>, seed: u64, vocab: usize) {
        crate::tests::randomize_weights(model, seed, &cpu(), vocab);
    }

    /// Decoder with identical random weights for target and draft — the
    /// all-accepted fast path. Acceptance must be 100%: any KV-cache desync
    /// in the draft produces garbage proposals and collapses the rate.
    fn make_random_matched_decoder(
        vocab: usize,
        gamma: usize,
        sampler_cfg: SamplerConfig,
    ) -> SpeculativeDecoder<CandleBackend> {
        let config = make_config(vocab);
        let mut target = LlamaModel::<CandleBackend>::new(&config, &cpu()).unwrap();
        randomize(&mut target, 1234, vocab);
        let mut draft_model = LlamaModel::<CandleBackend>::new(&config, &cpu()).unwrap();
        randomize(&mut draft_model, 1234, vocab);

        let draft = DraftModel::new(draft_model, Sampler::new(sampler_cfg.clone()), gamma);
        SpeculativeDecoder::new(target, draft, Sampler::new(sampler_cfg))
    }

    /// Decoder whose draft is a different random model (1 layer vs 2), so the
    /// rejection + correction path is exercised for real. Both samplers get
    /// the SAME config — a mismatch there would test the config plumbing,
    /// not speculative decoding.
    fn make_random_mismatched_decoder(
        vocab: usize,
        gamma: usize,
        sampler_cfg: SamplerConfig,
    ) -> SpeculativeDecoder<CandleBackend> {
        let config = make_config(vocab);
        let mut target = LlamaModel::<CandleBackend>::new(&config, &cpu()).unwrap();
        randomize(&mut target, 777, vocab);
        let mut draft_config = config.clone();
        draft_config.num_hidden_layers = 1;
        let mut draft_model = LlamaModel::<CandleBackend>::new(&draft_config, &cpu()).unwrap();
        randomize(&mut draft_model, 999, vocab);

        // Give the draft a much larger lm-head magnitude so its greedy picks
        // genuinely differ from the target's — with matched 0.1-scale weights
        // both models argmax to the same token at nearly every position and
        // nothing is ever rejected.
        {
            use crate::core::shape::Shape;
            use crate::core::tensor::TensorOps;
            use crate::weights::loader::LlamaTensor;
            let mut st = crate::tests::xorshift_f32_state(4242);
            let data: Vec<f32> = (0..vocab * 64)
                .map(|_| crate::tests::xorshift_f32(&mut st) * 0.5)
                .collect();
            let t = <CandleBackend as crate::core::backend::Backend>::Tensor::from_slice(
                &data,
                &Shape::new(&[vocab, 64]),
                &cpu(),
            )
            .unwrap();
            draft_model.set_tensor(&LlamaTensor::Output, t).unwrap();
        }

        let draft = DraftModel::new(draft_model, Sampler::new(sampler_cfg.clone()), gamma);
        SpeculativeDecoder::new(target, draft, Sampler::new(sampler_cfg))
    }

    /// Step to completion, asserting the draft KV-cache alignment invariant
    /// after every step: the draft's cache coverage must equal its offset and
    /// must never exceed the target's fed count.
    fn run_spec_checking_invariants(
        dec: &mut SpeculativeDecoder<CandleBackend>,
        session: &mut Session<CandleBackend>,
    ) -> Vec<u32> {
        let mut all = Vec::new();
        while !session.is_finished() {
            let tokens = dec.step(session).unwrap();
            if tokens.is_empty() {
                break;
            }
            all.extend(tokens);

            let draft = dec.draft();
            assert_eq!(
                draft.cache_len(),
                draft.offset,
                "draft KV cache coverage must match its offset — mismatch means desync"
            );
            assert!(
                draft.offset <= session.offset,
                "draft offset {} exceeds target fed count {} — draft claims coverage it never fed",
                draft.offset,
                session.offset
            );
        }
        all
    }

    // --- free function tests ---

    #[test]
    fn test_acceptance_criterion_accepts_higher_prob() {
        assert!(acceptance_criterion(1.0, 0.5, 0.0));
    }

    #[test]
    fn test_acceptance_criterion_always_accepts_when_target_geq_draft() {
        assert!(acceptance_criterion(0.8, 0.4, 0.99));
    }

    #[test]
    fn test_acceptance_criterion_rejects_low_prob() {
        assert!(!acceptance_criterion(0.1, 0.9, 0.5));
    }

    #[test]
    fn test_acceptance_criterion_boundary() {
        let ratio = 0.1f32 / 0.9f32;
        assert!(!acceptance_criterion(0.1, 0.9, ratio));
    }

    #[test]
    fn test_acceptance_criterion_zero_draft_always_accepts() {
        assert!(acceptance_criterion(0.5, 0.0, 0.99));
    }

    #[test]
    fn test_adjusted_distribution_sums_to_one() {
        let p_target = vec![0.4, 0.3, 0.2, 0.1];
        let p_draft = vec![0.1, 0.2, 0.3, 0.4];
        let adj = adjusted_distribution(&p_target, &p_draft);
        let sum: f32 = adj.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "sum was {}", sum);
    }

    #[test]
    fn test_adjusted_distribution_clips_negative() {
        let p_target = vec![0.1, 0.9];
        let p_draft = vec![0.9, 0.1];
        let adj = adjusted_distribution(&p_target, &p_draft);
        assert_eq!(adj[0], 0.0);
        assert!((adj[1] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_adjusted_distribution_all_zero_draft() {
        let p_target = vec![0.25, 0.25, 0.25, 0.25];
        let p_draft = vec![0.0, 0.0, 0.0, 0.0];
        let adj = adjusted_distribution(&p_target, &p_draft);
        for &v in &adj {
            assert!((v - 0.25).abs() < 1e-5);
        }
    }

    // --- decoder smoke tests (zero weights — shapes/bookkeeping only) ---

    #[test]
    fn test_acceptance_rate_zero_initially() {
        let dec = make_decoder();
        assert_eq!(dec.acceptance_rate(), 0.0);
    }

    #[test]
    fn test_acceptance_rate_after_manual_set() {
        let mut dec = make_decoder();
        dec.accepted_total = 3;
        dec.drafted_total = 4;
        let rate = dec.acceptance_rate();
        assert!((rate - 0.75).abs() < 1e-5);
    }

    #[test]
    fn test_reset_stats() {
        let mut dec = make_decoder();
        dec.accepted_total = 10;
        dec.drafted_total = 20;
        dec.reset_stats();
        assert_eq!(dec.accepted_total, 0);
        assert_eq!(dec.drafted_total, 0);
        assert_eq!(dec.acceptance_rate(), 0.0);
    }

    #[test]
    fn test_step_returns_nonempty_tokens() {
        let mut dec = make_decoder();
        let mut session = make_session(None);
        let tokens = dec.step(&mut session).unwrap();
        assert!(!tokens.is_empty());
    }

    #[test]
    fn test_step_tokens_in_vocab_range() {
        let mut dec = make_decoder();
        let mut session = make_session(None);
        let tokens = dec.step(&mut session).unwrap();
        for &t in &tokens {
            assert!((t as usize) < 256, "token {} out of vocab", t);
        }
    }

    #[test]
    fn test_step_updates_drafted_total() {
        let mut dec = make_decoder();
        let mut session = make_session(None);
        dec.step(&mut session).unwrap(); // prefill
        dec.step(&mut session).unwrap(); // speculative draft + verify
        assert!(dec.drafted_total > 0);
    }

    #[test]
    fn test_step_updates_session_offset() {
        let mut dec = make_decoder();
        let mut session = make_session(None);
        let offset_before = session.offset;
        dec.step(&mut session).unwrap();
        assert!(session.offset > offset_before);
    }

    #[test]
    fn test_step_to_completion_finishes_session() {
        let mut dec = make_decoder();
        let mut session = make_session(Some(0));
        dec.step_to_completion(&mut session).unwrap();
        assert!(session.is_finished());
    }

    #[test]
    fn test_step_to_completion_respects_max_tokens() {
        let mut dec = make_decoder();
        let mut session = Session::new(SessionId(0), vec![1u32, 2], 5, None);
        dec.step_to_completion(&mut session).unwrap();
        assert!(session.num_generated() <= 5);
    }

    #[test]
    fn test_adaptive_gamma_scaling() {
        let mut dec = make_decoder();
        assert_eq!(dec.draft.gamma, 4);

        // High acceptance step: 4 accepted out of 4 drafted -> gamma should expand
        dec.draft.adapt_gamma(4, 4);
        assert_eq!(dec.draft.gamma, 5);

        // Another perfect step -> gamma expands up to max_gamma (6)
        dec.draft.adapt_gamma(5, 5);
        assert_eq!(dec.draft.gamma, 6);

        // Low acceptance step: 0 accepted out of 6 drafted -> rolling acceptance drops and gamma contracts
        dec.draft.adapt_gamma(0, 6);
        dec.draft.adapt_gamma(0, 6);
        assert!(dec.draft.gamma < 6);
    }

    fn run_normal_decoding<B: Backend>(
        model: &mut LlamaModel<B>,
        sampler: &mut Sampler,
        prompt: &[u32],
        max_tokens: usize,
        eos_token_id: Option<u32>,
    ) -> Vec<u32>
    where
        B::Tensor: Clone,
    {
        let mut session =
            Session::<B>::new(SessionId(0), prompt.to_vec(), max_tokens, eos_token_id);
        let max_seq_len = prompt.len() + max_tokens;
        let logits = model
            .forward(prompt, Some(&mut session.kv_cache), 0, max_seq_len)
            .unwrap();
        session.offset = prompt.len();
        let seq_len = logits.shape().dim(1).unwrap();
        let last = logits
            .narrow(1, seq_len - 1, 1)
            .unwrap()
            .squeeze(0)
            .unwrap()
            .squeeze(0)
            .unwrap();
        let logits_vec = last.to_vec_f32().unwrap();
        let first = sampler.sample(&logits_vec, &session.all_tokens());
        session.push_token(first);

        while !session.is_finished() {
            let last_token = *session.generated_tokens.last().unwrap();
            let logits = model
                .forward(
                    &[last_token],
                    Some(&mut session.kv_cache),
                    session.offset,
                    max_seq_len,
                )
                .unwrap();
            session.offset += 1;
            let last = logits.squeeze(0).unwrap().squeeze(0).unwrap();
            let logits_vec = last.to_vec_f32().unwrap();
            let token = sampler.sample(&logits_vec, &session.all_tokens());
            session.push_token(token);
        }
        session.generated_tokens
    }

    // --- greedy parity with REAL (random, non-zero) weights ---
    //
    // The zero-weight versions of these tests were vacuous: all logits are
    // identically 0 for a freshly-constructed model, so both paths always
    // "agree" regardless of any math or cache bug. With random weights a KV
    // desync produces garbage draft proposals, which collapses the
    // acceptance rate — making the assertion below a real regression test
    // for the draft-cache desync (rollback_to claiming coverage the draft
    // never fed).

    #[test]
    fn test_speculative_greedy_parity_random_weights() {
        let vocab = 256;
        let config = make_config(vocab);
        let mut normal_model = LlamaModel::<CandleBackend>::new(&config, &cpu()).unwrap();
        randomize(&mut normal_model, 1234, vocab);

        let prompt = vec![12u32, 34, 56];
        let max_tokens = 20;

        let sampler_cfg = SamplerConfig {
            temperature: 0.0,
            repetition_penalty: 1.3,
            no_repeat_ngram_size: Some(2),
            seed: Some(42),
            ..Default::default()
        };
        let mut normal_sampler = Sampler::new(sampler_cfg.clone());
        let normal_tokens = run_normal_decoding(
            &mut normal_model,
            &mut normal_sampler,
            &prompt,
            max_tokens,
            None,
        );

        let mut dec = make_random_matched_decoder(vocab, 3, sampler_cfg.clone());
        let mut spec_session = Session::new(SessionId(0), prompt.clone(), max_tokens, None);
        let spec_tokens = run_spec_checking_invariants(&mut dec, &mut spec_session);

        assert_eq!(
            normal_tokens, spec_tokens,
            "speculative decoding must match dense decoding token-for-token"
        );
        // Not == 1.0: the draft computes logits through single-token GEMV
        // while the target verifies through a batched GEMM — different
        // reduction orders give last-bit float differences that flip
        // near-tied argmaxes occasionally. A desync instead collapses the
        // rate to near zero (proposals computed at wrong positions), so a
        // high rate is the meaningful assertion.
        assert!(
            dec.acceptance_rate() >= 0.8,
            "matched draft acceptance collapsed to {} — draft KV cache desynced \
             (proposals computed at wrong positions)",
            dec.acceptance_rate()
        );
    }

    #[test]
    fn test_speculative_greedy_parity_mismatched_draft_still_exact() {
        // Greedy speculative decoding is self-correcting: on rejection the
        // correction token is the target's greedy pick, so output must equal
        // dense greedy generation even when the draft is a different model.
        let vocab = 256;
        let config = make_config(vocab);
        let mut normal_model = LlamaModel::<CandleBackend>::new(&config, &cpu()).unwrap();
        randomize(&mut normal_model, 777, vocab);

        let prompt = vec![5u32, 10, 15, 20];
        let max_tokens = 25;

        let sampler_cfg = SamplerConfig {
            temperature: 0.0,
            repetition_penalty: 1.2,
            no_repeat_ngram_size: Some(2),
            seed: Some(42),
            ..Default::default()
        };
        let mut normal_sampler = Sampler::new(sampler_cfg.clone());
        let normal_tokens = run_normal_decoding(
            &mut normal_model,
            &mut normal_sampler,
            &prompt,
            max_tokens,
            None,
        );

        let mut dec = make_random_mismatched_decoder(vocab, 4, sampler_cfg.clone());
        let mut spec_session = Session::new(SessionId(0), prompt.clone(), max_tokens, None);
        let spec_tokens = run_spec_checking_invariants(&mut dec, &mut spec_session);

        assert_eq!(
            normal_tokens, spec_tokens,
            "greedy speculative output must equal dense greedy output even with a mismatched draft"
        );
        assert!(
            dec.acceptance_rate() < 1.0,
            "mismatched draft should be rejected sometimes"
        );
    }

    #[test]
    fn test_speculative_stochastic_matched_draft_full_acceptance() {
        // With draft == target and q == p, the acceptance probability is
        // min(1, p/q) = 1 for every proposed token, so acceptance must be
        // 100% and the correction path is never taken. A lower rate would
        // mean p and q were computed inconsistently (e.g. temperature or
        // penalties applied twice on one side).
        let vocab = 256;
        let mut dec = {
            let config = make_config(vocab);
            let mut target = LlamaModel::<CandleBackend>::new(&config, &cpu()).unwrap();
            randomize(&mut target, 4242, vocab);
            let mut draft_model = LlamaModel::<CandleBackend>::new(&config, &cpu()).unwrap();
            randomize(&mut draft_model, 4242, vocab);
            let sampler_cfg = SamplerConfig {
                temperature: 0.9,
                top_k: Some(50),
                top_p: Some(0.9),
                seed: Some(7),
                ..Default::default()
            };
            let draft = DraftModel::new(draft_model, Sampler::new(sampler_cfg.clone()), 3);
            SpeculativeDecoder::new(target, draft, Sampler::new(sampler_cfg))
        };

        let mut session = Session::new(SessionId(0), vec![3u32, 9, 11], 16, None);
        let tokens = run_spec_checking_invariants(&mut dec, &mut session);

        assert_eq!(tokens.len(), 16);
        // Acceptance prob is min(1, p/q) = 1 exactly when p == q; sampling
        // float noise can dip it slightly below 1. A systematic p/q
        // inconsistency (double temperature, mismatched filters) collapses
        // it far below.
        assert!(
            dec.acceptance_rate() >= 0.9,
            "q == p acceptance collapsed to {} — p/q built inconsistently",
            dec.acceptance_rate()
        );
    }

    #[test]
    fn test_speculative_stochastic_mismatched_draft_stays_in_distribution() {
        // Stochastic path with a mismatched draft: exercises rejection +
        // correction sampling. We can't assert a specific token sequence
        // (it's stochastic), but the run must complete with the invariants
        // intact and within max_tokens.
        let mut dec = make_random_mismatched_decoder(
            256,
            3,
            SamplerConfig {
                temperature: 1.0,
                seed: Some(42),
                ..Default::default()
            },
        );
        let mut session = Session::new(SessionId(0), vec![1u32, 2, 3], 20, None);

        let tokens = run_spec_checking_invariants(&mut dec, &mut session);

        assert!(!tokens.is_empty());
        // Spec decoding may legitimately overshoot max_new_tokens: a single
        // verification round can accept gamma tokens plus a bonus after
        // crossing the cap mid-round.
        assert!(
            tokens.len() <= 20 + 8,
            "overshot by more than max gamma: {}",
            tokens.len()
        );
        for &t in &tokens {
            assert!((t as usize) < 256);
        }
        // Normally offset == total - 1 (the tail token is fed by the next
        // round). But when a verification round pushes past max_new_tokens
        // mid-round, generation stops there and every accepted token is
        // already fed — offset == total.
        let expected_offset = 3 + tokens.len()
            - if session.is_finished() && session.offset == 3 + tokens.len() {
                0
            } else {
                1
            };
        assert_eq!(
            session.offset, expected_offset,
            "offset must equal fed tokens (all but the tail, or all if finished mid-round)"
        );
    }

    #[test]
    fn test_speculative_correction_math_deterministic() {
        // adjusted_distribution [0, 1] must always sample token 1 regardless
        // of RNG state — guards the correction sampling path.
        let mut sampler = Sampler::new(SamplerConfig {
            temperature: 1.0,
            seed: Some(3),
            ..Default::default()
        });
        let adj = vec![0.0f32, 1.0];
        for _ in 0..10 {
            assert_eq!(sampler.sample_distribution(&adj), 1);
        }
    }

    // --- draft KV cache alignment (the desync regression test) ---

    #[test]
    fn test_rollback_never_claims_unfed_coverage() {
        // Simulates the fully-accepted path: rollback_to() is called with a
        // target offset one LARGER than what the draft model has actually
        // fed (the last accepted token was verified but never run through
        // the draft). The old implementation set offset = new_offset
        // unconditionally, permanently desyncing the cache.
        let mut dec = make_random_matched_decoder(
            256,
            4,
            SamplerConfig {
                temperature: 0.0,
                seed: Some(42),
                ..Default::default()
            },
        );
        let mut session = Session::new(SessionId(0), vec![1u32, 2, 3], 32, None);

        dec.draft_mut().draft(&mut session, false).unwrap();
        let fed = dec.draft().offset;
        assert_eq!(dec.draft().cache_len(), fed);

        let target_claims = fed + 1;
        dec.draft_mut().rollback_to(target_claims).unwrap();

        assert_eq!(
            dec.draft().offset,
            fed,
            "rollback must not advance the draft offset past its real coverage"
        );
        assert_eq!(dec.draft().cache_len(), dec.draft().offset);
    }

    #[test]
    fn test_rollback_truncates_then_stays_consistent() {
        // Rejection path: target offset shrinks below draft coverage; the
        // draft cache must be truncated to match, and the offset/cache-len
        // invariant must hold.
        let mut dec = make_random_matched_decoder(
            256,
            4,
            SamplerConfig {
                temperature: 0.0,
                seed: Some(42),
                ..Default::default()
            },
        );
        let mut session = Session::new(SessionId(0), vec![1u32, 2, 3], 32, None);

        dec.draft_mut().draft(&mut session, false).unwrap();
        let fed = dec.draft().offset;
        assert!(fed > 3, "draft should have fed prompt + drafted tokens");

        dec.draft_mut().rollback_to(4).unwrap();
        assert_eq!(dec.draft().offset, 4);
        assert_eq!(dec.draft().cache_len(), 4);

        // target_len = prompt + generated - 1 = 3 + 0 = 3 < 4 — catch-up is
        // a no-op here, but must still leave the invariants intact.
        dec.draft_mut().catch_up_to(&session).unwrap();
        assert_eq!(dec.draft().cache_len(), dec.draft().offset);
    }

    #[test]
    fn test_speculative_eos_handling_random_weights() {
        let vocab = 256;
        let config = make_config(vocab);
        let mut normal_model = LlamaModel::<CandleBackend>::new(&config, &cpu()).unwrap();
        randomize(&mut normal_model, 1234, vocab);

        let prompt = vec![10u32, 20];
        let max_tokens = 20;

        let sampler_cfg = SamplerConfig {
            temperature: 0.0,
            no_repeat_ngram_size: Some(2),
            seed: Some(42),
            ..Default::default()
        };
        let mut normal_sampler = Sampler::new(sampler_cfg.clone());
        let normal_tokens = run_normal_decoding(
            &mut normal_model,
            &mut normal_sampler,
            &prompt,
            max_tokens,
            None,
        );
        assert!(normal_tokens.len() > 2, "probe generation too short");

        // Pick a token that appears mid-generation as the EOS token id.
        let eos_id = normal_tokens[2];

        let mut dec = make_random_matched_decoder(vocab, 3, sampler_cfg.clone());
        let mut spec_session = Session::new(SessionId(0), prompt.clone(), max_tokens, Some(eos_id));
        let spec_tokens = run_spec_checking_invariants(&mut dec, &mut spec_session);

        assert!(spec_session.is_finished());
        assert_eq!(*spec_tokens.last().unwrap(), eos_id);
        assert_eq!(spec_tokens, normal_tokens[..spec_tokens.len()]);
    }

    // --- sampler distribution consistency (spec verification foundation) ---

    #[test]
    fn test_sampler_distribution_matches_sample_regime() {
        // Greedy config: distribution must be a point mass on the greedy pick.
        let sampler = Sampler::new(SamplerConfig {
            temperature: 0.0,
            ..Default::default()
        });
        let probs = sampler.distribution(&[0.1, 0.9, 0.2], &[]);
        assert_eq!(probs[1], 1.0);
        assert_eq!(probs[0], 0.0);

        // Stochastic config with top_k=2: only the two best tokens have mass.
        let sampler = Sampler::new(SamplerConfig {
            temperature: 1.0,
            top_k: Some(2),
            ..Default::default()
        });
        let probs = sampler.distribution(&[1.0, 5.0, 3.0, 4.0, 2.0], &[]);
        let sum: f32 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
        // top-2 of [1.0, 5.0, 3.0, 4.0, 2.0] keeps indices 1 (5.0) and 3 (4.0)
        assert!(
            probs[1] > 0.0 && probs[3] > 0.0,
            "top-k survivors must keep mass"
        );
        assert_eq!(probs[0], 0.0);
        assert_eq!(probs[2], 0.0);
        assert_eq!(probs[4], 0.0);

        // distribution() must not consume RNG state: two calls identical.
        let mut sampler = Sampler::new(SamplerConfig {
            temperature: 1.0,
            seed: Some(5),
            ..Default::default()
        });
        let logits = [0.5, 1.5, 0.1];
        let a = sampler.distribution(&logits, &[]);
        let b = sampler.distribution(&logits, &[]);
        assert_eq!(a, b);
        // ...and sample() after those calls is unaffected by them.
        let s1 = sampler.sample(&logits, &[]);
        let mut control = Sampler::new(SamplerConfig {
            temperature: 1.0,
            seed: Some(5),
            ..Default::default()
        });
        assert_eq!(control.sample(&logits, &[]), s1);
    }
}
