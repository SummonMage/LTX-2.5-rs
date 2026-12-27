//! Text-only Gemma 4 Unified encoder. The checkpoint contains the tokenizer,
//! transformer configuration and weights; no external model files are needed.

use crate::Weights;
use anyhow::{Context, Result, ensure};
use candle_core::{DType, Tensor};
#[cfg(test)]
use candle_core::Device;
use mage_inference::candle09;
use candle_nn::{ops, rotary_emb};
use serde_json::Value;
use tokenizers::Tokenizer;

const MAX_TOKENS: usize = 1024;
const FULL: &str = "full_attention";
const SLIDING: &str = "sliding_attention";

fn tokenize(w: &Weights, prompt: &str, cfg: &Value) -> Result<Vec<u32>> {
    let mut tokenizer = Tokenizer::from_bytes(w.bytes("tokenizer_json")?)
        .map_err(anyhow::Error::from_boxed)
        .context("invalid embedded Gemma tokenizer")?;
    tokenizer.with_padding(None);
    tokenizer
        .with_truncation(None)
        .map_err(anyhow::Error::from_boxed)?;
    let encoding = tokenizer
        .encode(prompt.trim(), true)
        .map_err(anyhow::Error::from_boxed)?;
    let mut ids = encoding.get_ids().to_vec();
    // Some tokenizer exports have no post-processor. LTX always prepends
    // BOS in that case, even for the empty (negative) prompt.
    let bos = u32::try_from(cfg["bos_token_id"].as_u64().unwrap_or(2))?;
    if ids.first() != Some(&bos) || encoding.get_special_tokens_mask().first() != Some(&1) {
        ids.insert(0, bos);
    }
    ids.truncate(MAX_TOKENS);
    Ok(ids)
}

fn embeddings(w: &Weights, root: &str, ids: &[u32]) -> Result<Tensor> {
    // Gather the requested rows before converting to F32: the entire vocabulary
    // would otherwise cost several extra GiB per prompt.
    let table = w.tensors.tensor(&format!("{root}.embed_tokens.weight"))?;
    let &[vocab, width] = table.shape() else {
        anyhow::bail!("invalid Gemma embedding shape {:?}", table.shape());
    };
    let dtype = DType::try_from(table.dtype())?;
    ensure!(
        matches!(dtype, DType::BF16 | DType::F16 | DType::F32),
        "unsupported Gemma embedding dtype {dtype:?}"
    );
    let stride = width * dtype.size_in_bytes();
    let mut rows = Vec::with_capacity(ids.len() * stride);
    for &id in ids {
        ensure!((id as usize) < vocab, "Gemma token {id} outside vocabulary");
        let start = id as usize * stride;
        rows.extend_from_slice(&table.data()[start..start + stride]);
    }
    let x = Tensor::from_raw_buffer(&rows, dtype, &[ids.len(), width], &candle09::device()?)?;
    Ok((x.to_dtype(DType::F32)? * (width as f64).sqrt())?)
}

fn norm(w: &Weights, x: &Tensor, prefix: &str, eps: f32) -> Result<Tensor> {
    let scale = w.get(&format!("{prefix}.weight"))?;
    Ok(ops::rms_norm(x, &scale, eps)?)
}

struct Attention {
    mask: Tensor,
    cos: Tensor,
    sin: Tensor,
    tied_kv: bool,
    // Later shared layers read the last producer of the same attention type.
    kv: Option<(Tensor, Tensor)>,
}

impl Attention {
    fn new(cfg: &Value, kind: &str, n: usize, dim: usize) -> Result<Self> {
        ensure!(
            dim > 0 && dim % 2 == 0,
            "invalid Gemma head dimension {dim}"
        );
        let window = if kind == SLIDING {
            cfg["sliding_window"].as_u64().unwrap_or(1024) as usize
        } else {
            n
        };
        ensure!(window > 0, "empty Gemma attention window");
        let mut mask = vec![f32::NEG_INFINITY; n * n];
        for (i, row) in mask.chunks_exact_mut(n).enumerate() {
            row[(i + 1).saturating_sub(window)..=i].fill(0.);
        }

        let rope = &cfg["rope_parameters"][kind];
        let (default_kind, theta) = if kind == SLIDING {
            ("default", 10_000.)
        } else {
            ("proportional", 1_000_000.)
        };
        let theta = rope["rope_theta"].as_f64().unwrap_or(theta);
        let (fraction, factor) = match rope["rope_type"].as_str().unwrap_or(default_kind) {
            "default" => (1., 1.),
            "proportional" => (
                rope["partial_rotary_factor"].as_f64().unwrap_or(0.25),
                rope["factor"].as_f64().unwrap_or(1.),
            ),
            other => anyhow::bail!("unsupported Gemma RoPE: {other}"),
        };
        ensure!(
            (0.0..=1.0).contains(&fraction) && theta > 0. && factor > 0.,
            "invalid Gemma RoPE parameters"
        );
        // Proportional RoPE keeps the *full* head dimension in the exponent
        // and zeroes the omitted frequencies, leaving their pairs untouched.
        let pairs = dim / 2;
        let mut inv = vec![0f32; pairs];
        for (i, f) in inv
            .iter_mut()
            .take((pairs as f64 * fraction) as usize)
            .enumerate()
        {
            *f = (theta.powf(-(i as f64) / pairs as f64) / factor) as f32;
        }
        let pos = Tensor::arange(0f32, n as f32, &candle09::device()?)?.reshape((n, 1))?;
        let angles = pos.broadcast_mul(&Tensor::from_vec(inv, pairs, pos.device())?)?;
        Ok(Self {
            mask: Tensor::from_vec(mask, (n, n), pos.device())?,
            cos: angles.cos()?,
            sin: angles.sin()?,
            tied_kv: kind == FULL && cfg["attention_k_eq_v"] == true,
            kv: None,
        })
    }

    fn rotate(&self, x: &Tensor) -> Result<Tensor> {
        // [tokens, heads, dim] -> [heads, tokens, dim]
        let x = x.transpose(0, 1)?.contiguous()?.unsqueeze(0)?;
        Ok(rotary_emb::rope(&x, &self.cos, &self.sin)?.squeeze(0)?)
    }

    fn forward(
        &mut self,
        w: &Weights,
        x: &Tensor,
        p: &str,
        shared: bool,
        eps: f32,
    ) -> Result<Tensor> {
        let n = x.dim(0)?;
        let dim = self.cos.dim(1)? * 2;
        let project = |name: &str| -> Result<Tensor> {
            let y = w.linear(x, &format!("{p}.{name}_proj"))?;
            Ok(y.reshape((n, (), dim))?)
        };
        let q = self.rotate(&norm(w, &project("q")?, &format!("{p}.q_norm"), eps)?)?;
        if !shared {
            let raw_k = project("k")?;
            // In tied global attention V comes from K *before* its learned
            // normalization and RoPE. V's own RMSNorm has no learned scale.
            let raw_v = if self.tied_kv {
                raw_k.clone()
            } else {
                project("v")?
            };
            let k = self.rotate(&norm(w, &raw_k, &format!("{p}.k_norm"), eps)?)?;
            let ones = Tensor::ones(dim, DType::F32, raw_v.device())?;
            let v = ops::rms_norm(&raw_v, &ones, eps)?
                .transpose(0, 1)?
                .contiguous()?;
            ensure!(k.dims() == v.dims(), "Gemma K/V shape mismatch");
            self.kv = Some((k, v));
        }
        let (k, v) = self
            .kv
            .as_ref()
            .context("missing Gemma shared K/V producer")?;
        let heads = q.dim(0)?;
        let groups = k.dim(0)?;
        ensure!(
            groups > 0 && heads % groups == 0,
            "invalid Gemma GQA head counts"
        );
        // Share K/V without duplicating them. Gemma 4 uses unit scale.
        let grouped = q.reshape((groups, heads / groups, n, dim))?;
        let mut outputs = Vec::new();
        for i in 0..heads / groups {
            let query = grouped.narrow(1, i, 1)?.squeeze(1)?;
            outputs.push(candle09::attention(&query, k, v, 1., Some(&self.mask), false)?);
        }
        let out = Tensor::stack(&outputs, 1)?;
        let out = out
            .reshape((heads, n, dim))?
            .transpose(0, 1)?
            .reshape((n, ()))?;
        w.linear(&out, &format!("{p}.o_proj"))
    }
}

/// Return the embedding, intermediate block outputs and final normalized
/// hidden state in HF order. Every tensor is unpadded `[tokens, hidden]`.
pub fn encode(w: &Weights, prompt: &str) -> Result<Vec<Tensor>> {
    let config = w.meta("gemma_config")?;
    let cfg = config.get("text_config").unwrap_or(&config);
    let model = cfg["model_type"]
        .as_str()
        .or_else(|| config["model_type"].as_str());
    ensure!(
        matches!(
            model,
            Some("gemma4_unified_text" | "gemma4_unified" | "gemma4_text" | "gemma4")
        ),
        "unsupported Gemma model type {model:?}"
    );
    ensure!(
        cfg["hidden_activation"]
            .as_str()
            .unwrap_or("gelu_pytorch_tanh")
            == "gelu_pytorch_tanh"
            && cfg["enable_moe_block"] != true
            && cfg["hidden_size_per_layer_input"].as_u64().unwrap_or(0) == 0
            && cfg["use_bidirectional_attention"] != "all",
        "expected dense causal Gemma 4 text configuration without per-layer inputs"
    );
    let root = ["model.language_model", "model"]
        .into_iter()
        .find(|p| w.has(&format!("{p}.embed_tokens.weight")))
        .context("missing Gemma text embeddings")?;
    let layers = cfg["num_hidden_layers"]
        .as_u64()
        .context("missing Gemma layer count")? as usize;
    let shared = cfg["num_kv_shared_layers"].as_u64().unwrap_or(0) as usize;
    ensure!(layers > shared, "invalid Gemma shared layer count");
    let eps = cfg["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32;
    let ids = tokenize(w, prompt, cfg)?;
    let mut x = embeddings(w, root, &ids)?;
    let mut states = Vec::new();
    let mut sliding = None;
    let mut full = None;
    for i in 0..layers {
        states.push(x.clone());
        let p = format!("{root}.layers.{i}");
        let a = format!("{p}.self_attn");
        let kind = if i + 1 == layers {
            FULL
        } else if cfg["layer_types"].is_null() {
            if i % 6 == 5 { FULL } else { SLIDING }
        } else {
            cfg["layer_types"][i]
                .as_str()
                .context("invalid Gemma layer_types")?
        };
        let slot = match kind {
            SLIDING => &mut sliding,
            FULL => &mut full,
            _ => anyhow::bail!("unsupported Gemma layer type {kind}"),
        };
        if slot.is_none() {
            // Global and local head sizes differ, and may be represented as
            // per-layer overrides in the serialized configuration.
            let dim = w.get(&format!("{a}.q_norm.weight"))?.dims1()?;
            *slot = Some(Attention::new(cfg, kind, ids.len(), dim)?);
        }
        let attn = slot.as_mut().context("missing Gemma attention")?;
        let y = norm(w, &x, &format!("{p}.input_layernorm"), eps)?;
        let y = attn
            .forward(w, &y, &a, i >= layers - shared, eps)
            .with_context(|| format!("Gemma layer {i} attention"))?;
        x = (&x + norm(w, &y, &format!("{p}.post_attention_layernorm"), eps)?)?;

        let y = norm(w, &x, &format!("{p}.pre_feedforward_layernorm"), eps)?;
        let gate = w.linear(&y, &format!("{p}.mlp.gate_proj"))?.gelu()?;
        let up = w.linear(&y, &format!("{p}.mlp.up_proj"))?;
        let y = w.linear(&(gate * up)?, &format!("{p}.mlp.down_proj"))?;
        x = (&x + norm(w, &y, &format!("{p}.post_feedforward_layernorm"), eps)?)?;
        let scalar = format!("{p}.layer_scalar");
        if w.has(&scalar) {
            x = x.broadcast_mul(&w.get(&scalar)?)?;
        }
    }
    states.push(norm(w, &x, &format!("{root}.norm"), eps)?);
    Ok(states)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn sliding_mask_and_partial_rope() -> Result<()> {
        let local = Attention::new(&json!({"sliding_window": 2}), SLIDING, 4, 8)?;
        let mask = local.mask.to_vec2::<f32>()?;
        assert_eq!(mask[2], [f32::NEG_INFINITY, 0., 0., f32::NEG_INFINITY]);
        let full = Attention::new(&json!({}), FULL, 4, 8)?;
        let x = Tensor::ones((4, 1, 8), DType::F32, &Device::Cpu)?;
        let y = full.rotate(&x)?.to_vec3::<f32>()?;
        assert!((y[0][1][0] - (1f32.cos() - 1f32.sin())).abs() < 1e-6);
        assert!((y[0][1][4] - (1f32.cos() + 1f32.sin())).abs() < 1e-6);
        assert_eq!(y[0][1][1..4], [1.; 3]);
        Ok(())
    }

    #[test]
    fn unpadded_hidden_states_with_tied_and_shared_kv() -> Result<()> {
        // Two query heads, one KV head. Zero queries give uniform causal
        // attention, so the first residual can be checked by hand.
        let cfg = json!({
            "model_type": "gemma4_unified", "text_config": {
                "num_hidden_layers": 2, "num_kv_shared_layers": 1,
                "layer_types": [FULL, FULL], "attention_k_eq_v": true
            }
        });
        let tokenizer = json!({
            "version": "1.0", "model": {
                "type": "WordLevel", "unk_token": "<unk>",
                "vocab": {"<unk>": 0, "word": 1, "<bos>": 2}
            }
        });
        let d = &Device::Cpu;
        let table = Tensor::new(&[[0f32; 4], [0., 1., 0., 1.], [1., 0., 1., 0.]], d)?;
        let ones = Tensor::ones(4, DType::F32, d)?;
        let eye = Tensor::eye(4, DType::F32, d)?;
        let zeros = Tensor::zeros_like(&eye)?;
        let mut data = vec![
            (
                "tokenizer_json".to_owned(),
                Tensor::new(tokenizer.to_string().as_bytes(), d)?,
            ),
            (
                "model.embed_tokens.weight".into(),
                table.to_dtype(DType::BF16)?,
            ),
            ("model.norm.weight".into(), ones.clone()),
        ];
        for i in 0..2 {
            let mut add =
                |name, value| data.push((format!("model.layers.{i}.{name}.weight"), value));
            for name in [
                "input_layernorm",
                "post_attention_layernorm",
                "pre_feedforward_layernorm",
                "post_feedforward_layernorm",
            ] {
                add(name, ones.clone());
            }
            for name in [
                "mlp.gate_proj",
                "mlp.up_proj",
                "mlp.down_proj",
                "self_attn.q_proj",
            ] {
                add(name, zeros.clone());
            }
            add("self_attn.q_norm", ones.narrow(0, 0, 2)?);
            add("self_attn.o_proj", eye.clone());
            if i == 0 {
                add("self_attn.k_norm", ones.narrow(0, 0, 2)?);
                add("self_attn.k_proj", eye.narrow(0, 0, 2)?);
            }
        }
        let meta = [("gemma_config".to_owned(), cfg.to_string())].into();
        let bytes = safetensors::serialize(data, Some(meta))?;
        let weights = Weights::new(&bytes)?;
        let states = encode(&weights, " word ")?;
        assert_eq!(states.len(), 3);
        assert!(states.iter().all(|x| x.dims() == [2, 4]));
        let embedding = states[0].to_vec2::<f32>()?;
        assert_eq!(embedding[0], [2., 0., 2., 0.]);
        assert_eq!(embedding[1], [0., 2., 0., 2.]);
        let first = states[1].to_vec2::<f32>()?;
        assert_eq!(first[0][1], 0.);
        assert!((first[1][0] - 1.).abs() < 1e-5);
        assert!((first[1][3] - 3.).abs() < 1e-5);
        let last = states[2].to_vec2::<f32>()?;
        assert!((last[1][0] - 2. / 10f32.sqrt()).abs() < 1e-5);
        assert_eq!(encode(&weights, "")?[0].dims(), [1, 4]);
        Ok(())
    }
}
