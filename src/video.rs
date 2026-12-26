//! LTX 2.5 distilled, video branch. Batch one, `[tokens, channels]` internally.
use crate::Weights;
use anyhow::{Context, Result, ensure};
use candle_core::{Device, Tensor, D};
use mage_inference::noise::Noise;
use serde_json::Value;

const SIGMAS: [f64; 9] = [1., 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.];

fn rms(x: &Tensor, eps: f64) -> Result<Tensor> {
    Ok(x.broadcast_div(&(x.sqr()?.mean_keepdim(D::Minus1)? + eps)?.sqrt()?)?)
}

fn ff(w: &Weights, prefix: &str, x: &Tensor) -> Result<Tensor> {
    let h = w.linear(x, &format!("{prefix}.ff.net.0.proj"))?.gelu()?;
    w.linear(&h, &format!("{prefix}.ff.net.2"))
}

struct Rope {
    sin: Tensor,
    cos: Tensor,
}

impl Rope {
    // Frequencies interleave axes *before* splitting the model dimension into heads.
    fn new<const A: usize>(coords: &[[f64; A]], max: [f64; A], theta: f64, dim: usize, heads: usize) -> Result<Self> {
        let bands = dim / (2 * A);
        ensure!(heads > 0 && dim.is_multiple_of(2 * heads) && bands > 1 && max.iter().all(|m| *m > 0.), "invalid split RoPE dimensions");
        let mut angles = Vec::with_capacity(coords.len() * dim / 2);
        for p in coords {
            angles.extend(std::iter::repeat_n(0f32, dim / 2 - bands * A));
            for band in 0..bands {
                let freq = std::f64::consts::PI * theta.powf(band as f64 / (bands - 1) as f64);
                for axis in 0..A {
                    angles.push((freq * (2. * p[axis] / max[axis] - 1.)) as f32);
                }
            }
        }
        let phase = Tensor::from_vec(angles, (coords.len(), heads, dim / heads / 2), &Device::Cpu)?;
        Ok(Self { sin: phase.sin()?, cos: phase.cos()? })
    }

    fn apply(&self, q: &Tensor) -> Result<Tensor> {
        let halves = q.chunk(2, 2)?;
        let re = ((&halves[0] * &self.cos)? - (&halves[1] * &self.sin)?)?;
        let im = ((&halves[0] * &self.sin)? + (&halves[1] * &self.cos)?)?;
        Ok(Tensor::cat(&[re, im], 2)?)
    }
}

fn attention(w: &Weights, prefix: &str, x: &Tensor, context: &Tensor, heads: usize, rope: Option<&Rope>, eps: f64) -> Result<Tensor> {
    let linear = |input: &Tensor, name: &str| w.linear(input, &format!("{prefix}.{name}"));
    let qk = |input: &Tensor, which: &str| -> Result<Tensor> {
        let t = linear(input, &format!("to_{which}"))?;
        let t = rms(&t, eps)?.broadcast_mul(&w.get(&format!("{prefix}.{which}_norm.weight"))?)?;
        let t = t.reshape((t.dim(0)?, heads, ()))?;
        let t = if let Some(r) = rope { r.apply(&t)? } else { t };
        Ok(t.transpose(0, 1)?.contiguous()?)
    };
    ensure!(heads > 0, "attention has zero heads");
    let q = qk(x, "q")?;
    let k = qk(context, "k")?.t()?.contiguous()?;
    let v = linear(context, "to_v")?.reshape((context.dim(0)?, heads, ()))?.transpose(0, 1)?.contiguous()?;
    let (_, tokens, width) = q.dims3()?;
    // Bound peak SDPA memory without changing the key/value softmax domain.
    let mut rows = Vec::new();
    for start in (0..tokens).step_by(128) {
        let slice = q.narrow(1, start, (tokens - start).min(128))?.contiguous()?;
        let scores = (slice.matmul(&k)? / (width as f64).sqrt())?;
        let probs = candle_nn::ops::softmax_last_dim(&scores)?;
        rows.push(probs.matmul(&v)?);
    }
    let mut out = Tensor::cat(&rows, 1)?.transpose(0, 1)?.contiguous()?;
    if w.has(&format!("{prefix}.to_gate_logits.weight")) {
        let gates = (candle_nn::ops::sigmoid(&linear(x, "to_gate_logits")?)? * 2.)?;
        out = out.broadcast_mul(&gates.unsqueeze(2)?)?;
    }
    linear(&out.flatten_from(1)?, "to_out.0")
}

fn int(cfg: &Value, key: &str, default: usize) -> usize {
    cfg[key].as_u64().map_or(default, |v| v as usize)
}

fn dit_prefix(w: &Weights) -> Result<&'static str> {
    ["", "model.diffusion_model."].into_iter()
        .find(|p| w.has(&format!("{p}patchify_proj.weight")))
        .context("missing video patchify projection")
}

/// Input is Gemma's list of unpadded [text length, hidden dim] hidden states.
pub fn connect(text: &Weights, model: &Weights, cfg: &Value, states: Vec<Tensor>) -> Result<Tensor> {
    let (tokens, hidden) = states.first().context("Gemma returned no hidden states")?.dims2()?;
    ensure!((1..=1024).contains(&tokens), "invalid text token count");
    let states = states.into_iter().map(|s| rms(&s, 1e-6)).collect::<Result<Vec<_>>>()?;
    let features = Tensor::stack(&states, 2)?.flatten_from(1)?;
    drop(states);
    let proj = ["text_embedding_projection.video_aggregate_embed", "video_aggregate_embed"]
        .into_iter().find(|p| text.has(&format!("{p}.weight"))).context("missing video feature projection")?;
    let dim = text.tensors.tensor(&format!("{proj}.weight"))?.shape()[0];
    let mut x = text.linear(&(features * (dim as f64 / hidden as f64).sqrt())?, proj)?;
    let (w, root) = [model, text].into_iter().find_map(|w| {
        ["video_embeddings_connector", "model.diffusion_model.video_embeddings_connector", "video_connector"]
            .into_iter().find(|r| w.has(&format!("{r}.learnable_registers"))).map(|r| (w, r))
    }).context("missing video connector registers")?;
    let regs = w.get(&format!("{root}.learnable_registers"))?;
    let count = regs.dim(0)?;
    ensure!(count > 0 && 1024 % count == 0, "invalid register count");
    if tokens < 1024 {
        let pad = regs.repeat((1024 / count, 1))?.narrow(0, tokens, 1024 - tokens)?;
        x = Tensor::cat(&[x, pad], 0)?;
    }
    let heads = int(cfg, "connector_num_attention_heads", 30);
    let max_pos = cfg["connector_positional_embedding_max_pos"][0].as_f64().unwrap_or(1.);
    let pos: Vec<_> = (0..1024).map(|i| [i as f64]).collect();
    let rope = Rope::new(&pos, [max_pos], 10000., dim, heads)?;
    let blocks = int(cfg, "connector_num_layers", 2);
    ensure!(blocks > 0, "empty connector");
    for i in 0..blocks {
        let p = format!("{root}.transformer_1d_blocks.{i}");
        let z = rms(&x, 1e-6)?;
        x = (x + attention(w, &format!("{p}.attn1"), &z, &z, heads, Some(&rope), 1e-6)?)?;
        x = (&x + ff(w, &p, &rms(&x, 1e-6)?)?)?;
    }
    rms(&x, 1e-6)
}

fn timestep(w: &Weights, p: &str, t: f64) -> Result<(Tensor, Tensor)> {
    let phase = (0..128).map(|i| t * 10000_f64.powf(-(i as f64) / 128.));
    let v: Vec<_> = phase.clone().map(|z| z.cos() as f32).chain(phase.map(|z| z.sin() as f32)).collect();
    let t = Tensor::from_vec(v, (1, 256), &Device::Cpu)?;
    let t = w.linear(&t, &format!("{p}.emb.timestep_embedder.linear_1"))?.silu()?;
    let t = w.linear(&t, &format!("{p}.emb.timestep_embedder.linear_2"))?;
    let a = w.linear(&t.silu()?, &format!("{p}.linear"))?;
    Ok((t, a))
}

fn affine(x: &Tensor, params: &Tensor, index: usize) -> Result<Tensor> {
    Ok(x.broadcast_mul(&(params.get(index+1)? + 1.)?)?.broadcast_add(&params.get(index)?)?)
}

struct Denoiser<'a> {
    w: &'a Weights<'a>,
    cfg: &'a Value,
    context: &'a Tensor,
    heads: usize,
    rope: Rope,
}

impl Denoiser<'_> {
    fn velocity(&self, x: &Tensor, sigma: f64) -> Result<Tensor> {
        let w = self.w;
        let root = dit_prefix(w)?;
        let mut x = w.linear(x, &format!("{root}patchify_proj"))?;
        let eps = self.cfg["norm_eps"].as_f64().unwrap_or(1e-6);
        let time = sigma * self.cfg["timestep_scale_multiplier"].as_f64().unwrap_or(1000.);
        let (embedded, modulation) = timestep(w, &format!("{root}adaln_single"), time)?;
        let prompt = if w.has(&format!("{root}prompt_adaln_single.linear.weight")) {
            Some(timestep(w, &format!("{root}prompt_adaln_single"), time)?.1)
        } else { None };
        let layers = int(self.cfg, "num_layers", 48);
        ensure!(layers > 0, "empty transformer");
        for i in 0..layers {
            let p = format!("{root}transformer_blocks.{i}");
            let table = w.get(&format!("{p}.scale_shift_table"))?;
            let a = (&table + modulation.reshape(table.shape())?)?;
            let q = affine(&rms(&x, eps)?, &a, 0)?;
            let attn = attention(w, &format!("{p}.attn1"), &q, &q, self.heads, Some(&self.rope), eps)?;
            x = (x + attn.broadcast_mul(&a.get(2)?)?)?;
            let mut q = rms(&x, eps)?;
            let mut kv = self.context.clone();
            let cross_ada = a.dim(0)? == 9;
            if cross_ada {
                q = affine(&q, &a, 6)?;
                let mut table = w.get(&format!("{p}.prompt_scale_shift_table"))?;
                if let Some(m) = &prompt {
                    table = (&table + m.reshape(table.shape())?)?;
                }
                kv = affine(&kv, &table, 0)?;
            }
            let mut cross = attention(w, &format!("{p}.attn2"), &q, &kv, self.heads, None, eps)?;
            if cross_ada { cross = cross.broadcast_mul(&a.get(8)?)?; }
            x = (x + cross)?;
            let z = affine(&rms(&x, eps)?, &a, 3)?;
            x = (x + ff(w, &p, &z)?.broadcast_mul(&a.get(5)?)?)?;
        }
        let a = w.get(&format!("{root}scale_shift_table"))?.broadcast_add(&embedded)?;
        let centered = x.broadcast_sub(&x.mean_keepdim(1)?)?;
        w.linear(&affine(&rms(&centered, 1e-6)?, &a, 0)?, &format!("{root}proj_out"))
    }
}

fn ancestral(x: &Tensor, v: &Tensor, sigma: f64, next: f64, rng: &mut Noise) -> Result<Tensor> {
    if next == 0. { return Ok((x - (v * sigma)?)?); }
    let down = next * next / sigma;
    let ratio = (1. - next) / (1. - down);
    let scale = (next.powi(2) - (down * ratio).powi(2)).max(0.).sqrt();
    let noise = Tensor::from_vec(rng.latent(x.elem_count()), x.shape(), x.device())?;
    Ok((((x + (v * (down - sigma))?)? * ratio)? + (noise * scale)?)?)
}

#[derive(Clone, Copy)]
pub struct Grid {
    pub frames: usize,
    pub width: usize,
    pub height: usize,
    pub fps: u32,
}

impl Grid {
    pub fn latent_shape(self) -> Result<(usize, usize, usize)> {
        ensure!(self.fps > 0 && self.frames > 0 && self.frames % 8 == 1, "frames must be 8n+1 and fps positive");
        ensure!(self.height > 0 && self.width > 0 && self.height.is_multiple_of(32) && self.width.is_multiple_of(32), "width and height must be positive multiples of 32");
        let (t,h,w) = (self.frames / 8 + 1, self.height / 32, self.width / 32);
        t.checked_mul(h).and_then(|n| n.checked_mul(w)).and_then(|n| n.checked_mul(128)).context("grid overflow")?;
        Ok((t,h,w))
    }

    fn positions(self) -> Result<Vec<[f64; 3]>> {
        let (t,h,w) = self.latent_shape()?;
        let mut out = Vec::with_capacity(t*h*w);
        for i in 0..t {
            let mid = if i == 0 { 0.5 } else { (8*i - 3) as f64 };
            for row in 0..h {
                for col in 0..w {
                    out.push([mid / self.fps as f64, (row*32+16) as f64, (col*32+16) as f64]);
                }
            }
        }
        Ok(out)
    }
}

pub fn sample(w: &Weights, cfg: &Value, context: &Tensor, grid: Grid, seed: u32) -> Result<Tensor> {
    let (t,h,b) = grid.latent_shape()?;
    let heads = int(cfg, "num_attention_heads", 32);
    let dim = heads * int(cfg, "attention_head_dim", 128);
    let channels = int(cfg, "in_channels", 128);
    ensure!(cfg["rope_type"].as_str().unwrap_or("split") == "split", "only split RoPE supported");
    ensure!(cfg["use_middle_indices_grid"].as_bool().unwrap_or(true), "expected midpoint positions");
    let mut max = [20.,2048.,2048.];
    for (i,m) in max.iter_mut().enumerate() {
        *m = cfg["positional_embedding_max_pos"][i].as_f64().unwrap_or(*m);
    }
    let theta = cfg["positional_embedding_theta"].as_f64().unwrap_or(10000.);
    let rope = Rope::new(&grid.positions()?, max, theta, dim, heads)?;
    let denoiser = Denoiser { w, cfg, context, heads, rope };
    let mut x = Tensor::from_vec(Noise::new(seed).latent(t*h*b*channels), (t*h*b,channels), &Device::Cpu)?;
    let mut rng = Noise::new(seed.wrapping_add(10_000));
    for (i, pair) in SIGMAS.windows(2).enumerate() {
        eprintln!("Distilled video step {}/{}", i+1, SIGMAS.len()-1);
        let velocity = denoiser.velocity(&x, pair[0])?;
        x = ancestral(&x, &velocity, pair[0], pair[1], &mut rng)?;
    }
    Ok(x.t()?.contiguous()?.reshape((1,channels,t,h,b))?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use safetensors::{Dtype, tensor::{TensorView, serialize}};
    use serde_json::json;

    const GRID: Grid = Grid { width: 32, height: 32, frames: 9, fps: 10 };

    #[test]
    fn causal_coordinates_and_rotation() -> Result<()> {
        assert_eq!(GRID.positions()?, [[0.05,16.,16.], [0.5,16.,16.]]);
        assert!(Grid { frames: 8, ..GRID }.latent_shape().is_err());
        assert!(Grid { width: 33, ..GRID }.latent_shape().is_err());
        let r = Rope::new(&[[0.75]], [1.], 4., 4, 1)?;
        let x = Tensor::from_vec(vec![1_f32,2.,3.,4.], (1,1,4), &Device::Cpu)?;
        let rotated = r.apply(&x)?.flatten_all()?.to_vec1::<f32>()?;
        for (v, expected) in rotated.iter().zip([-3.,2.,1.,4.]) {
            assert!((v-expected).abs() < 1e-5);
        }
        Ok(())
    }

    #[test]
    fn ancestral_terminal_is_clean_sample() -> Result<()> {
        let x = Tensor::new(&[1f32,-2.], &Device::Cpu)?;
        let v = Tensor::new(&[2f32,-4.], &Device::Cpu)?;
        assert_eq!(ancestral(&x, &v, 0.25, 0., &mut Noise::new(12))?.to_vec1::<f32>()?, [0.5,-1.]);
        Ok(())
    }

    // A one-layer checkpoint exercises the full eight-step video-only path
    // with real QKV, gating, static prompt modulation and FFN weights.
    fn tiny_checkpoint() -> Result<Vec<u8>> {
        let mut params = Vec::new();
        let mut noise = Noise::new(73);
        let mut add = |name: String, shape: Vec<usize>, scale: f32| {
            let values = noise.latent(shape.iter().product());
            let bytes = values.iter().flat_map(|x| (x*scale).to_le_bytes()).collect::<Vec<_>>();
            params.push((name, shape, bytes));
        };
        for (name, output, input) in [
            ("patchify_proj", 12, 2),
            ("adaln_single.emb.timestep_embedder.linear_1", 12, 256),
            ("adaln_single.emb.timestep_embedder.linear_2", 12, 12),
            ("adaln_single.linear", 108, 12),
            ("proj_out", 2, 12),
            ("text_embedding_projection.video_aggregate_embed", 12, 8),
        ] {
            add(format!("{name}.weight"), vec![output,input], 0.1);
        }
        add("scale_shift_table".into(), vec![2,12], 0.2);
        add("video_embeddings_connector.learnable_registers".into(), vec![8,12], 1.);
        add("transformer_blocks.0.scale_shift_table".into(), vec![9,12], 0.5);
        add("transformer_blocks.0.prompt_scale_shift_table".into(), vec![2,12], 0.3);
        for (p,n) in [("transformer_blocks.0", 2), ("video_embeddings_connector.transformer_1d_blocks.0", 1)] {
            for i in 1..=n {
                let attn = format!("{p}.attn{i}");
                for proj in ["to_q", "to_k", "to_v", "to_out.0"] {
                    add(format!("{attn}.{proj}.weight"), vec![12,12], 0.3);
                }
                for norm in ["q_norm", "k_norm"] {
                    add(format!("{attn}.{norm}.weight"), vec![12], 1.);
                }
                add(format!("{attn}.to_gate_logits.weight"), vec![1,12], 0.1);
            }
            add(format!("{p}.ff.net.0.proj.weight"), vec![48,12], 0.1);
            add(format!("{p}.ff.net.2.weight"), vec![12,48], 0.1);
        }
        let views = params.iter().map(|(name,shape,data)| {
            Ok((name,TensorView::new(Dtype::F32,shape.clone(),data)?))
        }).collect::<Result<Vec<_>>>()?;
        Ok(serialize(views, None)?)
    }

    #[test]
    fn tiny_video_transformer_responds_to_prompt_and_seed() -> Result<()> {
        let bytes = tiny_checkpoint()?;
        let w = Weights::new(&bytes)?;
        let cfg = json!({"num_attention_heads": 1, "attention_head_dim": 12, "num_layers": 1,
            "in_channels": 2, "connector_num_attention_heads": 1, "connector_num_layers": 1});
        let hidden = Tensor::new(&[[1_f32, 2., 3., 4.], [4., 3., 2., 1.]], &Device::Cpu)?;
        let ctx = connect(&w, &w, &cfg, vec![hidden.clone(),hidden])?;
        assert_eq!(ctx.dims(), [1024,12]);
        let run = |context: &Tensor, seed| -> Result<Vec<f32>> {
            let latent = sample(&w, &cfg, context, GRID, seed)?;
            assert_eq!(latent.dims(), [1,2,2,1,1]);
            Ok(latent.flatten_all()?.to_vec1::<f32>()?)
        };
        let x = run(&ctx, 1)?;
        assert!(x.iter().all(|v| v.is_finite()));
        assert_eq!(x, run(&ctx,1)?);
        assert_ne!(x, run(&ctx,2)?);
        assert_ne!(x, run(&ctx.neg()?,1)?);
        Ok(())
    }
}
