//! CPU decoder for the convolutional (not diffusion) video VAE.
//! Internally a single video is [time, height, width, channels].
use crate::Weights;
use anyhow::{Context, Result, bail, ensure};
use candle_core::{DType, Device, Module, Storage, Tensor};
use candle_nn::{GroupNorm, LayerNorm, ops::silu};
use mage_inference::noise::Noise;
use mage_inference::candle09;
use serde_json::Value;

#[derive(Clone, Copy)]
enum Padding {
    Reflect,
    Zeros,
    Replicate,
    Circular,
}

impl Padding {
    fn index(self, i: isize, size: usize) -> Option<usize> {
        let n = size as isize;
        if (0..n).contains(&i) {
            return Some(i as usize);
        }
        match self {
            Self::Zeros => None,
            Self::Replicate => Some(i.clamp(0, n - 1) as usize),
            Self::Circular => Some(i.rem_euclid(n) as usize),
            Self::Reflect => {
                let period = 2 * (n - 1);
                let j = i.rem_euclid(period);
                Some(j.min(period - j) as usize)
            }
        }
    }
}

// Candle has no conv3d. Lower bounded groups of output sites to a dense matrix,
// gathering contiguous channel runs instead of expanding the entire video.
fn conv3d(
    x: &Tensor,
    kernel: &Tensor,
    bias: &Tensor,
    causal: bool,
    pad: Padding,
) -> Result<Tensor> {
    let (t, h, w, c) = x.dims4()?;
    let (out, cin, kt, kh, kw) = kernel.dims5()?;
    ensure!(cin == c && bias.dims() == [out], "invalid conv3d channels");
    ensure!(
        [kt, kh, kw].iter().all(|k| *k == 1 || *k == 3),
        "unsupported conv3d kernel {kt}x{kh}x{kw}"
    );
    if matches!(pad, Padding::Reflect) {
        ensure!(h > kh / 2 && w > kw / 2, "input too small for reflection padding");
    }
    let x = x.contiguous()?;
    let sites = t * h * w;
    let k = kt * kh * kw * c;
    let filter = kernel.permute((0, 2, 3, 4, 1))?.contiguous()?.reshape((out, k))?.t()?;
    if k == c {
        return Ok(candle09::matmul(&x.reshape((sites, c))?, &filter)?.broadcast_add(bias)?.reshape((t, h, w, out))?);
    }
    let host = x.to_device(&Device::Cpu)?;
    let (storage, layout) = host.storage_and_layout();
    let Storage::Cpu(cpu) = &*storage else {
        bail!("conv3d requires CPU tensors")
    };
    let src = &cpu.as_slice::<f32>()?[layout.start_offset()..];
    let left = if causal { kt - 1 } else { kt / 2 };
    let chunk = (4_194_304 / k).max(1); // 16 MiB of F32 patches
    let mut result = Vec::with_capacity(sites * out);
    for begin in (0..sites).step_by(chunk) {
        let end = (begin + chunk).min(sites);
        let mut patches = Vec::with_capacity((end - begin) * k);
        for pos in begin..end {
            let (frame, y, col) = (pos / (h * w), pos / w % h, pos % w);
            for dt in 0..kt {
                let f = (frame + dt).saturating_sub(left).min(t - 1);
                for dy in 0..kh {
                    let row = pad.index((y + dy) as isize - (kh / 2) as isize, h);
                    for dx in 0..kw {
                        let ix = pad.index((col + dx) as isize - (kw / 2) as isize, w);
                        if let (Some(y), Some(x)) = (row, ix) {
                            let p = ((f * h + y) * w + x) * c;
                            patches.extend_from_slice(&src[p..p + c]);
                        } else {
                            patches.resize(patches.len() + c, 0.);
                        }
                    }
                }
            }
        }
        let rows = Tensor::from_vec(patches, (end - begin, k), x.device())?;
        let y = candle09::matmul(&rows, &filter)?.broadcast_add(bias)?;
        result.extend(y.flatten_all()?.to_vec1::<f32>()?);
    }
    Ok(Tensor::from_vec(result, (t, h, w, out), x.device())?)
}

// Up blocks pack offsets as (time, y, x); the encoder's RGB patchifier
// instead packed (x, y). Temporal expansion removes the leading extra frame.
fn shuffle(x: &Tensor, [dt, dy, dx]: [usize; 3], rgb: bool) -> Result<Tensor> {
    let (t, h, w, packed) = x.dims4()?;
    let count = dt * dy * dx;
    ensure!(count > 0 && packed % count == 0, "bad packed channel count {packed}");
    let c = packed / count;
    let order = if rgb { [0, 4, 1, 6, 2, 5, 3] } else { [0, 4, 1, 5, 2, 6, 3] };
    let y = x.reshape(&[t, h, w, c, dt, dy, dx][..])?.permute(&order[..])?;
    let y = y.contiguous()?.reshape((t * dt, h * dy, w * dx, c))?;
    Ok(y.narrow(0, dt - 1, (t - 1) * dt + 1)?)
}

struct Decoder<'a, 'b> {
    w: &'a Weights<'b>,
    causal: bool,
    pad: Padding,
    groups: bool,
    time: Option<Tensor>,
    noise: Noise,
}

impl Decoder<'_, '_> {
    fn conv(&self, x: &Tensor, name: &str) -> Result<Tensor> {
        let weight = self.w.get(&format!("{name}.weight"))?;
        let bias = self.w.get(&format!("{name}.bias"))?;
        conv3d(x, &weight, &bias, self.causal, self.pad).with_context(|| name.to_owned())
    }

    fn norm(&self, x: &Tensor, name: &str) -> Result<Tensor> {
        if !self.groups {
            return Ok(x.broadcast_div(&(x.sqr()?.mean_keepdim(3)? + 1e-8)?.sqrt()?)?);
        }
        let c = x.dim(3)?;
        let norm = GroupNorm::new(
            self.w.get(&format!("{name}.weight"))?,
            self.w.get(&format!("{name}.bias"))?,
            c, 32, 1e-6,
        )?;
        let x = x.permute((3, 0, 1, 2))?.unsqueeze(0)?.contiguous()?;
        Ok(norm.forward(&x)?.squeeze(0)?.permute((1, 2, 3, 0))?.contiguous()?)
    }

    fn embed(&self, name: &str) -> Result<Option<Tensor>> {
        let Some(time) = &self.time else { return Ok(None) };
        let name = format!("{name}.timestep_embedder");
        let x = self.w.linear(time, &format!("{name}.linear_1"))?;
        Ok(Some(self.w.linear(&silu(&x)?, &format!("{name}.linear_2"))?))
    }

    fn modulation(&self, name: &str, emb: Option<&Tensor>, n: usize, c: usize) -> Result<Option<Tensor>> {
        let Some(emb) = emb else { return Ok(None) };
        let table = self.w.get(&format!("{name}.scale_shift_table"))?;
        Ok(Some((table.reshape((n, c))? + emb.reshape((n, c))?)?))
    }

    fn residual(&mut self, x: &Tensor, name: &str, emb: Option<&Tensor>) -> Result<Tensor> {
        let (t, h, w, c) = x.dims4()?;
        let modulation = self.modulation(name, emb, 4, c)?;
        let mut y = x.clone();
        for i in 1..=2 {
            y = self.norm(&y, &format!("{name}.norm{i}"))?;
            y = modulate(y, modulation.as_ref(), 2 * (i - 1))?;
            y = self.conv(&silu(&y)?, &format!("{name}.conv{i}.conv"))?;
            let key = format!("{name}.per_channel_scale{i}");
            if self.w.has(&key) {
                let scale = self.w.get(&key)?.reshape(y.dim(3)?)?;
                let noise = Tensor::from_vec(self.noise.latent(h * w), (h, w, 1), x.device())?;
                y = y.broadcast_add(&noise.broadcast_mul(&scale)?)?;
            }
        }
        let skip = if c != y.dim(3)? {
            let norm = LayerNorm::new(
                self.w.get(&format!("{name}.norm3.weight"))?,
                self.w.get(&format!("{name}.norm3.bias"))?,
                1e-5,
            );
            let x = norm.forward(&x.reshape((t * h * w, c))?)?.reshape((t, h, w, c))?;
            self.conv(&x, &format!("{name}.conv_shortcut"))?
        } else {
            x.clone()
        };
        Ok((skip + y)?)
    }

    fn attention(&self, x: &Tensor, name: &str) -> Result<Tensor> {
        let (t, h, w, c) = x.dims4()?;
        let project = |x: Tensor, layer: &str| -> Result<Tensor> {
            let kernel = self.w.get(&format!("{name}.{layer}.weight"))?;
            let bias = self.w.get(&format!("{name}.{layer}.bias"))?;
            let out = kernel.dim(0)?;
            let y = candle09::matmul(&x.reshape((t * h * w, kernel.dim(1)?))?,
                &kernel.reshape((out, kernel.dim(1)?))?.t()?)?;
            Ok(y.broadcast_add(&bias)?.reshape((t, h * w, out))?)
        };
        let gamma = self.w.get(&format!("{name}.norm.gamma"))?.reshape(c)?;
        let norm = x.sqr()?.sum_keepdim(3)?.sqrt()?.maximum(1e-12f32)?;
        let y = x.broadcast_div(&norm)?.broadcast_mul(&(gamma * (c as f64).sqrt())?)?;
        let qkv = project(y, "to_qkv")?.chunk(3, 2)?;
        let q = qkv[0].contiguous()?;
        let k = qkv[1].contiguous()?;
        let v = qkv[2].contiguous()?;
        let y = candle09::attention(&q, &k, &v, (c as f64).sqrt().recip(), None, false)?;
        Ok((x + project(y, "proj")?.reshape((t, h, w, c))?)?)
    }

    fn block(&mut self, mut x: Tensor, name: &str, block: &Value) -> Result<Tensor> {
        let kind = block[0].as_str().context("invalid decoder block name")?;
        let options = &block[1];
        let stride = match kind {
            "res_x" => {
                let count = options.as_u64().or_else(|| options["num_layers"].as_u64())
                    .context("missing res_x num_layers")?;
                let emb = self.embed(&format!("{name}.time_embedder"))?;
                for j in 0..count {
                    x = self.residual(&x, &format!("{name}.res_blocks.{j}"), emb.as_ref())?;
                }
                return Ok(x);
            }
            "res_x_y" => return self.residual(&x, name, None),
            "attn" => return self.attention(&x, name),
            "compress_all" => [2, 2, 2],
            "compress_space" => [1, 2, 2],
            "compress_time" => [2, 1, 1],
            _ => bail!("unsupported convolutional VAE decoder block {kind}"),
        };
        let y = self.conv(&x, &format!("{name}.conv.conv"))?;
        let y = shuffle(&y, stride, false)?;
        if options["residual"].as_bool().unwrap_or(false) {
            let skip = shuffle(&x, stride, false)?;
            let repeat = y.dim(3)? / skip.dim(3)?;
            return Ok((y + skip.repeat((1, 1, 1, repeat))?)?);
        }
        Ok(y)
    }
}

fn modulate(x: Tensor, table: Option<&Tensor>, row: usize) -> Result<Tensor> {
    let Some(table) = table else { return Ok(x) };
    let scale = (table.get(row + 1)? + 1.)?;
    Ok(x.broadcast_mul(&scale)?.broadcast_add(&table.get(row)?)?)
}

fn time_features(t: f32) -> Result<Tensor> {
    let angles: Vec<_> = (0..128).map(|i| t * (-10000f32.ln() * i as f32 / 128.).exp()).collect();
    let values: Vec<_> = angles.iter().map(|a| a.cos()).chain(angles.iter().map(|a| a.sin())).collect();
    Ok(Tensor::from_vec(values, (1, 256), &candle09::device()?)?)
}

/// Decode normalized `[1,C,T,H,W]` latent video to RGB `[1,3,T',H',W']` in [-1,1].
pub fn decode(w: &Weights<'_>, latent: &Tensor) -> Result<Tensor> {
    decode_seeded(w, latent, 0)
}

/// Decode with a reproducible stream for input noise and residual noise maps.
pub fn decode_seeded(w: &Weights<'_>, latent: &Tensor, seed: u32) -> Result<Tensor> {
    let metadata = w.meta("config")?;
    let cfg = metadata.get("vae").unwrap_or(&metadata);
    let class = cfg["_class_name"].as_str().unwrap_or("CausalVideoAutoencoder");
    ensure!(class == "CausalVideoAutoencoder", "expected convolutional VAE, found {class}");
    ensure!(cfg["dims"].as_u64().unwrap_or(3) == 3, "expected 3D convolutional VAE");
    let blocks = cfg["decoder_blocks"].as_array().context("missing VAE decoder_blocks")?;
    let patch = cfg["patch_size"].as_u64().unwrap_or(4) as usize;
    ensure!((1..=32).contains(&patch), "invalid VAE patch size {patch}");
    let (batch, c, t, h, width) = latent.dims5()?;
    ensure!(batch == 1 && !latent.dims().contains(&0), "expected one nonempty latent video");
    ensure!(latent.dtype() == DType::F32 && latent.device().is_cpu(), "VAE requires CPU F32");
    let prefix = if w.has("vae.decoder.conv_in.conv.weight") { "vae." } else { "" };
    let root = format!("{prefix}decoder");
    let stats = |name: &str| -> Result<Tensor> {
        Ok(w.get(&format!("{prefix}per_channel_statistics.{name}-of-means"))?.reshape(c)?)
    };
    let mut rng = Noise::new(seed);
    let mut x = latent.squeeze(0)?;
    let time = if cfg["timestep_conditioning"].as_bool().unwrap_or(true) {
        let multiplier = w.get(&format!("{root}.timestep_scale_multiplier"))?.reshape(())?.to_scalar::<f32>()?;
        let noise = Tensor::from_vec(rng.latent(x.elem_count()), (c, t, h, width), x.device())?;
        x = ((x * 0.875)? + (noise * 0.125)?)?;
        Some(time_features(0.05 * multiplier)?)
    } else {
        None
    };
    let mut decoder = Decoder {
        w,
        causal: cfg["causal_decoder"].as_bool().unwrap_or(false),
        pad: match cfg["spatial_padding_mode"].as_str().unwrap_or("reflect") {
            "reflect" => Padding::Reflect,
            "replicate" => Padding::Replicate,
            "circular" => Padding::Circular,
            "zeros" => Padding::Zeros,
            other => bail!("unsupported VAE spatial padding {other}"),
        },
        groups: match cfg["norm_layer"].as_str().unwrap_or("pixel_norm") {
            "pixel_norm" => false,
            "group_norm" => true,
            other => bail!("unsupported VAE normalization {other}"),
        },
        time,
        noise: rng,
    };
    x = x.permute((1, 2, 3, 0))?.contiguous()?;
    x = x.broadcast_mul(&stats("std")?)?.broadcast_add(&stats("mean")?)?;
    x = decoder.conv(&x, &format!("{root}.conv_in.conv"))?;
    for (i, block) in blocks.iter().rev().enumerate() {
        let name = format!("{root}.up_blocks.{i}");
        x = decoder.block(x, &name, block).with_context(|| format!("decoding {name}"))?;
    }
    x = decoder.norm(&x, &format!("{root}.conv_norm_out"))?;
    let emb = decoder.embed(&format!("{root}.last_time_embedder"))?;
    let table = decoder.modulation(&root, emb.as_ref(), 2, x.dim(3)?)?;
    x = modulate(x, table.as_ref(), 0)?;
    x = decoder.conv(&silu(&x)?, &format!("{root}.conv_out.conv"))?;
    ensure!(x.dim(3)? == 3 * patch * patch, "expected RGB VAE output");
    let rgb = shuffle(&x, [1, patch, patch], true)?;
    Ok(rgb.clamp(-1f32, 1f32)?.permute((3, 0, 1, 2))?.unsqueeze(0)?.contiguous()?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn convolution_replicates_first_frame_without_looking_ahead() -> Result<()> {
        let device = &Device::Cpu;
        let video = Tensor::from_vec(vec![1f32, 3., 7.], (3, 1, 1, 1), device)?;
        let weights = Tensor::ones((1, 1, 3, 1, 1), DType::F32, device)?;
        let bias = Tensor::zeros(1, DType::F32, device)?;
        let sums = |causal| -> Result<Vec<f32>> {
            Ok(conv3d(&video, &weights, &bias, causal, Padding::Zeros)?
                .flatten_all()?
                .to_vec1()?)
        };
        assert_eq!(sums(true)?, [3., 5., 11.]);
        assert_eq!(sums(false)?, [5., 11., 17.]);
        Ok(())
    }

    #[test]
    fn shuffle_drops_leading_frame_and_unpacks_rgb_in_xy_order() -> Result<()> {
        let offsets = Tensor::arange(0f32, 16., &Device::Cpu)?.reshape((2, 1, 1, 8))?;
        let up = shuffle(&offsets, [2, 2, 2], false)?;
        assert_eq!(up.dims(), [3, 2, 2, 1]);
        assert_eq!(up.get(0)?.flatten_all()?.to_vec1::<f32>()?, [4., 5., 6., 7.]);
        let pixels = Tensor::arange(0f32, 4., &Device::Cpu)?.reshape((1, 1, 1, 4))?;
        let rgb = shuffle(&pixels, [1, 2, 2], true)?;
        assert_eq!(rgb.flatten_all()?.to_vec1::<f32>()?, [0., 2., 1., 3.]);
        Ok(())
    }
}
