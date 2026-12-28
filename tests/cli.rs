//! Exercise the installed CLI contract without downloading or redistributing any model.
use anyhow::{Result, ensure};
use candle_core::{Device, Tensor};
use mage_inference::noise::Noise;
use serde_json::{Value, json};
use std::{fs, path::Path, process::Command};

struct Fixture {
    tensors: Vec<(String, Tensor)>,
    rng: Noise,
}

impl Fixture {
    fn new() -> Self {
        Self {
            tensors: Vec::new(),
            rng: Noise::new(42),
        }
    }

    fn add(&mut self, name: &str, shape: &[usize]) -> Result<()> {
        let values = self.rng.latent(shape.iter().product());
        let tensor = (Tensor::from_vec(values, shape, &Device::Cpu)? * 0.25)?;
        self.tensors.push((name.into(), tensor));
        Ok(())
    }

    fn save(self, path: &Path, key: &str, cfg: Value) -> Result<()> {
        fs::create_dir_all(path.parent().unwrap())?;
        let meta = [(key.to_owned(), cfg.to_string())].into();
        fs::write(path, safetensors::serialize(self.tensors, Some(meta))?)?;
        Ok(())
    }
}

fn checkpoints(root: &Path) -> Result<()> {
    let mut text = Fixture::new();
    let tokenizer = json!({"version": "1.0", "model": {
        "type": "WordLevel", "unk_token": "<unk>",
        "vocab": {"<unk>": 0, "word": 1, "<bos>": 2}
    }});
    text.tensors.push((
        "tokenizer_json".into(),
        Tensor::new(tokenizer.to_string().as_bytes(), &Device::Cpu)?,
    ));
    text.add("model.embed_tokens.weight", &[3, 4])?;
    text.add("model.norm.weight", &[4])?;
    for norm in [
        "input_layernorm",
        "post_attention_layernorm",
        "pre_feedforward_layernorm",
        "post_feedforward_layernorm",
    ] {
        text.add(&format!("model.layers.0.{norm}.weight"), &[4])?;
    }
    for proj in [
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
        "self_attn.q_proj",
        "self_attn.o_proj",
    ] {
        text.add(&format!("model.layers.0.{proj}.weight"), &[4, 4])?;
    }
    for norm in ["q_norm", "k_norm"] {
        text.add(&format!("model.layers.0.self_attn.{norm}.weight"), &[2])?;
    }
    text.add("model.layers.0.self_attn.k_proj.weight", &[2, 4])?;
    text.add("text_embedding_projection.video_aggregate_embed.weight", &[12, 8])?;
    text.save(
        &root.join("text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors"),
        "gemma_config",
        json!({"model_type":"gemma4_unified","text_config":{
            "num_hidden_layers":1, "num_kv_shared_layers":0, "attention_k_eq_v":true
        }}),
    )?;

    let mut model = Fixture::new();
    for (name, output, input) in [
        ("patchify_proj", 12, 2),
        ("adaln_single.emb.timestep_embedder.linear_1", 12, 256),
        ("adaln_single.emb.timestep_embedder.linear_2", 12, 12),
        ("adaln_single.linear", 108, 12),
        ("proj_out", 2, 12),
    ] {
        model.add(&format!("{name}.weight"), &[output, input])?;
    }
    model.add("scale_shift_table", &[2, 12])?;
    model.add("video_embeddings_connector.learnable_registers", &[8, 12])?;
    model.add("transformer_blocks.0.scale_shift_table", &[9, 12])?;
    model.add("transformer_blocks.0.prompt_scale_shift_table", &[2, 12])?;
    for (p, count) in [
        ("transformer_blocks.0", 2),
        ("video_embeddings_connector.transformer_1d_blocks.0", 1),
    ] {
        for i in 1..=count {
            for proj in ["to_q", "to_k", "to_v", "to_out.0"] {
                model.add(&format!("{p}.attn{i}.{proj}.weight"), &[12, 12])?;
            }
            for norm in ["q_norm", "k_norm"] {
                model.add(&format!("{p}.attn{i}.{norm}.weight"), &[12])?;
            }
            model.add(&format!("{p}.attn{i}.to_gate_logits.weight"), &[1, 12])?;
        }
        model.add(&format!("{p}.ff.net.0.proj.weight"), &[48, 12])?;
        model.add(&format!("{p}.ff.net.2.weight"), &[12, 48])?;
    }
    model.save(
        &root.join("diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors"),
        "config",
        json!({"transformer": {
            "num_attention_heads":1, "attention_head_dim":12, "num_layers":1,
            "in_channels":2, "connector_num_attention_heads":1, "connector_num_layers":1
        }}),
    )?;

    // Three causal 2x temporal/spatial shuffles, followed by a 4x spatial unpatchify.
    let mut vae = Fixture::new();
    vae.add("per_channel_statistics.mean-of-means", &[2])?;
    vae.add("per_channel_statistics.std-of-means", &[2])?;
    for (layer, out) in [
        ("conv_in", 2),
        ("up_blocks.0.conv", 16),
        ("up_blocks.1.conv", 16),
        ("up_blocks.2.conv", 16),
        ("conv_out", 48),
    ] {
        vae.add(&format!("decoder.{layer}.conv.weight"), &[out, 2, 1, 1, 1])?;
        vae.add(&format!("decoder.{layer}.conv.bias"), &[out])?;
    }
    vae.save(
        &root.join("vae/ltx-2.5-video-vae-conv-bf16.safetensors"),
        "config",
        json!({"vae": {"timestep_conditioning":false,
            "decoder_blocks": [["compress_all",{}], ["compress_all",{}], ["compress_all",{}]]
        }}),
    )
}

#[test]
fn local_split_checkpoints_to_mp4() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let output = dir.path().join("movie.mp4");
    checkpoints(dir.path())?;
    let mut cli = Command::new(env!("CARGO_BIN_EXE_ltx-video"));
    cli.arg("--weights")
        .arg(dir.path())
        .args(["--prompt", "word", "--seed", "123", "--output"])
        .arg(&output)
        .env("RAYON_NUM_THREADS", "2")
        .env("MAGE_TRACE", "1");
    let run = cli.output()?;
    ensure!(run.status.success(), "{}", String::from_utf8_lossy(&run.stderr));
    if std::env::var("MAGE_BACKEND").as_deref() == Ok("vulkan") {
        let trace = String::from_utf8_lossy(&run.stderr);
        ensure!(trace.lines().any(|line| {
            line.starts_with("MAGE_TRANSFER ")
                && line.split_whitespace().nth(2).and_then(|n| n.parse::<u64>().ok()) > Some(0)
        }), "no Vulkan readback: {trace}");
    }
    let info = Command::new("ffprobe")
        .args(["-v", "error", "-count_frames", "-show_streams", "-of", "json"])
        .arg(&output)
        .output()?;
    ensure!(info.status.success(), "ffprobe failed");
    let streams: Value = serde_json::from_slice(&info.stdout)?;
    let video = &streams["streams"][0];
    assert_eq!(video["codec_name"], "h264");
    assert_eq!(video["width"], 320);
    assert_eq!(video["height"], 192);
    assert_eq!(video["nb_read_frames"], "17");
    assert_eq!(video["r_frame_rate"], "24/1");
    let before = fs::read(&output)?;
    assert!(!cli.output()?.status.success());
    assert_eq!(before, fs::read(output)?);
    Ok(())
}

#[test]
fn missing_weights_never_produce_an_output() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let output = dir.path().join("movie.mp4");
    let run = Command::new(env!("CARGO_BIN_EXE_ltx-video"))
        .arg("--weights")
        .arg(dir.path())
        .args(["--prompt", "word", "--seed", "123", "--output"])
        .arg(&output)
        .output()?;
    assert!(!run.status.success());
    assert!(String::from_utf8_lossy(&run.stderr).contains("diffusion_models"));
    assert!(!output.exists());
    Ok(())
}
