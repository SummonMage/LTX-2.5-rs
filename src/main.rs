use anyhow::{Context, Result, ensure};
use candle_core::Tensor;
use clap::Parser;
use ltx_video::{Weights, gemma, map_file, vae, video::{self, Grid}};
use std::{io::Write, path::{Path, PathBuf}, process::{Command, Stdio}};

const TEXT: &str = "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors";
const MODEL: &str = "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors";
const VAE: &str = "vae/ltx-2.5-video-vae-conv-bf16.safetensors";

#[derive(Parser)]
#[command(version, about = "Experimental CPU LTX-2.5 distilled video-only inference (single stage)")]
struct Args {
    /// Local LTX-2.5 split checkpoint directory; never downloaded.
    #[arg(long)]
    weights: PathBuf,
    #[arg(long)]
    prompt: String,
    #[arg(long)]
    seed: u32,
    /// New MP4 path. Requires ffmpeg with libx264.
    #[arg(long)]
    output: PathBuf,
    #[arg(long, default_value_t = 320)]
    width: usize,
    #[arg(long, default_value_t = 192)]
    height: usize,
    /// Must be 8n + 1.
    #[arg(long, default_value_t = 17)]
    frames: usize,
    #[arg(long, default_value_t = 24)]
    fps: u32,
}

fn encode_mp4(frames: &Tensor, grid: Grid, output: &Path) -> Result<()> {
    ensure!(frames.dims() == [1, 3, grid.frames, grid.height, grid.width],
        "unexpected VAE output: {:?}", frames.dims());
    let parent = output.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    let tmp = tempfile::Builder::new().suffix(".mp4").tempfile_in(parent)?;
    let mut child = Command::new("ffmpeg")
        .args(["-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
            &format!("{}x{}", grid.width, grid.height), "-r", &grid.fps.to_string(),
            "-i", "pipe:0", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart"])
        .arg(tmp.path()).stdin(Stdio::piped()).spawn().context("starting ffmpeg")?;
    let write = (|| -> Result<()> {
        let mut pipe = child.stdin.take().context("opening ffmpeg stdin")?;
        let rgb = frames.squeeze(0)?.permute((1,2,3,0))?;
        for i in 0..grid.frames {
            let data = rgb.get(i)?.contiguous()?.flatten_all()?.to_vec1::<f32>()?;
            ensure!(data.iter().all(|v| v.is_finite()), "non-finite pixel in decoded frame {i}");
            let bytes = data.iter().map(|v| ((v+1.)*127.5).round() as u8).collect::<Vec<_>>();
            pipe.write_all(&bytes)?;
        }
        Ok(())
    })();
    let status = child.wait()?;
    write?;
    ensure!(status.success(), "ffmpeg failed: {status}");
    tmp.persist_noclobber(output)?;
    Ok(())
}

fn run(args: Args) -> Result<()> {
    let grid = Grid { frames: args.frames, width: args.width, height: args.height, fps: args.fps };
    grid.latent_shape()?;
    ensure!(!args.prompt.trim().is_empty(), "prompt cannot be empty");
    ensure!(
        args.output.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("mp4")),
        "output must be an .mp4 file"
    );
    ensure!(!args.output.try_exists()?, "output already exists");
    if let Some(parent) = args.output.parent().filter(|p| !p.as_os_str().is_empty()) {
        ensure!(parent.is_dir(), "missing output directory {}", parent.display());
    }
    let model_bytes = map_file(&args.weights.join(MODEL))?;
    let text_bytes = map_file(&args.weights.join(TEXT))?;
    let vae_bytes = map_file(&args.weights.join(VAE))?;
    let model = Weights::new(&model_bytes).context("opening transformer")?;
    let text = Weights::new(&text_bytes).context("opening text encoder")?;
    let vae = Weights::new(&vae_bytes).context("opening convolutional VAE")?;
    let config = model.meta("config")?;
    let cfg = config.get("transformer").context("missing transformer config")?;
    let ffmpeg = Command::new("ffmpeg").args(["-hide_banner", "-encoders"]).output()
        .context("ffmpeg must be installed")?;
    ensure!(ffmpeg.status.success() && String::from_utf8_lossy(&ffmpeg.stdout).split_whitespace().any(|s| s == "libx264"), "ffmpeg requires libx264");
    eprintln!("Encoding prompt with Gemma 4");
    let states = gemma::encode(&text, &args.prompt)?;
    let context = video::connect(&text, &model, cfg, states)?;
    drop(text);
    drop(text_bytes);
    let latent = video::sample(&model, cfg, &context, grid, args.seed)?;
    drop(model);
    drop(model_bytes);
    eprintln!("Decoding convolutional VAE");
    let rgb = vae::decode_seeded(&vae, &latent, args.seed)?;
    encode_mp4(&rgb, grid, &args.output)
}

fn main() -> Result<()> {
    let args = Args::parse();
    let _session = mage_inference::runtime::Session::enter().map_err(anyhow::Error::msg)?;
    run(args)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{Device, DType};

    #[test]
    fn valid_mp4_and_no_clobber() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("video.mp4");
        let grid = Grid { width: 32, height: 32, frames: 9, fps: 24 };
        let rgb = Tensor::zeros((1,3,9,32,32), DType::F32, &Device::Cpu)?;
        encode_mp4(&rgb, grid, &path)?;
        let bytes = std::fs::read(&path)?;
        assert!(encode_mp4(&rgb, grid, &path).is_err());
        assert_eq!(std::fs::read(&path)?, bytes);
        let out = Command::new("ffprobe").args(["-v","error","-show_entries","stream=codec_name,width,height,nb_frames","-of","json"]).arg(path).output()?;
        assert!(out.status.success());
        let metadata: serde_json::Value = serde_json::from_slice(&out.stdout)?;
        let stream = &metadata["streams"][0];
        assert_eq!(stream["codec_name"],"h264");
        assert_eq!(stream["nb_frames"],"9");
        assert_eq!(stream["width"],32);
        assert_eq!(stream["height"],32);
        Ok(())
    }
}
