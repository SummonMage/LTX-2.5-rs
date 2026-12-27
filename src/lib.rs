use anyhow::{Context, Result};
use candle_core::{DType, Device, Tensor, safetensors::Load};
use safetensors::SafeTensors;
use mage_inference::candle09::{self, Linear};
use std::{collections::HashMap, sync::Mutex};
use std::path::Path;

pub mod gemma;
pub mod vae;
pub mod video;

/// A read-only, memory mapped checkpoint. Do not modify the file during inference.
pub struct Weights<'a> {
    tensors: SafeTensors<'a>,
    metadata: std::collections::HashMap<String, String>,
    packed: Mutex<HashMap<String, Linear>>,
}

impl<'a> Weights<'a> {
    pub fn new(data: &'a [u8]) -> Result<Self> {
        let (_, header) = SafeTensors::read_metadata(data)?;
        Ok(Self {
            tensors: SafeTensors::deserialize(data)?,
            metadata: header.metadata().clone().unwrap_or_default(),
            packed: Mutex::default(),
        })
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.tensor(name).is_ok()
    }

    pub fn bytes(&self, name: &str) -> Result<&'a [u8]> {
        Ok(self.tensors.tensor(name)?.data())
    }

    pub fn meta(&self, key: &str) -> Result<serde_json::Value> {
        let raw = self.metadata.get(key).with_context(|| format!("missing metadata {key}"))?;
        serde_json::from_str(raw).with_context(|| format!("invalid {key} metadata"))
    }

    pub fn get(&self, name: &str) -> Result<Tensor> {
        let tensor = self.tensors.tensor(name).with_context(|| format!("missing {name}"))?;
        Ok(tensor.load(&Device::Cpu)?.to_dtype(DType::F32)?)
    }

    pub fn linear(&self, x: &Tensor, prefix: &str) -> Result<Tensor> {
        // Keep gates, conditioning and output layers dense. Never cache a dense fallback.
        if candle09::enabled() && prefix.contains("transformer_blocks.")
            && [".to_q", ".to_k", ".to_v", ".to_out.0", ".ff.net.0.proj", ".ff.net.2"]
                .iter().any(|suffix| prefix.ends_with(suffix))
        {
            let cached = self.packed.lock().unwrap().get(prefix).cloned();
            let op = match cached {
                Some(op) => op,
                None => {
                    let bias = format!("{prefix}.bias");
                    let bias = self.has(&bias).then(|| self.get(&bias)).transpose()?;
                    let op = Linear::new(self.get(&format!("{prefix}.weight"))?, bias);
                    if op.is_packed() {
                        self.packed.lock().unwrap().insert(prefix.to_owned(), op.clone());
                    }
                    op
                }
            };
            return x.contiguous()?.apply(&op).with_context(|| format!("projecting {prefix}"));
        }
        let weight = self.get(&format!("{prefix}.weight"))?;
        let y = x.contiguous()?.matmul(&weight.t()?).with_context(|| format!("projecting {prefix}"))?;
        let bias = format!("{prefix}.bias");
        if self.has(&bias) {
            Ok(y.broadcast_add(&self.get(&bias)?)?)
        } else {
            Ok(y)
        }
    }
}

pub fn map_file(path: &Path) -> Result<memmap2::Mmap> {
    let file = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    // SAFETY: checkpoints must remain immutable for the duration of inference.
    Ok(unsafe { memmap2::Mmap::map(&file)? })
}
