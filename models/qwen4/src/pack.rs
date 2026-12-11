//! Persist the same packed matrices used by direct BF16 loading. Each record
//! is a flat U32 SafeTensor containing FP16 affine parameters and Q4 nibbles.
use crate::{kernels::Kernels, validate};
use anyhow::{Context, Result, ensure};
use memmap2::Mmap;
use rink_core::{Accelerator, checkpoint::Checkpoint};
use rink_metal::{Metal, MetalBuffer};
use safetensors::{
    Dtype, SafeTensors,
    tensor::{Metadata, TensorView},
};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    io::Write,
    os::unix::fs::MetadataExt,
    path::{Path, PathBuf},
};

const PACK: &str = "rink-q4-v1.safetensors";

pub(super) fn pack_matrix(d: &mut Metal, k: &Kernels, v: &TensorView<'_>) -> Result<MetalBuffer> {
    ensure!(
        v.dtype() == Dtype::BF16 && v.shape().last().is_some_and(|&n| n > 0 && n % 64 == 0),
        "expected group-aligned BF16 matrix"
    );
    let groups = v.data().len() / 128;
    let packed = unsafe { d.allocate_uninitialized(groups * 36)? };
    let input = d.upload(v.data())?;
    k.run(d, "pack4", &[&packed, &input], &[groups], groups * 32, 128)?;
    d.synchronize()?;
    Ok(packed)
}

// The original checkpoint is immutable while loaded. File identities also
// detect replacing a shard with another release of exactly the same size.
fn source(directory: &Path) -> Result<String> {
    let index = directory.join("model.safetensors.index.json");
    let files: BTreeSet<String> = if index.exists() {
        let data: Value = serde_json::from_slice(&std::fs::read(index)?)?;
        let mut files = data["weight_map"]
            .as_object()
            .context("missing Qwen weight map")?
            .values()
            .map(|v| v.as_str().map(str::to_owned).context("invalid shard name"))
            .collect::<Result<BTreeSet<_>>>()?;
        files.insert("model.safetensors.index.json".into());
        files
    } else {
        ["model.safetensors".into()].into_iter().collect()
    };
    let mut entries = Vec::new();
    for file in files {
        ensure!(
            Path::new(&file)
                .components()
                .all(|c| matches!(c, std::path::Component::Normal(_))),
            "invalid shard name"
        );
        let m = directory.join(&file).metadata()?;
        entries.push((file, m.dev(), m.ino(), m.len(), m.mtime(), m.mtime_nsec()));
    }
    Ok(serde_json::to_string(&entries)?)
}
pub(super) struct Pack {
    file: File,
    metadata: Metadata,
    start: usize,
}
impl Pack {
    pub fn open(directory: &Path) -> Result<Option<Self>> {
        let file = match File::open(directory.join(PACK)) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e.into()),
        };
        // Readers retain the old inode when prepare atomically replaces a pack.
        let map = unsafe { Mmap::map(&file)? };
        let (header, metadata) = SafeTensors::read_metadata(&map)
            .context("invalid Rink weight pack. Run rink prepare to rebuild it")?;
        let identity = source(directory)?;
        if metadata.metadata().as_ref().and_then(|m| m.get("source")) != Some(&identity) {
            eprintln!(
                "Qwen4 checkpoint changed. Using the original shards until the next rink prepare."
            );
            return Ok(None);
        }
        Ok(Some(Self {
            file,
            metadata,
            start: header + 8,
        }))
    }
    fn range(&self, name: &str, groups: usize) -> Result<std::ops::Range<usize>> {
        let t = self
            .metadata
            .info(name)
            .with_context(|| format!("missing packed matrix {name}"))?;
        ensure!(
            t.dtype == Dtype::U32 && t.shape == [groups * 9],
            "invalid packed matrix {name}"
        );
        Ok(self.start + t.data_offsets.0..self.start + t.data_offsets.1)
    }
    pub fn upload(&self, d: &mut Metal, name: &str, groups: usize) -> Result<MetalBuffer> {
        let range = self.range(name, groups)?;
        d.upload_file_range(&self.file, range.start as u64, range.len())
    }
}
fn projection(name: &str, v: &TensorView<'_>) -> bool {
    name == "lm_head.weight"
        || (name.starts_with("model.language_model.layers.")
            || name.starts_with("model.language_model.hyper_connection_mixer."))
            && !name.contains(".ple_embedding.")
            && (v.shape().len() == 2
                || name.ends_with(".mlp.experts.gate_up_proj")
                || name.ends_with(".mlp.experts.down_proj"))
}
pub fn prepare(directory: &Path) -> Result<PathBuf> {
    validate(directory)?;
    let identity = source(directory)?;
    let ck = Checkpoint::open(directory)?;
    let path = directory.join(PACK);
    // A malformed or stale cache can always be replaced from the originals.
    if let Ok(Some(pack)) = Pack::open(directory) {
        let complete = ck.names().all(|name| {
            ck.tensor(name).is_ok_and(|v| {
                !projection(name, &v) || pack.range(name, v.data().len() / 128).is_ok()
            })
        });
        if complete {
            return Ok(path);
        }
    }
    let mut header = BTreeMap::new();
    header.insert(
        "__metadata__".to_owned(),
        json!({"source":identity,"format":"rink affine Q4, group 64, v1"}),
    );
    let mut names = Vec::new();
    let mut offset = 0;
    for name in ck.names() {
        let v = ck.tensor(name)?;
        if !projection(name, &v) {
            continue;
        }
        let words = v.data().len() / 128 * 9;
        header.insert(
            name.to_owned(),
            json!({"dtype":"U32","shape":[words],"data_offsets":[offset,offset+words*4]}),
        );
        offset += words * 4;
        names.push(name);
    }
    ensure!(
        !names.is_empty(),
        "checkpoint contains no Qwen4 projections"
    );
    let mut header = serde_json::to_vec(&header)?;
    header.resize(header.len().next_multiple_of(8), b' ');
    let mut tmp = tempfile::NamedTempFile::new_in(directory)?;
    tmp.write_all(&(header.len() as u64).to_le_bytes())?;
    tmp.write_all(&header)?;
    let mut d = Metal::new()?;
    let k = Kernels::new(&mut d)?;
    eprintln!(
        "Packing {:.2} GiB of Qwen4 projections on {}…",
        offset as f64 / (1u64 << 30) as f64,
        d.name()
    );
    for name in names {
        let v = ck.tensor(name)?;
        let buf = pack_matrix(&mut d, &k, &v)?;
        tmp.write_all(&d.read(&buf)?)?;
    }
    ensure!(
        source(directory)? == identity,
        "checkpoint changed while preparing weights"
    );
    tmp.as_file().sync_all()?;
    tmp.persist(&path)?;
    Ok(path)
}
