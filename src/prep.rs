//! Expand the versioned phenoradar_prep contract before typed config validation.
//! Plain user files and existing path-based configurations require no manifest.
use crate::workflow::Mode;
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, de::DeserializeOwned};
use serde_json::{Map, Value, json};
use std::{
    fs,
    path::{Component, Path, PathBuf},
};

#[derive(Deserialize)]
struct Selector {
    prep_run: Option<PathBuf>,
}

#[derive(Deserialize)]
struct Run {
    phenoradar_inputs: Inputs,
}

#[derive(Deserialize)]
struct Inputs {
    version: u64,
    sample_key: String,
    metadata: PathBuf,
    orthogroup_expression: PathBuf,
    normalization: String,
    alignments: PathBuf,
    sequence_weight: String,
    weight_source: String,
}

pub(crate) fn manifest(base: &Path, path: &Path) -> PathBuf {
    let path = base.join(path);
    if path.is_dir() {
        path.join("run.json")
    } else {
        path
    }
}

// Lower-level entry points, including prepare-aa, also accept prep_run.
pub(crate) fn load<T: DeserializeOwned>(file: &Path, mode: Mode, predict: bool) -> Result<T> {
    let text = fs::read_to_string(file)?;
    let selector: Selector = serde_saphyr::from_str(&text)?;
    let Some(path) = selector.prep_run else {
        return Ok(serde_saphyr::from_str(&text)?);
    };
    let base = std::path::absolute(file)?;
    let path = manifest(base.parent().context("missing config directory")?, &path);
    Ok(serde_saphyr::from_str(&expand(
        &text, &path, mode, predict,
    )?)?)
}

fn section<'a>(map: &'a mut Map<String, Value>, key: &str) -> Result<&'a mut Map<String, Value>> {
    map.entry(key)
        .or_insert_with(|| json!({}))
        .as_object_mut()
        .with_context(|| format!("{key} must be a mapping"))
}

fn fill(map: &mut Map<String, Value>, key: &str, value: Value) -> Result<()> {
    let slot = map.entry(key).or_insert_with(|| value.clone());
    ensure!(
        *slot == value,
        "{key} conflicts with prep_run. Omit this field or use explicit inputs without prep_run"
    );
    Ok(())
}

pub(crate) fn expand(text: &str, path: &Path, mode: Mode, predict: bool) -> Result<String> {
    let file = fs::File::open(path).with_context(|| format!("open prep_run {}", path.display()))?;
    let run: Run = serde_json::from_reader(std::io::BufReader::new(file))
        .with_context(|| format!("read phenoradar_inputs from {}", path.display()))?;
    let input = run.phenoradar_inputs;
    ensure!(
        input.version == 2,
        "unsupported phenoradar_inputs version {} (expected 2)",
        input.version
    );
    ensure!(
        input.sample_key == "species",
        "unsupported phenoradar_inputs.sample_key"
    );
    ensure!(
        input.normalization == "rescaled_over_mapped_targets",
        "unsupported phenoradar_inputs.normalization"
    );
    ensure!(
        input.sequence_weight == "tpm" && input.weight_source == "original_target_tpm",
        "unsupported phenoradar_inputs.sequence_weight or weight_source"
    );
    let root = path.parent().context("missing prep_run directory")?;
    let resolve = |p: &Path| -> Result<PathBuf> {
        ensure!(
            p.file_name().is_some()
                && p.components()
                    .all(|c| matches!(c, Component::Normal(_) | Component::CurDir)),
            "expected a relative input path under prep_run: {}",
            p.display()
        );
        Ok(root.join(p))
    };
    let mut config: Map<String, Value> = serde_saphyr::from_str(text)?;
    config.remove("prep_run");
    let data = match (mode, predict) {
        (Mode::Expression, true) => &mut config,
        _ => section(&mut config, "dataset")?,
    };
    let meta = section(data, "metadata")?;
    fill(meta, "path", json!(resolve(&input.metadata)?))?;
    fill(meta, "sample_id_col", json!(input.sample_key))?;
    if !predict && meta.contains_key("trait_state_col") {
        meta.entry("split_group_col")
            .or_insert(json!("phylogenetic_block_id"));
    }
    match mode {
        Mode::Expression => {
            let tpm = section(data, "orthogroup_tpm")?;
            fill(tpm, "path", json!(resolve(&input.orthogroup_expression)?))?;
            fill(tpm, "sample_id_col", json!(input.sample_key))?;
            fill(tpm, "orthogroup_col", json!("orthogroup"))?;
            fill(tpm, "value_col", json!("tpm"))?;
        }
        Mode::AminoAcid => {
            let aa = section(data, "amino_acid")?;
            let pattern = resolve(&input.alignments)?;
            ensure!(
                crate::amino::alignment_name(&pattern)? == Some("{orthogroup}"),
                "invalid phenoradar_inputs.alignments pattern"
            );
            fill(aa, "alignment_dir", json!(pattern))?;
            ensure!(
                aa.get("sequence_tpm_path").is_none_or(Value::is_null),
                "prep_run uses FASTA tpm= tags. Omit sequence_tpm_path or use explicit inputs without prep_run"
            );
        }
    }
    Ok(serde_json::to_string(&config)?)
}
