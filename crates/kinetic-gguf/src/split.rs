//! Models stored in several files, as llama.cpp's `gguf-split` writes them:
//! `name-00001-of-00003.gguf` and so on, each a whole GGUF file with
//! `split.no`, `split.count` and, in the first, `split.tensors.count`.

use std::path::{Path, PathBuf};

use crate::{Error, Gguf};

/// How many files the model whose first file has `header` is stored in.
pub(crate) fn count(header: &Gguf) -> Result<usize, Error> {
    let Some(count) = header.get("split.count") else {
        return Ok(1);
    };
    let count = count
        .as_u64()
        .filter(|&c| c > 0)
        .ok_or_else(|| Error::Invalid("split.count must be a positive integer".into()))?;
    if number(header)? != 0 {
        return Err(Error::Invalid(
            "this is not the first file of a split model; open the one numbered 00001".into(),
        ));
    }
    Ok(count as usize)
}

/// The position of a file among the files of its model, from zero.
fn number(header: &Gguf) -> Result<u64, Error> {
    header
        .get("split.no")
        .map_or(Some(0), |v| v.as_u64())
        .ok_or_else(|| Error::Invalid("split.no must be an integer".into()))
}

/// The paths of all `count` files of a model whose first file is `first`.
pub(crate) fn paths(first: &Path, count: usize) -> Result<Vec<PathBuf>, Error> {
    let name = first.file_name().and_then(|n| n.to_str()).unwrap_or("");
    let suffix = format!("-00001-of-{count:05}.gguf");
    let stem = name.strip_suffix(&suffix).ok_or_else(|| {
        Error::Invalid(format!(
            "a model split in {count} files must be opened by a name ending in {suffix}"
        ))
    })?;
    Ok((1..=count)
        .map(|i| first.with_file_name(format!("{stem}-{i:05}-of-{count:05}.gguf")))
        .collect())
}

/// Joins the headers of every file of a model, in order, into one: the
/// keys of the first and the tensors of all. Returns it with the index of
/// the file holding each tensor.
pub(crate) fn join(headers: Vec<Gguf>) -> Result<(Gguf, Vec<usize>), Error> {
    let count = headers.len() as u64;
    for (i, h) in headers.iter().enumerate() {
        let same_count = h.get("split.count").and_then(|v| v.as_u64()) == Some(count);
        if number(h)? != i as u64 || !same_count {
            return Err(Error::Invalid(format!(
                "file {} of the split model does not say it is file {} of {count}",
                i + 1,
                i + 1
            )));
        }
    }
    let mut parts = headers.into_iter();
    let mut joined = parts.next().expect("at least one file");
    let mut part = vec![0; joined.tensors.len()];
    for (i, h) in parts.enumerate() {
        part.extend(std::iter::repeat_n(i + 1, h.tensors.len()));
        joined.tensors.extend(h.tensors);
    }
    let listed = joined.get("split.tensors.count").and_then(|v| v.as_u64());
    if listed.is_some_and(|n| n != joined.tensors.len() as u64) {
        return Err(Error::Invalid(format!(
            "the split model lists {} tensors but its files hold {}",
            listed.unwrap_or(0),
            joined.tensors.len()
        )));
    }
    Ok((joined, part))
}
