use std::cell::RefCell;
use std::collections::HashSet;

use kinetic_gguf::{Gguf, TensorInfo, TensorSource, Value};
use kinetic_quant::{dequantize, Matrix};

use crate::blocks::{Activation, Experts, SwiGlu};
use crate::LoadError;

/// The layer a tensor's name puts it in, `blk.<n>.`, if any.
#[cfg_attr(not(any(feature = "cuda", feature = "vulkan")), allow(dead_code))]
pub(crate) fn block_of(tensor: &str) -> Option<usize> {
    tensor.strip_prefix("blk.")?.split('.').next()?.parse().ok()
}

/// Typed access to the tensors and hyperparameters of a model file.
pub(crate) struct Loader<'a> {
    file: &'a dyn TensorSource,
    /// The tensors and `<arch>.` keys read so far.
    read: RefCell<HashSet<String>>,
}

impl<'a> Loader<'a> {
    pub fn new(file: &'a dyn TensorSource) -> Self {
        Loader {
            file,
            read: RefCell::default(),
        }
    }

    pub fn header(&self) -> &'a Gguf {
        self.file.header()
    }

    pub fn hparam(&self, key: &str) -> Result<&'a Value, LoadError> {
        self.read.borrow_mut().insert(key.to_string());
        self.header()
            .arch_key(key)
            .ok_or_else(|| LoadError(format!("missing hyperparameter {key}")))
    }

    /// Fails on any tensor or `<arch>.` key of the file that was neither
    /// read so far nor named in `skipped`, so a file with parts a family
    /// has no place for does not load as if they were not there.
    pub fn check_all_read(&self, skipped: &[&str]) -> Result<(), LoadError> {
        let h = self.header();
        let prefix = format!("{}.", h.architecture().unwrap_or_default());
        let read = self.read.borrow();
        let keys = h
            .metadata
            .iter()
            .filter_map(|(k, _)| k.strip_prefix(&prefix));
        let names = keys.chain(h.tensors.iter().map(|t| t.name.as_str()));
        let left: Vec<&str> = names
            .filter(|n| !read.contains(*n) && !skipped.contains(n))
            .collect();
        if left.is_empty() {
            return Ok(());
        }
        Err(LoadError(format!(
            "the file has parts this architecture does not use yet: {}",
            left.join(", ")
        )))
    }

    pub fn usize(&self, key: &str) -> Result<usize, LoadError> {
        self.hparam(key)?
            .as_u64()
            .map(|v| v as usize)
            .ok_or_else(|| LoadError(format!("{key} is not an integer")))
    }

    pub fn f32(&self, key: &str) -> Result<f32, LoadError> {
        self.hparam(key)?
            .as_f32()
            .ok_or_else(|| LoadError(format!("{key} is not a float")))
    }

    /// [`Loader::usize`], or `default` when the file does not set `key`.
    pub fn usize_or(&self, key: &str, default: usize) -> Result<usize, LoadError> {
        match self.header().arch_key(key) {
            Some(_) => self.usize(key),
            None => Ok(default),
        }
    }

    /// [`Loader::f32`], or `default` when the file does not set `key`.
    pub fn f32_or(&self, key: &str, default: f32) -> Result<f32, LoadError> {
        match self.header().arch_key(key) {
            Some(_) => self.f32(key),
            None => Ok(default),
        }
    }

    /// Fails on the per-tensor scales llama.cpp multiplies a product, its
    /// input or the cache by, such as the second scale of NVFP4 weights,
    /// unless a family read them to apply them: the output would be wrong
    /// without.
    pub fn refuse_weight_scales(&self) -> Result<(), LoadError> {
        const SCALES: &[&str] = &[".scale", ".input_scale", ".k_scale", ".v_scale"];
        let read = self.read.borrow();
        match self
            .header()
            .tensors
            .iter()
            .find(|t| SCALES.iter().any(|s| t.name.ends_with(s)) && !read.contains(&t.name))
        {
            Some(t) => Err(LoadError(format!(
                "tensor {} scales a weight, which is not supported yet",
                t.name
            ))),
            None => Ok(()),
        }
    }

    fn tensor(&self, name: &str) -> Result<&'a TensorInfo, LoadError> {
        self.read.borrow_mut().insert(name.to_string());
        self.header()
            .tensor(name)
            .ok_or_else(|| LoadError(format!("missing tensor {name}")))
    }

    /// A 2-D weight with `cols` inputs and `rows` outputs.
    pub fn matrix(&self, name: &str, cols: usize, rows: usize) -> Result<Matrix<'a>, LoadError> {
        let t = self.tensor(name)?;
        if t.dims != [cols as u64, rows as u64] {
            return Err(LoadError(format!(
                "{name} has shape {:?}, expected [{cols}, {rows}]",
                t.dims
            )));
        }
        Ok(Matrix::new(t.ty, self.file.tensor_data(t), rows, cols))
    }

    /// A 2-D weight that stores several projections of the same input one
    /// after another, as one matrix of `rows[i]` outputs each.
    pub fn split_rows<const N: usize>(
        &self,
        name: &str,
        cols: usize,
        rows: [usize; N],
    ) -> Result<[Matrix<'a>; N], LoadError> {
        let m = self.matrix(name, cols, rows.iter().sum())?;
        let mut at = 0;
        Ok(rows.map(|n| {
            at += n;
            m.rows(at - n..at)
        }))
    }

    /// Projections a file stores either joined in `fused`, as
    /// [`Loader::split_rows`] reads them, or each in its own tensor of
    /// `parts`, with the names of the tensors read.
    pub fn fused_or_split<const N: usize>(
        &self,
        fused: &str,
        parts: [&str; N],
        cols: usize,
        rows: [usize; N],
    ) -> Result<(Vec<String>, [Matrix<'a>; N]), LoadError> {
        if self.header().tensor(fused).is_some() {
            return Ok((vec![fused.into()], self.split_rows(fused, cols, rows)?));
        }
        let matrices: Vec<Matrix<'a>> = parts
            .iter()
            .zip(rows)
            .map(|(name, n)| self.matrix(name, cols, n))
            .collect::<Result<_, _>>()?;
        let matrices = matrices.try_into().expect("one matrix per part");
        Ok((parts.map(String::from).into(), matrices))
    }

    /// A 3-D weight of `count` matrices with `cols` inputs and `rows`
    /// outputs each.
    pub fn experts(
        &self,
        name: &str,
        cols: usize,
        rows: usize,
        count: usize,
    ) -> Result<Experts<'a>, LoadError> {
        let t = self.tensor(name)?;
        if t.dims != [cols as u64, rows as u64, count as u64] {
            return Err(LoadError(format!(
                "{name} has shape {:?}, expected [{cols}, {rows}, {count}]",
                t.dims
            )));
        }
        let data = self.file.tensor_data(t);
        Ok(Experts {
            ty: t.ty,
            data,
            rows,
            cols,
            stride: data.len() / count,
        })
    }

    /// A small tensor dequantized to f32, checked to hold `len` values.
    pub fn vector(&self, name: &str, len: usize) -> Result<Vec<f32>, LoadError> {
        let t = self.tensor(name)?;
        if t.elements() != len as u64 {
            return Err(LoadError(format!(
                "{name} has {} values, expected {len}",
                t.elements()
            )));
        }
        let mut out = vec![0.0; len];
        dequantize(t.ty, self.file.tensor_data(t), &mut out)
            .map_err(|e| LoadError(format!("{name}: {e}")))?;
        Ok(out)
    }

    /// [`Loader::vector`] for a tensor the file may leave out.
    pub fn optional_vector(&self, name: &str, len: usize) -> Result<Option<Vec<f32>>, LoadError> {
        match self.header().tensor(name) {
            Some(_) => self.vector(name, len).map(Some),
            None => Ok(None),
        }
    }

    /// A per-layer array hyperparameter of exactly `len` values.
    pub fn array<T>(
        &self,
        key: &str,
        len: usize,
        item: impl Fn(&Value) -> Option<T>,
    ) -> Result<Vec<T>, LoadError> {
        let items = self
            .hparam(key)?
            .as_array()
            .filter(|a| a.len() == len)
            .ok_or_else(|| LoadError(format!("{key} is not an array of {len} values")))?;
        items
            .iter()
            .map(|v| item(v).ok_or_else(|| LoadError(format!("{key} has an invalid value"))))
            .collect()
    }

    /// A per-layer integer hyperparameter, stored either as an array of
    /// `len` values or as one value for every layer.
    pub fn usizes(&self, key: &str, len: usize) -> Result<Vec<usize>, LoadError> {
        match self.hparam(key)?.as_array() {
            Some(_) => self.array(key, len, |v| v.as_u64().map(|n| n as usize)),
            None => Ok(vec![self.usize(key)?; len]),
        }
    }

    /// The gated feed-forward of layer `i`, under the usual tensor names.
    pub fn swiglu(&self, i: usize, d: usize, n_ff: usize) -> Result<SwiGlu<'a>, LoadError> {
        Ok(SwiGlu {
            gate: self.matrix(&format!("blk.{i}.ffn_gate.weight"), d, n_ff)?,
            up: self.matrix(&format!("blk.{i}.ffn_up.weight"), d, n_ff)?,
            down: self.matrix(&format!("blk.{i}.ffn_down.weight"), n_ff, d)?,
            activation: Activation::Silu,
            folding: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use kinetic_gguf::{Gguf, TensorInfo, TensorSource, TensorType, Value};

    use super::{block_of, Loader};

    struct Header(Gguf);

    impl TensorSource for Header {
        fn header(&self) -> &Gguf {
            &self.0
        }

        fn tensor_data(&self, _: &TensorInfo) -> &[u8] {
            &[0; 4]
        }
    }

    fn file(metadata: Vec<(String, Value)>, names: &[&str]) -> Header {
        Header(Gguf {
            version: 3,
            alignment: 32,
            data_offset: 0,
            metadata,
            tensors: names
                .iter()
                .map(|&name| TensorInfo {
                    name: name.into(),
                    dims: vec![1],
                    ty: TensorType::F32,
                    offset: 0,
                    size: 4,
                })
                .collect(),
        })
    }

    #[test]
    fn check_all_read_names_what_was_left() {
        let file = file(
            vec![
                ("general.architecture".into(), Value::String("x".into())),
                ("x.read".into(), Value::U32(1)),
                ("x.left".into(), Value::U32(2)),
            ],
            &["a", "b"],
        );
        let l = Loader::new(&file);
        l.usize("read").unwrap();
        l.vector("a", 1).unwrap();
        let err = l.check_all_read(&[]).unwrap_err().0;
        assert!(err.ends_with(": left, b"), "{err}");
        l.check_all_read(&["left", "b"]).unwrap();
    }

    #[test]
    fn weight_scales_are_refused() {
        let plain = file(
            Vec::new(),
            &["blk.0.attn_q.weight", "blk.0.layer_output_scale.weight"],
        );
        assert!(Loader::new(&plain).refuse_weight_scales().is_ok());
        for name in [
            "blk.0.attn_q.scale",
            "blk.3.ffn_up_exps.input_scale",
            "blk.0.attn_k.k_scale",
            "output.scale",
        ] {
            let scaled = file(Vec::new(), &["blk.0.attn_q.weight", name]);
            let err = Loader::new(&scaled).refuse_weight_scales().unwrap_err();
            assert!(err.0.contains(name), "{}", err.0);
        }
    }

    #[test]
    fn layer_tensors_name_their_block() {
        assert_eq!(block_of("blk.12.ffn_up_exps.weight"), Some(12));
        assert_eq!(block_of("token_embd.weight"), None);
        assert_eq!(block_of("blk.x.attn_q.weight"), None);
    }
}
