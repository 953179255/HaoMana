//! GGUF reader for HaoMana.
//!
//! Self-contained parser: header, metadata KVs, tensor table, mmap-backed
//! tensor data. Format reference: ggml GGUF v2/v3 specification.
//! No upstream source is copied; only the on-disk layout is implemented.

pub mod dequant;
pub mod tokenizer;

use memmap2::Mmap;
use std::collections::BTreeMap;
use std::fmt;
use std::fs::File;
use std::path::{Path, PathBuf};

pub const GGUF_MAGIC: u32 = 0x4655_4747; // "GGUF" little-endian

#[derive(Debug)]
pub enum GgufError {
    Io(std::io::Error),
    BadMagic(u32),
    UnsupportedVersion(u32),
    UnexpectedEof,
    BadValueType(u32),
    BadUtf8,
    MissingTensor(String),
}

impl fmt::Display for GgufError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GgufError::Io(e) => write!(f, "io error: {e}"),
            GgufError::BadMagic(m) => write!(f, "not a GGUF file (magic 0x{m:08x})"),
            GgufError::UnsupportedVersion(v) => write!(f, "unsupported GGUF version {v}"),
            GgufError::UnexpectedEof => write!(f, "unexpected end of file while parsing"),
            GgufError::BadValueType(t) => write!(f, "unknown metadata value type {t}"),
            GgufError::BadUtf8 => write!(f, "invalid utf-8 in GGUF string"),
            GgufError::MissingTensor(n) => write!(f, "tensor not found: {n}"),
        }
    }
}

impl std::error::Error for GgufError {}

impl From<std::io::Error> for GgufError {
    fn from(e: std::io::Error) -> Self {
        GgufError::Io(e)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum MetaValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<MetaValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl MetaValue {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            MetaValue::U8(v) => Some(v as u64),
            MetaValue::U16(v) => Some(v as u64),
            MetaValue::U32(v) => Some(v as u64),
            MetaValue::U64(v) => Some(v),
            MetaValue::I8(v) if v >= 0 => Some(v as u64),
            MetaValue::I16(v) if v >= 0 => Some(v as u64),
            MetaValue::I32(v) if v >= 0 => Some(v as u64),
            MetaValue::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            MetaValue::I8(v) => Some(v as i64),
            MetaValue::I16(v) => Some(v as i64),
            MetaValue::I32(v) => Some(v as i64),
            MetaValue::I64(v) => Some(v),
            MetaValue::U8(v) => Some(v as i64),
            MetaValue::U16(v) => Some(v as i64),
            MetaValue::U32(v) => Some(v as i64),
            MetaValue::U64(v) => i64::try_from(v).ok(),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            MetaValue::F32(v) => Some(v as f64),
            MetaValue::F64(v) => Some(v),
            _ => self.as_i64().map(|v| v as f64),
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            MetaValue::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            MetaValue::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[MetaValue]> {
        match self {
            MetaValue::Array(a) => Some(a),
            _ => None,
        }
    }

    /// Number of elements for arrays, 1 for scalars.
    pub fn len(&self) -> usize {
        match self {
            MetaValue::Array(a) => a.len(),
            _ => 1,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub offset: u64,
    /// Absolute offset from the start of the mapped file (tensor data section + offset).
    pub abs_offset: u64,
    pub n_elements: u64,
}

impl TensorInfo {
    /// Bytes on disk for this tensor, when the element size is known.
    pub fn byte_size(&self) -> Option<u64> {
        let blck = ggml_blck_size(self.ggml_type) as u64;
        let ty_size = ggml_type_size(self.ggml_type)? as u64;
        if blck == 0 || self.n_elements % blck != 0 {
            return None;
        }
        Some(self.n_elements / blck * ty_size)
    }
}

/// ggml tensor types we care about in HaoMana (values from ggml.h).
pub mod types {
    pub const F32: u32 = 0;
    pub const F16: u32 = 1;
    pub const Q4_0: u32 = 2;
    pub const Q4_1: u32 = 3;
    pub const Q5_0: u32 = 6;
    pub const Q5_1: u32 = 7;
    pub const Q8_0: u32 = 8;
    pub const Q8_1: u32 = 9;
    pub const Q2_K: u32 = 10;
    pub const Q3_K: u32 = 11;
    pub const Q4_K: u32 = 12;
    pub const Q5_K: u32 = 13;
    pub const Q6_K: u32 = 14;
    pub const Q8_K: u32 = 15;
    pub const IQ2_XXS: u32 = 16;
    pub const IQ2_XS: u32 = 17;
    pub const IQ3_XXS: u32 = 18;
    pub const IQ1_S: u32 = 19;
    pub const IQ4_NL: u32 = 20;
    pub const IQ3_S: u32 = 21;
    pub const IQ2_S: u32 = 22;
    pub const IQ4_XS: u32 = 23;
    pub const I8: u32 = 24;
    pub const I16: u32 = 25;
    pub const I32: u32 = 26;
    pub const I64: u32 = 27;
    pub const F64: u32 = 28;
    pub const IQ1_M: u32 = 29;
    pub const BF16: u32 = 30;
    pub const TQ1_0: u32 = 34;
    pub const TQ2_0: u32 = 35;
    pub const MXFP4: u32 = 39;
}

/// ggml_blck_size for every type we know; 0 = unknown.
pub fn ggml_blck_size(ty: u32) -> u32 {
    match ty {
        types::F32 | types::F16 | types::BF16 | types::F64 | types::I8 | types::I16
        | types::I32 | types::I64 => 1,
        types::Q4_0 | types::Q4_1 | types::Q5_0 | types::Q5_1 | types::Q8_0 | types::Q8_1
        | types::IQ4_NL => 32,
        types::Q2_K | types::Q3_K | types::Q4_K | types::Q5_K | types::Q6_K | types::Q8_K
        | types::IQ2_XXS | types::IQ2_XS | types::IQ3_XXS | types::IQ1_S | types::IQ3_S
        | types::IQ2_S | types::IQ4_XS | types::IQ1_M => 256,
        types::TQ1_0 | types::TQ2_0 => 256,
        types::MXFP4 => 32,
        _ => 0,
    }
}

/// ggml_type_size (bytes per block) for every type we know; None = unknown.
pub fn ggml_type_size(ty: u32) -> Option<u32> {
    Some(match ty {
        types::F32 => 4,
        types::F16 => 2,
        types::BF16 => 2,
        types::F64 => 8,
        types::I8 => 1,
        types::I16 => 2,
        types::I32 => 4,
        types::I64 => 8,
        types::Q4_0 => 18,
        types::Q4_1 => 20,
        types::Q5_0 => 22,
        types::Q5_1 => 24,
        types::Q8_0 => 34,
        types::Q8_1 => 36,
        types::Q2_K => 84,
        types::Q3_K => 110,
        types::Q4_K => 144,
        types::Q5_K => 176,
        types::Q6_K => 210,
        types::Q8_K => 292,
        types::IQ2_XXS => 66,
        types::IQ2_XS => 74,
        types::IQ3_XXS => 98,
        types::IQ1_S => 50,
        types::IQ4_NL => 18,
        types::IQ3_S => 110,
        types::IQ2_S => 82,
        types::IQ4_XS => 136,
        types::IQ1_M => 56,
        types::TQ1_0 => 54,
        types::TQ2_0 => 66,
        types::MXFP4 => 17,
        _ => return None,
    })
}

pub fn is_quant_block_type(ty: u32) -> bool {
    ggml_blck_size(ty) > 1
}

fn align_up(v: u64, alignment: u64) -> u64 {
    if alignment == 0 {
        return v;
    }
    v.div_ceil(alignment) * alignment
}

#[derive(Debug)]
pub struct Gguf {
    mmap: Mmap,
    path: PathBuf,
    pub version: u32,
    pub metadata: BTreeMap<String, MetaValue>,
    pub tensors: Vec<TensorInfo>,
    pub alignment: u64,
    pub data_offset: u64,
    pub file_size: u64,
}

impl Gguf {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, GgufError> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path)?;
        let file_size = file.metadata()?.len();
        // SAFETY: the file is not mutated while mapped; callers treat it as read-only.
        let mmap = unsafe { Mmap::map(&file)? };
        let mut r = Reader::new(&mmap);
        let magic = r.u32()?;
        if magic != GGUF_MAGIC {
            return Err(GgufError::BadMagic(magic));
        }
        let version = r.u32()?;
        if !(2..=3).contains(&version) {
            return Err(GgufError::UnsupportedVersion(version));
        }
        let tensor_count = r.u64()? as usize;
        let kv_count = r.u64()? as usize;

        let mut metadata = BTreeMap::new();
        for _ in 0..kv_count {
            let key = r.string()?;
            let value = r.value()?;
            metadata.insert(key, value);
        }

        let mut tensors = Vec::with_capacity(tensor_count);
        for _ in 0..tensor_count {
            let name = r.string()?;
            let n_dims = r.u32()? as usize;
            if n_dims > 8 {
                return Err(GgufError::UnexpectedEof);
            }
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(r.u64()?);
            }
            let ggml_type = r.u32()?;
            let offset = r.u64()?;
            let n_elements = dims.iter().product::<u64>();
            tensors.push(TensorInfo {
                name,
                dims,
                ggml_type,
                offset,
                abs_offset: 0,
                n_elements,
            });
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(MetaValue::as_u64)
            .unwrap_or(32);
        let data_offset = align_up(r.pos as u64, alignment);
        for t in &mut tensors {
            t.abs_offset = data_offset + t.offset;
        }

        Ok(Gguf {
            mmap,
            path,
            version,
            metadata,
            tensors,
            alignment,
            data_offset,
            file_size,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn metadata(&self, key: &str) -> Option<&MetaValue> {
        self.metadata.get(key)
    }

    pub fn str(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).and_then(MetaValue::as_str)
    }

    pub fn u32(&self, key: &str) -> Option<u32> {
        self.metadata
            .get(key)
            .and_then(MetaValue::as_u64)
            .map(|v| v as u32)
    }

    pub fn u64(&self, key: &str) -> Option<u64> {
        self.metadata.get(key).and_then(MetaValue::as_u64)
    }

    pub fn f32(&self, key: &str) -> Option<f32> {
        self.metadata.get(key).and_then(MetaValue::as_f64).map(|v| v as f32)
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    pub fn tensor_required(&self, name: &str) -> Result<&TensorInfo, GgufError> {
        self.tensor(name).ok_or_else(|| GgufError::MissingTensor(name.to_string()))
    }

    /// Raw tensor bytes from the mapped file (no copy). Empty when the type is unknown.
    pub fn tensor_bytes(&self, t: &TensorInfo) -> &[u8] {
        let Some(size) = t.byte_size() else {
            return &[];
        };
        let start = t.abs_offset as usize;
        let end = start.saturating_add(size as usize);
        if end > self.mmap.len() {
            return &[];
        }
        &self.mmap[start..end]
    }

    pub fn raw(&self) -> &[u8] {
        &self.mmap
    }

    pub fn arch(&self) -> Option<&str> {
        self.str("general.architecture")
    }

    /// Key with architecture prefix, e.g. `key("block_count")` -> "<arch>.block_count".
    pub fn arch_key(&self, suffix: &str) -> Option<String> {
        let a = self.arch()?;
        Some(format!("{a}.{suffix}"))
    }

    pub fn arch_u32(&self, suffix: &str) -> Option<u32> {
        let k = self.arch_key(suffix)?;
        self.u32(&k)
    }

    pub fn arch_u64(&self, suffix: &str) -> Option<u64> {
        let k = self.arch_key(suffix)?;
        self.u64(&k)
    }

    pub fn arch_f32(&self, suffix: &str) -> Option<f32> {
        let k = self.arch_key(suffix)?;
        self.f32(&k)
    }

    /// Token strings from `tokenizer.ggml.tokens` (if present).
    pub fn tokenizer_tokens(&self) -> Option<Vec<String>> {
        let arr = self.metadata.get("tokenizer.ggml.tokens")?.as_array()?;
        let mut out = Vec::with_capacity(arr.len());
        for v in arr {
            out.push(v.as_str()?.to_string());
        }
        Some(out)
    }

    /// Token types from `tokenizer.ggml.token_type` (if present).
    pub fn tokenizer_token_types(&self) -> Option<Vec<i32>> {
        let arr = self.metadata.get("tokenizer.ggml.token_type")?.as_array()?;
        let mut out = Vec::with_capacity(arr.len());
        for v in arr {
            out.push(v.as_i64()? as i32);
        }
        Some(out)
    }
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Reader { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], GgufError> {
        if self.pos.checked_add(n).map_or(true, |end| end > self.buf.len()) {
            return Err(GgufError::UnexpectedEof);
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8, GgufError> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, GgufError> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }

    fn u32(&mut self) -> Result<u32, GgufError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64, GgufError> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn i8(&mut self) -> Result<i8, GgufError> {
        Ok(self.u8()? as i8)
    }

    fn i16(&mut self) -> Result<i16, GgufError> {
        Ok(self.u16()? as i16)
    }

    fn i32(&mut self) -> Result<i32, GgufError> {
        Ok(self.u32()? as i32)
    }

    fn i64(&mut self) -> Result<i64, GgufError> {
        Ok(self.u64()? as i64)
    }

    fn f32(&mut self) -> Result<f32, GgufError> {
        Ok(f32::from_bits(self.u32()?))
    }

    fn f64(&mut self) -> Result<f64, GgufError> {
        Ok(f64::from_bits(self.u64()?))
    }

    fn string(&mut self) -> Result<String, GgufError> {
        let len = self.u64()? as usize;
        let bytes = self.take(len)?;
        String::from_utf8(bytes.to_vec()).map_err(|_| GgufError::BadUtf8)
    }

    fn value(&mut self) -> Result<MetaValue, GgufError> {
        let ty = self.u32()?;
        self.value_of(ty)
    }

    fn value_of(&mut self, ty: u32) -> Result<MetaValue, GgufError> {
        Ok(match ty {
            0 => MetaValue::U8(self.u8()?),
            1 => MetaValue::I8(self.i8()?),
            2 => MetaValue::U16(self.u16()?),
            3 => MetaValue::I16(self.i16()?),
            4 => MetaValue::U32(self.u32()?),
            5 => MetaValue::I32(self.i32()?),
            6 => MetaValue::F32(self.f32()?),
            7 => MetaValue::Bool(self.u8()? != 0),
            8 => MetaValue::String(self.string()?),
            9 => {
                let elem_ty = self.u32()?;
                let count = self.u64()? as usize;
                // Guard against absurd counts on corrupt files (each value >= 1 byte).
                if count > self.buf.len().saturating_sub(self.pos) {
                    return Err(GgufError::UnexpectedEof);
                }
                let mut items = Vec::with_capacity(count);
                for _ in 0..count {
                    items.push(self.value_of(elem_ty)?);
                }
                MetaValue::Array(items)
            }
            10 => MetaValue::U64(self.u64()?),
            11 => MetaValue::I64(self.i64()?),
            12 => MetaValue::F64(self.f64()?),
            other => return Err(GgufError::BadValueType(other)),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn push_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    fn build_minimal() -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes()); // tensors
        out.extend_from_slice(&4u64.to_le_bytes()); // kvs

        push_str(&mut out, "general.architecture");
        out.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut out, "qwen4");

        push_str(&mut out, "qwen4.block_count");
        out.extend_from_slice(&4u32.to_le_bytes());
        out.extend_from_slice(&40u32.to_le_bytes());

        push_str(&mut out, "tokenizer.ggml.tokens");
        out.extend_from_slice(&9u32.to_le_bytes()); // array
        out.extend_from_slice(&8u32.to_le_bytes()); // of strings
        out.extend_from_slice(&2u64.to_le_bytes());
        push_str(&mut out, "hi");
        push_str(&mut out, "there");

        push_str(&mut out, "qwen4.flag");
        out.extend_from_slice(&7u32.to_le_bytes());
        out.push(1);

        // tensor table: name, n_dims, dims, type, offset
        push_str(&mut out, "w");
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&32u64.to_le_bytes());
        out.extend_from_slice(&4u64.to_le_bytes());
        out.extend_from_slice(&types::F32.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());

        while out.len() % 32 != 0 {
            out.push(0);
        }
        for i in 0..128u32 {
            out.extend_from_slice(&(i as f32).to_le_bytes());
        }
        out
    }

    #[test]
    fn parses_minimal_gguf() {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        f.write_all(&build_minimal()).unwrap();
        f.flush().unwrap();
        let g = Gguf::open(f.path()).unwrap();
        assert_eq!(g.version, 3);
        assert_eq!(g.arch(), Some("qwen4"));
        assert_eq!(g.arch_u32("block_count"), Some(40));
        assert_eq!(g.tokenizer_tokens().unwrap(), vec!["hi", "there"]);
        assert_eq!(g.metadata("qwen4.flag"), Some(&MetaValue::Bool(true)));
        let t = g.tensor_required("w").unwrap();
        assert_eq!(t.dims, vec![32, 4]);
        let bytes = g.tensor_bytes(t);
        assert_eq!(bytes.len(), 128 * 4);
        let first = f32::from_le_bytes(bytes[0..4].try_into().unwrap());
        assert_eq!(first, 0.0);
        let last_idx = 127;
        let last = f32::from_le_bytes(bytes[last_idx * 4..last_idx * 4 + 4].try_into().unwrap());
        assert_eq!(last, 127.0);
    }

    #[test]
    fn rejects_non_gguf() {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        f.write_all(b"not a gguf file at all").unwrap();
        f.flush().unwrap();
        assert!(matches!(Gguf::open(f.path()), Err(GgufError::BadMagic(_))));
    }
}
