// GGUF header parser: port of ui/models.py `_gguf_parse_py` (Python), over a C ABI
// so the Python gateway can call it via ctypes (stdlib only, no PyO3).
// Status: 0 ok, 1 short buffer (IndexError), 2 bad magic (ValueError),
// 3 unknown kv type in *aux (KeyError), 4 bad alignment type, 5 alignment == 0,
// 6 array nesting too deep (RecursionError).

use std::os::raw::c_int;

#[derive(Debug)]
enum Err {
    Short,
    BadMagic,
    Unknown(u32),
    BadAlign(u32),
    ZeroAlign,
    TooDeep,
}

struct Rd<'a> {
    b: &'a [u8],
    o: usize,
}
impl<'a> Rd<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], Err> {
        let end = self.o.checked_add(n).ok_or(Err::Short)?;
        if end > self.b.len() {
            return Err(Err::Short);
        }
        let s = &self.b[self.o..end];
        self.o = end;
        Ok(s)
    }
    fn u8v(&mut self) -> Result<u8, Err> {
        Ok(self.take(1)?[0])
    }
    fn u16v(&mut self) -> Result<u16, Err> {
        let s = self.take(2)?;
        Ok(u16::from_le_bytes([s[0], s[1]]))
    }
    fn u32v(&mut self) -> Result<u32, Err> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }
    fn u64v(&mut self) -> Result<u64, Err> {
        let s = self.take(8)?;
        Ok(u64::from_le_bytes(s.try_into().unwrap()))
    }
    fn f32v(&mut self) -> Result<f32, Err> {
        Ok(f32::from_bits(self.u32v()?))
    }
    fn f64v(&mut self) -> Result<f64, Err> {
        Ok(f64::from_bits(self.u64v()?))
    }
    fn rstr(&mut self) -> Result<String, Err> {
        let n = usize::try_from(self.u64v()?).map_err(|_| Err::Short)?;
        let s = self.take(n)?;
        Ok(String::from_utf8_lossy(s).into_owned())
    }
}

#[derive(Clone)]
enum Val {
    U(u64),
    I(i64),
    F(f64),
    B(bool),
    S(String),
}

fn scalar_size(t: u32) -> Option<usize> {
    Some(match t {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        10..=12 => 8,
        _ => return None,
    })
}

/// Returns None for arrays (matching Python, which discards them). Depth is
/// capped near Python's recursion limit so a crafted header nesting arrays
/// thousands deep errors instead of overflowing the stack.
fn rval(r: &mut Rd, t: u32) -> Result<Option<Val>, Err> {
    rval_d(r, t, 0)
}

fn rval_d(r: &mut Rd, t: u32, depth: u32) -> Result<Option<Val>, Err> {
    if depth > 1000 {
        return Err(Err::TooDeep);
    }
    Ok(Some(match t {
        0 => Val::U(r.u8v()? as u64),
        1 => Val::I(r.u8v()? as i8 as i64),
        2 => Val::U(r.u16v()? as u64),
        3 => Val::I(r.u16v()? as i16 as i64),
        4 => Val::U(r.u32v()? as u64),
        5 => Val::I(r.u32v()? as i32 as i64),
        6 => Val::F(r.f32v()? as f64),
        7 => Val::B(r.u8v()? != 0),
        8 => Val::S(r.rstr()?),
        9 => {
            let at = r.u32v()?;
            let n = r.u64v()?;
            if let Some(sz) = scalar_size(at) {
                let skip = (sz as u64).checked_mul(n).ok_or(Err::Short)?;
                r.take(usize::try_from(skip).map_err(|_| Err::Short)?)?;
            } else {
                for _ in 0..n {
                    rval_d(r, at, depth + 1)?;
                }
            }
            return Ok(None);
        }
        10 => Val::U(r.u64v()?),
        11 => Val::I(r.u64v()? as i64),
        12 => Val::F(r.f64v()?),
        _ => return Err(Err::Unknown(t)),
    }))
}

fn esc(out: &mut Vec<u8>, s: &str) {
    out.push(b'"');
    // Fast path: clean ASCII-ish names (the overwhelming majority) copy verbatim.
    if s.bytes().all(|b| b >= 0x20 && b != b'"' && b != b'\\') {
        out.extend_from_slice(s.as_bytes());
        out.push(b'"');
        return;
    }
    for c in s.chars() {
        match c {
            '"' => out.extend_from_slice(b"\\\""),
            '\\' => out.extend_from_slice(b"\\\\"),
            '\n' => out.extend_from_slice(b"\\n"),
            '\r' => out.extend_from_slice(b"\\r"),
            '\t' => out.extend_from_slice(b"\\t"),
            c if (c as u32) < 0x20 => {
                out.extend_from_slice(format!("\\u{:04x}", c as u32).as_bytes())
            }
            c => {
                let mut buf = [0u8; 4];
                out.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
            }
        }
    }
    out.push(b'"');
}

fn num_f64(out: &mut Vec<u8>, v: f64) {
    if v.is_nan() {
        out.extend_from_slice(b"NaN");
    } else if v.is_infinite() {
        out.extend_from_slice(if v > 0.0 { b"Infinity" } else { b"-Infinity" });
    } else {
        out.extend_from_slice(format!("{}", v).as_bytes());
    }
}

fn push_u64(out: &mut Vec<u8>, mut x: u64) {
    let mut buf = [0u8; 20];
    let mut i = 20;
    loop {
        i -= 1;
        buf[i] = b'0' + (x % 10) as u8;
        x /= 10;
        if x == 0 {
            break;
        }
    }
    out.extend_from_slice(&buf[i..]);
}

fn push_i64(out: &mut Vec<u8>, x: i64) {
    if x < 0 {
        out.push(b'-');
        push_u64(out, x.unsigned_abs());
    } else {
        push_u64(out, x as u64);
    }
}

fn val_json(out: &mut Vec<u8>, v: &Val) {
    match v {
        Val::U(x) => push_u64(out, *x),
        Val::I(x) => push_i64(out, *x),
        Val::F(x) => num_f64(out, *x),
        Val::B(x) => out.extend_from_slice(if *x { b"true" } else { b"false" }),
        Val::S(s) => esc(out, s),
    }
}

fn parse(buf: &[u8]) -> Result<Vec<u8>, Err> {
    // Python: bytes(buf[:4]) != b"GGUF" -> ValueError, even for len < 4.
    if buf.len() < 4 || &buf[..4] != b"GGUF" {
        return Err(Err::BadMagic);
    }
    let mut r = Rd { b: buf, o: 4 };
    r.u32v()?; // version
    let nt = r.u64v()?;
    let nkv = r.u64v()?;
    // Insertion-ordered meta (Vec + index; later duplicate keys overwrite earlier).
    let mut meta: Vec<(String, Val)> = Vec::new();
    let mut index: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    for _ in 0..nkv {
        let k = r.rstr()?;
        let t = r.u32v()?;
        let v = rval(&mut r, t)?;
        if let Some(v) = v {
            if !k.starts_with("tokenizer.") {
                match index.get(&k) {
                    Some(&i) => meta[i].1 = v,
                    None => {
                        index.insert(k.clone(), meta.len());
                        meta.push((k, v));
                    }
                }
            }
        }
    }
    let mut out: Vec<u8> = Vec::with_capacity(buf.len() / 4 + 64);
    out.extend_from_slice(b"{\"meta\":{");
    for (i, (k, v)) in meta.iter().enumerate() {
        if i > 0 {
            out.push(b',');
        }
        esc(&mut out, k);
        out.push(b':');
        val_json(&mut out, v);
    }
    out.extend_from_slice(b"},\"tensors\":[");
    for i in 0..nt {
        let name = r.rstr()?;
        let ndims = r.u32v()?;
        for _ in 0..ndims {
            r.u64v()?;
        }
        r.u32v()?; // type
        let off = r.u64v()?;
        if i > 0 {
            out.push(b',');
        }
        out.push(b'[');
        esc(&mut out, &name);
        out.extend_from_slice(b",");
        push_u64(&mut out, off);
        out.push(b']');
    }
    // general.alignment (default 32), as in the Python original. Python ints
    // floor-divide; bools are ints; integral floats take the int path.
    enum Al {
        Int(i128),
        Float(f64),
    }
    let al = match meta.iter().find(|(k, _)| k == "general.alignment") {
        None => Al::Int(32),
        Some((_, Val::U(x))) => Al::Int(*x as i128),
        Some((_, Val::I(x))) => Al::Int(*x as i128),
        Some((_, Val::B(x))) => Al::Int(*x as i128),
        Some((_, Val::F(x))) if x.fract() == 0.0 && x.abs() < 9.0e15 => Al::Int(*x as i128),
        Some((_, Val::F(x))) => Al::Float(*x),
        Some((_, Val::S(_))) => return Err(Err::BadAlign(8)),
    };
    out.extend_from_slice(b"],\"start\":");
    match al {
        Al::Int(a) => {
            if a == 0 {
                return Err(Err::ZeroAlign);
            }
            let num = r.o as i128 + a - 1;
            let mut q = num / a;
            if num % a != 0 && ((num < 0) != (a < 0)) {
                q -= 1; // truncating -> floor division, like Python
            }
            let start = q * a;
            if start < 0 {
                out.extend_from_slice(b"-");
                push_u64(&mut out, start.unsigned_abs() as u64);
            } else {
                push_u64(&mut out, start as u64);
            }
        }
        Al::Float(a) => {
            if a == 0.0 {
                return Err(Err::ZeroAlign);
            }
            let start = ((r.o as f64 + a - 1.0) / a).floor() * a;
            num_f64(&mut out, start);
        }
    }
    out.extend_from_slice(b"}");
    Ok(out)
}

/// Parse a GGUF header; on success `*out` points to a `coli_gguf_free`-owned
/// buffer (see the status codes at the top of this file).
///
/// # Safety
/// `buf` must be readable for `len` bytes; `out`, `out_len`, `out_cap` and
/// `aux` must be valid, writable pointers.
#[no_mangle]
pub unsafe extern "C" fn coli_gguf_parse(
    buf: *const u8,
    len: usize,
    out: *mut *const u8,
    out_len: *mut usize,
    out_cap: *mut usize,
    aux: *mut i64,
) -> c_int {
    let slice: &[u8] = if buf.is_null() || len == 0 {
        &[]
    } else {
        std::slice::from_raw_parts(buf, len)
    };
    match parse(slice) {
        Ok(mut v) => {
            v.shrink_to_fit();
            let (ptr, l, cap) = (v.as_ptr(), v.len(), v.capacity());
            std::mem::forget(v);
            *out = ptr;
            *out_len = l;
            *out_cap = cap;
            0
        }
        Err(Err::Short) => 1,
        Err(Err::BadMagic) => 2,
        Err(Err::Unknown(t)) => {
            *aux = t as i64;
            3
        }
        Err(Err::BadAlign(t)) => {
            *aux = t as i64;
            4
        }
        Err(Err::ZeroAlign) => 5,
        Err(Err::TooDeep) => 6,
    }
}

/// Release a buffer returned by `coli_gguf_parse`.
///
/// # Safety
/// `p` must come from `coli_gguf_parse` with the same `len`/`cap` it reported,
/// and must not be used afterwards.
#[no_mangle]
pub unsafe extern "C" fn coli_gguf_free(p: *mut u8, len: usize, cap: usize) {
    if !p.is_null() && cap > 0 {
        drop(Vec::from_raw_parts(p, len, cap));
    }
}
