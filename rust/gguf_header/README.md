# coli_gguf — optional Rust accelerator for GGUF header parsing

The Models page (`ui/models.py`) parses GGUF headers — metadata kv and the
tensor table — to size every variant of every repo it lists. The reference
implementation is the pure-Python `_gguf_parse_py` in `ui/models.py`
(standard library only, kept as the fallback and the spec).

This crate is a port of that function, checked against it case by case
(truncation sweep included, see `c/tests/test_gguf_parse_rust.py`). It is
loaded through a plain C ABI with `ctypes` (no PyO3, no pip dependencies)
when the shared library is present, and ranks nowhere near the inference
hot path: the engines in `c/` are already C/SIMD/CUDA and are untouched.
On a synthetic 3,000-tensor header corpus the Rust parse measured
~7–10× the Python one, most of the remaining time being `json.loads`
materialising the same Python objects the caller needs anyway.

## Build (optional)

```bash
cd rust/gguf_header
cargo build --release
```

`ui/models.py` then finds `target/release/libcoli_gguf.so`
(`.dylib` on macOS, `coli_gguf.dll` on Windows) automatically, or wherever
`COLI_GGUF_RS` points (a directory containing the library, or the library
file itself). Without it, everything works exactly as before.

## Interface

```c
int  coli_gguf_parse(const uint8_t* buf, size_t len,
                     const uint8_t** out, size_t* out_len, size_t* out_cap,
                     int64_t* aux);
void coli_gguf_free(uint8_t* p, size_t len, size_t cap);
```

Success returns JSON `{"meta":{...},"tensors":[[name,offset],...],"start":N}`
with the Python function's exact semantics (array kv dropped,
`tokenizer.*` kv dropped, UTF-8 replacement decoding, alignment rounding).
Status codes mirror the Python exceptions: 1 = `IndexError` (short buffer),
2 = `ValueError` (bad magic), 3 = `KeyError` (unknown kv type, in `*aux`),
4 = `TypeError` (non-numeric alignment), 5 = `ZeroDivisionError`,
6 = `RecursionError` (array nesting past ~1000, as in Python).
