"""The optional Rust GGUF header parser (rust/gguf_header) must behave exactly like the
pure-Python reference `_gguf_parse_py` in ui/models.py: same meta (array and tokenizer.*
kv dropped), same tensor table, same data start, same exceptions. Without a built
library the wrapper falls back to the Python parser and these tests still pass (the
Rust-specific one is skipped)."""
import importlib.util
import math
import struct
import sys
import unittest
from pathlib import Path

C = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(C))
spec = importlib.util.spec_from_file_location("gguf_rust_models", C.parent / "ui/models.py")
models = importlib.util.module_from_spec(spec)
spec.loader.exec_module(models)


def s(x):
    b = x.encode() if isinstance(x, str) else x
    return struct.pack("<Q", len(b)) + b


FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def kv(k, t, val):
    out = s(k) + struct.pack("<I", t)
    if t == 8:
        return out + s(val)
    if t == 9:
        at, vals = val
        out += struct.pack("<IQ", at, len(vals))
        for v in vals:
            out += s(v) if at == 8 else struct.pack(FMT[at], v)
        return out
    return out + struct.pack(FMT[t], val)


def build(kvs, tensors):
    tb = b""
    for name, dims, ty, off in tensors:
        tb += s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        tb += struct.pack("<IQ", ty, off)
    return b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs)) + b"".join(kvs) + tb


def all_scalars():
    return build(
        [kv("a.u8", 0, 255), kv("a.i8", 1, -128), kv("a.u16", 2, 65535), kv("a.i16", 3, -32768),
         kv("a.u32", 4, 4294967295), kv("a.i32", 5, -2147483648), kv("a.f32", 6, 1.5),
         kv("a.boolt", 7, True), kv("a.boolf", 7, False), kv("a.str", 8, "héllo \"q\" \\ \x01\x1f"),
         kv("a.u64", 10, 18446744073709551615), kv("a.i64", 11, -9223372036854775808),
         kv("a.f64", 12, -0.25), kv("a.f32nan", 6, float("nan")), kv("a.inf", 12, float("inf")),
         kv("a.ninf", 12, float("-inf")), kv("general.alignment", 4, 32),
         kv("general.architecture", 8, "qwen3"), kv("tokenizer.ggml.tokens", 9, (8, ["a", "b"])),
         kv("arr.nums", 9, (4, [1, 2, 3])), kv("arr.strs", 9, (8, ["x"])),
         kv("dup", 4, 1), kv("dup", 4, 2)],
        [("w", [2, 3], 5, 0), ("e", [], 0, 12345)])


def outcome(fn, buf):
    try:
        return ("ok", fn(buf))
    except BaseException as e:      # noqa: BLE001 - comparing exception identity is the point
        return ("err", type(e), getattr(e, "args", ()))


def same(a, b):
    if a == b:
        return True
    return repr(a) == repr(b)       # NaN != NaN; float specials compare by repr


def nested_array_kv(depth):
    payload = struct.pack("<IQ", 4, 1) + struct.pack("<I", 7)
    for _ in range(depth):
        payload = struct.pack("<IQ", 9, 1) + payload
    return s("k") + struct.pack("<I", 9) + payload


class ParityTest(unittest.TestCase):
    def check(self, buf):
        self.assertTrue(same(outcome(models._gguf_parse_py, buf), outcome(models._gguf_parse, buf)),
                        "wrapper disagrees with the Python reference")

    def test_cases(self):
        cases = {
            "empty": build([], []),
            "all-scalars": all_scalars(),
            "align-64": build([kv("general.alignment", 4, 64)], [("t", [1], 0, 0)]),
            "align-float": build([kv("general.alignment", 6, 16.0)], [("t", [1], 0, 0)]),
            "align-float-frac": build([kv("general.alignment", 6, 3.5)], [("t", [1], 0, 0)]),
            "align-bool": build([kv("general.alignment", 7, True)], [("t", [1], 0, 0)]),
            "align-neg": build([kv("general.alignment", 5, -32)], [("t", [1], 0, 0)]),
            "align-zero": build([kv("general.alignment", 4, 0)], [("t", [1], 0, 0)]),
            "align-str": build([kv("general.alignment", 8, "x")], [("t", [1], 0, 0)]),
            "bad-magic": b"GGUX" + all_scalars()[4:],
            "short": b"GGU",
            "unknown-type": build([s("k") + struct.pack("<I", 42) + b"\x00" * 8], []),
            "array-unknown-elem": build([s("k") + struct.pack("<IQ", 9, 42) + struct.pack("<Q", 1) + b"\x00" * 8], []),
            "nested-array-100": build([nested_array_kv(100)], []),
            "nested-array-too-deep": build([nested_array_kv(3000)], []),
            "big": build([kv(f"key.{i}", 5, i) for i in range(200)] + [kv("general.alignment", 4, 32)],
                         [(f"blk.{i}.attn.weight", [1024, 4096], 4, i * 8192) for i in range(3000)]),
        }
        for name, buf in cases.items():
            with self.subTest(case=name):
                self.check(buf)

    def test_truncation_sweep(self):
        buf = all_scalars()
        for n in range(len(buf) + 1):
            with self.subTest(length=n):
                self.check(buf[:n])

    def test_bytearray_input(self):
        buf = bytearray(all_scalars())
        self.assertTrue(same(outcome(models._gguf_parse_py, bytes(buf)), outcome(models._gguf_parse, buf)))

    def test_meta_semantics(self):
        meta, tensors, start = models._gguf_parse(all_scalars())
        self.assertNotIn("arr.nums", meta)                 # arrays are dropped
        self.assertNotIn("tokenizer.ggml.tokens", meta)    # tokenizer.* is dropped
        self.assertEqual(meta["dup"], 2)                   # later duplicate wins
        self.assertTrue(math.isnan(meta["a.f32nan"]))
        self.assertEqual(meta["a.inf"], float("inf"))
        self.assertEqual(tensors, [("w", 0), ("e", 12345)])
        self.assertEqual(start % 32, 0)


class RustLoadedTest(unittest.TestCase):
    def test_rust_library_is_used_when_built(self):
        if models._gguf_rs_load() is None:
            self.skipTest("libcoli_gguf not built (cargo build --release in rust/gguf_header)")
        meta, tensors, _ = models._gguf_parse(all_scalars())
        self.assertEqual(meta["general.architecture"], "qwen3")
        self.assertEqual(len(tensors), 2)


if __name__ == "__main__":
    unittest.main()
