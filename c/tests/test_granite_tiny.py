"""The granite engine against a miniature Granite checkpoint it can check exactly.

A tiny GGUF (hidden 32, 2 layers, F32 tensors, the real tensor names and the
non-default multipliers/scale from the meta) plus a byte-level tokenizer.json
whose byte tokens are the byte values themselves, so the reference below can
tokenize by hand. The reference is modeling_granite.py in plain Python
(RMSNorm, NeoX RoPE, attention scale from the meta, residual/embedding/logit
multipliers); the engine is driven over the mux serve protocol and must
greedily produce the reference's tokens, on a fresh prompt and on a second
turn that reuses the KV prefix. Greedy margins are asserted in the reference,
so a different summation order (AVX2 FMA vs AVX1 mul+add vs SSE) cannot flip
an argmax silently: if a margin ever gets small the test data is wrong, not
the engine.
"""
import json
import math
import os
import random
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

C = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(C))

HID, LAYERS, HEADS, KVHEADS, HD, INTER = 32, 2, 4, 2, 8, 64
SCALE, EMB_S, RES_S, LOGIT_S, EPS, THETA = 0.05, 1.3, 0.7, 2.0, 1e-5, 10000.0
EOS = 257
SPECIALS = {"<|im_start|>": 256, "<|im_end|>": 257, "<think>": 258, "</think>": 259,
            "<tool_call>": 260, "</tool_call>": 261}


def _byte_unicode():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


B2U = _byte_unicode()
U2B = {v: k for k, v in B2U.items()}


def encode(text):
    ids, i = [], 0
    specials = sorted(SPECIALS.items(), key=lambda kv: -len(kv[0]))
    while i < len(text):
        hit = next(((s, v) for s, v in specials if text.startswith(s, i)), None)
        if hit:
            ids.append(hit[1])
            i += len(hit[0])
        else:
            b = text[i].encode("utf-8", "surrogateescape")
            ids.extend(b)
            i += 1
    return ids


def decode(ids):
    inv = {v: k for k, v in SPECIALS.items()}
    out = b""
    for t in ids:
        out += inv[t].encode() if t in inv else bytes([t])
    return out.decode("utf-8", "surrogateescape")


def _s(x):
    b = x.encode()
    return struct.pack("<Q", len(b)) + b


def write_gguf(path, weights):
    """weights: {tensor name: (dims ggml-order, flat floats row-major)}."""
    def kv_u32(k, v):
        return _s(k) + struct.pack("<I", 4) + struct.pack("<I", v)

    def kv_f32(k, v):
        return _s(k) + struct.pack("<I", 6) + struct.pack("<f", v)

    def kv_str(k, v):
        return _s(k) + struct.pack("<I", 8) + _s(v)

    kvs = [
        kv_str("general.architecture", "granite"),
        kv_str("general.name", "granite-tiny"),
        kv_u32("general.alignment", 32),
        kv_u32("granite.block_count", LAYERS),
        kv_u32("granite.embedding_length", HID),
        kv_u32("granite.attention.head_count", HEADS),
        kv_u32("granite.attention.head_count_kv", KVHEADS),
        kv_u32("granite.feed_forward_length", INTER),
        kv_u32("granite.vocab_size", 262),
        kv_u32("granite.context_length", 512),
        kv_u32("granite.rope.dimension_count", HD),
        kv_f32("granite.rope.freq_base", THETA),
        kv_f32("granite.attention.layer_norm_rms_epsilon", EPS),
        kv_f32("granite.attention.scale", SCALE),
        kv_f32("granite.embedding_scale", EMB_S),
        kv_f32("granite.residual_scale", RES_S),
        kv_f32("granite.logit_scale", LOGIT_S),
        kv_f32("general.sampling.temp", 0.7),
        kv_f32("general.sampling.top_p", 0.95),
        kv_u32("tokenizer.ggml.eos_token_id", EOS),
    ]
    names = list(weights)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(names), len(kvs)) + b"".join(kvs)
    infos = b""
    offset = 0
    blobs = []
    for name in names:
        dims, vals = weights[name]
        infos += _s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        infos += struct.pack("<I", 0) + struct.pack("<Q", offset)   # F32
        blob = struct.pack("<%df" % len(vals), *vals)
        blobs.append(blob)
        offset += (len(blob) + 31) & ~31
    data_start = (len(head) + len(infos) + 31) & ~31
    with open(path, "wb") as f:
        f.write(head + infos)
        f.write(b"\x00" * (data_start - len(head) - len(infos)))
        for blob in blobs:
            f.write(blob)
            f.write(b"\x00" * ((32 - len(blob) % 32) % 32))


def make_weights():
    rng = random.Random(1234)

    def mat(rows, cols, scale=0.4):
        return (cols, rows), [rng.gauss(0, scale) for _ in range(rows * cols)]

    def norm(n=HID):
        return (n,), [rng.gauss(1.0, 0.2) for _ in range(n)]

    w = {
        "token_embd.weight": mat(262, HID),
        "output.weight": mat(262, HID),
        "output_norm.weight": norm(),
    }
    for li in range(LAYERS):
        p = f"blk.{li}."
        w[p + "attn_norm.weight"] = norm()
        w[p + "attn_q.weight"] = mat(HEADS * HD, HID)
        w[p + "attn_k.weight"] = mat(KVHEADS * HD, HID)
        w[p + "attn_v.weight"] = mat(KVHEADS * HD, HID)
        w[p + "attn_output.weight"] = mat(HID, HEADS * HD)
        w[p + "ffn_norm.weight"] = norm()
        w[p + "ffn_gate.weight"] = mat(INTER, HID)
        w[p + "ffn_up.weight"] = mat(INTER, HID)
        w[p + "ffn_down.weight"] = mat(HID, INTER)
    return w


def write_tokenizer(path):
    vocab = {B2U[b]: b for b in range(256)}
    added = [{"id": v, "content": k, "single_word": False, "lstrip": False, "rstrip": False,
              "normalized": False, "special": k in ("<|im_start|>", "<|im_end|>")}
             for k, v in SPECIALS.items()]
    tok = {
        "version": "1.0", "truncation": None, "padding": None,
        "added_tokens": added,
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False,
                          "trim_offsets": True, "use_regex": True},
        "post_processor": {"type": "TemplateProcessing", "single": [], "pair": [], "special_tokens": []},
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
        "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
                  "end_of_word_suffix": None, "fuse_unk": False, "vocab": vocab, "merges": []},
    }
    Path(path).write_text(json.dumps(tok), encoding="utf-8")


# ------------------------------------------------------------ reference math

def _rmsnorm(x, w):
    inv = 1.0 / math.sqrt(sum(v * v for v in x) / len(x) + EPS)
    return [x[i] * inv * w[i] for i in range(len(x))]


def _matvec(W, dims, x):
    cols, rows = dims
    return [sum(W[o * cols + i] * x[i] for i in range(cols)) for o in range(rows)]


def _rope(vec, pos, heads):
    out = list(vec)
    half = HD // 2
    for h in range(heads):
        base = h * HD
        for i in range(half):
            ang = pos * (THETA ** (-(2 * i) / HD))
            c, s = math.cos(ang), math.sin(ang)
            a, b = vec[base + i], vec[base + i + half]
            out[base + i] = a * c - b * s
            out[base + i + half] = b * c + a * s
    return out


class Reference:
    def __init__(self, w):
        self.w = w
        self.kcache = [[] for _ in range(LAYERS)]
        self.vcache = [[] for _ in range(LAYERS)]

    def _layer(self, li, x, pos):
        w = self.w
        p = f"blk.{li}."
        h = _rmsnorm(x, w[p + "attn_norm.weight"][1])
        q = _rope(_matvec(w[p + "attn_q.weight"][1], w[p + "attn_q.weight"][0], h), pos, HEADS)
        k = _rope(_matvec(w[p + "attn_k.weight"][1], w[p + "attn_k.weight"][0], h), pos, KVHEADS)
        v = _matvec(w[p + "attn_v.weight"][1], w[p + "attn_v.weight"][0], h)
        self.kcache[li].append(k)
        self.vcache[li].append(v)
        group = HEADS // KVHEADS
        att = [0.0] * (HEADS * HD)
        for hd_i in range(HEADS):
            kvh = hd_i // group
            scores = []
            for t in range(pos + 1):
                kr = self.kcache[li][t]
                scores.append(sum(q[hd_i * HD + j] * kr[kvh * HD + j] for j in range(HD)) * SCALE)
            mx = max(scores)
            ex = [math.exp(s - mx) for s in scores]
            tot = sum(ex)
            for j in range(HD):
                att[hd_i * HD + j] = sum(ex[t] / tot * self.vcache[li][t][kvh * HD + j]
                                         for t in range(pos + 1))
        ao = _matvec(w[p + "attn_output.weight"][1], w[p + "attn_output.weight"][0], att)
        x = [x[i] + ao[i] * RES_S for i in range(HID)]
        h = _rmsnorm(x, w[p + "ffn_norm.weight"][1])
        gate = _matvec(w[p + "ffn_gate.weight"][1], w[p + "ffn_gate.weight"][0], h)
        up = _matvec(w[p + "ffn_up.weight"][1], w[p + "ffn_up.weight"][0], h)
        act = [(gv / (1.0 + math.exp(-gv))) * uv for gv, uv in zip(gate, up)]
        dn = _matvec(w[p + "ffn_down.weight"][1], w[p + "ffn_down.weight"][0], act)
        return [x[i] + dn[i] * RES_S for i in range(HID)]

    def logits(self, token_id, pos):
        w = self.w
        dims, vals = w["token_embd.weight"]
        cols = dims[0]
        x = [vals[token_id * cols + i] * EMB_S for i in range(HID)]
        for li in range(LAYERS):
            x = self._layer(li, x, pos)
        x = _rmsnorm(x, w["output_norm.weight"][1])
        odims, ovals = w["output.weight"]
        return [v / LOGIT_S for v in _matvec(ovals, odims, x)]

    def greedy(self, prompt_ids, max_new=8):
        out, margin = [], 1e9
        for pos, tid in enumerate(prompt_ids):
            lo = self.logits(tid, pos)
        for step in range(max_new):
            top = sorted(lo, reverse=True)
            margin = min(margin, top[0] - top[1])
            nt = lo.index(top[0])
            if nt == EOS:
                break
            out.append(nt)
            lo = self.logits(nt, len(prompt_ids) + step)
        return out, margin


# ------------------------------------------------------------------- the test

def _engine_binary():
    name = "granite.exe" if sys.platform == "win32" else "granite"
    return C / name


class GraniteTinyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bin = _engine_binary()
        if not cls.bin.is_file():
            if os.environ.get("GRANITE_TINY_REQUIRED"):
                raise unittest.SkipTest("granite engine binary not built (make granite)")
            raise unittest.SkipTest("granite engine binary not built (make granite)")
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.weights = make_weights()
        write_gguf(cls.dir / "tiny.gguf", cls.weights)
        write_tokenizer(cls.dir / "tokenizer.json")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _submit(self, proc, rid, prompt, max_new=12):
        payload = prompt.encode("utf-8", "surrogateescape")
        proc.stdin.write(f"SUBMIT {rid} 0 {len(payload)} {max_new} 0 1.0\n".encode() + payload + b"\n")
        proc.stdin.flush()
        text = b""
        while True:
            line = proc.stdout.readline()
            if not line:
                self.fail(f"engine closed the stream mid-request (stderr in {self.err.name})")
            parts = line.split()
            if not parts:
                continue
            if parts[0] == b"DATA":
                n = int(parts[2])
                text += proc.stdout.read(n)
                proc.stdout.read(1)
            elif parts[0] == b"DONE":
                return text
            elif parts[0] == b"ERROR":
                self.fail(f"engine answered ERROR: {line!r}")

    def test_engine_greedy_matches_reference(self):
        ref = Reference(self.weights)
        p1 = ("<|im_start|>system\n<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n"
              "<|im_start|>assistant\n<think>\n")
        ids1, margin1 = ref.greedy(encode(p1), max_new=12)
        self.assertGreater(margin1, 1e-3, f"greedy margin too small for a portable test: {margin1}")

        env = dict(os.environ, SNAP=str(self.dir), SERVE="1", SERVE_BATCH="1", CTX="128",
                   SEED="1", OMP_NUM_THREADS="2")
        self.err = open(self.dir / "engine.log", "wb")
        proc = subprocess.Popen([str(self.bin)], env=env, stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=self.err)
        try:
            while True:
                line = proc.stdout.readline()
                self.assertTrue(line, "engine died during the handshake")
                if line.startswith(b"STAT"):
                    break
            text1 = self._submit(proc, 7, p1)
            got1 = encode(text1.decode("utf-8", "surrogateescape"))
            # the engine may emit the eos-adjacent text only; compare token ids
            self.assertEqual(got1, ids1, f"turn 1: engine {got1} != reference {ids1} (margin {margin1:g})")

            p2 = ("<|im_start|>system\n<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n"
                  "<|im_start|>assistant\n" + text1.decode("utf-8", "surrogateescape") +
                  "<|im_end|>\n<|im_start|>user\nAgain<|im_end|>\n<|im_start|>assistant\n<think>\n")
            ref2 = Reference(self.weights)
            ids2, margin2 = ref2.greedy(encode(p2), max_new=12)
            self.assertGreater(margin2, 1e-3, f"turn 2 margin too small: {margin2}")
            text2 = self._submit(proc, 8, p2)
            got2 = encode(text2.decode("utf-8", "surrogateescape"))
            self.assertEqual(got2, ids2, f"turn 2 (prefix reuse): engine {got2} != reference {ids2}")
        finally:
            try:
                proc.stdin.close()
            except Exception:
                pass
            proc.wait(timeout=30)
            self.err.close()


class GraniteCudaTest(unittest.TestCase):
    """The same greedy answer with the matmuls on the card (a CUDA=1 build
    with COLI_CUDA=1): opt-in via GRANITE_TINY_CUDA=1, since CI builds the
    CPU engine. When the binary has no CUDA path the run is still correct --
    it just also passes on the CPU fallback, so this gates the build, not
    the speed."""

    @unittest.skipUnless(os.environ.get("GRANITE_TINY_CUDA"),
                         "set GRANITE_TINY_CUDA=1 with a CUDA=1 build to run the GPU path")
    def test_cuda_matches_reference(self):
        if not _engine_binary().is_file():
            raise unittest.SkipTest("granite engine binary not built (make granite CUDA=1)")
        weights = make_weights()
        ref_ids, _margin = Reference(weights).greedy(
            encode("<|im_start|>system\n<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n"
                   "<|im_start|>assistant\n<think>\n"), max_new=12)
        with tempfile.TemporaryDirectory() as d:
            write_gguf(os.path.join(d, "tiny.gguf"), weights)
            write_tokenizer(os.path.join(d, "tokenizer.json"))
            env = dict(os.environ, SNAP=d, SERVE="1", SERVE_BATCH="1", CTX="128",
                       SEED="1", COLI_CUDA="1")
            err = open(os.path.join(d, "engine.log"), "wb")
            proc = subprocess.Popen([str(_engine_binary())], env=env, stdin=subprocess.PIPE,
                                    stdout=subprocess.PIPE, stderr=err)
            try:
                while True:
                    line = proc.stdout.readline()
                    self.assertTrue(line, "engine died during the handshake")
                    if line.startswith(b"STAT"):
                        break
                p1 = ("<|im_start|>system\n<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n"
                      "<|im_start|>assistant\n<think>\n")
                # reuse the tiny test's own submit helper through a shim object
                shim = GraniteTinyTest()
                shim.err = err
                text = shim._submit(proc, 7, p1)
                got = encode(text.decode("utf-8", "surrogateescape"))
                self.assertEqual(got, ref_ids)
            finally:
                try:
                    proc.stdin.close()
                except Exception:
                    pass
                proc.wait(timeout=30)
                err.close()
            log = Path(d, "engine.log").read_text(encoding="utf-8", errors="replace") \
                if Path(d, "engine.log").exists() else ""
            self.assertIn("[CUDA] granite: GGUF matmuls on device", log)


class GraniteGatewayTest(unittest.TestCase):
    """The gateway side: render the template and parse its tool calls."""

    @classmethod
    def setUpClass(cls):
        import openai_server
        cls.s = openai_server
        cls.s.ARCH = "granite"

    def test_render_and_parse(self):
        s = self.s
        tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {
            "type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}}]
        r = s.render_chat_granite([{"role": "user", "content": "Hi"}], enable_thinking=True)
        self.assertEqual(r, "<|im_start|>system\n<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n"
                            "<|im_start|>assistant\n<think>\n")
        reply = ("Let me check.\n<tool_call>\n<function=get_weather>\n<parameter=city>\nKyiv\n"
                 "</parameter>\n<parameter=days>\n2\n</parameter>\n</function>\n</tool_call>")
        _content, calls = s.parse_arch_tool_calls(reply, tools)
        self.assertEqual(len(calls), 1)
        self.assertEqual(json.loads(calls[0]["function"]["arguments"]), {"city": "Kyiv", "days": 2})
        self.assertEqual(s._tool_stream_markers(), ("<tool_call>",))
        self.assertEqual(s.default_reasoning_effort(), "high")


if __name__ == "__main__":
    unittest.main()
