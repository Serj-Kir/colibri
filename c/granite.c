/* granite.c -- Granite (dense) GGUF engine: TwIL-8B and other GraniteForCausalLM
 * checkpoints, read as they are from GGUF (llama.cpp's "granite" architecture:
 * RMSNorm, NeoX RoPE, SwiGLU, GQA, no biases, no expert tiers -- every weight is
 * read every token, so the file is memory-mapped and the page cache is the tier).
 *
 * Semantics follow transformers' modeling_granite.py exactly: the attention
 * scale is granite.attention.scale from the file (the trained 1/head_dim, not
 * 1/sqrt), embeddings and residual branches take their multipliers, logits are
 * divided by granite.logit_scale, RMSNorm has no +1 offset.
 *
 * CPU only. Speaks the mux serve protocol (docs/serve_protocol.md, one KV slot,
 * concurrent=1) and the legacy line protocol for `coli chat` (SERVE=1 without
 * SERVE_BATCH). Weights stay in the mapping; only the norms (small) are copied
 * out as float32 at load. */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <unistd.h>
#include <fcntl.h>
#include <errno.h>
#include <signal.h>
#ifdef _WIN32
#include <windows.h>
#include <io.h>
#else
#include <sys/mman.h>
#include <sys/stat.h>
#include <poll.h>
#include <dirent.h>
#endif
#include <omp.h>

#include "cpu_check.h"    /* refuse a build this processor cannot run (#1979) */
#include "compat.h"
#include "omp_tune.h"
#include "json.h"
static const char *jstr(jval *o, const char *k) { jval *v = json_get(o, k); return (v && v->t == J_STR) ? v->str : NULL; }
#include "tok.h"

/* sample.h's prerequisites (see its header): the presets it reads, the
 * temperature/nucleus globals and falloc(). Cfg here is only what
 * stops_arm_tok touches; granite has no config stop list, the EOS arms it. */
typedef struct { int n_stop; int stop_ids[64]; } Cfg;
static float g_temp = 0.7f, g_nuc = 0.95f;
static inline float *falloc(int64_t n) { return coli_falloc(n); }
#include "sample.h"

#include "ggml_quants.h"
#include "gguf.h"
#ifdef COLI_CUDA
#include "backend_cuda.h"   /* coli_cuda_tensor_upload/matmul: GGUF blocks on the card (fmt 100+t) */
#endif
#include "serve_codec.h"
#include "serve_budget.h"
#include "load_fail.h"

static double now_s(void) { return compat_now_s(); }
static double rss_gb(void) { return compat_rss_gb(); }

static void *xmalloc(size_t n) {
    void *p = malloc(n ? n : 1);
    if (!p) coli_load_fail(COLI_LOAD_FAIL_NOMEM, "out of memory (%zu bytes)", n);
    return p;
}

/* ------------------------------------------------------------------ model */

typedef struct {
    int type;                 /* GQ_* */
    int64_t rows;             /* output dim (ne[1]) */
    const uint8_t *ptr;       /* first row, in the mapping */
    int64_t rb;               /* row bytes */
    void *ct;                 /* ColiCudaTensor* once uploaded (CUDA builds) */
    int ct_state;             /* 0 untried, 1 on the device, -1 stays on the CPU */
} GMat;

typedef struct {
    GMat q, k, v, o, gate, up, down;
    float *attn_norm, *ffn_norm;
} GLayer;

typedef struct {
    gguf_ctx gg;
    void **map;               /* one mapping per GGUF part */
    size_t *map_len;
    int ctx, hidden, inter, layers, heads, kv_heads, head_dim, vocab;
    float eps, attn_scale, emb_scale, resid_scale, logit_scale, rope_theta;
    float samp_temp, samp_top_p;
    int eos_id;
    GMat embd, head;
    float *final_norm;
    GLayer *L;
    /* KV cache + conversation state (single slot) */
    float **K, **V;
    int *hist, hist_len;
    float *logits;            /* pending sampling row, when valid */
    int have_logits;
    Tok tok;
} Model;

static const uint8_t *tensor_ptr(Model *m, const gguf_tensor *t) {
    return (const uint8_t *)m->map[t->file] + t->off;
}

static GMat load_mat(Model *m, const char *name, int64_t rows, int64_t cols, int required) {
    char nm[128];
    snprintf(nm, sizeof nm, "%s", name);
    const gguf_tensor *t = gguf_find(&m->gg, nm);
    if (!t) {
        if (required) coli_load_fail(COLI_LOAD_FAIL_FORMAT, "missing tensor %s", nm);
        GMat z = { GQ_F32, 0, NULL, 0, NULL, 0 };
        return z;
    }
    if (t->n_dims != 2 || t->ne[0] != cols || t->ne[1] != rows)
        coli_load_fail(COLI_LOAD_FAIL_UNSUPPORTED,
                       "%s: shape [%lld x %lld], engine expects [%lld x %lld]",
                       nm, (long long)(t->n_dims > 0 ? t->ne[0] : 0),
                       (long long)(t->n_dims > 1 ? t->ne[1] : 0),
                       (long long)cols, (long long)rows);
    int64_t rb = gq_row_bytes(t->type, cols);
    if (rb < 0) coli_load_fail(COLI_LOAD_FAIL_UNSUPPORTED, "%s: type %d has no row form", nm, t->type);
    GMat w = { t->type, rows, tensor_ptr(m, t), rb, NULL, 0 };
    return w;
}

static float *load_norm(Model *m, const char *name, int64_t n) {
    const gguf_tensor *t = gguf_find(&m->gg, name);
    if (!t) coli_load_fail(COLI_LOAD_FAIL_FORMAT, "missing tensor %s", name);
    float *w = xmalloc((size_t)n * sizeof(float));
    if (gguf_read_f32(&m->gg, t, w) || (t->n_dims > 0 && t->ne[0] != n))
        coli_load_fail(COLI_LOAD_FAIL_FORMAT, "%s: cannot read as %lld floats", name, (long long)n);
    return w;
}

static void *map_part(const char *path, size_t *len_out) {
#ifdef _WIN32
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    if (n < 0) { fclose(f); return NULL; }
    void *p = malloc((size_t)n);
    if (!p) { fclose(f); return NULL; }
    if (fread(p, 1, (size_t)n, f) != (size_t)n) { free(p); fclose(f); return NULL; }
    fclose(f);
    *len_out = (size_t)n;
    return p;
#else
    int fd = open(path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) || st.st_size <= 0) { close(fd); return NULL; }
    void *p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (p == MAP_FAILED) return NULL;
    *len_out = (size_t)st.st_size;
    return p;
#endif
}

/* Resolve the GGUF file for a model argument: a .gguf file itself, a directory
 * gguf_import.py wrote (gguf.json names the file), or a directory holding one. */
static int resolve_gguf(const char *snap, char *gguf_path, size_t cap, char *tok_dir, size_t tcap) {
    if (gguf_is_file(snap)) {
        snprintf(gguf_path, cap, "%s", snap);
        const char *slash = strrchr(snap, '/');
#ifdef _WIN32
        const char *bs = strrchr(snap, '\\');
        if (bs && (!slash || bs > slash)) slash = bs;
#endif
        if (slash) snprintf(tok_dir, tcap, "%.*s", (int)(slash - snap), snap);
        else snprintf(tok_dir, tcap, ".");
        return 0;
    }
    char gj[4096];
    snprintf(gj, sizeof gj, "%s/gguf.json", snap);
    FILE *f = fopen(gj, "rb");
    if (f) {
        char buf[8192]; size_t n = fread(buf, 1, sizeof buf - 1, f); fclose(f); buf[n] = 0;
        char *arena = NULL; jval *r = json_parse(buf, &arena);
        const char *g = r ? jstr(r, "gguf") : NULL;
        if (!g || !*g) coli_load_fail(COLI_LOAD_FAIL_FORMAT, "%s: no \"gguf\" path", gj);
        gguf_path_join(gguf_path, cap, snap, g);
        snprintf(tok_dir, tcap, "%s", snap);
        free(arena);
        return 0;
    }
#ifdef _WIN32
    char pat[4096]; snprintf(pat, sizeof pat, "%s\\*.gguf", snap);
    struct _finddata_t fd;
    intptr_t h = _findfirst(pat, &fd);
    if (h != -1) { snprintf(gguf_path, cap, "%s\\%s", snap, fd.name); _findclose(h);
                   snprintf(tok_dir, tcap, "%s", snap); return 0; }
#else
    /* opendir without <dirent.h> churn: try the common names via gguf_is_file */
    const char *names[] = { "model.gguf", NULL };
    for (int i = 0; names[i]; i++) {
        char p[4096]; snprintf(p, sizeof p, "%s/%s", snap, names[i]);
        if (gguf_is_file(p)) { snprintf(gguf_path, cap, "%s", p); snprintf(tok_dir, tcap, "%s", snap); return 0; }
    }
    DIR *d = opendir(snap);
    if (d) {
        struct dirent *e;
        while ((e = readdir(d)) != NULL) {
            size_t ln = strlen(e->d_name);
            if (ln > 5 && !strcmp(e->d_name + ln - 5, ".gguf") &&
                strstr(e->d_name, "mmproj") == NULL) {
                snprintf(gguf_path, cap, "%s/%s", snap, e->d_name);
                snprintf(tok_dir, tcap, "%s", snap);
                closedir(d);
                return 0;
            }
        }
        closedir(d);
    }
#endif
    coli_load_fail(COLI_LOAD_FAIL_IO, "%s: no .gguf file found (import it with `coli import`, or pass the file)", snap);
    return -1;
}

static void model_load(Model *m, const char *snap) {
    memset(m, 0, sizeof *m);
    static char gguf_path[4096], tok_dir[4096];
    resolve_gguf(snap, gguf_path, sizeof gguf_path, tok_dir, sizeof tok_dir);
    if (gguf_open(&m->gg, gguf_path))
        coli_load_fail(COLI_LOAD_FAIL_FORMAT, "GGUF %s: %s", gguf_path, m->gg.err);
    const char *arch = gguf_get_str(&m->gg, "general.architecture");
    if (!arch || strcmp(arch, "granite"))
        coli_load_fail(COLI_LOAD_FAIL_UNSUPPORTED,
                       "%s: architecture %s, this engine serves \"granite\" GGUFs",
                       gguf_path, arch ? arch : "(none)");
    m->map = calloc((size_t)m->gg.n_files, sizeof(void *));
    m->map_len = calloc((size_t)m->gg.n_files, sizeof(size_t));
    if (!m->map || !m->map_len) coli_load_fail(COLI_LOAD_FAIL_NOMEM, "out of memory");
    for (int p = 0; p < m->gg.n_files; p++) {
        m->map[p] = map_part(m->gg.paths[p], &m->map_len[p]);
        if (!m->map[p])
            coli_load_fail(COLI_LOAD_FAIL_IO, "%s: cannot memory-map (%s)", m->gg.paths[p], strerror(errno));
    }
    m->hidden = (int)gguf_get_int(&m->gg, "granite.embedding_length", -1);
    m->layers = (int)gguf_get_int(&m->gg, "granite.block_count", -1);
    m->heads = (int)gguf_get_int(&m->gg, "granite.attention.head_count", -1);
    m->kv_heads = (int)gguf_get_int(&m->gg, "granite.attention.head_count_kv", -1);
    m->inter = (int)gguf_get_int(&m->gg, "granite.feed_forward_length", -1);
    m->vocab = (int)gguf_get_int(&m->gg, "granite.vocab_size", -1);
    m->ctx = (int)gguf_get_int(&m->gg, "granite.context_length", 131072);
    m->head_dim = (int)gguf_get_int(&m->gg, "granite.rope.dimension_count", 0);
    if (m->head_dim <= 0 && m->heads > 0 && m->hidden > 0) m->head_dim = m->hidden / m->heads;
    m->eps = (float)gguf_get_float(&m->gg, "granite.attention.layer_norm_rms_epsilon", 1e-5);
    m->attn_scale = (float)gguf_get_float(&m->gg, "granite.attention.scale", 0.0);
    if (m->attn_scale == 0.0f && m->head_dim > 0) m->attn_scale = 1.0f / sqrtf((float)m->head_dim);
    m->emb_scale = (float)gguf_get_float(&m->gg, "granite.embedding_scale", 1.0);
    m->resid_scale = (float)gguf_get_float(&m->gg, "granite.residual_scale", 1.0);
    m->logit_scale = (float)gguf_get_float(&m->gg, "granite.logit_scale", 1.0);
    if (m->logit_scale == 0.0f) m->logit_scale = 1.0f;
    m->rope_theta = (float)gguf_get_float(&m->gg, "granite.rope.freq_base", 10000.0);
    m->samp_temp = (float)gguf_get_float(&m->gg, "general.sampling.temp", 0.7);
    m->samp_top_p = (float)gguf_get_float(&m->gg, "general.sampling.top_p", 0.95);
    if (m->hidden < 1 || m->layers < 1 || m->heads < 1 || m->kv_heads < 1 ||
        m->inter < 1 || m->vocab < 1 || m->head_dim < 1 || m->head_dim % 2 ||
        m->heads % m->kv_heads)
        coli_load_fail(COLI_LOAD_FAIL_UNSUPPORTED,
                       "%s: granite geometry incomplete (hidden=%d layers=%d heads=%d kv=%d inter=%d vocab=%d hd=%d)",
                       gguf_path, m->hidden, m->layers, m->heads, m->kv_heads, m->inter, m->vocab, m->head_dim);

    m->embd = load_mat(m, "token_embd.weight", m->vocab, m->hidden, 1);
    m->head = load_mat(m, "output.weight", m->vocab, m->hidden, 0);
    if (!m->head.ptr) m->head = m->embd;    /* a tied checkpoint ships no output.weight */
    m->final_norm = load_norm(m, "output_norm.weight", m->hidden);
    m->L = calloc((size_t)m->layers, sizeof(GLayer));
    if (!m->L) coli_load_fail(COLI_LOAD_FAIL_NOMEM, "out of memory");
    int qdim = m->heads * m->head_dim, kvdim = m->kv_heads * m->head_dim;
    for (int i = 0; i < m->layers; i++) {
        GLayer *g = &m->L[i];
        char nm[128];
        #define LM(field, suf, rows_, cols_) do { \
            snprintf(nm, sizeof nm, "blk.%d.%s", i, suf); \
            g->field = load_mat(m, nm, rows_, cols_, 1); } while (0)
        LM(q, "attn_q.weight", qdim, m->hidden);
        LM(k, "attn_k.weight", kvdim, m->hidden);
        LM(v, "attn_v.weight", kvdim, m->hidden);
        LM(o, "attn_output.weight", m->hidden, qdim);
        LM(gate, "ffn_gate.weight", m->inter, m->hidden);
        LM(up, "ffn_up.weight", m->inter, m->hidden);
        LM(down, "ffn_down.weight", m->hidden, m->inter);
        #undef LM
        snprintf(nm, sizeof nm, "blk.%d.attn_norm.weight", i);
        g->attn_norm = load_norm(m, nm, m->hidden);
        snprintf(nm, sizeof nm, "blk.%d.ffn_norm.weight", i);
        g->ffn_norm = load_norm(m, nm, m->hidden);
    }
    char tokpath[4096];
    snprintf(tokpath, sizeof tokpath, "%.*s/tokenizer.json", (int)sizeof tokpath - 17, tok_dir);
    if (access(tokpath, F_OK))   /* beside the GGUF itself (a direct --model file) */
        snprintf(tokpath, sizeof tokpath, "%.*s/tokenizer.json", (int)sizeof tokpath - 17, snap);
    tok_load(&m->tok, tokpath);
    m->eos_id = (int)gguf_get_int(&m->gg, "tokenizer.ggml.eos_token_id", -1);
    if (m->eos_id < 0) m->eos_id = tok_id_of(&m->tok, "<|im_end|>");
    if (m->eos_id < 0) m->eos_id = tok_id_of(&m->tok, "<|endoftext|>");
    m->logits = falloc(m->vocab);
}

/* ------------------------------------------------------------------ math */

static void rmsnorm(float *dst, const float *x, const float *w, int n, float eps) {
    float ss = 0.f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; i++) dst[i] = x[i] * inv * w[i];
}

#ifdef COLI_CUDA
static int g_cuda_dev = -1;

/* COLI_CUDA=1: the GGUF block matmuls run on the card (weights uploaded once,
 * activations stay host-side; a matrix the device cannot take stays on the
 * CPU). Without it, or when the device does not come up, everything is CPU. */
static void granite_cuda_init(void) {
    const char *e = getenv("COLI_CUDA");
    if (!e || !*e || !strcmp(e, "0")) return;
    const char *gl = getenv("COLI_GPUS");
    if (!gl || !*gl) gl = getenv("COLI_GPU");
    int dev = gl && *gl ? atoi(gl) : 0;
    if (dev < 0 || dev >= coli_cuda_available_device_count() || !coli_cuda_init(&dev, 1)) {
        fprintf(stderr, "[CUDA] granite: device %d did not come up: the CPU\n", dev);
        return;
    }
    g_cuda_dev = dev;
    atexit(coli_cuda_shutdown);
    fprintf(stderr, "[CUDA] granite: GGUF matmuls on device %d\n", dev);
}
#endif

/* y[S][O] = x[S][I] @ W^T with W rows of ggml type w->type. */
static void matmul_rows(Model *m, float *y, const float *x, int S, int I, int O, GMat *w) {
    (void)m;
#ifdef COLI_CUDA
    if (g_cuda_dev >= 0 && w->ct_state >= 0) {
        int fmt = -1;
        if (w->type == GQ_F32) fmt = 0;
        else if (w->type == GQ_BF16) fmt = 9;
        else if (gq_has_int(w->type)) {
            int be = coli_cuda_block_elems(100 + w->type);
            if (be > 0 && I % be == 0 && I % 32 == 0) fmt = 100 + w->type;
        }
        if (fmt >= 0) {
            if (w->ct_state == 0) {
                ColiCudaTensor *t = NULL;
                if (coli_cuda_tensor_upload(&t, w->ptr, NULL, fmt, I, O, g_cuda_dev)) { w->ct = t; w->ct_state = 1; }
                else w->ct_state = -1;
            }
            if (w->ct_state == 1) {
                if (coli_cuda_matmul((ColiCudaTensor **)&w->ct, y, x, w->ptr, NULL, fmt, S, I, O, g_cuda_dev, 0))
                    return;
                w->ct_state = -1;   /* a failed call: recompute on the CPU below */
            }
        }
    }
#endif
    if (w->type == GQ_F32) {
        #pragma omp parallel for schedule(static)
        for (int o = 0; o < O; o++) {
            const float *row = (const float *)(w->ptr + (int64_t)o * w->rb);
            for (int s = 0; s < S; s += 2) {
                if (s + 1 < S) { float d[2]; gq_dot_f32_x2(d, row, x + (int64_t)s * I, x + (int64_t)(s + 1) * I, I);
                                 y[(int64_t)s * O + o] = d[0]; y[(int64_t)(s + 1) * O + o] = d[1]; }
                else y[(int64_t)s * O + o] = gq_dot_f32(row, x + (int64_t)s * I, I);
            }
        }
        return;
    }
    if (w->type == GQ_F16 || w->type == GQ_BF16) {
        #pragma omp parallel for schedule(static)
        for (int o = 0; o < O; o++) {
            const uint8_t *row = w->ptr + (int64_t)o * w->rb;
            for (int s = 0; s < S; s++)
                y[(int64_t)s * O + o] = w->type == GQ_F16 ? gq_dot_f16_f32(row, x + (int64_t)s * I, I)
                                                          : gq_dot_bf16_f32(row, x + (int64_t)s * I, I);
        }
        return;
    }
    gq_act a;
    memset(&a, 0, sizeof a);
    if (gq_act_set(&a, x, S, I)) coli_load_fail(COLI_LOAD_FAIL_NOMEM, "out of memory (activations)");
    #pragma omp parallel for schedule(static)
    for (int o = 0; o < O; o++)
        gq_row_all(y + o, O, &a, w->ptr + (int64_t)o * w->rb, w->type, I);
    gq_act_free(&a);
}

#define GR_CHUNK 256

typedef struct {
    Model *m;
    int ctx;
    float *x, *xn, *q, *kk, *vv, *att, *hact, *tmp, *logit_buf;
    float *cos_t, *sin_t;    /* [GR_CHUNK][head_dim/2] for the current chunk */
    float *inv_freq;
} Forward;

/* One chunk of S rows at absolute positions pos0..pos0+S-1 through the whole
 * stack. want_logits: with a token id >= 0 in ids[S-1] this still only feeds
 * rows; the caller reads logits via head_last() after the final chunk. */
static void forward_chunk(Forward *f, const int *ids, int S, int pos0) {
    Model *m = f->m;
    const int H = m->hidden, I = m->inter, hd = m->head_dim;
    const int qdim = m->heads * hd, kvdim = m->kv_heads * hd;
    for (int s = 0; s < S; s++) {
        const uint8_t *row = m->embd.ptr + (int64_t)ids[s] * m->embd.rb;
        gq_dequant_row(m->embd.type, row, f->x + (int64_t)s * H, H);
        if (m->emb_scale != 1.0f) {
            float *xr = f->x + (int64_t)s * H;
            for (int i = 0; i < H; i++) xr[i] *= m->emb_scale;
        }
    }
    for (int li = 0; li < m->layers; li++) {
        GLayer *g = &m->L[li];
        for (int s = 0; s < S; s++)
            rmsnorm(f->xn + (int64_t)s * H, f->x + (int64_t)s * H, g->attn_norm, H, m->eps);
        matmul_rows(m, f->q, f->xn, S, H, qdim, &g->q);
        matmul_rows(m, f->kk, f->xn, S, H, kvdim, &g->k);
        matmul_rows(m, f->vv, f->xn, S, H, kvdim, &g->v);
        for (int s = 0; s < S; s++) {
            const float *cs = f->cos_t + (int64_t)s * (hd / 2), *sn = f->sin_t + (int64_t)s * (hd / 2);
            float *kr = f->kk + (int64_t)s * kvdim;
            for (int h = 0; h < m->heads; h++) {
                float *qr = f->q + (int64_t)s * qdim + h * hd;
                for (int i = 0; i < hd / 2; i++) {
                    float a = qr[i], b = qr[i + hd / 2];
                    qr[i] = a * cs[i] - b * sn[i];
                    qr[i + hd / 2] = b * cs[i] + a * sn[i];
                }
            }
            for (int h = 0; h < m->kv_heads; h++) {
                float *kr2 = kr + h * hd;
                for (int i = 0; i < hd / 2; i++) {
                    float a = kr2[i], b = kr2[i + hd / 2];
                    kr2[i] = a * cs[i] - b * sn[i];
                    kr2[i + hd / 2] = b * cs[i] + a * sn[i];
                }
            }
            memcpy(m->K[li] + (int64_t)(pos0 + s) * kvdim, kr, (size_t)kvdim * sizeof(float));
            memcpy(m->V[li] + (int64_t)(pos0 + s) * kvdim, f->vv + (int64_t)s * kvdim, (size_t)kvdim * sizeof(float));
        }
        memset(f->att, 0, (size_t)S * qdim * sizeof(float));
        {
            int group = m->heads / m->kv_heads;
            #pragma omp parallel
            {
                float *sc = xmalloc((size_t)f->ctx * sizeof(float));
                #pragma omp for schedule(static)
                for (int idx = 0; idx < S * m->heads; idx++) {
                    int s = idx / m->heads, h = idx % m->heads;
                    int pos = pos0 + s, kvh = h / group;
                    const float *qr = f->q + (int64_t)s * qdim + h * hd;
                    float mx = -INFINITY;
                    for (int t = 0; t <= pos; t++) {
                        const float *kr = m->K[li] + (int64_t)t * kvdim + kvh * hd;
                        float d = 0.f;
                        for (int i = 0; i < hd; i++) d += qr[i] * kr[i];
                        sc[t] = d * m->attn_scale;
                        if (sc[t] > mx) mx = sc[t];
                    }
                    float sum = 0.f;
                    for (int t = 0; t <= pos; t++) { sc[t] = expf(sc[t] - mx); sum += sc[t]; }
                    float inv = sum > 0.f ? 1.0f / sum : 0.f;
                    float *ar = f->att + (int64_t)s * qdim + h * hd;
                    for (int t = 0; t <= pos; t++) {
                        float wgt = sc[t] * inv;
                        const float *vr = m->V[li] + (int64_t)t * kvdim + kvh * hd;
                        for (int i = 0; i < hd; i++) ar[i] += wgt * vr[i];
                    }
                }
                free(sc);
            }
        }
        matmul_rows(m, f->tmp, f->att, S, qdim, H, &g->o);
        for (int64_t i = 0; i < (int64_t)S * H; i++) f->x[i] += f->tmp[i] * m->resid_scale;
        for (int s = 0; s < S; s++)
            rmsnorm(f->xn + (int64_t)s * H, f->x + (int64_t)s * H, g->ffn_norm, H, m->eps);
        matmul_rows(m, f->q, f->xn, S, H, I, &g->gate);          /* reuse q buffer: [S][I] */
        matmul_rows(m, f->tmp, f->xn, S, H, I, &g->up);
        for (int64_t i = 0; i < (int64_t)S * I; i++) {
            float gv = f->q[i];
            f->hact[i] = (gv / (1.0f + expf(-gv))) * f->tmp[i];
        }
        matmul_rows(m, f->tmp, f->hact, S, I, H, &g->down);
        for (int64_t i = 0; i < (int64_t)S * H; i++) f->x[i] += f->tmp[i] * m->resid_scale;
    }
}

static void forward_init(Forward *f, Model *m, int ctx) {
    memset(f, 0, sizeof *f);
    f->m = m; f->ctx = ctx;
    const int H = m->hidden, I = m->inter, hd = m->head_dim;
    const int qdim = m->heads * hd, kvdim = m->kv_heads * hd;
    f->x = falloc((int64_t)GR_CHUNK * H);
    f->xn = falloc((int64_t)GR_CHUNK * H);
    f->q = falloc((int64_t)GR_CHUNK * (qdim > I ? qdim : I));
    f->kk = falloc((int64_t)GR_CHUNK * kvdim);
    f->vv = falloc((int64_t)GR_CHUNK * kvdim);
    f->att = falloc((int64_t)GR_CHUNK * qdim);
    f->hact = falloc((int64_t)GR_CHUNK * I);
    f->tmp = falloc((int64_t)GR_CHUNK * (H > I ? H : I));
    f->logit_buf = falloc(m->vocab);
    f->cos_t = falloc((int64_t)GR_CHUNK * (hd / 2));
    f->sin_t = falloc((int64_t)GR_CHUNK * (hd / 2));
    f->inv_freq = falloc(hd / 2);
    for (int i = 0; i < hd / 2; i++) f->inv_freq[i] = powf(m->rope_theta, -(float)(2 * i) / (float)hd);
    m->K = calloc((size_t)m->layers, sizeof(float *));
    m->V = calloc((size_t)m->layers, sizeof(float *));
    if (!m->K || !m->V) coli_load_fail(COLI_LOAD_FAIL_NOMEM, "out of memory (layer table)");
    for (int i = 0; i < m->layers; i++) {
        m->K[i] = falloc((int64_t)ctx * kvdim);
        m->V[i] = falloc((int64_t)ctx * kvdim);
    }
    m->hist = xmalloc((size_t)ctx * sizeof(int));
    m->hist_len = 0;
}

/* Feed ids[0..n) at absolute positions pos0.., in chunks; the residual stream
 * of the last row ends in f->x row (n-1 % GR_CHUNK). Logits for that row are
 * produced by head_last(). */
static void forward_tokens(Forward *f, const int *ids, int n, int pos0) {
    for (int off = 0; off < n; off += GR_CHUNK) {
        int S = n - off < GR_CHUNK ? n - off : GR_CHUNK;
        for (int s = 0; s < S; s++) {
            int pos = pos0 + off + s;
            for (int i = 0; i < f->m->head_dim / 2; i++) {
                float ang = (float)pos * f->inv_freq[i];
                f->cos_t[(int64_t)s * (f->m->head_dim / 2) + i] = cosf(ang);
                f->sin_t[(int64_t)s * (f->m->head_dim / 2) + i] = sinf(ang);
            }
        }
        forward_chunk(f, ids + off, S, pos0 + off);
    }
}

static void head_last(Forward *f, const int *ids, int n) {
    Model *m = f->m;
    int s = (n - 1) % GR_CHUNK;
    rmsnorm(f->xn, f->x + (int64_t)s * m->hidden, m->final_norm, m->hidden, m->eps);
    matmul_rows(m, f->logit_buf, f->xn, 1, m->hidden, m->vocab, &m->head);
    if (m->logit_scale != 1.0f)
        for (int i = 0; i < m->vocab; i++) f->logit_buf[i] /= m->logit_scale;
    memcpy(m->logits, f->logit_buf, (size_t)m->vocab * sizeof(float));
    m->have_logits = 1;
}

/* Feed ids[0..n) starting at absolute pos0 (hist must already hold the prefix
 * before pos0), ending with pending logits for the next token. */
static void feed(Forward *f, const int *ids, int n, int pos0) {
    if (n <= 0) return;
    forward_tokens(f, ids, n, pos0);
    head_last(f, ids, n);
    for (int i = 0; i < n; i++) f->m->hist[pos0 + i] = ids[i];
    f->m->hist_len = pos0 + n;
}

/* ------------------------------------------------------------------ serve */

static volatile sig_atomic_t g_intr = 0;
static void on_sigint(int sig) { (void)sig; g_intr = 1; }
static void granite_sigint_arm(void) {
#ifdef _WIN32
    signal(SIGINT, on_sigint);
#else
    struct sigaction sa; memset(&sa, 0, sizeof sa);
    sa.sa_handler = on_sigint; sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, NULL);
#endif
}

typedef struct {
    int (*control)(void *ctx);        /* 0 none, 1 graceful stop, 2 cancel */
    void *control_ctx;
    int (*emit)(void *ctx, const char *data, size_t len);
    void *emit_ctx;
} GenSink;

/* Generate from the pending logits. Returns the emitted count; *why:
 * 0 eos/stop, 1 length, 2 graceful stop, 3 cancelled. */
static int generate(Forward *f, int max_new, GenSink *sink, int *why) {
    Model *m = f->m;
    int emitted = 0;
    *why = 1;
    if (!m->have_logits) return 0;
    char piece[512];
    for (int s = 0; s < max_new; s++) {
        int ctl = sink->control ? sink->control(sink->control_ctx) : 0;
        if (ctl == 1) { *why = 2; return emitted; }
        if (ctl == 2) { *why = 3; return emitted; }
        if (g_intr) { *why = 2; return emitted; }
        if (m->hist_len >= f->ctx) { *why = 1; return emitted; }
        int nt = pick_tok(m->logits, m->vocab, -1);
        m->have_logits = 0;
        if (is_stop(nt)) {
            /* record the terminator in KV: a legacy next turn appends its suffix after it */
            if (m->hist_len < f->ctx) feed(f, &nt, 1, m->hist_len);
            *why = 0;
            return emitted;
        }
        int nb = tok_decode(&m->tok, &nt, 1, piece, (int)sizeof piece - 1);
        if (nb > 0) sink->emit(sink->emit_ctx, piece, (size_t)nb);
        emitted++;
        if (m->hist_len >= f->ctx) { *why = 1; return emitted; }
        feed(f, &nt, 1, m->hist_len);
    }
    return emitted;
}

static void print_tiers(Model *m) {
    double gb = 0;
    for (int p = 0; p < m->gg.n_files; p++) gb += (double)m->map_len[p] / 1e9;
    printf("TIERS 0 0 0 0.00 %.2f\n", gb);
    fflush(stdout);
}

static void print_hwinfo(Model *m) {
    long cores = omp_get_max_threads();
    double total = 0, avail = 0;
    FILE *f = fopen("/proc/meminfo", "r");
    if (f) {
        char line[256];
        while (fgets(line, sizeof line, f)) {
            long v;
            if (sscanf(line, "MemTotal: %ld kB", &v) == 1) total = v / 1048576.0;
            else if (sscanf(line, "MemAvailable: %ld kB", &v) == 1) avail = v / 1048576.0;
        }
        fclose(f);
    }
    char cpu[128] = "unknown";
    f = fopen("/proc/cpuinfo", "r");
    if (f) {
        char line[512];
        while (fgets(line, sizeof line, f)) {
            if (!strncmp(line, "model name", 10)) {
                const char *c = strchr(line, ':');
                if (c) { snprintf(cpu, sizeof cpu, "%s", c + 2); }
                char *nl = strchr(cpu, '\n'); if (nl) *nl = 0;
                break;
            }
        }
        fclose(f);
    }
    printf("HWINFO %ld %.2f %.2f 0 0.00 %s|\n", cores, total, avail, cpu);
    fflush(stdout);
    (void)m;
}

static const ColiServeWireProfile granite_wire = {
    .max_header_bytes = 511,
    .max_payload_bytes = 1u << 22,
    .max_tokens = 1 << 20,
    .require_exact_lf = 1,
    .require_finite_sampling = 0,
};

typedef struct {
    ColiServeCommand cmd;
} Pending;

static Pending *g_pending = NULL;
static int g_npending = 0;

typedef struct {
    char id[COLI_SERVE_ID_CAP];
    int stop, cancel;
} CurReq;

static int mux_control(void *ctx) {
    CurReq *cur = (CurReq *)ctx;
    if (g_intr) return 2;
    if (!coli_stdin_readable()) return 0;
    ColiServeCommand cmd;
    ColiServeReadResult r = coli_serve_read_command(stdin, &granite_wire, &cmd);
    if (r == COLI_SERVE_READ_EOF || r == COLI_SERVE_READ_BAD_FRAME) { cur->cancel = 1; return 2; }
    if (r != COLI_SERVE_READ_OK) return 0;
    if (cmd.kind == COLI_SERVE_COMMAND_STOP && !strcmp(cmd.id, cur->id)) { cur->stop = 1; return 1; }
    if (cmd.kind == COLI_SERVE_COMMAND_CANCEL && !strcmp(cmd.id, cur->id)) { cur->cancel = 1; return 2; }
    if (cmd.kind == COLI_SERVE_COMMAND_SUBMIT && cmd.slot == 0) {
        if (g_npending < 16) { g_pending[g_npending++] = (Pending){ cmd }; return 0; }
        coli_serve_write_error(stdout, cmd.id, "SLOT_BUSY");
    } else if (cmd.kind == COLI_SERVE_COMMAND_SUBMIT) {
        coli_serve_write_error(stdout, cmd.id, "invalid cache slot");
    } else if (cmd.kind == COLI_SERVE_COMMAND_IMAGE || cmd.kind == COLI_SERVE_COMMAND_DECIDE) {
        coli_serve_write_error(stdout, cmd.id, "NOT_SUPPORTED");
    }
    coli_serve_command_dispose(&cmd);
    return 0;
}

typedef struct { const char *id; } MuxEmit;
static int mux_emit(void *ctx, const char *data, size_t len) {
    return coli_serve_write_data(stdout, ((MuxEmit *)ctx)->id, data, len);
}

static int serve_mux_loop(Forward *f) {
    Model *m = f->m;
    coli_serve_stdio_init();
    {
        Cfg c0; memset(&c0, 0, sizeof c0);
        stops_arm_tok(&c0, m->eos_id, &m->tok);
    }
    if (!coli_serve_write_ready_caps(stdout, rss_gb(), "vision=0 concurrent=1")) return 1;
    print_hwinfo(m);
    print_tiers(m);
    g_pending = calloc(16, sizeof(Pending));
    for (;;) {
        ColiServeCommand cmd;
        if (g_npending > 0) {
            cmd = g_pending[0].cmd;
            memmove(g_pending, g_pending + 1, (size_t)(--g_npending) * sizeof(Pending));
        } else {
            ColiServeReadResult r = coli_serve_read_command(stdin, &granite_wire, &cmd);
            if (r == COLI_SERVE_READ_EOF || r == COLI_SERVE_READ_BAD_FRAME) return 0;
            if (r == COLI_SERVE_READ_NOMEM) { coli_serve_write_error(stdout, cmd.id, "out of memory"); return 1; }
            if (r != COLI_SERVE_READ_OK) continue;
        }
        if (cmd.kind == COLI_SERVE_COMMAND_IMAGE || cmd.kind == COLI_SERVE_COMMAND_DECIDE) {
            coli_serve_write_error(stdout, cmd.id, "NOT_SUPPORTED");
            coli_serve_command_dispose(&cmd);
            continue;
        }
        if (cmd.kind != COLI_SERVE_COMMAND_SUBMIT) {   /* STOP/CANCEL with nothing running */
            coli_serve_command_dispose(&cmd);
            continue;
        }
        if (cmd.slot != 0) {
            coli_serve_write_error(stdout, cmd.id, "invalid cache slot");
            coli_serve_command_dispose(&cmd);
            continue;
        }
        if (cmd.logprobs > 0) {
            coli_serve_write_error(stdout, cmd.id, "logprobs not supported by this engine");
            coli_serve_command_dispose(&cmd);
            continue;
        }
        int *ids = xmalloc((size_t)(f->ctx + 1) * sizeof(int));
        int np = tok_encode(&m->tok, (const char *)cmd.payload, (int)cmd.payload_bytes, ids, f->ctx + 1);
        if (np <= 0) {
            coli_serve_write_error(stdout, cmd.id, "EMPTY_PROMPT");
            free(ids); coli_serve_command_dispose(&cmd);
            continue;
        }
        int budget = coli_serve_budget(np, cmd.max_tokens, f->ctx, 0);
        if (budget < 0) {
            char msg[160];
            snprintf(msg, sizeof msg, "CONTEXT_EXCEEDED prompt_tokens=%d requested=%d capacity=%d",
                     np, cmd.max_tokens, f->ctx);
            coli_serve_write_error(stdout, cmd.id, msg);
            free(ids); coli_serve_command_dispose(&cmd);
            continue;
        }
        coli_serve_write_accept(stdout, cmd.id, np);
        g_temp = cmd.temperature;
        g_nuc = cmd.top_p;
        int prefix = 0;
        while (prefix < m->hist_len && prefix < np && m->hist[prefix] == ids[prefix]) prefix++;
        double t0 = now_s();
        if (np > prefix) feed(f, ids + prefix, np - prefix, prefix);
        else if (m->hist_len > prefix) { /* prompt is a strict prefix of history: re-read its last token */
            m->hist_len = prefix;
            if (np > 0) feed(f, ids + np - 1, 1, np - 1);
        }
        m->hist_len = np;
        CurReq cur; memset(&cur, 0, sizeof cur);
        snprintf(cur.id, sizeof cur.id, "%s", cmd.id);
        MuxEmit em = { cmd.id };
        GenSink sink = { mux_control, &cur, mux_emit, &em };
        int why = 1;
        int emitted = generate(f, budget, &sink, &why);
        double dt = now_s() - t0;
        if (dt < 1e-9) dt = 1e-9;
        if (why == 3) {
            m->hist_len = np;    /* a cancelled turn keeps only its prompt in the cache */
            coli_serve_write_error(stdout, cmd.id, "CANCELLED");
        } else {
            ColiServeDone done = { emitted, emitted / dt, 0.0, rss_gb(), np, why == 1 ? 1 : 0 };
            print_tiers(m);
            coli_serve_write_done(stdout, cmd.id, &done);
        }
        free(ids);
        coli_serve_command_dispose(&cmd);
        if (cur.cancel && g_intr) return 0;
    }
}

/* ------------------------------------------------------------ legacy chat */

static int legacy_emit(void *ctx, const char *data, size_t len) {
    (void)ctx;
    return fwrite(data, 1, len, stdout) == len;
}
static int legacy_control(void *ctx) {
    (void)ctx;
    return g_intr ? 1 : 0;
}

static void legacy_end_stat(int tok, double tps, int prompt_tokens, const char *cause) {
    printf("\n\x01\x01" "END" "\x01\x01\n");
    if (cause) printf("STAT %d %.2f 0.0 %.2f %d 0 CONTEXT_EXCEEDED %s\n", tok, tps, rss_gb(), prompt_tokens, cause);
    else printf("STAT %d %.2f 0.0 %.2f %d 0\n", tok, tps, rss_gb(), prompt_tokens);
    fflush(stdout);
}

static int serve_legacy_loop(Forward *f) {
    Model *m = f->m;
    coli_serve_stdio_init();
    granite_sigint_arm();
    {
        Cfg c0; memset(&c0, 0, sizeof c0);
        stops_arm_tok(&c0, m->eos_id, &m->tok);
    }
    g_temp = m->samp_temp;
    g_nuc = m->samp_top_p;
    if (getenv("COLI_TEMP")) g_temp = (float)atof(getenv("COLI_TEMP"));
    if (getenv("NUCLEUS")) g_nuc = (float)atof(getenv("NUCLEUS"));
    int ngen = getenv("NGEN") ? atoi(getenv("NGEN")) : 1024;
    if (ngen < 1) ngen = 1024;
    printf("\x01\x01" "READY" "\x01\x01\n");
    printf("STAT 0 0.00 0.0 %.2f\n", rss_gb());
    fflush(stdout);
    print_tiers(m);
    int thinking = !(getenv("THINK") && !atoi(getenv("THINK")));
    char *line = NULL; size_t cap = 0; ssize_t nr;
    while ((nr = getline(&line, &cap, stdin)) > 0) {
        g_intr = 0;
        if (nr > 0 && line[nr - 1] == '\n') line[--nr] = 0;
        if (!strcmp(line, "\x02RESET")) {
            m->hist_len = 0; m->have_logits = 0;
            legacy_end_stat(0, 0.0, 0, NULL);
            continue;
        }
        if (!strcmp(line, "\x02MORE")) {
            if (!m->have_logits || m->hist_len < 1) { legacy_end_stat(0, 0.0, 0, NULL); continue; }
            double t0 = now_s();
            GenSink sink = { legacy_control, NULL, legacy_emit, NULL };
            int why = 1;
            int emitted = generate(f, ngen, &sink, &why);
            double dt = now_s() - t0; if (dt < 1e-6) dt = 1e-6;
            legacy_end_stat(emitted, emitted / dt, 0, NULL);
            print_tiers(m);
            continue;
        }
        /* \x02PROMPT <bytes> <max> <temp> <top_p>\n<payload>\n : raw prompt, prefix reuse */
        const char *input = line;
        size_t input_len = (size_t)nr;
        char *raw = NULL;
        float base_temp = g_temp, base_nuc = g_nuc;
        int req_ngen = ngen, raw_mode = 0;
        if (!strncmp(line, "\x02PROMPT ", 8)) {
            unsigned long long nb = 0; double rt = 0, rp = 0; int nv = 0;
            int nf = sscanf(line + 8, "%llu %d %lf %lf%n", &nb, &req_ngen, &rt, &rp, &nv);
            (void)nv;
            if (nf < 4 || nb > (16u << 20) || req_ngen < 1) { legacy_end_stat(0, 0.0, 0, NULL); continue; }
            raw = xmalloc((size_t)nb + 1);
            if (fread(raw, 1, (size_t)nb, stdin) != (size_t)nb) { free(raw); break; }
            int delim = fgetc(stdin);
            if (delim != '\n' && delim != EOF) ungetc(delim, stdin);
            raw[nb] = 0;
            input = raw; input_len = (size_t)nb; raw_mode = 1;
            g_temp = (float)rt; g_nuc = (float)rp;
        }
        int *ids = xmalloc((size_t)(f->ctx + 1) * sizeof(int));
        int prefix = 0, np = 0;
        if (raw_mode) {
            np = tok_encode(&m->tok, input, (int)input_len, ids, f->ctx + 1);
            if (np > f->ctx - 1) {
                fprintf(stderr, "[granite] prompt does not fit: >=%d tokens, context is %d (CTX=%d)\n",
                        np, f->ctx, f->ctx);
                legacy_end_stat(0, 0.0, np, "PROMPT_TOO_LONG");
                free(ids); free(raw); g_temp = base_temp; g_nuc = base_nuc;
                continue;
            }
            while (prefix < m->hist_len && prefix < np && m->hist[prefix] == ids[prefix]) prefix++;
            int k = np - prefix;
            if (k > 0) feed(f, ids + prefix, k, prefix);   /* feed() copies the tail into hist */
            else if (np > 0 && prefix == m->hist_len && np <= m->hist_len) {
                m->hist_len = np;
                feed(f, ids + np - 1, 1, np - 1);
                m->hist_len = np;
            }
            m->hist_len = np;
        } else {
            if (nr < 1) { legacy_end_stat(0, 0.0, 0, NULL); free(ids); continue; }
            char suf[70000];
            int w;
            if (m->hist_len == 0)
                w = snprintf(suf, sizeof suf, "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%s",
                             line, thinking ? "<think>\n" : "<think></think>");
            else
                w = snprintf(suf, sizeof suf, "\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%s",
                             line, thinking ? "<think>\n" : "<think></think>");
            int clipped = (w < 0 || (size_t)w >= sizeof suf);
            int nn = clipped ? 0 : tok_encode(&m->tok, suf, w, ids, f->ctx + 1);
            if (clipped || m->hist_len + nn > f->ctx - 1) {
                const char *cause = clipped ? "RENDER_CLIPPED" : "HISTORY_FULL";
                fprintf(stderr, "[granite] turn does not fit the context (CTX=%d); start over with :reset\n", f->ctx);
                legacy_end_stat(0, 0.0, nn, cause);
                free(ids);
                continue;
            }
            feed(f, ids, nn, m->hist_len);
            np = m->hist_len;
        }
        double t0 = now_s();
        GenSink sink = { legacy_control, NULL, legacy_emit, NULL };
        int why = 1;
        int budget = req_ngen;
        int room = f->ctx - m->hist_len;
        if (budget > room) budget = room;
        int emitted = generate(f, budget, &sink, &why);
        double dt = now_s() - t0; if (dt < 1e-6) dt = 1e-6;
        if (why == 3) m->hist_len = np;
        legacy_end_stat(emitted, emitted / dt, np, NULL);
        print_tiers(m);
        free(ids); free(raw);
        g_temp = base_temp; g_nuc = base_nuc;
    }
    free(line);
    return 0;
}

/* ------------------------------------------------------------------- main */

static void print_launcher_help(const char *name, const char *usage) {
    fprintf(stderr, "%s\n", name);
    fprintf(stderr, "usage: %s\n", usage);
}

int main(int argc, char **argv) {
    coli_omp_tune_threads("granite");
    const char *seed = getenv("SEED");
    g_rng = (seed && *seed) ? strtoull(seed, NULL, 10) ^ 0x9E3779B97F4A7C15ULL
                            : (uint64_t)(time(NULL) ^ ((uint64_t)getpid() << 32) ^ (uintptr_t)&argc);
    if (!g_rng) g_rng = 0x9E3779B97F4A7C15ULL;
    const char *snap = getenv("SNAP");
    if (!snap || !*snap) snap = getenv("COLI_MODEL");
    if ((!snap || !*snap) && argc > 1 && argv[1][0] && !strchr(argv[1], '\n')) {
        /* gateway passes a numeric cap as argv[1]; a path is a direct launch */
        char *end = NULL;
        strtol(argv[1], &end, 10);
        if (end && *end == 0) snap = NULL;
        else snap = argv[1];
    }
    if (!snap || !*snap) {
        print_launcher_help("granite", "SNAP=<model directory or .gguf> SERVE=1 ./granite [cap]");
        return 1;
    }
    static Model m;
    double t0 = now_s();
    model_load(&m, snap);
#ifdef COLI_CUDA
    granite_cuda_init();
#endif
    int ctx = getenv("CTX") ? atoi(getenv("CTX")) : 4096;
    if (ctx < 1) ctx = 4096;
    if (ctx > m.ctx) ctx = m.ctx;
    Forward f;
    forward_init(&f, &m, ctx);
    double dt = now_s() - t0;
    double mapped_mb = 0;
    for (int p = 0; p < m.gg.n_files; p++) mapped_mb += (double)m.map_len[p] / 1e6;
    /* the banner shape `coli chat` parses out of the pre-READY stdout preamble */
    printf("loaded in %.1fs | resident dense: %.0f MB\n", dt, mapped_mb);
    fflush(stdout);
    fprintf(stderr, "[granite] %d layers, hidden %d, vocab %d, ctx %d (buffer %d), weights %.2f GB mapped\n",
            m.layers, m.hidden, m.vocab, m.ctx, ctx, mapped_mb / 1000.0);
    const char *serve = getenv("SERVE");
    if (serve && serve[0] == '1') {
        granite_sigint_arm();
        const char *batch = getenv("SERVE_BATCH");
        if (batch && batch[0] == '1') return serve_mux_loop(&f);
        return serve_legacy_loop(&f);
    }
    fprintf(stderr, "granite: set SERVE=1 (or SERVE=1 SERVE_BATCH=1 for the gateway protocol)\n");
    return 1;
}
