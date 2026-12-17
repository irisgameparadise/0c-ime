/* qsel: see qsel.h and README.md.
 *
 * 桌面（qsel v2）另外跑 fp32 權重的選字模型與補標點的雙向 encoder：線性層照 fp32 乘加，
 * 不量化；x86 另編一份 AVX2＋FMA 版本，由 qsel_dispatch.c 依 CPU 選用（見 README）。
 *
 * Numerics follow model.onnx under onnxruntime's CPU provider with fp32 compute
 * (MatMulNBits accuracy_level 1): every 4-bit weight is dequantized as
 * (q - 8) * scale and multiplied in fp32; GELU (erf), softmax and the log softmax
 * are fp32 as well (on arm64 with vector exp and erf of libm's accuracy class).
 * LayerNorm statistics and the final sum of each score are taken in double.
 * Otherwise only summation order differs. Masked attention entries, which
 * onnxruntime adds as float32-lowest and which then contribute exactly zero, are
 * skipped. Against a float64 evaluation of the graph (qsel_reference.py) this
 * stays several times closer than onnxruntime does.
 */
#if defined(__linux__) || defined(__ANDROID__)
#define _GNU_SOURCE
#endif
#ifdef QSEL_VARIANT /* qsel_dispatch.c 依 CPU 選一份；名稱見 qsel_variant.h */
#include "qsel_variant.h"
#endif
#include "qsel.h"
#include "qsel_f16.h"
#include "qsel_disk.h"
#include "qsel_lowrank.h"

#include <errno.h>
#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include "qsel_win.h" /* pthreads 與 mmap 的 Win32 版本 */
#else
#include <fcntl.h>
#include <pthread.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(__aarch64__)
#include <arm_neon.h>
#define QSEL_NEON 1
#else
#define QSEL_NEON 0
#endif

/* x86：以 -mavx2 -mfma（MSVC 為 /arch:AVX2，同時開放 FMA）編譯的那一份用 AVX2 的核心；其他照一般 C（SSE2）。 */
#if !QSEL_NEON && defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#include <immintrin.h>
#define QSEL_AVX2 1
#else
#define QSEL_AVX2 0
#endif
/* 半精度權重（dtype 4）：AVX2 版用 F16C（qsel_dispatch.c 只在 CPU 有 F16C 時選它；
 * 建置要加 -mf16c）。純 C 與 arm64 用 qsel_f16.h（vcvt_f32_f16，尾數走位元轉換）。 */
#if QSEL_AVX2 && (defined(__F16C__) || defined(_MSC_VER))
#define QSEL_F16C 1
#else
#define QSEL_F16C 0
#endif

/* -DQSEL_ACCELERATE (Apple): the matrix products go to Accelerate's cblas_sgemm on
 * dequantized panels of ACC_NT rows instead of the kernel below. */
#ifdef QSEL_ACCELERATE
#include <Accelerate/Accelerate.h>
#define ACC_NT 32
#else
#define ACC_NT 8
#endif

#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "qsel files are little-endian"
#endif

/* ---- file format (see qsel_convert.py) ---- */

#define QSEL_VERSION 3 /* 1：手機的 q4 選字模型；2：另記模型種類（offset 20），權重可為 fp32；3：另有 binary16 等新 dtype、offset 420 的旗標 */
#define HDR_FIXED 424
#define HDR_ENTRY 32
#define MAX_LAYERS 32
#define MAX_TENSORS (16 + MAX_LAYERS * 16 + 32) /* 槽 528–543 留給低秩（LRTAB、COLD…）：見 lowrank-format.md */
#define S_LRTAB 528
#define S_COLD 529
#define FLAG_COLD_TAIL 1u /* offset 420：資料段（與 SHA）之後有冷尾段 */
#define FLAG_LOWRANK 2u   /* offset 420：低秩檔（槽 528 有 LRTAB），與槽 528 是否存在必須一致 */

enum { DT_F32 = 1, DT_Q4B16 = 2, DT_I64 = 3, DT_F16 = 4, DT_E4B11 = 5, DT_U32 = 6, DT_LRTAB = 7, DT_COLD = 8 };
enum {
    S_EMB_NORM, S_FINAL_NORM, S_HEAD_DENSE, S_HEAD_NORM, S_DEC_EMB, S_BASE_EMB, S_TONE_EMB,
    S_TYPE_EMB, S_OUT_IDS, S_OUT_BIAS, S_OUT_Q, S_OUT_S,
    /* 補標點的分類頭：Linear(D, D)＋GELU＋Linear(D, classes)，各有 bias */
    S_CLS1_W = 12, S_CLS1_B, S_CLS2_W, S_CLS2_B,
    S_LAYER0 = 16, S_LAYER_STRIDE = 16,
};
enum {
    L_ATTN_NORM, L_MLP_NORM, L_Q_Q, L_Q_S, L_K_Q, L_K_S, L_V_Q, L_V_S, L_O_Q, L_O_S,
    L_UP_Q, L_UP_S, L_DOWN_Q, L_DOWN_S,
};

/* ---- limits of one call ---- */

#define MAX_L 4096
#define MAX_TARGETS (1 << 20)

/* ---- tiling ---- */

#define NT 8         /* weight rows dequantized at a time (one panel) */
#define MLP_ROWS 96  /* at most this many rows of the MLP at a time (in even chunks) */
#define ATT_ROWS 16  /* query rows per attention task */
#define VCHUNK 256   /* vocabulary rows per output task (fixed, so results do not depend on threads) */

/* 線性層的權重 [n][k]：4-bit 區塊（q、s）、fp32（f，桌面）或 IEEE binary16（h，桌面，dtype 4）。
 * 三種的列都是連續的 k 個元素；同一時間只有一種指標不是 NULL。 */
typedef struct {
    const uint8_t *q; /* [n][k/16][8]: element 2j of a block is the low nibble of byte j */
    const float *s;   /* [n][k/16] */
    const float *f;   /* fp32 [n][k]；有 f 時 q、s、h 為 NULL */
    int n, k;
    const uint16_t *h; /* binary16 [n][k]，小端；有 h 時 q、s、f 為 NULL */
    const uint8_t *e;  /* E4B11（dtype 5）：變長分塊，見 e4_row；有 e 時 q、s、f、h 為 NULL */
    const uint32_t *eo; /* e 的列偏移 [n+1]（位元組，相對 e）；parse 已驗遞增且末項＝e 的長度 */
    uint64_t elen;
} q4mat;

typedef struct {
    const float *attn_norm, *mlp_norm; /* attn_norm is NULL in layer 0 */
    q4mat wq, wk, wv, wo, up, down;
} layer_t;

typedef void (*task_fn)(void *ctx, int task, int thread);

struct qsel_model {
    uint8_t *map;
    size_t map_len;
    uint8_t *dmap; /* separate data mapping, or NULL */
    size_t dmap_len;
    const uint8_t *data;
    size_t data_len;

    int kind; /* QSEL_SELECT 或 QSEL_PUNCT */
    int D, layers, heads, hd, inter, vocab, n_bases, n_tones, n_types, n_out, reading_type;
    float eps, scale, inv_freq[64];
    const float *emb_norm, *final_norm, *head_dense, *head_norm, *dec_emb, *base_emb, *tone_emb,
        *type_emb, *out_bias;
    const uint16_t *dec_h; /* 輸入嵌入表是 binary16 時（dec_emb 為 NULL） */
    /* 低秩檔：輸入嵌入與輸出層由 LRTAB（熱列）與冷尾段（冷列）組成，沒有槽 4、10 的全表；lr_on＝目前實際啟用低秩區間 */
    qsel_lr *lr;
    int lr_on;
    char *path;
    const int64_t *out_ids;
    q4mat out;
    /* 補標點：分類頭（n_cls 類） */
    int n_cls;
    q4mat cls1, cls2;
    const float *cls1_b, *cls2_b;
    layer_t layer[MAX_LAYERS];

    /* threads */
    int threads;
    pthread_t *th;
    pthread_mutex_t mu;
    pthread_cond_t go, done;
    unsigned gen;
    int stop, started;
    task_fn fn;
    void *ctx;
    int ntasks;
    /* claim 的高 32 位是這一輪的 gen、低 32 位是下一個工作；pending 是還沒做完的工作數。 */
    _Atomic uint64_t claim;
    atomic_int pending;
    pthread_mutex_t call;

    /* 前綴快取（qsel_set_prefix_cache），由 call 保護：上一次呼叫前 pc_rows 列每一層的
     * key、value（轉過位置之後），以及算出它們的輸入。pc_kv 是 [pc_alloc][layers][2][D]
     * （以列為主，長大時原有的列不動）；pc_tok [pc_rows][5]；pc_mask [pc_rows][pc_rows]；
     * pc_reach [pc_rows] 是那次呼叫每一列看到的最後一欄（全部欄，不只 pc_rows 以內）。 */
    int pc_max, pc_rows, pc_alloc, pc_reused;
    float *pc_kv;
    int64_t *pc_tok;
    uint8_t *pc_mask;
    int32_t *pc_reach;
};

const char *qsel_strerror(int code) {
    switch (code) {
    case QSEL_OK: return "ok";
    case QSEL_EIO: return "cannot open or map the model file";
    case QSEL_EFORMAT: return "not a qsel model this runtime knows";
    case QSEL_EINPUT: return "inputs out of range or inconsistent";
    case QSEL_ENOMEM: return "out of memory";
    case QSEL_ETHREAD: return "cannot start threads";
    }
    return "unknown error";
}

/* ---- thread pool ---- */

/* 領一個這一輪（gen）的工作；這一輪的工作領完了、或已經是下一輪時回傳 -1。 */
static int claim_task(qsel_model *m, unsigned gen, int n) {
    uint64_t c = atomic_load(&m->claim);
    for (;;) {
        if ((unsigned)(c >> 32) != gen || (int)(uint32_t)c >= n) return -1;
        if (atomic_compare_exchange_weak(&m->claim, &c, c + 1)) return (int)(uint32_t)c;
    }
}

/* 做完一個工作；最後一個叫醒等著的 run()。 */
static void finish_task(qsel_model *m) {
    if (atomic_fetch_sub(&m->pending, 1) == 1) {
        pthread_mutex_lock(&m->mu);
        pthread_cond_signal(&m->done);
        pthread_mutex_unlock(&m->mu);
    }
}

/* run() 只等工作做完，不等每個執行緒報到：CPU 被別的程式占滿時，沒被排到的執行緒不會拖住這一輪
 * （它晚醒來時這一輪的工作已經領完，claim 的 gen 也對不上，什麼都不做）。fn、ctx 只在這一輪的工作
 * 還沒做完時讀：領得到工作就表示 run() 還在等。 */
static void *worker(void *arg) {
    qsel_model *m = arg;
    int id;
    pthread_mutex_lock(&m->mu);
    id = ++m->started;
    unsigned seen = 0; /* gen starts at 0; a job started before this thread ran is still picked up */
    for (;;) {
        while (m->gen == seen && !m->stop) pthread_cond_wait(&m->go, &m->mu);
        if (m->stop) break;
        seen = m->gen;
        task_fn fn = m->fn;
        void *ctx = m->ctx;
        int n = m->ntasks;
        pthread_mutex_unlock(&m->mu);
        for (int t; (t = claim_task(m, seen, n)) >= 0;) {
            fn(ctx, t, id);
            finish_task(m);
        }
        pthread_mutex_lock(&m->mu);
    }
    pthread_mutex_unlock(&m->mu);
    return NULL;
}

static void run(qsel_model *m, task_fn fn, void *ctx, int ntasks) {
    if (m->threads <= 1 || ntasks <= 1) {
        for (int t = 0; t < ntasks; t++) fn(ctx, t, 0);
        return;
    }
    pthread_mutex_lock(&m->mu);
    m->fn = fn;
    m->ctx = ctx;
    m->ntasks = ntasks;
    m->gen++;
    atomic_store(&m->pending, ntasks);
    atomic_store(&m->claim, (uint64_t)m->gen << 32);
    unsigned gen = m->gen;
    pthread_cond_broadcast(&m->go);
    pthread_mutex_unlock(&m->mu);
    for (int t; (t = claim_task(m, gen, ntasks)) >= 0;) {
        fn(ctx, t, 0);
        finish_task(m);
    }
    pthread_mutex_lock(&m->mu);
    while (atomic_load(&m->pending) > 0) pthread_cond_wait(&m->done, &m->mu);
    pthread_mutex_unlock(&m->mu);
}

/* ---- loading ---- */

static uint32_t crc32(const uint8_t *p, size_t n) {
    uint32_t c = 0xffffffffu;
    for (size_t i = 0; i < n; i++) {
        c ^= p[i];
        for (int k = 0; k < 8; k++) c = (c >> 1) ^ (0xedb88320u & (0u - (c & 1)));
    }
    return ~c;
}

static uint32_t rd32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static uint64_t rd64(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }

#ifdef _WIN32
static int map_file(const char *path, uint8_t **out, size_t *len) {
    void *p = qsel_map_readonly(path, len);
    if (!p) return QSEL_EIO;
    *out = p;
    return QSEL_OK;
}
#define munmap qsel_unmap
#else
static int map_file(const char *path, uint8_t **out, size_t *len) {
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return QSEL_EIO;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        int e = errno;
        close(fd);
        errno = e;
        return QSEL_EIO;
    }
    /* 32 位元平台：off_t 可能是 64 位元（_FILE_OFFSET_BITS=64），size_t 只有 32 位元，轉型會截斷成只映射前段 */
    if ((uintmax_t)st.st_size > SIZE_MAX) {
        close(fd);
        errno = EFBIG;
        return QSEL_EIO;
    }
    void *p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    int e = errno;
    close(fd);
    if (p == MAP_FAILED) {
        errno = e;
        return QSEL_EIO;
    }
    *out = p;
    *len = (size_t)st.st_size;
    return QSEL_OK;
}
#endif

typedef struct {
    int present, dtype;
    uint32_t rows, cols;
    const uint8_t *ptr;
    uint64_t len;
} entry_t;

static int get(const entry_t *e, int slot, int dtype, uint32_t rows, uint32_t cols, const void **out) {
    if (!e[slot].present || e[slot].dtype != dtype || e[slot].rows != rows || e[slot].cols != cols) return 0;
    *out = e[slot].ptr;
    return 1;
}

/* 線性層：v1 一定是 4-bit（qslot 與 qslot+1 的 scale）；v2 也可以是 fp32 或 binary16 [n][k]（只用 qslot）。
 * k 必須是 32 的倍數（4-bit 一次還原兩個區塊；fp32 的核心一次讀 4 個 k）。 */
static int get_q4(const entry_t *e, int qslot, int n, int k, q4mat *w) {
    const void *q, *s;
    memset(w, 0, sizeof *w);
    if (k % 32) return 0;
    if (e[qslot].present && e[qslot].dtype == DT_F16) {
        if (!get(e, qslot, DT_F16, n, k, &q) || e[qslot + 1].present) return 0;
        w->h = q;
    } else if (e[qslot].present && e[qslot].dtype == DT_E4B11) {
        /* 列偏移表在下一個槽：u32[n+1]，從 0 起遞增，每列至少 k/64 個最小塊、至多 k/64 個最大塊，末項＝資料長度 */
        const void *o;
        if (k % 64 || !get(e, qslot, DT_E4B11, n, k, &q) || !get(e, qslot + 1, DT_U32, 1, n + 1, &o)) return 0;
        const uint32_t *eo = o;
        uint32_t lo = (uint32_t)(k / 64) * 19, hi = (uint32_t)(k / 64) * 129;
        if (rd32((const uint8_t *)eo) != 0) return 0;
        for (int i = 0; i < n; i++) {
            uint32_t a = rd32((const uint8_t *)(eo + i)), b = rd32((const uint8_t *)(eo + i + 1));
            if (b < a || b - a < lo || b - a > hi) return 0;
        }
        if (rd32((const uint8_t *)(eo + n)) != e[qslot].len) return 0;
        w->e = q;
        w->eo = eo;
        w->elen = e[qslot].len;
    } else if (e[qslot].present && e[qslot].dtype == DT_F32) {
        if (!get(e, qslot, DT_F32, n, k, &q) || e[qslot + 1].present) return 0;
        w->f = q;
    } else {
        if (!get(e, qslot, DT_Q4B16, n, k, &q) || !get(e, qslot + 1, DT_F32, n, k / 16, &s)) return 0;
        w->q = q;
        w->s = s;
    }
    w->n = n;
    w->k = k;
    return 1;
}

static int parse(qsel_model *m) {
    const uint8_t *h = m->map;
    uint32_t version = m->map_len < HDR_FIXED ? 0 : rd32(h + 8);
    if (m->map_len < HDR_FIXED || memcmp(h, "0CQSEL1\0", 8) != 0 || version < 1 || version > QSEL_VERSION)
        return QSEL_EFORMAT;
    m->kind = version == 1 ? QSEL_SELECT : (int)rd32(h + 20);
    if (m->kind != QSEL_SELECT && m->kind != QSEL_PUNCT) return QSEL_EFORMAT;
    /* offset 420：v3 的旗標。目前沒有定義任何位元；v1、v2 這 4 bytes 本來就是保留的 0。 */
    uint32_t flags = rd32(h + 420);
    if ((flags & ~(FLAG_COLD_TAIL | FLAG_LOWRANK)) || (flags && version < 3) || (flags && m->dmap)) return QSEL_EFORMAT;
    uint32_t hbytes = rd32(h + 12);
    if (hbytes < HDR_FIXED || hbytes > m->map_len) return QSEL_EFORMAT;
    /* Bound the CRC scratch allocation by the format, even for large mapped files. */
    uint32_t nt = rd32(h + 416);
    if (nt > MAX_TENSORS || (uint64_t)HDR_FIXED + (uint64_t)nt * HDR_ENTRY != hbytes) return QSEL_EFORMAT;
    {
        uint8_t *copy = malloc(hbytes);
        if (!copy) return QSEL_ENOMEM;
        memcpy(copy, h, hbytes);
        memset(copy + 16, 0, 4);
        uint32_t c = crc32(copy, hbytes);
        free(copy);
        if (c != rd32(h + 16)) return QSEL_EFORMAT;
    }
    uint64_t doff = rd64(h + 24), dlen = rd64(h + 32);
    if (m->dmap) {
        if (doff != 0 || dlen != m->dmap_len) return QSEL_EFORMAT;
        m->data = m->dmap;
    } else {
        if (doff < hbytes || doff % 4096 || doff > m->map_len) return QSEL_EFORMAT;
        if (flags & FLAG_COLD_TAIL ? m->map_len - doff < dlen : m->map_len - doff != dlen) return QSEL_EFORMAT;
        m->data = m->map + doff;
    }
    m->data_len = (size_t)dlen;
    const uint8_t *c = h + 104;
    m->D = (int)rd32(c + 0);
    m->layers = (int)rd32(c + 4);
    m->heads = (int)rd32(c + 8);
    m->hd = (int)rd32(c + 12);
    m->inter = (int)rd32(c + 16);
    m->vocab = (int)rd32(c + 20);
    m->n_bases = (int)rd32(c + 24);
    m->n_tones = (int)rd32(c + 28);
    m->n_types = (int)rd32(c + 32);
    m->n_out = (int)rd32(c + 36);
    uint32_t block = rd32(c + 40);
    m->reading_type = (int)rd32(c + 44);
    memcpy(&m->eps, h + 152, 4);
    memcpy(&m->scale, h + 156, 4);
    memcpy(m->inv_freq, h + 160, sizeof m->inv_freq);
    int select = m->kind == QSEL_SELECT;
    if (block != 16 || m->D <= 0 || m->D > 4096 || m->D % 32 || m->layers < 1 || m->layers > MAX_LAYERS ||
        m->heads < 1 || m->heads > m->D || m->hd < 8 || m->hd % 8 || m->hd > 128 || m->heads * m->hd != m->D || m->inter <= 0 ||
        m->inter % 32 || m->inter > 16384 || m->vocab <= 0 || m->vocab > (1 << 24) || m->n_types <= 0 ||
        (select && (m->n_bases <= 0 || m->n_tones <= 0 || m->n_out <= 0 || m->n_out > m->vocab)) ||
        !(m->eps > 0 && m->eps < 1) || !(m->scale > 0 && m->scale < 1e3f))
        return QSEL_EFORMAT;
    entry_t e[MAX_TENSORS];
    uint64_t cold_off = 0, cold_len = 0;
    memset(e, 0, sizeof e);
    for (uint32_t i = 0; i < nt; i++) {
        const uint8_t *t = h + HDR_FIXED + (size_t)i * HDR_ENTRY;
        uint32_t slot = rd32(t), dtype = rd32(t + 4), rows = rd32(t + 8), cols = rd32(t + 12);
        uint64_t off = rd64(t + 16), len = rd64(t + 24);
        if (slot >= MAX_TENSORS || e[slot].present || off % 64) return QSEL_EFORMAT;
        uint64_t elements = (uint64_t)rows * cols;
        if (!elements) return QSEL_EFORMAT;
        if (dtype == DT_COLD) { /* 冷尾段：在資料段之外，不映射進來用，只記下檔案裡的位置 */
            if (version < 3 || slot != S_COLD || !(flags & FLAG_COLD_TAIL) || off < dlen || off > m->map_len - doff ||
                len > m->map_len - doff - off || elements > UINT64_MAX / 2 || len != elements * 2)
                return QSEL_EFORMAT;
            cold_off = doff + off, cold_len = len;
            e[slot] = (entry_t){1, DT_COLD, rows, cols, NULL};
            continue;
        }
        if (off > dlen || len > dlen - off) return QSEL_EFORMAT;
        if (dtype == DT_LRTAB) {
            if (version < 3 || slot != S_LRTAB || rows != 1 || len != cols) return QSEL_EFORMAT;
        } else if (dtype == DT_Q4B16) {
            if (cols % 16 || len != elements / 2) return QSEL_EFORMAT;
        } else if (dtype == DT_E4B11) {
            /* 每塊 64 個值，最小 3+16 位元組（2 位）、最大 129（f16）；實際長度由列偏移表檢查 */
            if (version < 3 || cols % 64 || elements > UINT64_MAX / 129 || len < elements / 64 * 19 || len > elements / 64 * 129 ||
                len > 0xffffffffu)
                return QSEL_EFORMAT;
        } else if (dtype == DT_U32) {
            if (version < 3 || rows != 1 || cols < 2 || len != (uint64_t)cols * 4) return QSEL_EFORMAT;
        } else {
            unsigned width = dtype == DT_F32 ? 4 : dtype == DT_I64 ? 8 : dtype == DT_F16 ? 2 : 0;
            if (dtype == DT_F16 && version < 3) return QSEL_EFORMAT; /* v3 才有的 dtype：v1、v2 檔裡出現就是壞檔 */
            if (!width || elements > UINT64_MAX / width || len != elements * width) return QSEL_EFORMAT;
        }
        e[slot] = (entry_t){1, (int)dtype, rows, cols, m->data + off, len};
    }
    const void *p;
    int D = m->D;
#define NEED(slot, dt, r, cl, dst) do { if (!get(e, slot, dt, r, cl, &p)) return QSEL_EFORMAT; dst = p; } while (0)
    NEED(S_EMB_NORM, DT_F32, 1, D, m->emb_norm);
    NEED(S_FINAL_NORM, DT_F32, 1, D, m->final_norm);
    NEED(S_HEAD_DENSE, DT_F32, D, D, m->head_dense);
    NEED(S_HEAD_NORM, DT_F32, 1, D, m->head_norm);
    int lowrank = e[S_LRTAB].present;
    if (lowrank != !!(flags & FLAG_LOWRANK) || e[S_COLD].present != !!(flags & FLAG_COLD_TAIL)) return QSEL_EFORMAT;
    if (lowrank) {
        /* 輸入嵌入與輸出層都從低秩表取：槽 4、10 不能同時存在；COLD 有沒有取決於有沒有冷列（qsel_lr_open 核對） */
        if (!select || e[S_DEC_EMB].present || e[S_OUT_Q].present || e[S_OUT_Q + 1].present || (e[S_COLD].present && !cold_len) ||
            (!e[S_COLD].present && (flags & FLAG_COLD_TAIL)))
            return QSEL_EFORMAT;
        int lrc = qsel_lr_open(&m->lr, e[S_LRTAB].ptr, e[S_LRTAB].cols, m->vocab, D, m->path, cold_off, cold_len);
        if (lrc != QSEL_LR_OK) return lrc == QSEL_LR_EIO ? QSEL_EIO : lrc == QSEL_LR_ENOMEM ? QSEL_ENOMEM : QSEL_EFORMAT;
        const char *fb = getenv("QSEL_WEIGHTS_FALLBACK");
        m->lr_on = !(fb && fb[0] == '1') && qsel_disk_class(m->path) == QSEL_DISK_SSD;
    } else if (e[S_COLD].present) {
        return QSEL_EFORMAT;
    }
    if (lowrank) {
        /* 沒有全表 */
    } else if (get(e, S_DEC_EMB, DT_F16, m->vocab, D, &p)) {
        m->dec_h = p;
    } else {
        NEED(S_DEC_EMB, DT_F32, m->vocab, D, m->dec_emb);
    }
    NEED(S_TYPE_EMB, DT_F32, m->n_types, D, m->type_emb);
    if (select) {
        NEED(S_BASE_EMB, DT_F32, m->n_bases, D, m->base_emb);
        NEED(S_TONE_EMB, DT_F32, m->n_tones, D, m->tone_emb);
        NEED(S_OUT_IDS, DT_I64, 1, m->n_out, m->out_ids);
        NEED(S_OUT_BIAS, DT_F32, 1, m->vocab, m->out_bias);
        if (lowrank) m->out = (q4mat){.n = m->vocab, .k = D};
        else if (!get_q4(e, S_OUT_Q, m->vocab, D, &m->out)) return QSEL_EFORMAT;
        if (version == 1 && (m->out.f || m->out.h)) return QSEL_EFORMAT;
        if (m->out.e) return QSEL_EFORMAT; /* 輸出層（與輸入嵌入共用）只能是 f32、f16 */
    } else {
        /* 補標點：分類頭；沒有讀音嵌入與詞表輸出層 */
        if (!e[S_CLS2_W].present || e[S_CLS2_W].cols != (uint32_t)D) return QSEL_EFORMAT;
        m->n_cls = (int)e[S_CLS2_W].rows;
        if (m->n_cls < 2 || m->n_cls > 64) return QSEL_EFORMAT;
        if (!get(e, S_CLS1_W, DT_F32, D, D, &p)) return QSEL_EFORMAT;
        m->cls1 = (q4mat){.f = p, .n = D, .k = D};
        if (!get(e, S_CLS2_W, DT_F32, m->n_cls, D, &p)) return QSEL_EFORMAT;
        m->cls2 = (q4mat){.f = p, .n = m->n_cls, .k = D};
        NEED(S_CLS1_B, DT_F32, 1, D, m->cls1_b);
        NEED(S_CLS2_B, DT_F32, 1, m->n_cls, m->cls2_b);
        for (int s = S_BASE_EMB; s <= S_TONE_EMB; s++)
            if (e[s].present) return QSEL_EFORMAT;
        for (int s = S_OUT_IDS; s <= S_OUT_S; s++)
            if (e[s].present) return QSEL_EFORMAT;
    }
    for (int l = 0; l < m->layers; l++) {
        int b = S_LAYER0 + l * S_LAYER_STRIDE;
        layer_t *ly = &m->layer[l];
        if (l == 0) {
            if (e[b + L_ATTN_NORM].present) return QSEL_EFORMAT;
            ly->attn_norm = NULL;
        } else {
            NEED(b + L_ATTN_NORM, DT_F32, 1, D, ly->attn_norm);
        }
        NEED(b + L_MLP_NORM, DT_F32, 1, D, ly->mlp_norm);
        if (!get_q4(e, b + L_Q_Q, D, D, &ly->wq) || !get_q4(e, b + L_K_Q, D, D, &ly->wk) ||
            !get_q4(e, b + L_V_Q, D, D, &ly->wv) || !get_q4(e, b + L_O_Q, D, D, &ly->wo) ||
            !get_q4(e, b + L_UP_Q, 2 * m->inter, D, &ly->up) || !get_q4(e, b + L_DOWN_Q, D, m->inter, &ly->down))
            return QSEL_EFORMAT;
        if (version == 1 && (ly->wq.f || ly->wk.f || ly->wv.f || ly->wo.f || ly->up.f || ly->down.f || ly->wq.h || ly->wk.h ||
                             ly->wv.h || ly->wo.h || ly->up.h || ly->down.h))
            return QSEL_EFORMAT;
    }
#undef NEED
    for (int i = 0; i < m->n_out; i++)
        if (m->out_ids[i] < 0 || m->out_ids[i] >= m->vocab) return QSEL_EFORMAT;
    /* The embedding table is read a few rows at a time: no readahead around them. */
#ifndef _WIN32
    if (m->dec_h || m->dec_emb) {
        uintptr_t pg = (uintptr_t)sysconf(_SC_PAGESIZE);
        uintptr_t a = m->dec_h ? (uintptr_t)m->dec_h : (uintptr_t)m->dec_emb;
        uintptr_t z = a + (uintptr_t)m->vocab * D * (m->dec_h ? 2 : 4);
        a = (a + pg - 1) & ~(pg - 1);
        z &= ~(pg - 1);
        if (z > a) madvise((void *)a, z - a, MADV_RANDOM);
    }
#endif
    return QSEL_OK;
}

int qsel_open(const char *path, const char *data_path, int threads, qsel_model **out) {
    *out = NULL;
    if (threads < 1) threads = 1;
    if (threads > 64) threads = 64;
    qsel_model *m = calloc(1, sizeof *m);
    if (!m) return QSEL_ENOMEM;
    size_t plen = strlen(path) + 1;
    m->path = malloc(plen);
    if (!m->path) {
        free(m);
        return QSEL_ENOMEM;
    }
    memcpy(m->path, path, plen);
    int rc = map_file(path, &m->map, &m->map_len);
    if (rc == QSEL_OK && data_path) rc = map_file(data_path, &m->dmap, &m->dmap_len);
    if (rc == QSEL_OK) rc = parse(m);
    if (rc != QSEL_OK) {
        int e = errno;
        if (m->map) munmap(m->map, m->map_len);
        if (m->dmap) munmap(m->dmap, m->dmap_len);
        qsel_lr_close(m->lr);
        free(m->path);
        free(m);
        errno = e;
        return rc;
    }
    pthread_mutex_init(&m->mu, NULL);
    pthread_mutex_init(&m->call, NULL);
    pthread_cond_init(&m->go, NULL);
    pthread_cond_init(&m->done, NULL);
    m->threads = 1;
    if (threads > 1) {
        m->th = calloc((size_t)threads - 1, sizeof *m->th);
        if (!m->th) {
            qsel_close(m);
            return QSEL_ENOMEM;
        }
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setstacksize(&attr, 256 * 1024);
        for (int i = 0; i < threads - 1; i++) {
            if (pthread_create(&m->th[i], &attr, worker, m) != 0) {
                pthread_attr_destroy(&attr);
                qsel_close(m);
                return QSEL_ETHREAD;
            }
            m->threads++;
        }
        pthread_attr_destroy(&attr);
    }
    *out = m;
    return QSEL_OK;
}

static void prefix_free(qsel_model *m) {
    free(m->pc_kv);
    free(m->pc_tok);
    free(m->pc_mask);
    free(m->pc_reach);
    m->pc_kv = NULL, m->pc_tok = NULL, m->pc_mask = NULL, m->pc_reach = NULL;
    m->pc_rows = m->pc_alloc = 0;
}

void qsel_close(qsel_model *m) {
    if (!m) return;
    prefix_free(m);
    if (m->threads > 1) {
        pthread_mutex_lock(&m->mu);
        m->stop = 1;
        pthread_cond_broadcast(&m->go);
        pthread_mutex_unlock(&m->mu);
        for (int i = 0; i < m->threads - 1; i++) pthread_join(m->th[i], NULL);
    }
    free(m->th);
    pthread_mutex_destroy(&m->mu);
    pthread_mutex_destroy(&m->call);
    pthread_cond_destroy(&m->go);
    pthread_cond_destroy(&m->done);
    if (m->map) munmap(m->map, m->map_len);
    if (m->dmap) munmap(m->dmap, m->dmap_len);
    qsel_lr_close(m->lr);
    free(m->path);
    free(m);
}

void qsel_release_pages(qsel_model *m) {
    pthread_mutex_lock(&m->call);
    prefix_free(m); /* 快取是一般的 dirty 記憶體，最先還 */
#ifdef _WIN32
    /* 映射的頁是乾淨的，從工作集拿掉就好；這個行程只有模型 */
    SetProcessWorkingSetSize(GetCurrentProcess(), (SIZE_T)-1, (SIZE_T)-1);
#else
    madvise(m->map, m->map_len, MADV_DONTNEED);
    if (m->dmap) madvise(m->dmap, m->dmap_len, MADV_DONTNEED);
#endif
    pthread_mutex_unlock(&m->call);
}

/* ---- kernels ---- */

/* n 個 binary16 轉成 fp32（呼叫端傳入的 n 是 8 的倍數）。AVX2 用 F16C；純 C 與 arm64 用 qsel_f16_to_f32。
 * 三者在 NaN 之外逐位元相同。F16C 與 vcvt 會把 signaling NaN 變成 quiet，模型裡沒有 NaN，轉檔器也拒絕非有限值。 */
static void h2f_n(const uint16_t *src, float *dst, int n) {
#if QSEL_F16C
    int i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + i))));
    for (; i < n; i++) dst[i] = qsel_f16_to_f32_scalar(src[i]);
#else
    qsel_f16_to_f32(src, dst, n);
#endif
}

/* E4B11 的一列（k 個值）→ fp32。每塊 64 個值：1 位元組位寬 w；w<16：f16 尺度（2 位元組）＋ 64 個 w 位元的碼
 * （由低位元起連續），值＝(碼−L)·尺度，L＝2^(w−1)−1；w＝16：64 個原樣的 f16。乘積在 fp32 內精確（|碼−L|≤2047、
 * 尺度為 f16），所以任何實作的結果都逐位元相同。壞檔（位寬不合法、塊超出列、碼超過 2L、尺度非有限）不會越界讀：
 * 那一塊一律還原成 0，其後的塊也不再解（列偏移已保證列落在檔內）。 */
static void e4_row(const uint8_t *p, const uint8_t *end, int k, float *o) {
    int g = 0;
    for (; g < k / 64; g++, o += 64) {
        if (p >= end) break;
        int w = *p++;
        if (w == 16) {
            if (end - p < 128) { p = end; break; }
            uint16_t t[64];
            memcpy(t, p, 128); /* p 不一定對齊 */
            h2f_n(t, o, 64);
            p += 128;
            continue;
        }
        if (w < 2 || w > 12 || end - p < 2 + 8 * w) { p = end; break; }
        uint16_t sh;
        memcpy(&sh, p, 2);
        float s = qsel_f16_to_f32_scalar(sh);
        p += 2;
        if (!isfinite(s)) { p = end; break; }
        const int L = (1 << (w - 1)) - 1;
        const uint32_t mask = (1u << w) - 1;
        uint64_t acc = 0;
        int nb = 0, bad = 0;
        for (int i = 0; i < 64; i++) {
            while (nb < w) { acc |= (uint64_t)*p++ << nb; nb += 8; }
            int c = (int)(acc & mask);
            acc >>= w;
            nb -= w;
            bad |= c > 2 * L;
            o[i] = (float)(c - L) * s;
        }
        if (bad) { memset(o, 0, 64 * sizeof *o); p = end; g++; o += 64; break; }
    }
    if (g < k / 64) memset(o, 0, (size_t)(k - g * 64) * sizeof *o);
}

/* Rows [n0, n0+nr) of w as fp32, row-major [nr][k]; with nr < NT, zero rows up to NT. */
static void dequant(const q4mat *w, int n0, int nr, float *panel) {
    int kb = w->k / 16;
    if (w->e) {
        for (int r = 0; r < nr; r++)
            e4_row(w->e + w->eo[n0 + r], w->e + w->eo[n0 + r + 1], w->k, panel + (size_t)r * w->k);
        if (nr < NT) memset(panel + (size_t)nr * w->k, 0, (size_t)(NT - nr) * w->k * 4);
        return;
    }
    if (w->h) {
        h2f_n(w->h + (size_t)n0 * w->k, panel, nr * w->k);
        if (nr < NT) memset(panel + (size_t)nr * w->k, 0, (size_t)(NT - nr) * w->k * 4);
        return;
    }
    if (w->f) {
        memcpy(panel, w->f + (size_t)n0 * w->k, (size_t)nr * w->k * 4);
        if (nr < NT) memset(panel + (size_t)nr * w->k, 0, (size_t)(NT - nr) * w->k * 4);
        return;
    }
    for (int r = 0; r < nr; r++) {
        const uint8_t *q = w->q + (size_t)(n0 + r) * kb * 8;
        const float *s = w->s + (size_t)(n0 + r) * kb;
        float *o = panel + (size_t)r * w->k;
#if QSEL_NEON
        /* two blocks (32 weights, 16 bytes) at a time; k % 32 == 0 */
        for (int b = 0; b < kb; b += 2, q += 16, o += 32) {
            uint8x16_t v = vld1q_u8(q);
            uint8x16x2_t z = vzipq_u8(vandq_u8(v, vdupq_n_u8(15)), vshrq_n_u8(v, 4));
            int8x16_t i0 = vsubq_s8(vreinterpretq_s8_u8(z.val[0]), vdupq_n_s8(8));
            int8x16_t i1 = vsubq_s8(vreinterpretq_s8_u8(z.val[1]), vdupq_n_s8(8));
            float32x2_t sc = vld1_f32(s + b);
            int16x8_t a0 = vmovl_s8(vget_low_s8(i0)), a1 = vmovl_high_s8(i0);
            int16x8_t a2 = vmovl_s8(vget_low_s8(i1)), a3 = vmovl_high_s8(i1);
            vst1q_f32(o + 0, vmulq_lane_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a0))), sc, 0));
            vst1q_f32(o + 4, vmulq_lane_f32(vcvtq_f32_s32(vmovl_high_s16(a0)), sc, 0));
            vst1q_f32(o + 8, vmulq_lane_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a1))), sc, 0));
            vst1q_f32(o + 12, vmulq_lane_f32(vcvtq_f32_s32(vmovl_high_s16(a1)), sc, 0));
            vst1q_f32(o + 16, vmulq_lane_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a2))), sc, 1));
            vst1q_f32(o + 20, vmulq_lane_f32(vcvtq_f32_s32(vmovl_high_s16(a2)), sc, 1));
            vst1q_f32(o + 24, vmulq_lane_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a3))), sc, 1));
            vst1q_f32(o + 28, vmulq_lane_f32(vcvtq_f32_s32(vmovl_high_s16(a3)), sc, 1));
        }
#else
        for (int b = 0; b < kb; b++, q += 8, o += 16) {
            float sc = s[b];
            for (int j = 0; j < 8; j++) {
                o[2 * j] = (float)((int)(q[j] & 15) - 8) * sc;
                o[2 * j + 1] = (float)((int)(q[j] >> 4) - 8) * sc;
            }
        }
#endif
    }
    if (nr < NT) memset(panel + (size_t)nr * w->k, 0, (size_t)(NT - nr) * w->k * 4);
}

static uint64_t xt_floats(uint64_t rows, uint64_t k) { return (rows + 7) / 8 * 8 * k; }

#ifndef QSEL_ACCELERATE
/* Activations go k-major in tiles of 8 rows: tile t is rows 8t..8t+7 as [k][8],
 * zero past the last row. Then a weight row is one vector per 4 k and is broadcast
 * lane by lane against 8 rows at once (outer product), which needs a quarter of the
 * loads of row-by-row dot products: that is what bounds an in-order core like A55. */

static void pack_x(const float *x, int ldx, int rows, int k, float *xt) {
    for (int t = 0; t < rows; t += 8) {
        float *o = xt + (size_t)t * k;
        int mw = rows - t < 8 ? rows - t : 8;
        for (int i = 0; i < mw; i++) {
            const float *r = x + (size_t)(t + i) * ldx;
            for (int p = 0; p < k; p++) o[(size_t)p * 8 + i] = r[p];
        }
        for (int i = mw; i < 8; i++)
            for (int p = 0; p < k; p++) o[(size_t)p * 8 + i] = 0;
    }
}

/* c[n*8 + m] = sum_p w[n][p] * xt[p][m], p < k, for 8 weight rows (stride ldw) and
 * the 8 (wide) or first 4 rows of one activation tile. k % 4 == 0. */
#if QSEL_NEON
#define LANE(acc, x, v, l) acc = vfmaq_laneq_f32(acc, x, v, l)
/* 8 weight rows x 8 activation rows: 16 accumulators, 8 weight vectors, 2 activation vectors */
__attribute__((noinline)) static void kernel8(const float *w, int ldw, const float *xt, int k, float *c) {
    float32x4_t z = vdupq_n_f32(0);
    float32x4_t a0 = z, a1 = z, a2 = z, a3 = z, a4 = z, a5 = z, a6 = z, a7 = z;
    float32x4_t b0 = z, b1 = z, b2 = z, b3 = z, b4 = z, b5 = z, b6 = z, b7 = z;
    for (int p = 0; p < k; p += 4, w += 4) {
        float32x4_t v0 = vld1q_f32(w), v1 = vld1q_f32(w + ldw), v2 = vld1q_f32(w + 2 * ldw), v3 = vld1q_f32(w + 3 * ldw);
        float32x4_t v4 = vld1q_f32(w + 4 * ldw), v5 = vld1q_f32(w + 5 * ldw), v6 = vld1q_f32(w + 6 * ldw),
                    v7 = vld1q_f32(w + 7 * ldw);
#define STEP(l)                                                                                 \
    do {                                                                                        \
        float32x4_t xl = vld1q_f32(xt + (size_t)(p + l) * 8), xh = vld1q_f32(xt + (size_t)(p + l) * 8 + 4); \
        LANE(a0, xl, v0, l); LANE(b0, xh, v0, l); LANE(a1, xl, v1, l); LANE(b1, xh, v1, l);     \
        LANE(a2, xl, v2, l); LANE(b2, xh, v2, l); LANE(a3, xl, v3, l); LANE(b3, xh, v3, l);     \
        LANE(a4, xl, v4, l); LANE(b4, xh, v4, l); LANE(a5, xl, v5, l); LANE(b5, xh, v5, l);     \
        LANE(a6, xl, v6, l); LANE(b6, xh, v6, l); LANE(a7, xl, v7, l); LANE(b7, xh, v7, l);     \
    } while (0)
        STEP(0);
        STEP(1);
        STEP(2);
        STEP(3);
#undef STEP
    }
    vst1q_f32(c + 0, a0); vst1q_f32(c + 8, a1); vst1q_f32(c + 16, a2); vst1q_f32(c + 24, a3);
    vst1q_f32(c + 32, a4); vst1q_f32(c + 40, a5); vst1q_f32(c + 48, a6); vst1q_f32(c + 56, a7);
    vst1q_f32(c + 4, b0); vst1q_f32(c + 12, b1); vst1q_f32(c + 20, b2); vst1q_f32(c + 28, b3);
    vst1q_f32(c + 36, b4); vst1q_f32(c + 44, b5); vst1q_f32(c + 52, b6); vst1q_f32(c + 60, b7);
}

/* the same for the first 4 rows of a tile */
__attribute__((noinline)) static void kernel4(const float *w, int ldw, const float *xt, int k, float *c) {
    float32x4_t z = vdupq_n_f32(0);
    float32x4_t a0 = z, a1 = z, a2 = z, a3 = z, a4 = z, a5 = z, a6 = z, a7 = z;
    for (int p = 0; p < k; p += 4, w += 4) {
        float32x4_t v0 = vld1q_f32(w), v1 = vld1q_f32(w + ldw), v2 = vld1q_f32(w + 2 * ldw), v3 = vld1q_f32(w + 3 * ldw);
        float32x4_t v4 = vld1q_f32(w + 4 * ldw), v5 = vld1q_f32(w + 5 * ldw), v6 = vld1q_f32(w + 6 * ldw),
                    v7 = vld1q_f32(w + 7 * ldw);
#define STEP(l)                                                                                 \
    do {                                                                                        \
        float32x4_t xl = vld1q_f32(xt + (size_t)(p + l) * 8);                                   \
        LANE(a0, xl, v0, l); LANE(a1, xl, v1, l); LANE(a2, xl, v2, l); LANE(a3, xl, v3, l);     \
        LANE(a4, xl, v4, l); LANE(a5, xl, v5, l); LANE(a6, xl, v6, l); LANE(a7, xl, v7, l);     \
    } while (0)
        STEP(0);
        STEP(1);
        STEP(2);
        STEP(3);
#undef STEP
    }
    z = vdupq_n_f32(0);
    vst1q_f32(c + 0, a0); vst1q_f32(c + 8, a1); vst1q_f32(c + 16, a2); vst1q_f32(c + 24, a3);
    vst1q_f32(c + 32, a4); vst1q_f32(c + 40, a5); vst1q_f32(c + 48, a6); vst1q_f32(c + 56, a7);
    for (int n = 0; n < 8; n++) vst1q_f32(c + n * 8 + 4, z);
}
#undef LANE

static void kernel(const float *w, int ldw, const float *xt, int k, int wide, float *c) {
    if (wide) kernel8(w, ldw, xt, k, c);
    else kernel4(w, ldw, xt, k, c);
}
#elif QSEL_AVX2
/* 8 列權重 x 一塊 8 列活化值：每個 k 讀一次活化值（8 列），權重逐列廣播；8 個累加器。
 * 跟一般 C 版本同樣的運算順序（每個 k 依序 FMA），只是 FMA 不另外捨入。 */
static void kernel(const float *w, int ldw, const float *xt, int k, int wide, float *c) {
    (void)wide;
    __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
    const float *w1 = w + ldw, *w2 = w + 2 * (size_t)ldw, *w3 = w + 3 * (size_t)ldw, *w4 = w + 4 * (size_t)ldw,
                *w5 = w + 5 * (size_t)ldw, *w6 = w + 6 * (size_t)ldw, *w7 = w + 7 * (size_t)ldw;
    for (int p = 0; p < k; p++) {
        __m256 xv = _mm256_loadu_ps(xt + (size_t)p * 8);
        a0 = _mm256_fmadd_ps(_mm256_broadcast_ss(w + p), xv, a0);
        a1 = _mm256_fmadd_ps(_mm256_broadcast_ss(w1 + p), xv, a1);
        a2 = _mm256_fmadd_ps(_mm256_broadcast_ss(w2 + p), xv, a2);
        a3 = _mm256_fmadd_ps(_mm256_broadcast_ss(w3 + p), xv, a3);
        a4 = _mm256_fmadd_ps(_mm256_broadcast_ss(w4 + p), xv, a4);
        a5 = _mm256_fmadd_ps(_mm256_broadcast_ss(w5 + p), xv, a5);
        a6 = _mm256_fmadd_ps(_mm256_broadcast_ss(w6 + p), xv, a6);
        a7 = _mm256_fmadd_ps(_mm256_broadcast_ss(w7 + p), xv, a7);
    }
    _mm256_storeu_ps(c, a0), _mm256_storeu_ps(c + 8, a1), _mm256_storeu_ps(c + 16, a2), _mm256_storeu_ps(c + 24, a3);
    _mm256_storeu_ps(c + 32, a4), _mm256_storeu_ps(c + 40, a5), _mm256_storeu_ps(c + 48, a6), _mm256_storeu_ps(c + 56, a7);
}

/* 雙塊核心：8 列權重 x 兩塊（各 8 列）活化值。權重分兩趟、每趟 4 列：4 列x2 塊＝8 個累加器＋2 個活化值＋1 個廣播
 * ＝11 個 ymm（8 列x2 塊要 16 個累加器，放不下）。每個 k：4 次廣播＋2 次活化值載入配 8 次 FMA＝0.75 次載入／FMA
 * （單塊核心 9/8＝1.125）。每個累加器仍是同一個輸出、k 依序、同樣的 FMA，結果逐位元相同。 */
static void kernel2(const float *w, int ldw, const float *xa, const float *xb, int k, float *ca, float *cb) {
    for (int r = 0; r < 8; r += 4) {
        const float *w0 = w + (size_t)r * ldw, *w1 = w0 + ldw, *w2 = w0 + 2 * (size_t)ldw, *w3 = w0 + 3 * (size_t)ldw;
        __m256 a0 = _mm256_setzero_ps(), a1 = a0, a2 = a0, a3 = a0, b0 = a0, b1 = a0, b2 = a0, b3 = a0;
        for (int p = 0; p < k; p++) {
            __m256 xv = _mm256_loadu_ps(xa + (size_t)p * 8), yv = _mm256_loadu_ps(xb + (size_t)p * 8), t;
            t = _mm256_broadcast_ss(w0 + p), a0 = _mm256_fmadd_ps(t, xv, a0), b0 = _mm256_fmadd_ps(t, yv, b0);
            t = _mm256_broadcast_ss(w1 + p), a1 = _mm256_fmadd_ps(t, xv, a1), b1 = _mm256_fmadd_ps(t, yv, b1);
            t = _mm256_broadcast_ss(w2 + p), a2 = _mm256_fmadd_ps(t, xv, a2), b2 = _mm256_fmadd_ps(t, yv, b2);
            t = _mm256_broadcast_ss(w3 + p), a3 = _mm256_fmadd_ps(t, xv, a3), b3 = _mm256_fmadd_ps(t, yv, b3);
        }
        float *oa = ca + r * 8, *ob = cb + r * 8;
        _mm256_storeu_ps(oa, a0), _mm256_storeu_ps(oa + 8, a1), _mm256_storeu_ps(oa + 16, a2), _mm256_storeu_ps(oa + 24, a3);
        _mm256_storeu_ps(ob, b0), _mm256_storeu_ps(ob + 8, b1), _mm256_storeu_ps(ob + 16, b2), _mm256_storeu_ps(ob + 24, b3);
    }
}

/* 窄尾塊核心：最後一塊只有 <=4 列活化值時，用 xmm（4 個 lane）算；8 列權重、8 個 xmm 累加器。
 * 活化值只讀前 4 個 lane；輸出 c[b*8+i] 的 i>=4 補 0（跟舊核心補 0 列的結果一致，且後面不使用）。 */
static void kernel_n4(const float *w, int ldw, const float *xt, int k, float *c) {
    __m128 a0 = _mm_setzero_ps(), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0, a7 = a0;
    const float *w1 = w + ldw, *w2 = w + 2 * (size_t)ldw, *w3 = w + 3 * (size_t)ldw, *w4 = w + 4 * (size_t)ldw,
                *w5 = w + 5 * (size_t)ldw, *w6 = w + 6 * (size_t)ldw, *w7 = w + 7 * (size_t)ldw;
    for (int p = 0; p < k; p++) {
        __m128 xv = _mm_loadu_ps(xt + (size_t)p * 8);
        a0 = _mm_fmadd_ps(_mm_broadcast_ss(w + p), xv, a0);
        a1 = _mm_fmadd_ps(_mm_broadcast_ss(w1 + p), xv, a1);
        a2 = _mm_fmadd_ps(_mm_broadcast_ss(w2 + p), xv, a2);
        a3 = _mm_fmadd_ps(_mm_broadcast_ss(w3 + p), xv, a3);
        a4 = _mm_fmadd_ps(_mm_broadcast_ss(w4 + p), xv, a4);
        a5 = _mm_fmadd_ps(_mm_broadcast_ss(w5 + p), xv, a5);
        a6 = _mm_fmadd_ps(_mm_broadcast_ss(w6 + p), xv, a6);
        a7 = _mm_fmadd_ps(_mm_broadcast_ss(w7 + p), xv, a7);
    }
    __m128 z = _mm_setzero_ps();
    _mm_storeu_ps(c, a0), _mm_storeu_ps(c + 4, z), _mm_storeu_ps(c + 8, a1), _mm_storeu_ps(c + 12, z);
    _mm_storeu_ps(c + 16, a2), _mm_storeu_ps(c + 20, z), _mm_storeu_ps(c + 24, a3), _mm_storeu_ps(c + 28, z);
    _mm_storeu_ps(c + 32, a4), _mm_storeu_ps(c + 36, z), _mm_storeu_ps(c + 40, a5), _mm_storeu_ps(c + 44, z);
    _mm_storeu_ps(c + 48, a6), _mm_storeu_ps(c + 52, z), _mm_storeu_ps(c + 56, a7), _mm_storeu_ps(c + 60, z);
}
#elif defined(_MSC_VER)
static void kernel(const float *w, int ldw, const float *xt, int k, int wide, float *c) {
    /* MSVC has no vector extensions: plain loops, the same order of operations */
    float acc[8][8] = {{0}};
    for (int p = 0; p < k; p++) {
        const float *xv = xt + (size_t)p * 8;
        for (int n = 0; n < 8; n++) {
            float wv = w[(size_t)n * ldw + p];
            for (int m = 0; m < 8; m++) acc[n][m] += wv * xv[m];
        }
    }
    for (int n = 0; n < 8; n++) {
        memcpy(c + n * 8, acc[n], sizeof acc[n]);
        if (!wide)
            for (int m = 4; m < 8; m++) c[n * 8 + m] = 0;
    }
}
#else
static void kernel(const float *w, int ldw, const float *xt, int k, int wide, float *c) {
    /* portable (GCC/Clang vector extensions): the same order of operations */
    typedef float v8 __attribute__((vector_size(32)));
    v8 acc[8] = {{0}};
    for (int p = 0; p < k; p++) {
        v8 xv;
        memcpy(&xv, xt + (size_t)p * 8, sizeof xv);
        for (int n = 0; n < 8; n++) acc[n] += w[(size_t)n * ldw + p] * xv;
    }
    for (int n = 0; n < 8; n++) {
        memcpy(c + n * 8, &acc[n], sizeof acc[n]);
        if (!wide)
            for (int m = 4; m < 8; m++) c[n * 8 + m] = 0;
    }
}
#endif

/* Each dot product is summed in runs of KRUN and the runs added: a little closer to
 * exact than one running sum over all of k, for 64 adds per run. */
#define KRUN 128

/* y[m][n0+b] (+)= x[m] . panel[b] for all rows, b < nr, from packed xt */
static void store_rows(const float *c, int mw, int t, int nr, float *y, int ldy, int add) {
    for (int i = 0; i < mw; i++) {
        float *r = y + (size_t)(t + i) * ldy;
        if (add)
            for (int b = 0; b < nr; b++) r[b] += c[b * 8 + i];
        else
            for (int b = 0; b < nr; b++) r[b] = c[b * 8 + i];
    }
}

static void panel_rows(const float *xt, int rows, const float *panel, int nr, int k, float *y, int ldy, int add) {
    float c[64], part[64];
    for (int t = 0; t < rows; t += 8) {
        int mw = rows - t < 8 ? rows - t : 8;
        const float *xs = xt + (size_t)t * k;
#if QSEL_AVX2
        if (rows - t >= 16) { /* 剩 >=2 塊：兩塊共用一次權重廣播 */
            float c2[64], part2[64];
            const float *xs2 = xs + (size_t)8 * k;
            kernel2(panel, k, xs, xs2, k < KRUN ? k : KRUN, c, c2);
            for (int p = KRUN; p < k; p += KRUN) {
                kernel2(panel + p, k, xs + (size_t)p * 8, xs2 + (size_t)p * 8, k - p < KRUN ? k - p : KRUN, part, part2);
                for (int i = 0; i < 64; i++) c[i] += part[i], c2[i] += part2[i];
            }
            store_rows(c, 8, t, nr, y, ldy, add);
            store_rows(c2, 8, t + 8, nr, y, ldy, add);
            t += 8; /* 這一圈吃了兩塊 */
            continue;
        }
        if (mw <= 4) { /* 尾塊 <=4 列：窄核心 */
            kernel_n4(panel, k, xs, k < KRUN ? k : KRUN, c);
            for (int p = KRUN; p < k; p += KRUN) {
                kernel_n4(panel + p, k, xs + (size_t)p * 8, k - p < KRUN ? k - p : KRUN, part);
                for (int i = 0; i < 64; i++) c[i] += part[i];
            }
            store_rows(c, mw, t, nr, y, ldy, add);
            continue;
        }
#endif
        kernel(panel, k, xs, k < KRUN ? k : KRUN, mw > 4, c);
        for (int p = KRUN; p < k; p += KRUN) {
            kernel(panel + p, k, xs + (size_t)p * 8, k - p < KRUN ? k - p : KRUN, mw > 4, part);
            for (int i = 0; i < 64; i++) c[i] += part[i];
        }
        store_rows(c, mw, t, nr, y, ldy, add);
    }
}
#endif /* !QSEL_ACCELERATE */

static float dot(const float *a, const float *b, int n) {
#if QSEL_NEON
    float32x4_t s0 = vdupq_n_f32(0), s1 = s0;
    for (int i = 0; i < n; i += 8) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    return vaddvq_f32(vaddq_f32(s0, s1));
#elif QSEL_AVX2
    __m256 s0 = _mm256_setzero_ps(), s1 = s0;
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    }
    for (; i < n; i += 8) s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    s0 = _mm256_add_ps(s0, s1);
    __m128 h = _mm_add_ps(_mm256_castps256_ps128(s0), _mm256_extractf128_ps(s0, 1));
    h = _mm_add_ps(h, _mm_movehl_ps(h, h));
    return _mm_cvtss_f32(_mm_add_ss(h, _mm_shuffle_ps(h, h, 1)));
#else
    float s[4] = {0};
    for (int i = 0; i < n; i += 4)
        for (int l = 0; l < 4; l++) s[l] += a[i + l] * b[i + l];
    return (s[0] + s[2]) + (s[1] + s[3]);
#endif
}

/* LayerNormalization without bias. Mean and variance are taken in two passes in
 * double: against a float64 evaluation of the same graph this is about 3x closer
 * than onnxruntime is (and than float sums of x and x*x, which drift on long inputs). */
#if QSEL_AVX2
static inline double hsum4d(__m256d v) {
    __m128d h = _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1));
    return _mm_cvtsd_f64(_mm_add_sd(h, _mm_unpackhi_pd(h, h)));
}
/* 同樣兩段 double，四個 lane 一起加（n % 8 == 0） */
static void layernorm(const float *x, const float *w, float *y, int n, float eps) {
    __m256d s0 = _mm256_setzero_pd(), s1 = s0;
    for (int i = 0; i < n; i += 8) {
        s0 = _mm256_add_pd(s0, _mm256_cvtps_pd(_mm_loadu_ps(x + i)));
        s1 = _mm256_add_pd(s1, _mm256_cvtps_pd(_mm_loadu_ps(x + i + 4)));
    }
    double mean = hsum4d(_mm256_add_pd(s0, s1)) / n;
    __m256d mv = _mm256_set1_pd(mean);
    s0 = s1 = _mm256_setzero_pd();
    for (int i = 0; i < n; i += 8) {
        __m256d d0 = _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(x + i)), mv);
        __m256d d1 = _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(x + i + 4)), mv);
        s0 = _mm256_fmadd_pd(d0, d0, s0);
        s1 = _mm256_fmadd_pd(d1, d1, s1);
    }
    double var = hsum4d(_mm256_add_pd(s0, s1));
    float m = (float)mean, den = (float)sqrt(var / n + eps);
    __m256 m8 = _mm256_set1_ps(m), d8 = _mm256_set1_ps(den);
    for (int i = 0; i < n; i += 8)
        _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_div_ps(_mm256_sub_ps(_mm256_loadu_ps(x + i), m8), d8),
                                              _mm256_loadu_ps(w + i)));
}
#else
static void layernorm(const float *x, const float *w, float *y, int n, float eps) {
    double mean = 0, var = 0;
    for (int i = 0; i < n; i++) mean += x[i];
    mean /= n;
    for (int i = 0; i < n; i++) var += (x[i] - mean) * (x[i] - mean);
    float m = (float)mean, den = (float)sqrt(var / n + eps);
    for (int i = 0; i < n; i++) y[i] = (x[i] - m) / den * w[i];
}
#endif

static inline float gelu(float x) { return x * (0.5f * (erff(x / 1.41421354f) + 1.0f)); }

#if QSEL_NEON
/* libm's expf and erff cost 27 and 66 ns a call on a Cortex-A55; these take a few
 * ns per lane. exp: Cephes (within 1.4 ulp on the range used here, softmax inputs
 * <= 0); below -87.3 it is 0. erf: odd polynomial on |x| < 0.5 (fitted, within
 * 1e-7), else 1 - erfc with the Numerical Recipes erfcc fit (fractional error
 * 1.2e-7). GELU through it stays within 4.5e-7 of exact, as with libm's erff. */
static inline float32x4_t vexpq(float32x4_t x) {
    float32x4_t xc = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-87.3f)), vdupq_n_f32(88.3f));
    float32x4_t n = vrndnq_f32(vmulq_f32(xc, vdupq_n_f32(1.44269504088896341f)));
    float32x4_t r = vfmsq_f32(xc, n, vdupq_n_f32(0.693359375f));
    r = vfmsq_f32(r, n, vdupq_n_f32(-2.12194440e-4f));
    float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
    p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
    p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
    p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
    p = vaddq_f32(vfmaq_f32(r, p, vmulq_f32(r, r)), vdupq_n_f32(1.0f));
    int32x4_t e = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)), 23);
    float32x4_t y = vmulq_f32(p, vreinterpretq_f32_s32(e));
    return vbslq_f32(vcltq_f32(x, vdupq_n_f32(-87.3f)), vdupq_n_f32(0), y);
}

static inline float32x4_t verfq(float32x4_t x) {
    float32x4_t z = vabsq_f32(x), z2 = vmulq_f32(z, z);
    float32x4_t s = vdupq_n_f32(0.004730028100311756f);
    s = vfmaq_f32(vdupq_n_f32(-0.02676357887685299f), s, z2);
    s = vfmaq_f32(vdupq_n_f32(0.11282932758331299f), s, z2);
    s = vfmaq_f32(vdupq_n_f32(-0.37612614035606384f), s, z2);
    s = vfmaq_f32(vdupq_n_f32(1.128379225730896f), s, z2);
    s = vmulq_f32(s, z);
    float32x4_t t = vdivq_f32(vdupq_n_f32(1.0f), vfmaq_f32(vdupq_n_f32(1.0f), z, vdupq_n_f32(0.5f)));
    static const float c[10] = {0.17087277f, -0.82215223f, 1.48851587f, -1.13520398f, 0.27886807f,
                                -0.18628806f, 0.09678418f, 0.37409196f, 1.00002368f, -1.26551223f};
    float32x4_t q = vdupq_n_f32(c[0]);
    for (int i = 1; i < 10; i++) q = vfmaq_f32(vdupq_n_f32(c[i]), q, t);
    float32x4_t big = vsubq_f32(vdupq_n_f32(1.0f), vmulq_f32(t, vexpq(vsubq_f32(q, z2))));
    float32x4_t r = vbslq_f32(vcltq_f32(z, vdupq_n_f32(0.5f)), s, big);
    return vbslq_f32(vcltq_f32(x, vdupq_n_f32(0)), vnegq_f32(r), r);
}

static inline float32x4_t vgeluq(float32x4_t x) {
    float32x4_t e = verfq(vdivq_f32(x, vdupq_n_f32(1.41421354f)));
    return vmulq_f32(x, vmulq_f32(vdupq_n_f32(0.5f), vaddq_f32(e, vdupq_n_f32(1.0f))));
}
#endif

#if QSEL_AVX2
/* 上面 NEON 的 exp 與 erf 近似，8 個 lane */
static inline __m256 vexp8(__m256 x) {
    __m256 xc = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.3f)), _mm256_set1_ps(88.3f));
    __m256 n = _mm256_round_ps(_mm256_mul_ps(xc, _mm256_set1_ps(1.44269504088896341f)),
                               _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693359375f), xc);
    r = _mm256_fnmadd_ps(n, _mm256_set1_ps(-2.12194440e-4f), r);
    __m256 p = _mm256_set1_ps(1.9875691500e-4f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.3981999507e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(8.3334519073e-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(4.1665795894e-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.6666665459e-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(5.0000001201e-1f));
    p = _mm256_add_ps(_mm256_fmadd_ps(p, _mm256_mul_ps(r, r), r), _mm256_set1_ps(1.0f));
    __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
    __m256 y = _mm256_mul_ps(p, _mm256_castsi256_ps(e));
    return _mm256_andnot_ps(_mm256_cmp_ps(x, _mm256_set1_ps(-87.3f), _CMP_LT_OQ), y);
}

static inline __m256 verf8(__m256 x) {
    __m256 sign = _mm256_set1_ps(-0.0f);
    __m256 z = _mm256_andnot_ps(sign, x), z2 = _mm256_mul_ps(z, z);
    __m256 s = _mm256_set1_ps(0.004730028100311756f);
    s = _mm256_fmadd_ps(s, z2, _mm256_set1_ps(-0.02676357887685299f));
    s = _mm256_fmadd_ps(s, z2, _mm256_set1_ps(0.11282932758331299f));
    s = _mm256_fmadd_ps(s, z2, _mm256_set1_ps(-0.37612614035606384f));
    s = _mm256_fmadd_ps(s, z2, _mm256_set1_ps(1.128379225730896f));
    s = _mm256_mul_ps(s, z);
    __m256 t = _mm256_div_ps(_mm256_set1_ps(1.0f), _mm256_fmadd_ps(z, _mm256_set1_ps(0.5f), _mm256_set1_ps(1.0f)));
    static const float c[10] = {0.17087277f, -0.82215223f, 1.48851587f, -1.13520398f, 0.27886807f,
                                -0.18628806f, 0.09678418f, 0.37409196f, 1.00002368f, -1.26551223f};
    __m256 q = _mm256_set1_ps(c[0]);
    for (int i = 1; i < 10; i++) q = _mm256_fmadd_ps(q, t, _mm256_set1_ps(c[i]));
    __m256 big = _mm256_fnmadd_ps(t, vexp8(_mm256_sub_ps(q, z2)), _mm256_set1_ps(1.0f));
    __m256 r = _mm256_blendv_ps(big, s, _mm256_cmp_ps(z, _mm256_set1_ps(0.5f), _CMP_LT_OQ));
    return _mm256_or_ps(r, _mm256_and_ps(sign, x));
}

static inline __m256 vgelu8(__m256 x) {
    __m256 e = verf8(_mm256_div_ps(x, _mm256_set1_ps(1.41421354f)));
    return _mm256_mul_ps(x, _mm256_mul_ps(_mm256_set1_ps(0.5f), _mm256_add_ps(e, _mm256_set1_ps(1.0f))));
}
#endif

/* x[i] = gelu(x[i]) */
static void gelu_n(float *x, int n) {
    int i = 0;
#if QSEL_NEON
    for (; i + 4 <= n; i += 4) vst1q_f32(x + i, vgeluq(vld1q_f32(x + i)));
#elif QSEL_AVX2
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(x + i, vgelu8(_mm256_loadu_ps(x + i)));
#endif
    for (; i < n; i++) x[i] = gelu(x[i]);
}

/* g[j] = gelu(u[j]) * u[n + j] */
static void geglu(const float *u, float *g, int n) {
    int j = 0;
#if QSEL_NEON
    for (; j + 4 <= n; j += 4) vst1q_f32(g + j, vmulq_f32(vgeluq(vld1q_f32(u + j)), vld1q_f32(u + n + j)));
#elif QSEL_AVX2
    for (; j + 8 <= n; j += 8)
        _mm256_storeu_ps(g + j, _mm256_mul_ps(vgelu8(_mm256_loadu_ps(u + j)), _mm256_loadu_ps(u + n + j)));
#endif
    for (; j < n; j++) g[j] = gelu(u[j]) * u[n + j];
}

static float maxf_n(const float *x, int n) {
    float top = -INFINITY;
    int i = 0;
#if QSEL_AVX2
    if (n >= 8) {
        __m256 v = _mm256_loadu_ps(x);
        for (i = 8; i + 8 <= n; i += 8) v = _mm256_max_ps(v, _mm256_loadu_ps(x + i));
        float t8[8];
        _mm256_storeu_ps(t8, v);
        for (int l = 0; l < 8; l++)
            if (t8[l] > top) top = t8[l];
    }
#endif
#if QSEL_NEON
    if (n >= 4) {
        float32x4_t v = vld1q_f32(x);
        for (i = 4; i + 4 <= n; i += 4) v = vmaxq_f32(v, vld1q_f32(x + i));
        top = vmaxvq_f32(v);
    }
#endif
    for (; i < n; i++)
        if (x[i] > top) top = x[i];
    return top;
}

/* sum of exp(x[i] - top); with store, x[i] becomes exp(x[i] - top) */
static float sumexp_n(float *x, int n, float top, int store) {
    float sum = 0;
    int i = 0;
#if QSEL_NEON
    float32x4_t acc = vdupq_n_f32(0), t = vdupq_n_f32(top);
    for (; i + 4 <= n; i += 4) {
        float32x4_t e = vexpq(vsubq_f32(vld1q_f32(x + i), t));
        if (store) vst1q_f32(x + i, e);
        acc = vaddq_f32(acc, e);
    }
    sum = vaddvq_f32(acc);
    for (; i < n; i++) {
        float e = vgetq_lane_f32(vexpq(vdupq_n_f32(x[i] - top)), 0);
        if (store) x[i] = e;
        sum += e;
    }
#else
#if QSEL_AVX2
    {
        __m256 acc = _mm256_setzero_ps(), t = _mm256_set1_ps(top);
        for (; i + 8 <= n; i += 8) {
            __m256 e = vexp8(_mm256_sub_ps(_mm256_loadu_ps(x + i), t));
            if (store) _mm256_storeu_ps(x + i, e);
            acc = _mm256_add_ps(acc, e);
        }
        float t8[8];
        _mm256_storeu_ps(t8, acc);
        sum = ((t8[0] + t8[4]) + (t8[2] + t8[6])) + ((t8[1] + t8[5]) + (t8[3] + t8[7]));
    }
#endif
    for (; i < n; i++) {
        float e = expf(x[i] - top);
        if (store) x[i] = e;
        sum += e;
    }
#endif
    return sum;
}

/* ---- matmul over a thread pool ---- */

typedef struct {
    const float *x, *xt; /* activations, row-major and packed */
    int rows, ldx;
    const q4mat *w;  /* or */
    const float *wf; /* fp32 [n][k], n % NT == 0 */
    int n, k;
    float *y;
    int ldy, add;
    float *panels; /* per thread ACC_NT*kmax */
    int kmax;
} mm_t;

#ifdef QSEL_ACCELERATE
static void mm_task(void *ctx, int t, int thread) {
    mm_t *j = ctx;
    int n0 = t * ACC_NT, nr = j->n - n0 < ACC_NT ? j->n - n0 : ACC_NT;
    const float *panel = j->wf + (size_t)n0 * j->k;
    if (j->w && j->w->f) {
        panel = j->w->f + (size_t)n0 * j->k; /* fp32：sgemm 直接讀 mmap 的 nr 列 */
    } else if (j->w) {
        float *p = j->panels + (size_t)thread * ACC_NT * j->kmax;
        for (int r = 0; r < nr; r += NT) dequant(j->w, n0 + r, nr - r < NT ? nr - r : NT, p + (size_t)r * j->k);
        panel = p;
    }
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, j->rows, nr, j->k, 1.0f, j->x, j->ldx, panel, j->k,
                j->add ? 1.0f : 0.0f, j->y + n0, j->ldy);
}
#else
static void mm_task(void *ctx, int t, int thread) {
    mm_t *j = ctx;
    int n0 = t * NT, nr = j->n - n0 < NT ? j->n - n0 : NT;
    const float *panel;
    if (j->w && j->w->f && nr == NT) {
        panel = j->w->f + (size_t)n0 * j->k; /* fp32：直接讀 mmap 的 NT 列 */
    } else if (j->w) {
        float *p = j->panels + (size_t)thread * NT * j->kmax;
        dequant(j->w, n0, nr, p);
        panel = p;
    } else {
        panel = j->wf + (size_t)n0 * j->k;
    }
    panel_rows(j->xt, j->rows, panel, nr, j->k, j->y + n0, j->ldy, j->add);
}
#endif

typedef struct {
    float *panels;
    int kmax;
    float *xt;
} scratch_t;

enum { REPACK, SAME_X }; /* SAME_X: x is what the previous matmul packed, unchanged */

/* y[rows][n] (+)= x[rows][k] . w^T */
static void matmul(qsel_model *m, const scratch_t *s, int same, const float *x, int ldx, int rows, const q4mat *w,
                   const float *wf, int n, int k, float *y, int ldy, int add) {
#ifndef QSEL_ACCELERATE
    if (same != SAME_X) pack_x(x, ldx, rows, k, s->xt);
#else
    (void)same;
#endif
    mm_t j = {x, s->xt, rows, ldx, w, wf, n, k, y, ldy, add, s->panels, s->kmax};
    run(m, mm_task, &j, (n + ACC_NT - 1) / ACC_NT);
}

/* ---- attention ---- */

typedef struct {
    qsel_model *m;
    const float *q, *k, *v;
    float *o;
    int L, first; /* 算 first..L-1 列的 query；key、value 是全部 L 列 */
    const int32_t *rowptr, *cols;
    float *rowbuf; /* per thread L */
} att_t;

static void att_task(void *ctx, int t, int thread) {
    att_t *a = ctx;
    qsel_model *m = a->m;
    int D = m->D, hd = m->hd, L = a->L;
    int blocks = (L - a->first + ATT_ROWS - 1) / ATT_ROWS;
    int h = t / blocks, i0 = a->first + (t % blocks) * ATT_ROWS;
    int i1 = i0 + ATT_ROWS < L ? i0 + ATT_ROWS : L;
    float *sc = a->rowbuf + (size_t)thread * L;
    for (int i = i0; i < i1; i++) {
        const float *qi = a->q + (size_t)i * D + h * hd;
        float *oi = a->o + (size_t)i * D + h * hd;
        int b = a->rowptr[i], e = a->rowptr[i + 1];
        for (int d = 0; d < hd; d++) oi[d] = 0;
        if (b == e) {
            /* Nothing allowed: onnxruntime then sees every score as float32-lowest
             * and weighs all keys equally. */
            for (int j = 0; j < L; j++) {
                const float *vj = a->v + (size_t)j * D + h * hd;
                for (int d = 0; d < hd; d++) oi[d] += vj[d] * (1.0f / (float)L);
            }
            continue;
        }
#if QSEL_NEON
        if (hd == 64) { /* the query and the output row stay in registers */
            float32x4_t qv[16];
            for (int d = 0; d < 16; d++) qv[d] = vld1q_f32(qi + 4 * d);
            for (int p = b; p < e; p++) {
                const float *kj = a->k + (size_t)a->cols[p] * D + h * hd;
                float32x4_t s0 = vmulq_f32(qv[0], vld1q_f32(kj)), s1 = vmulq_f32(qv[1], vld1q_f32(kj + 4));
                float32x4_t s2 = vmulq_f32(qv[2], vld1q_f32(kj + 8)), s3 = vmulq_f32(qv[3], vld1q_f32(kj + 12));
                for (int d = 4; d < 16; d += 4) {
                    s0 = vfmaq_f32(s0, qv[d], vld1q_f32(kj + 4 * d));
                    s1 = vfmaq_f32(s1, qv[d + 1], vld1q_f32(kj + 4 * d + 4));
                    s2 = vfmaq_f32(s2, qv[d + 2], vld1q_f32(kj + 4 * d + 8));
                    s3 = vfmaq_f32(s3, qv[d + 3], vld1q_f32(kj + 4 * d + 12));
                }
                sc[p - b] = vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3))) * m->scale;
            }
            float mx = maxf_n(sc, e - b);
            float inv = 1.0f / sumexp_n(sc, e - b, mx, 1);
            float32x4_t ov[16];
            for (int d = 0; d < 16; d++) ov[d] = vdupq_n_f32(0);
            for (int p = b; p < e; p++) {
                float32x4_t wv = vdupq_n_f32(sc[p - b] * inv);
                const float *vj = a->v + (size_t)a->cols[p] * D + h * hd;
                for (int d = 0; d < 16; d++) ov[d] = vfmaq_f32(ov[d], vld1q_f32(vj + 4 * d), wv);
            }
            for (int d = 0; d < 16; d++) vst1q_f32(oi + 4 * d, ov[d]);
            continue;
        }
#endif
        for (int p = b; p < e; p++) sc[p - b] = dot(qi, a->k + (size_t)a->cols[p] * D + h * hd, hd) * m->scale;
        float mx = maxf_n(sc, e - b);
        float inv = 1.0f / sumexp_n(sc, e - b, mx, 1);
        for (int p = b; p < e; p++) {
            float w = sc[p - b] * inv;
            const float *vj = a->v + (size_t)a->cols[p] * D + h * hd;
            for (int d = 0; d < hd; d++) oi[d] += w * vj[d];
        }
    }
}

/* ---- output layer: log softmax over the vocabulary, streamed ---- */

typedef struct {
    qsel_model *m;
    const float *x, *xt; /* head output, row-major and packed */
    int P;
    float *mx, *sm;   /* [chunks][P] running max and sum of exp */
    const int32_t *tgt;    /* (vocabulary row, proj row, index in the target list), sorted */
    const int32_t *tstart; /* [chunks+1] */
    float *tlogit;         /* [R*N] */
    float *panels;
    float *logits; /* per thread P*VCHUNK */
    int kmax;
    const uint16_t *cold; /* 低秩檔：整段冷列（f16，精確路徑一次讀進來）；否則 NULL */
} out_t;

/* 輸出層的第 n0 .. n0+nr-1 列還原成 fp32 面板：一般檔照舊 dequant，低秩檔從熱列與整段冷列取（位元與 f16 檔相同）。 */
static void out_panel(const out_t *o, int n0, int nr, float *panel) {
    const qsel_model *m = o->m;
    if (!m->lr) {
        dequant(&m->out, n0, nr, panel);
        return;
    }
    for (int r = 0; r < nr; r++) h2f_n(qsel_lr_row_ptr(m->lr, n0 + r, o->cold), panel + (size_t)r * m->D, m->D);
    if (nr < NT) memset(panel + (size_t)nr * m->D, 0, (size_t)(NT - nr) * m->D * 4);
}

static void out_task(void *ctx, int c, int thread) {
    out_t *o = ctx;
    qsel_model *m = o->m;
    int P = o->P;
    int v0 = c * VCHUNK, v1 = v0 + VCHUNK < m->vocab ? v0 + VCHUNK : m->vocab;
    float *panel = o->panels + (size_t)thread * ACC_NT * o->kmax;
    float *lg = o->logits + (size_t)thread * P * VCHUNK;
    float *mx = o->mx + (size_t)c * P, *sm = o->sm + (size_t)c * P;
    int nv = v1 - v0;
    /* logits of the whole chunk for every row, then one max and one pass of exp per row */
#ifdef QSEL_ACCELERATE
    for (int n0 = v0; n0 < v1; n0 += ACC_NT) {
        int nr = v1 - n0 < ACC_NT ? v1 - n0 : ACC_NT;
        const float *pn = panel;
        if (m->out.f) pn = m->out.f + (size_t)n0 * m->D;
        else
            for (int r = 0; r < nr; r += NT) out_panel(o, n0 + r, nr - r < NT ? nr - r : NT, panel + (size_t)r * m->D);
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, P, nr, m->D, 1.0f, o->x, m->D, pn, m->D, 0.0f,
                    lg + (n0 - v0), VCHUNK);
    }
#else
    for (int n0 = v0; n0 < v1; n0 += NT) {
        int nr = v1 - n0 < NT ? v1 - n0 : NT;
        const float *pn = panel;
        if (m->out.f && nr == NT) pn = m->out.f + (size_t)n0 * m->D;
        else out_panel(o, n0, nr, panel);
        panel_rows(o->xt, P, pn, nr, m->D, lg + (n0 - v0), VCHUNK, 0);
    }
#endif
    const float *bias = m->out_bias + v0;
    for (int p = 0; p < P; p++) {
        float *r = lg + (size_t)p * VCHUNK;
        for (int b = 0; b < nv; b++) r[b] += bias[b];
        float top = maxf_n(r, nv);
        mx[p] = top;
        sm[p] = top == -INFINITY ? 0 : sumexp_n(r, nv, top, 0);
    }
    for (int t = o->tstart[c]; t < o->tstart[c + 1]; t++) {
        const int32_t *e = o->tgt + 3 * t;
        o->tlogit[e[2]] = lg[(size_t)e[1] * VCHUNK + (e[0] - v0)];
    }
}

/* ---- workspace ---- */

typedef struct {
    size_t x, h, q, k, v, xt, mlp_up, mlp_gate, panels, rowbuf, cosv, sinv, rowptr, cols, tsort, tstart, tlogit, mx,
        sm, logits, total;
} layout_t;

static uint64_t al(uint64_t n) { return (n + 63) & ~(uint64_t)63; }

/* 各區段的大小與位移用 uint64_t 算：維度都有上限（MAX_L、D ≤ 4096、inter ≤ 16384、vocab ≤ 2^24、
 * threads ≤ 64、RN ≤ MAX_TARGETS），單項乘積不超過 2^34，合計也遠小於 2^64；但 32 位元平台的 size_t
 * 只有 32 位元，合計可能放不下。放不下時 total 設成 SIZE_MAX，配置一定失敗（QSEL_ENOMEM），
 * 不會配置一塊被截斷的小緩衝再寫出界。 */
static void plan(const qsel_model *m, int64_t L, int64_t P, int64_t RN, int64_t nnz, layout_t *w) {
    uint64_t D = (uint64_t)m->D, T = (uint64_t)m->threads, half = (uint64_t)m->hd / 2;
    uint64_t kmax = (uint64_t)(m->inter > m->D ? m->inter : m->D);
    uint64_t chunks = m->kind == QSEL_SELECT ? ((uint64_t)m->vocab + VCHUNK - 1) / VCHUNK : 0;
    uint64_t mrows = (uint64_t)(L < MLP_ROWS ? L : MLP_ROWS);
    uint64_t off = 0;
    memset(w, 0, sizeof *w);
#define AT(f, bytes) do { w->f = (size_t)off; off += al(bytes); } while (0)
    AT(x, (uint64_t)L * D * 4);
    AT(h, (uint64_t)L * D * 4);
    AT(q, (uint64_t)L * D * 4);
    AT(k, (uint64_t)L * D * 4);
    AT(v, (uint64_t)L * D * 4);
    {
        uint64_t a = xt_floats((uint64_t)L, D), b = xt_floats(mrows, (uint64_t)m->inter);
        AT(xt, (a > b ? a : b) * 4);
    }
    AT(mlp_up, mrows * 2 * (uint64_t)m->inter * 4);
    AT(mlp_gate, mrows * (uint64_t)m->inter * 4);
    AT(panels, T * ACC_NT * kmax * 4);
    AT(rowbuf, T * (uint64_t)L * 4);
    AT(cosv, (uint64_t)L * half * 4);
    AT(sinv, (uint64_t)L * half * 4);
    AT(rowptr, ((uint64_t)L + 1) * 4);
    AT(cols, (uint64_t)nnz * 4);
    AT(tsort, (uint64_t)RN * 3 * 4);
    AT(tstart, (chunks + 1) * 4);
    AT(tlogit, (uint64_t)RN * 4);
    AT(mx, chunks * (uint64_t)P * 4);
    AT(sm, chunks * (uint64_t)P * 4);
    AT(logits, T * (uint64_t)P * VCHUNK * 4);
#undef AT
    w->total = off > SIZE_MAX ? SIZE_MAX : (size_t)off;
}

size_t qsel_workspace_bytes(const qsel_model *m, int64_t L, int64_t P, int64_t R, int64_t N) {
    layout_t w;
    plan(m, L, P, R * N, L * L, &w); /* upper bound: a full mask */
    return w.total;
}

/* ---- prefix cache ---- */

#define PC_TOK 5 /* id、base、tone、type、position */

/* rows 列 key、value 的 bytes（每列 layers × 2 × D 個 float）。rows ≤ MAX_L、layers ≤ 32、D ≤ 4096，
 * 最多 2^32：32 位元平台的 size_t 放不下，這時回傳 0，呼叫端當成配置失敗。 */
static int kv_bytes(const qsel_model *m, int rows, size_t *out) {
    uint64_t n = (uint64_t)rows * (uint64_t)m->layers * 2 * (uint64_t)m->D * 4;
    if (n > SIZE_MAX) return 0;
    *out = (size_t)n;
    return 1;
}

/* 快取現在佔的 bytes（放不下 size_t 時回報 SIZE_MAX；實際上配置不到這麼大）。 */
static size_t prefix_bytes(const qsel_model *m) {
    uint64_t r = (uint64_t)m->pc_rows;
    uint64_t n = (uint64_t)m->pc_alloc * (uint64_t)m->layers * 2 * (uint64_t)m->D * 4 + r * (PC_TOK * 8 + 4) + r * r;
    return n > SIZE_MAX ? SIZE_MAX : (size_t)n;
}

/* 這次呼叫前面幾列可以直接拿快取的 key、value。每一層只把一列跟遮罩允許的列混在一起，
 * 所以 [0, c) 這幾列在兩次呼叫算出來一樣的條件是：每一列在兩邊的輸入相同、遮罩在
 * [0, c) 內相同、兩次呼叫裡都不看 c 以後的列（前綴之後的列從沒影響過它們），而且至少
 * 看一列（整列遮掉的列要平均全部 L 列）。APP 的輸入（BOS、前文、SEP、最後一個音節之前
 * 的讀音，接著是候選樹，每個節點排在父節點後面）每一列只看自己和前面的列，所以這就是
 * 兩次輸入的共同前綴。 */
static int prefix_reuse(const qsel_model *m, const qsel_inputs *in, const int32_t *rowptr, const int32_t *cols) {
    int C = m->pc_rows, L = (int)in->L, lim = C < L ? C : L;
    int best = 0, reach = -1, diff = lim;
    for (int i = 0; i < lim; i++) {
        const int64_t *t = m->pc_tok + (size_t)i * PC_TOK;
        if (t[0] != in->ids[i] || t[1] != in->bases[i] || t[2] != in->tones[i] || t[3] != in->types[i] ||
            t[4] != in->positions[i] || rowptr[i] == rowptr[i + 1])
            break;
        int r = cols[rowptr[i + 1] - 1]; /* 欄照順序排：允許的最後一欄 */
        if (r > reach) reach = r;
        if (m->pc_reach[i] > reach) reach = m->pc_reach[i];
        const uint8_t *a = in->mask + (size_t)i * L, *b = m->pc_mask + (size_t)i * C;
        for (int j = 0; j < diff; j++)
            if ((a[j] != 0) != b[j]) {
                diff = j;
                break;
            }
        if (diff <= i) break; /* 遮罩在 [0, i] 內就不同：更長的前綴都不會相符 */
        if (reach <= i) best = i + 1;
    }
    return best;
}

/* 這次呼叫前面幾列（最多 max）留給下一次：每列至少看一列，且都不看最後一列之後。 */
static int prefix_keep(int max, int L, const int32_t *rowptr, const int32_t *cols) {
    int lim = max < L ? max : L, best = 0, reach = -1;
    for (int i = 0; i < lim; i++) {
        if (rowptr[i] == rowptr[i + 1]) break;
        int r = cols[rowptr[i + 1] - 1];
        if (r > reach) reach = r;
        if (reach <= i) best = i + 1;
    }
    return best;
}

int qsel_set_prefix_cache(qsel_model *m, int max_rows) {
    if (max_rows < 0 || max_rows > MAX_L || (max_rows > 0 && m->kind != QSEL_SELECT)) return QSEL_EINPUT;
    pthread_mutex_lock(&m->call);
    m->pc_max = max_rows;
    if (m->pc_rows > max_rows || max_rows == 0) prefix_free(m);
    pthread_mutex_unlock(&m->call);
    return QSEL_OK;
}

void qsel_prefix_info(qsel_model *m, int *reused, int *kept, size_t *bytes) {
    pthread_mutex_lock(&m->call);
    if (reused) *reused = m->pc_reused;
    if (kept) *kept = m->pc_rows;
    if (bytes) *bytes = prefix_bytes(m);
    pthread_mutex_unlock(&m->call);
}

/* ---- the forward pass ---- */

static int check(const qsel_model *m, const qsel_inputs *in) {
    int64_t L = in->L, P = in->P, R = in->R, N = in->N;
    if (L < 1 || L > MAX_L || P < 1 || P > L || R < 1 || N < 1 || R > MAX_TARGETS || N > MAX_TARGETS ||
        R * N > MAX_TARGETS)
        return QSEL_EINPUT;
    if (!in->ids || !in->bases || !in->tones || !in->types || !in->positions || !in->mask || !in->proj_pos ||
        !in->target_node || !in->target_ids)
        return QSEL_EINPUT;
    if (m->kind == QSEL_PUNCT) {
        for (int64_t i = 0; i < L; i++)
            if (in->ids[i] < 0 || in->ids[i] >= m->vocab || in->types[i] != 0) return QSEL_EINPUT;
    } else {
        for (int64_t i = 0; i < L; i++)
            if (in->ids[i] < 0 || in->ids[i] >= m->vocab || in->bases[i] < 0 || in->bases[i] >= m->n_bases ||
                in->tones[i] < 0 || in->tones[i] >= m->n_tones || in->types[i] < 0 || in->types[i] >= m->n_types)
                return QSEL_EINPUT;
    }
    for (int64_t i = 0; i < P; i++)
        if (in->proj_pos[i] < 0 || in->proj_pos[i] >= L) return QSEL_EINPUT;
    if (m->kind == QSEL_SELECT)
        for (int64_t i = 0; i < R * N; i++)
            if (in->target_node[i] < 0 || in->target_node[i] >= P || in->target_ids[i] < 0 ||
                in->target_ids[i] >= m->n_out)
                return QSEL_EINPUT;
    return QSEL_OK;
}

static int cmp_target(const void *a, const void *b) {
    const int32_t *x = a, *y = b;
    if (x[0] != y[0]) return x[0] < y[0] ? -1 : 1;
    return x[2] < y[2] ? -1 : x[2] > y[2];
}

static void rope(float *x, int L, int D, int hd, const float *cs, const float *sn) {
    int half = hd / 2;
    for (int i = 0; i < L; i++)
        for (int h = 0; h < D; h += hd) {
            float *r = x + (size_t)i * D + h;
            const float *c = cs + (size_t)i * half, *s = sn + (size_t)i * half;
            for (int j = 0; j < half; j++) {
                float a = r[j], b = r[j + half];
                r[j] = a * c[j] + -b * s[j];
                r[j + half] = b * c[j] + a * s[j];
            }
        }
}

/* 兩種模型共用的前向：骨幹之後，選字讀詞表輸出層的分數（scores），補標點跑分類頭（probs [P][n_cls]）。 */

/* ---- 低秩檔的區間分數（qsel_score_bounds；推導見 lowrank-format.md 與認證式文件） ---- */

#include "qsel_cert_consts.h"

#ifndef QSEL_VARIANT_NAME
#ifdef QSEL_VARIANT
#define QSEL_STR2(x) #x
#define QSEL_STR(x) QSEL_STR2(x)
#define QSEL_VARIANT_NAME QSEL_STR(QSEL_VARIANT)
#else
#define QSEL_VARIANT_NAME "plain"
#endif
#endif

/* 向量 exp（vexp8／vexpq）的簽名：固定 4096 個輸入上這份建置自己的 exp 的輸出位元，用來確認「量過的就是這份程式」
 * （編譯器換了或旗標不同會變）。libm 的 expf／logf 不進簽名：簽名分不出不同的 libm，它們改由 cert_selfcheck 驗界。
 * 沒有向量 exp 的建置（base、一般 C）沒有東西可簽，回常數。 */
static uint64_t cert_signature(void) {
    uint64_t hsh = 1469598103934665603ull;
#if QSEL_AVX2 || QSEL_NEON
    float in[8], out[8];
    for (int i = 0; i < 4096; i++) {
        uint32_t u = (uint32_t)i * 2654435761u;
        float d = -87.0f * ((float)(u >> 8) / 16777216.0f);
        uint32_t b;
        for (int l = 0; l < 8; l++) in[l] = d;
#if QSEL_AVX2
        _mm256_storeu_ps(out, vexp8(_mm256_loadu_ps(in)));
#else
        vst1q_f32(out, vexpq(vld1q_f32(in)));
#endif
        memcpy(&b, &out[0], 4);
        hsh = (hsh ^ b) * 1099511628211ull;
    }
#endif
    return hsh;
}

/* libm 的 1 ulp 界（認證用的常數，不是量出來的）：expf 在 [-87.3, 0] 的相對誤差 ≤ 2^-23；logf 的結果在 [8, 16) 時
 * 1 ulp ＝ 2^-20，所以絕對誤差 ≤ 2^-20，前提是 ln(1.01·詞彙數) < 16（bounds_stage 檢查）。 */
#define CERT_THETA_EXPF 1.1920928955078125e-07
#define CERT_E_LOGF 9.5367431640625e-07

/* 啟動時一次：固定樣本上驗 libm 的 expf、logf（以及向量 exp）不超過上面的界；超過就不認證（精確路徑照常）。
 * scale 只給測試縮小容許值，正式呼叫是 1。 */
static int cert_selfcheck(double scale, double th_vec) {
    for (int i = 0; i <= 4096; i++) {
        double d = -87.3 * (double)i / 4096.0;
        float df = (float)d;
        double ex = exp((double)df);
        if (fabs((double)expf(df) - ex) / ex > CERT_THETA_EXPF * scale) return 0;
#if QSEL_AVX2 || QSEL_NEON
        {
            float in[8], out[8];
            for (int l = 0; l < 8; l++) in[l] = df;
#if QSEL_AVX2
            _mm256_storeu_ps(out, vexp8(_mm256_loadu_ps(in)));
#else
            vst1q_f32(out, vexpq(vld1q_f32(in)));
#endif
            if (fabs((double)out[0] - ex) / ex > th_vec * scale) return 0;
        }
#endif
    }
    (void)th_vec;
    /* logf：兩端、2 的冪及其前後一個浮點數、再加一段均勻的點（到 ln x < 16 為止） */
    float xs[600];
    int nx = 0;
    xs[nx++] = 0.99f, xs[nx++] = 1.0f, xs[nx++] = 1.01f;
    for (int k = 0; k <= 22; k++) {
        float x = ldexpf(1.0f, k);
        xs[nx++] = x, xs[nx++] = nextafterf(x, 0.0f), xs[nx++] = nextafterf(x, INFINITY);
        xs[nx++] = x * 1.5f;
    }
    for (int i = 1; i <= 400; i++) xs[nx++] = 1.0f + 8.8e6f * (float)i / 400.0f;
    for (int i = 0; i < nx; i++)
        if (fabs((double)logf(xs[i]) - log((double)xs[i])) > CERT_E_LOGF * scale) return 0;
    return 1;
}

static qsel_cert_entry cert_cur;
static int cert_ok;
static atomic_int cert_state; /* 0 還沒做、1 有人在做、2 做完 */

static void cert_init(void) {
    double scale = 1;
#ifdef QSEL_TEST_HOOKS
    if (getenv("QSEL_CERT_SELFCHECK_SCALE")) scale = atof(getenv("QSEL_CERT_SELFCHECK_SCALE"));
#endif
    double th_vec = 0;
#if QSEL_AVX2 || QSEL_NEON
    uint64_t sig = cert_signature();
    const qsel_cert_entry *hit = NULL;
    for (size_t i = 0; i < sizeof qsel_cert_table / sizeof *qsel_cert_table; i++)
        if (qsel_cert_table[i].signature == sig && !strcmp(qsel_cert_table[i].variant, QSEL_VARIANT_NAME)) hit = &qsel_cert_table[i];
    if (!hit) return; /* 向量 exp 的這份建置沒有量過：不認證 */
    th_vec = hit->theta_exp;
#else
    (void)cert_signature; /* qsel_cert_consts.c 用它；沒有向量 exp 的建置不查表 */
#endif
    if (!cert_selfcheck(scale, th_vec)) return;
    cert_cur.variant = QSEL_VARIANT_NAME;
    cert_cur.theta_exp = th_vec > CERT_THETA_EXPF ? th_vec : CERT_THETA_EXPF; /* 向量 exp 與 libm 尾段（expf）都要蓋住 */
    cert_cur.theta_expf = CERT_THETA_EXPF;
    cert_cur.e_logf = CERT_E_LOGF;
    cert_ok = 1;
}

#ifdef QSEL_TEST_HOOKS
int qsel_cert_selfcheck_for_test(double scale) { return cert_selfcheck(scale, 8.399328e-08); }
#endif

static const qsel_cert_entry *cert_lookup(void) {
    if (atomic_load(&cert_state) != 2) {
        int zero = 0;
        if (atomic_compare_exchange_strong(&cert_state, &zero, 1)) {
            cert_init();
            atomic_store(&cert_state, 2);
        } else {
            while (atomic_load(&cert_state) != 2) {} /* 另一個執行緒正在做，只需幾毫秒 */
        }
    }
    return cert_ok ? &cert_cur : NULL;
}

#define BUF 5.9604644775390625e-08 /* u_f */
#define BUD 1.1102230246251565e-16 /* u_d */

static void outward(double l, double u, float *lo, float *hi) {
    float fl = (float)l, fh = (float)u;
    if ((double)fl > l) fl = nextafterf(fl, -INFINITY);
    if ((double)fh < u) fh = nextafterf(fh, INFINITY);
    *lo = fl, *hi = fh;
}

typedef struct {
    const qsel_model *m;
    const float *xt;
    int P;
    const qsel_lr_ctx *ctx;
    const double *eh; /* [P]：熱列 logit 的固定誤差項 2·γ_D·‖h‖·Wmax·(1+u_f)（再加 u_f|x|） */
    float *mxl, *sml, *mxh, *smh; /* [chunks][P] */
    const int32_t *tgt, *tstart;
    float *tlo, *thi; /* [R*N] */
    double escale;
    float *scratch;   /* 每個執行緒 2*P*VCHUNK + P*NT + NT*D */
    size_t stride;
} bnd_t;

static void bnd_task(void *vctx, int c, int thread) {
    bnd_t *o = vctx;
    const qsel_model *m = o->m;
    int P = o->P, D = m->D;
    int v0 = c * VCHUNK, v1 = v0 + VCHUNK < m->vocab ? v0 + VCHUNK : m->vocab, nv = v1 - v0;
    float *lo = o->scratch + (size_t)thread * o->stride, *hi = lo + (size_t)P * VCHUNK, *tmp = hi + (size_t)P * VCHUNK,
          *panel = tmp + (size_t)P * NT;
    const float *bias = m->out_bias + v0;
    /* 熱列：精確的 logit（照基底的乘加路徑，分組走 panel_rows），再加上基底可能的順序差 */
    int hot[VCHUNK], nh = 0;
    for (int b = 0; b < nv; b++) {
        if (qsel_lr_cold_index(m->lr, v0 + b) < 0) hot[nh++] = b;
    }
    for (int g = 0; g < nh; g += NT) {
        int gr = nh - g < NT ? nh - g : NT;
        for (int r = 0; r < gr; r++) h2f_n(qsel_lr_row_ptr(m->lr, v0 + hot[g + r], NULL), panel + (size_t)r * D, D);
        if (gr < NT) memset(panel + (size_t)gr * D, 0, (size_t)(NT - gr) * D * 4);
        panel_rows(o->xt, P, panel, gr, D, tmp, NT, 0);
        for (int p = 0; p < P; p++)
            for (int r = 0; r < gr; r++) {
                int b = hot[g + r];
                float x = tmp[(size_t)p * NT + r] + bias[b];
                if (bias[b] == -INFINITY) {
                    lo[(size_t)p * VCHUNK + b] = hi[(size_t)p * VCHUNK + b] = -INFINITY;
                    continue;
                }
                double e = o->eh[p] + BUF * fabs((double)x) * (1 + 64 * BUD) * o->escale;
                outward((double)x - e, (double)x + e, &lo[(size_t)p * VCHUNK + b], &hi[(size_t)p * VCHUNK + b]);
            }
    }
    /* 冷列：低秩近似加誤差界 */
    for (int b = 0; b < nv; b++) {
        int cc = qsel_lr_cold_index(m->lr, v0 + b);
        if (cc < 0) continue;
        for (int p = 0; p < P; p++) {
            if (bias[b] == -INFINITY) lo[(size_t)p * VCHUNK + b] = hi[(size_t)p * VCHUNK + b] = -INFINITY;
            else qsel_lr_cold_bound(m->lr, &o->ctx[p], cc, bias[b], &lo[(size_t)p * VCHUNK + b], &hi[(size_t)p * VCHUNK + b]);
        }
    }
    for (int p = 0; p < P; p++) {
        float *l = lo + (size_t)p * VCHUNK, *h = hi + (size_t)p * VCHUNK;
        float tl = maxf_n(l, nv), th = maxf_n(h, nv);
        o->mxl[(size_t)c * P + p] = tl, o->mxh[(size_t)c * P + p] = th;
        o->sml[(size_t)c * P + p] = tl == -INFINITY ? 0 : sumexp_n(l, nv, tl, 0);
        o->smh[(size_t)c * P + p] = th == -INFINITY ? 0 : sumexp_n(h, nv, th, 0);
    }
    for (int t = o->tstart[c]; t < o->tstart[c + 1]; t++) {
        const int32_t *e = o->tgt + 3 * t;
        o->tlo[e[2]] = lo[(size_t)e[1] * VCHUNK + (e[0] - v0)];
        o->thi[e[2]] = hi[(size_t)e[1] * VCHUNK + (e[0] - v0)];
    }
}

/* 由各塊的 max 與 sum 合併成每個節點的 lse（照基底的合併：double 的 top + logf(sum)） */
static double merge_lse(const float *mx, const float *sm, int chunks, int P, int p) {
    float top = -INFINITY;
    for (int c = 0; c < chunks; c++)
        if (mx[(size_t)c * P + p] > top) top = mx[(size_t)c * P + p];
    float sum = 0;
    for (int c = 0; c < chunks; c++)
        if (mx[(size_t)c * P + p] != -INFINITY) sum += sm[(size_t)c * P + p] * expf(mx[(size_t)c * P + p] - top);
    return (double)top + (double)logf(sum);
}

/* 回傳 QSEL_OK 並寫 lo/hi；判不出（沒有這份建置的常數、端點非有限）寫 (-inf, +inf)。 */
static int bounds_stage(qsel_model *m, const qsel_inputs *in, const float *v, const float *xt, int P, int RN,
                        const int32_t *ts, const int32_t *tstart, int chunks, float *lo, float *hi) {
    int D = m->D, R = (int)in->R, N = (int)in->N;
    for (int r = 0; r < R; r++) lo[r] = -INFINITY, hi[r] = INFINITY;
    const qsel_cert_entry *ce = cert_lookup();
    if (!ce) return QSEL_OK; /* 這份建置沒有量過 exp／log：不認證 */
    if (!(log(1.01 * (double)m->vocab) < 16)) return QSEL_OK; /* e_logf 的 1 ulp 界只在 ln(1.01·詞彙數) < 16 時成立 */
    qsel_lr_ctx *ctx = malloc((size_t)P * sizeof *ctx);
    double *eh = malloc((size_t)P * sizeof *eh);
    size_t stride = (size_t)2 * P * VCHUNK + (size_t)P * NT + (size_t)NT * D;
    float *scratch = malloc(stride * (size_t)m->threads * 4);
    float *buf = malloc((size_t)4 * chunks * P * 4 + (size_t)2 * RN * 4);
    if (!ctx || !eh || !scratch || !buf) {
        free(ctx), free(eh), free(scratch), free(buf);
        return QSEL_ENOMEM;
    }
    int rc = QSEL_OK;
    double Wmax = qsel_lr_wmax(m->lr), escale = 1;
#ifdef QSEL_TEST_HOOKS /* 突變測試：把所有誤差界乘上 QSEL_EPS_SCALE（正式建置沒有這個開關） */
    {
        const char *es = getenv("QSEL_EPS_SCALE");
        if (es) escale = atof(es);
        qsel_lr_set_eps_scale(m->lr, escale);
    }
#endif
    for (int p = 0; p < P; p++) {
        if (qsel_lr_prepare(m->lr, v + (size_t)p * D, &ctx[p]) != QSEL_LR_OK) {
            rc = QSEL_OK;
            goto done; /* h 非有限：不認證 */
        }
        eh[p] = 2 * (D * BUF / (1 - D * BUF)) * ctx[p].hn * Wmax * (1 + BUF) * (1 + 64 * BUD) * escale;
    }
    float *mxl = buf, *sml = mxl + (size_t)chunks * P, *mxh = sml + (size_t)chunks * P, *smh = mxh + (size_t)chunks * P,
          *tlo = smh + (size_t)chunks * P, *thi = tlo + RN;
    bnd_t b = {m, xt, P, ctx, eh, mxl, sml, mxh, smh, ts, tstart, tlo, thi, escale, scratch, stride};
    run(m, bnd_task, &b, chunks);
    /* η_LSE：log-sum-exp 的誤差界。θ_S＝分母 S 的相對誤差（exp 近似、累加、合併、引數相減），再加 logf 的絕對誤差 */
    double V = m->vocab, gam256 = 256 * BUF / (1 - 256 * BUF), gamc = chunks * BUF / (1 - chunks * BUF);
    double xi = BUF * (2 / 2.718281828459045) * sqrt(V), drop = V * 1.2e-38;
    double thS = (1 + ce->theta_exp) * (1 + gam256) * (1 + ce->theta_expf) * (1 + BUF) * (1 + gamc) - 1 + xi + drop;
    if (!(thS > 0 && thS < 0.5)) goto done;
    double eta = (-log1p(-thS) + ce->e_logf) * escale;
    double *L = malloc(sizeof(double) * 2 * (size_t)P);
    if (!L) {
        rc = QSEL_ENOMEM;
        goto done;
    }
    for (int p = 0; p < P; p++) {
        L[p] = merge_lse(mxl, sml, chunks, P, p);
        L[P + p] = merge_lse(mxh, smh, chunks, P, p);
    }
    double gd = (2.0 * N) * BUD / (1 - 2.0 * N * BUD);
    for (int r = 0; r < R; r++) {
        double sl = 0, sh = 0, mag = 0;
        int ok = 1;
        for (int j = 0; j < N; j++) {
            int i = r * N + j, p = (int)in->target_node[i];
            if (!(isfinite(tlo[i]) && isfinite(thi[i]) && isfinite(L[p]) && isfinite(L[P + p]))) {
                ok = 0;
                break;
            }
            double lj = ((double)tlo[i] - L[P + p]) - 2 * eta - 2 * BUD * (fabs(L[P + p]) + fabs(tlo[i]));
            double hj = ((double)thi[i] - L[p]) + 2 * eta + 2 * BUD * (fabs(L[p]) + fabs(thi[i]));
            sl += lj, sh += hj;
            mag += fmax(fabs(lj), fabs(hj));
        }
        if (!ok) continue;
        double zeta = (BUF + gd) * mag;
        outward(sl - zeta - BUD * mag, sh + zeta + BUD * mag, &lo[r], &hi[r]);
        if (!(isfinite(lo[r]) && isfinite(hi[r]))) lo[r] = -INFINITY, hi[r] = INFINITY;
    }
    free(L);
done:
    free(ctx), free(eh), free(scratch), free(buf);
    return rc;
}

static int forward(qsel_model *m, const qsel_inputs *in, float *scores, float *probs, float *blo, float *bhi) {
    int rc = check(m, in);
    if (rc != QSEL_OK) return rc;
    int L = (int)in->L, P = (int)in->P, RN = (int)(in->R * in->N), D = m->D, hd = m->hd, NI = m->inter;
    int64_t nnz = 0;
    for (int64_t i = 0; i < (int64_t)L * L; i++) nnz += in->mask[i] != 0;
    layout_t w;
    plan(m, L, P, RN, nnz, &w);
    pthread_mutex_lock(&m->call);
    uint8_t *ws = malloc(w.total);
    if (!ws) {
        pthread_mutex_unlock(&m->call);
        return QSEL_ENOMEM;
    }
    float *x = (float *)(ws + w.x), *hb = (float *)(ws + w.h), *q = (float *)(ws + w.q), *k = (float *)(ws + w.k),
          *v = (float *)(ws + w.v), *up = (float *)(ws + w.mlp_up), *gate = (float *)(ws + w.mlp_gate);
    float *cs = (float *)(ws + w.cosv), *sn = (float *)(ws + w.sinv);
    int32_t *rowptr = (int32_t *)(ws + w.rowptr), *cols = (int32_t *)(ws + w.cols);
    int kmax = NI > D ? NI : D;
    scratch_t s = {(float *)(ws + w.panels), kmax, (float *)(ws + w.xt)};

    /* sparse mask rows */
    {
        int32_t n = 0;
        for (int i = 0; i < L; i++) {
            rowptr[i] = n;
            const uint8_t *r = in->mask + (size_t)i * L;
            for (int j = 0; j < L; j++)
                if (r[j]) cols[n++] = j;
        }
        rowptr[L] = n;
    }
    /* [0, c) 列用上一次呼叫留下的 key、value（qsel_set_prefix_cache）；[0, keep) 列留給下一次。 */
    int c = 0, keep = 0;
    int64_t *ntok = NULL;
    uint8_t *nmask = NULL;
    int32_t *nreach = NULL;
    if (m->pc_max > 0) {
        if (m->pc_rows > 0) {
            c = prefix_reuse(m, in, rowptr, cols);
            /* 只留 key、value，不留各列的輸出：要投影的列照算 */
            for (int p = 0; p < P; p++)
                if (in->proj_pos[p] < c) c = (int)in->proj_pos[p];
        }
        keep = prefix_keep(m->pc_max, L, rowptr, cols); /* >= c：c 以前的列都不看 c 以後 */
        if (keep > m->pc_alloc) {
            size_t bytes;
            float *kv = kv_bytes(m, keep, &bytes) ? realloc(m->pc_kv, bytes) : NULL;
            if (kv) m->pc_kv = kv, m->pc_alloc = keep;
            else keep = prefix_keep(m->pc_alloc, L, rowptr, cols); /* 放得下的部分，仍 >= c */
        }
        if (keep > 0) {
            ntok = malloc((size_t)keep * PC_TOK * 8);
            nmask = malloc((size_t)keep * keep);
            nreach = malloc((size_t)keep * 4);
            if (!ntok || !nmask || !nreach) {
                free(ntok), free(nmask), free(nreach);
                ntok = NULL, nmask = NULL, nreach = NULL;
                keep = 0;
            }
        }
    }
    const size_t kvrow = (size_t)m->layers * 2 * D;
    int Lr = L - c; /* 要算的列數；>= 1，因為要投影的列一定算 */

    /* rotary tables */
    {
        int half = hd / 2;
        for (int i = c; i < L; i++) {
            float pos = (float)in->positions[i];
            for (int j = 0; j < half; j++) {
                float f = m->inv_freq[j] * pos;
                cs[(size_t)i * half + j] = cosf(f);
                sn[(size_t)i * half + j] = sinf(f);
            }
        }
    }
    /* embeddings */
    int emb_rc = QSEL_OK;
    for (int i = c; i < L; i++) {
        float *e = hb + (size_t)i * D;
        int64_t ty = in->types[i];
        if (ty == m->reading_type) {
            const float *b = m->base_emb + (size_t)in->bases[i] * D, *t = m->tone_emb + (size_t)in->tones[i] * D;
            for (int d = 0; d < D; d++) e[d] = b[d] + t[d];
        } else if (m->lr) {
            uint16_t row[4096]; /* D <= 4096：冷列讀回（pread，驗過分塊雜湊）或熱列 */
            if (qsel_lr_row(m->lr, (int)in->ids[i], row) != QSEL_LR_OK) {
                emb_rc = QSEL_EIO;
                break;
            }
            h2f_n(row, e, D);
        } else {
            if (m->dec_h) h2f_n(m->dec_h + (size_t)in->ids[i] * D, e, D); /* D % 32 == 0 */
            else memcpy(e, m->dec_emb + (size_t)in->ids[i] * D, (size_t)D * 4);
        }
        const float *te = m->type_emb + (size_t)ty * D;
        for (int d = 0; d < D; d++) e[d] += te[d];
        layernorm(e, m->emb_norm, x + (size_t)i * D, D, m->eps);
    }
    if (emb_rc != QSEL_OK) {
        free(ws);
        pthread_mutex_unlock(&m->call);
        return emb_rc;
    }

    /* 每一列的運算不因同一塊、同一段裡有哪些列而變，所以只算 [c, L) 列跟算全部 L 列，
     * 這些列得到的位元相同。 */
    att_t at = {m, q, k, v, hb, L, c, rowptr, cols, (float *)(ws + w.rowbuf)};
    int att_tasks = m->heads * ((Lr + ATT_ROWS - 1) / ATT_ROWS);
    float *xc = x + (size_t)c * D, *hc = hb + (size_t)c * D;
    int half = hd / 2;
    for (int l = 0; l < m->layers; l++) {
        const layer_t *ly = &m->layer[l];
        const float *ain = xc;
        if (ly->attn_norm) {
            for (int i = c; i < L; i++) layernorm(x + (size_t)i * D, ly->attn_norm, hb + (size_t)i * D, D, m->eps);
            ain = hc;
        }
        matmul(m, &s, REPACK, ain, D, Lr, &ly->wq, NULL, D, D, q + (size_t)c * D, D, 0);
        matmul(m, &s, SAME_X, ain, D, Lr, &ly->wk, NULL, D, D, k + (size_t)c * D, D, 0);
        matmul(m, &s, SAME_X, ain, D, Lr, &ly->wv, NULL, D, D, v + (size_t)c * D, D, 0);
        rope(q + (size_t)c * D, Lr, D, hd, cs + (size_t)c * half, sn + (size_t)c * half);
        rope(k + (size_t)c * D, Lr, D, hd, cs + (size_t)c * half, sn + (size_t)c * half);
        for (int i = 0; i < c; i++) {
            const float *r = m->pc_kv + i * kvrow + (size_t)2 * l * D;
            memcpy(k + (size_t)i * D, r, (size_t)D * 4);
            memcpy(v + (size_t)i * D, r + D, (size_t)D * 4);
        }
        for (int i = c; i < keep; i++) {
            float *r = m->pc_kv + i * kvrow + (size_t)2 * l * D;
            memcpy(r, k + (size_t)i * D, (size_t)D * 4);
            memcpy(r + D, v + (size_t)i * D, (size_t)D * 4);
        }
        run(m, att_task, &at, att_tasks); /* 寫 hb 的 [c, L) 列 */
        matmul(m, &s, REPACK, hc, D, Lr, &ly->wo, NULL, D, D, xc, D, 1);
        for (int i = c; i < L; i++) layernorm(x + (size_t)i * D, ly->mlp_norm, hb + (size_t)i * D, D, m->eps);
        /* even chunks, so that no chunk of a few rows dequantizes the MLP once more */
        int chunk = (Lr + (Lr + MLP_ROWS - 1) / MLP_ROWS - 1) / ((Lr + MLP_ROWS - 1) / MLP_ROWS);
        chunk = (chunk + 7) / 8 * 8 < MLP_ROWS ? (chunk + 7) / 8 * 8 : MLP_ROWS;
        for (int r0 = c; r0 < L; r0 += chunk) {
            int nr = L - r0 < chunk ? L - r0 : chunk;
            matmul(m, &s, REPACK, hb + (size_t)r0 * D, D, nr, &ly->up, NULL, 2 * NI, D, up, 2 * NI, 0);
            for (int i = 0; i < nr; i++) {
                const float *u = up + (size_t)i * 2 * NI;
                float *g = gate + (size_t)i * NI;
                geglu(u, g, NI);
            }
            matmul(m, &s, REPACK, gate, NI, nr, &ly->down, NULL, D, NI, x + (size_t)r0 * D, D, 1);
        }
    }
    if (m->pc_max > 0) {
        for (int i = 0; i < keep; i++) {
            int64_t *t = ntok + (size_t)i * PC_TOK;
            t[0] = in->ids[i], t[1] = in->bases[i], t[2] = in->tones[i], t[3] = in->types[i], t[4] = in->positions[i];
            for (int j = 0; j < keep; j++) nmask[(size_t)i * keep + j] = in->mask[(size_t)i * L + j] != 0;
            nreach[i] = cols[rowptr[i + 1] - 1];
        }
        free(m->pc_tok), free(m->pc_mask), free(m->pc_reach);
        m->pc_tok = ntok, m->pc_mask = nmask, m->pc_reach = nreach;
        m->pc_rows = keep;
        if (keep == 0) {
            free(m->pc_kv);
            m->pc_kv = NULL, m->pc_alloc = 0;
        } else if (keep < m->pc_alloc) { /* 這次沒留的部分還回去 */
            float *kv = realloc(m->pc_kv, (size_t)keep * kvrow * 4);
            if (kv) m->pc_kv = kv, m->pc_alloc = keep;
        }
    }
    m->pc_reused = c;

    /* head on the projected rows: q = final norm, k = dense, v = gelu + norm */
    for (int p = 0; p < P; p++) layernorm(x + (size_t)in->proj_pos[p] * D, m->final_norm, q + (size_t)p * D, D, m->eps);
    matmul(m, &s, REPACK, q, D, P, NULL, m->head_dense, D, D, k, D, 0);
    for (int p = 0; p < P; p++) {
        float *r = k + (size_t)p * D;
        gelu_n(r, D);
        layernorm(r, m->head_norm, v + (size_t)p * D, D, m->eps);
    }

    if (m->kind == QSEL_PUNCT) {
        /* 分類頭：h = gelu(v·W1ᵀ + b1)，logits = h·W2ᵀ + b2，再 softmax；都是 fp32，同 onnxruntime 的 Gemm 與 Softmax */
        int C = m->n_cls;
        matmul(m, &s, REPACK, v, D, P, &m->cls1, NULL, D, D, k, D, 0);
        for (int p = 0; p < P; p++) {
            float *r = k + (size_t)p * D;
            for (int d = 0; d < D; d++) r[d] += m->cls1_b[d];
            gelu_n(r, D);
        }
        float *lg = q; /* q 這時已經用完：P * C <= L * D */
        matmul(m, &s, REPACK, k, D, P, &m->cls2, NULL, C, D, lg, C, 0);
        for (int p = 0; p < P; p++) {
            float *r = lg + (size_t)p * C, *o = probs + (size_t)p * C, top = -INFINITY, sum = 0;
            for (int c = 0; c < C; c++) {
                r[c] += m->cls2_b[c];
                if (r[c] > top) top = r[c];
            }
            for (int c = 0; c < C; c++) sum += o[c] = expf(r[c] - top);
            for (int c = 0; c < C; c++) o[c] /= sum;
        }
        free(ws);
        pthread_mutex_unlock(&m->call);
        return QSEL_OK;
    }

    /* targets sorted by vocabulary row, then streamed with the vocabulary */
    int chunks = (m->vocab + VCHUNK - 1) / VCHUNK;
    int32_t *ts = (int32_t *)(ws + w.tsort), *tstart = (int32_t *)(ws + w.tstart);
    for (int i = 0; i < RN; i++) {
        ts[3 * i] = (int32_t)m->out_ids[in->target_ids[i]];
        ts[3 * i + 1] = (int32_t)in->target_node[i];
        ts[3 * i + 2] = i;
    }
    qsort(ts, (size_t)RN, 12, cmp_target);
    for (int c = 0, t = 0; c <= chunks; c++) {
        while (t < RN && ts[3 * t] < c * VCHUNK) t++;
        tstart[c] = t;
    }
    tstart[chunks] = RN;
    float *tlogit = (float *)(ws + w.tlogit), *mx = (float *)(ws + w.mx), *sm = (float *)(ws + w.sm);
#ifndef QSEL_ACCELERATE
    pack_x(v, D, P, D, s.xt);
#endif
#ifndef QSEL_ACCELERATE
    if (blo && m->lr_on) { /* 區間分數：冷列不讀回，用低秩近似與誤差界 */
        int brc = bounds_stage(m, in, v, s.xt, P, RN, ts, tstart, chunks, blo, bhi);
        free(ws);
        pthread_mutex_unlock(&m->call);
        return brc;
    }
#endif
    /* 低秩檔的精確路徑（qsel_score）：整段冷列一次讀進來（逐塊驗），用完即丟，不留在行程裡 */
    uint16_t *cold = NULL;
    if (m->lr && qsel_lr_ncold(m->lr) > 0) {
        cold = malloc((size_t)qsel_lr_ncold(m->lr) * (size_t)D * 2);
        if (!cold || qsel_lr_read_cold(m->lr, 0, qsel_lr_ncold(m->lr), cold) != QSEL_LR_OK) {
            int rc = cold ? QSEL_EIO : QSEL_ENOMEM;
            free(cold);
            free(ws);
            pthread_mutex_unlock(&m->call);
            return rc;
        }
    }
    out_t ot = {m, v, s.xt, P, mx, sm, ts, tstart, tlogit, s.panels, (float *)(ws + w.logits), kmax, cold};
    run(m, out_task, &ot, chunks);
    free(cold);

    /* merge the chunks in a fixed order: log p = (x - max) - log(sum exp(x - max)) */
    float *lse_max = q, *lse_log = q + P; /* q is free now (P <= L) */
    for (int p = 0; p < P; p++) {
        float top = -INFINITY;
        for (int c = 0; c < chunks; c++)
            if (mx[(size_t)c * P + p] > top) top = mx[(size_t)c * P + p];
        float sum = 0;
        for (int c = 0; c < chunks; c++)
            if (mx[(size_t)c * P + p] != -INFINITY) sum += sm[(size_t)c * P + p] * expf(mx[(size_t)c * P + p] - top);
        lse_max[p] = top;
        lse_log[p] = logf(sum);
    }
    int N = (int)in->N;
    for (int r = 0; r < (int)in->R; r++) {
        double acc = 0; /* up to 32 terms of a score near -400: sum in double */
        for (int j = 0; j < N; j++) {
            int i = r * N + j;
            int p = (int)in->target_node[i];
            acc += ((double)tlogit[i] - lse_max[p]) - lse_log[p];
        }
        scores[r] = (float)acc;
        if (blo) blo[r] = bhi[r] = scores[r]; /* 沒有啟用低秩：區間縮成精確分數 */
    }
    free(ws);
    pthread_mutex_unlock(&m->call);
    return QSEL_OK;
}

int qsel_score(qsel_model *m, const qsel_inputs *in, float *scores) {
    if (m->kind != QSEL_SELECT) return QSEL_EINPUT;
    return forward(m, in, scores, NULL, NULL, NULL);
}

int qsel_score_bounds(qsel_model *m, const qsel_inputs *in, float *lo, float *hi, uint8_t *exact) {
    if (m->kind != QSEL_SELECT || !lo || !hi) return QSEL_EINPUT;
    int rc = forward(m, in, lo, NULL, lo, hi);
    if (rc == QSEL_OK && exact) memset(exact, m->lr_on ? 0 : 1, (size_t)in->R);
    return rc;
}

int qsel_score_exact(qsel_model *m, const qsel_inputs *in, float *scores) { return qsel_score(m, in, scores); }

int qsel_format(const qsel_model *m) {
    int f = QSEL_FMT_F32;
    if (m->layer[0].wq.h) f = QSEL_FMT_F16;
    if (m->lr) f |= QSEL_FMT_LOWRANK;
    if (m->lr_on) f |= QSEL_FMT_LOWRANK_ON;
    return f;
}

int qsel_punct(qsel_model *m, const int64_t *ids, int64_t L, float *probs) {
    if (m->kind != QSEL_PUNCT || !ids || !probs || L < 1 || L > QSEL_PUNCT_MAX_L) return QSEL_EINPUT;
    /* 雙向 encoder：位置 0..L-1、每一列看全部的列、每一列都要輸出 */
    size_t n = (size_t)L;
    int64_t *v = calloc(n * 6, 8);
    uint8_t *mask = malloc(n * n);
    if (!v || !mask) {
        free(v), free(mask);
        return QSEL_ENOMEM;
    }
    memset(mask, 1, n * n);
    qsel_inputs in = {.L = L, .P = L, .R = 1, .N = 1, .ids = ids, .bases = v, .tones = v, .types = v,
                      .positions = v + n, .mask = mask, .proj_pos = v + n, .target_node = v, .target_ids = v};
    for (size_t i = 0; i < n; i++) v[n + i] = (int64_t)i;
    int rc = forward(m, &in, NULL, probs, NULL, NULL);
    free(v), free(mask);
    return rc;
}

int qsel_kind(const qsel_model *m) { return m->kind; }
int qsel_classes(const qsel_model *m) { return m->kind == QSEL_PUNCT ? m->n_cls : 0; }

static int score_packed_impl(qsel_model *m, const void *buf, size_t len, float *scores, float *hi, uint8_t *exact, size_t cap, size_t *n) {
    int64_t hdr[4];
    if (!buf || len < sizeof hdr) return QSEL_EINPUT;
    memcpy(hdr, buf, sizeof hdr);
    int64_t L = hdr[0], P = hdr[1], R = hdr[2], N = hdr[3];
    if (L < 1 || L > MAX_L || P < 1 || P > L || R < 1 || N < 1 || R > MAX_TARGETS || N > MAX_TARGETS ||
        R * N > MAX_TARGETS)
        return QSEL_EINPUT;
    uint64_t words = 4 + 5 * (uint64_t)L + (uint64_t)P + 2 * (uint64_t)(R * N);
    if (len != words * 8 + (uint64_t)L * L) return QSEL_EINPUT;
    if (n) *n = (size_t)R;
    if ((uint64_t)R > cap) return QSEL_EINPUT;
    const uint8_t *b = buf;
    int64_t *w = NULL;
    const int64_t *v;
    if ((uintptr_t)b % 8) { /* int64 loads need alignment in C: copy the words */
        w = malloc(words * 8);
        if (!w) return QSEL_ENOMEM;
        memcpy(w, b, words * 8);
        v = w;
    } else {
        v = (const int64_t *)(const void *)b;
    }
    v += 4;
    qsel_inputs in = {.L = L, .P = P, .R = R, .N = N};
    in.ids = v, v += L;
    in.bases = v, v += L;
    in.tones = v, v += L;
    in.types = v, v += L;
    in.positions = v, v += L;
    in.proj_pos = v, v += P;
    in.target_node = v, v += R * N;
    in.target_ids = v;
    in.mask = b + words * 8;
    int rc = hi ? qsel_score_bounds(m, &in, scores, hi, exact) : qsel_score(m, &in, scores);
    free(w);
    return rc;
}

int qsel_score_packed(qsel_model *m, const void *buf, size_t len, float *scores, size_t cap, size_t *n) {
    return score_packed_impl(m, buf, len, scores, NULL, NULL, cap, n);
}

int qsel_score_bounds_packed(qsel_model *m, const void *buf, size_t len, float *lo, float *hi, uint8_t *exact, size_t cap, size_t *n) {
    if (!lo || !hi) return QSEL_EINPUT;
    return score_packed_impl(m, buf, len, lo, hi, exact, cap, n);
}
