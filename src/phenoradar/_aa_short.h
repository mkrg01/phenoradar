/* Final, immutable AA blocks. Each 16-bit word contains the row and an
 * index into a column-local dictionary. Continue in a new span when the
 * dictionary fills. Both scanning and extraction keep the exact CSC order. */
typedef struct {
    int32_t start, base;
} ShortSpan;

typedef struct {
    int height, width, shift;
    int32_t *offsets;
    ShortSpan *spans;
    uint16_t *codes;
    double *values;
} ShortBlock;

static const char short_name[] = "phenoradar.short_columns";

static void short_free(ShortBlock *x) {
    if (!x) return;
    PyMem_Free(x->offsets);
    PyMem_Free(x->spans);
    PyMem_Free(x->codes);
    PyMem_Free(x->values);
    PyMem_Free(x);
}

static void short_destroy(PyObject *capsule) {
    short_free(PyCapsule_GetPointer(capsule, short_name));
}

/* The caller bounds the two variable-length arrays together using the
 * existing encoding's byte count. No expanded CSC or second code array. */
static int build_short(ShortBlock *x, const int32_t *logical, const int32_t *mapping,
        const double *palette, const uint64_t *planes, const double *data,
        const int32_t *rows, const int32_t *ptr, int32_t packed, int32_t fallback,
        int32_t nnz, int32_t count, int32_t capacity, int32_t max_spans) {
    int words = (x->height + 63) / 64, limit = 1 << (16 - x->shift);
    int32_t next = 0, spans = 0, values = 0;
    for (int32_t col = 0; col < x->width; ++col) {
        int32_t index = mapping[col], end = logical[col + 1];
        if (!valid_mapping(index, packed, fallback) || end < next || end > nnz) return -1;
        x->offsets[col] = spans;
        if (index >= 0) {
            const uint64_t *low = planes + 2 * (int64_t)index * words;
            const uint64_t *high = low + words;
            if (end > next) {
                if (spans == max_spans || capacity - values - spans < 4) return 0;
                x->spans[spans++] = (ShortSpan){next, values};
                memcpy(x->values + values, palette + 3 * (int64_t)index, 3 * sizeof(double));
                values += 3;
            }
            for (int w = 0; w < words; ++w) {
                uint64_t active = low[w] | high[w];
                while (active) {
                    int bit = first_bit(active), row = 64 * w + bit;
                    if (next >= end || row >= x->height) return -1;
                    int code = ((low[w] >> bit) & 1) + 2 * ((high[w] >> bit) & 1);
                    x->codes[next++] = (uint16_t)(row | ((code - 1) << x->shift));
                    active &= active - 1;
                }
            }
            if (next != end) return -1;
        } else {
            int32_t i = ptr[-1 - index];
            if (i < 0 || i > count - (end - next) || ptr[-index] != i + (end - next)) return -1;
            while (next < end) {
                if (spans == max_spans || capacity - values - spans < 2) return 0;
                int32_t base = values;
                x->spans[spans++] = (ShortSpan){next, base};
                /* At most 64 distinct float64 bit patterns, including signed zero. */
                unsigned char slots[128] = {0};
                while (next < end) {
                    if ((uint32_t)rows[i] >= (uint32_t)x->height) return -1;
                    uint64_t key = bits(data[i]);
                    unsigned slot = (unsigned)((key * UINT64_C(0x9e3779b97f4a7c15)) >> 57);
                    while (slots[slot] && bits(x->values[base + slots[slot] - 1]) != key)
                        slot = (slot + 1) & 127;
                    if (!slots[slot]) {
                        if (values - base == limit) break;
                        if (capacity - values <= spans) return 0;
                        x->values[values++] = data[i];
                        slots[slot] = (unsigned char)(values - base);
                    }
                    x->codes[next++] = (uint16_t)(rows[i++] | ((slots[slot] - 1) << x->shift));
                }
            }
        }
    }
    x->offsets[x->width] = spans;
    x->spans[spans] = (ShortSpan){next, values};
    return 1;
}

static PyObject *pack_short_columns(PyObject *self, PyObject *args) {
    PyObject *o[7]; Py_buffer b[7] = {{0}};
    int height;
    Py_ssize_t budget;
    ShortBlock *x = NULL;
    if (!PyArg_ParseTuple(args, "inOOOOOOO", &height, &budget,
                          &o[0], &o[1], &o[2], &o[3], &o[4], &o[5], &o[6])) return NULL;
    GET(0, 4, 0); GET(1, 4, 0); GET(2, 8, 0); GET(3, 8, 0);
    GET(4, 8, 0); GET(5, 4, 0); GET(6, 4, 0);
    Py_ssize_t width = b[1].len / 4, packed = b[2].len / 24;
    Py_ssize_t count = b[4].len / 8, fallback = b[6].len / 4 - 1;
    REQUIRE(height > 0 && height <= 4096 && budget >= 0 && width < INT32_MAX);
    REQUIRE(count < INT32_MAX && packed <= width && fallback == width - packed);
    REQUIRE(shape(&b[0], width + 1, 1, 4) && shape(&b[2], packed, 3, 8));
    REQUIRE(shape(&b[3], packed, 2 * ((height + 63) / 64), 8));
    REQUIRE(shape(&b[5], count, 1, 4) && csc_offsets(b[6].buf, fallback, count));
    const int32_t *logical = b[0].buf;
    int32_t nnz = logical[width];
    REQUIRE(nnz >= 0 && nnz < INT32_MAX && csc_offsets(logical, width, nnz));
    REQUIRE(nnz <= (int64_t)height * width && nnz <= (PY_SSIZE_T_MAX - b[0].len) / 2);
    Py_ssize_t fixed = b[0].len + 2 * (Py_ssize_t)nnz;
    if (nnz == 0 || budget <= fixed || budget - fixed <= 24) goto skip;
    int shift = height <= 1024 ? 10 : height <= 2048 ? 11 : 12;
    /* One sentinel span, then one slot per span or dictionary entry. */
    Py_ssize_t limit = (budget - fixed - 1) / 8 - 1;
    int32_t capacity = (int32_t)Py_MIN(limit, Py_MIN(4 * (int64_t)nnz, INT32_MAX - 1));
    int32_t max_spans = (int32_t)Py_MIN((int64_t)capacity,
            (int64_t)width + nnz / (1 << (16 - shift)));
    x = PyMem_Calloc(1, sizeof(*x));
    if (!x) goto oom;
    x->height = height; x->width = (int)width; x->shift = shift;
    x->offsets = PyMem_Malloc((size_t)b[0].len);
    x->codes = PyMem_Malloc((size_t)nnz * 2);
    x->spans = PyMem_Malloc((size_t)(max_spans + 1) * sizeof(ShortSpan));
    x->values = PyMem_Malloc((size_t)capacity * sizeof(double));
    if (!x->offsets || !x->codes || !x->spans || !x->values) goto oom;
    int status;
    Py_BEGIN_ALLOW_THREADS
    status = build_short(x, logical, b[1].buf, b[2].buf, b[3].buf, b[4].buf,
                         b[5].buf, b[6].buf, (int32_t)packed, (int32_t)fallback,
                         nnz, (int32_t)count, capacity, max_spans);
    Py_END_ALLOW_THREADS
    REQUIRE(status >= 0);
    if (!status) goto skip;
    int32_t nspans = x->offsets[width], nvalues = x->spans[nspans].base;
    size_t span_bytes = (size_t)(nspans + 1) * sizeof(ShortSpan);
    size_t value_bytes = (size_t)nvalues * sizeof(double);
    ShortSpan *spans = PyMem_Realloc(x->spans, span_bytes);
    if (!spans) goto oom;
    x->spans = spans;
    double *values = PyMem_Realloc(x->values, value_bytes);
    if (!values) goto oom;
    x->values = values;
    PyObject *handle = PyCapsule_New(x, short_name, short_destroy);
    if (!handle) goto fail;
    release(b, 7);
    return Py_BuildValue("Nn", handle, fixed + (Py_ssize_t)(span_bytes + value_bytes));
skip:
    short_free(x); release(b, 7); Py_RETURN_NONE;
oom:
    PyErr_NoMemory();
fail:
    short_free(x); release(b, 7); return NULL;
}

static PyObject *scan_short_columns(PyObject *self, PyObject *args) {
    PyObject *handle, *o[2]; Py_buffer b[2] = {{0}};
    int fused;
    if (!PyArg_ParseTuple(args, "OpOO", &handle, &fused, &o[0], &o[1])) return NULL;
    const ShortBlock *x = PyCapsule_GetPointer(handle, short_name);
    if (!x) return NULL;
    GET(0, 8, 0); GET(1, 8, 1);
    REQUIRE(shape(&b[0], x->height, 1, 8) && shape(&b[1], x->width, 1, 8));
    const double *residual = b[0].buf;
    double *out = b[1].buf;
    int mask = (1 << x->shift) - 1;
    Py_BEGIN_ALLOW_THREADS
    for (int col = 0; col < x->width; ++col) {
        double total = 0.;
        for (int k = x->offsets[col]; k < x->offsets[col + 1]; ++k) {
            const double *dict = x->values + x->spans[k].base;
            for (int i = x->spans[k].start; i < x->spans[k+1].start; ++i) {
                uint16_t code = x->codes[i];
                double value = dict[code >> x->shift], r = residual[code & mask];
                total = fused ? fma(value, r, total) : total + value * r;
            }
        }
        out[col] = total;
    }
    Py_END_ALLOW_THREADS
    release(b, 2); Py_RETURN_NONE;
fail:
    release(b, 2); return NULL;
}

static PyObject *gather_short_columns(PyObject *self, PyObject *args) {
    PyObject *handle, *o[4]; Py_buffer b[4] = {{0}};
    if (!PyArg_ParseTuple(args, "OOOOO", &handle, &o[0], &o[1], &o[2], &o[3])) return NULL;
    const ShortBlock *x = PyCapsule_GetPointer(handle, short_name);
    if (!x) return NULL;
    GET(0, 8, 0); GET(1, 4, 0); GET(2, 8, 1); GET(3, 4, 1);
    Py_ssize_t count = b[0].len / 8, nnz = b[2].len / 8;
    REQUIRE(shape(&b[1], count + 1, 1, 4) && shape(&b[3], nnz, 1, 4));
    REQUIRE(csc_offsets(b[1].buf, count, nnz));
    const int64_t *cols = b[0].buf;
    const int32_t *ptr = b[1].buf;
    double *out = b[2].buf;
    int32_t *rows = b[3].buf;
    int mask = (1 << x->shift) - 1, valid = 1;
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t j = 0; j < count; ++j) {
        int64_t col = cols[j];
        if (col < 0 || col >= x->width) { valid = 0; break; }
        int first = x->offsets[col], stop = x->offsets[col+1];
        int32_t dest = ptr[j], length = x->spans[stop].start - x->spans[first].start;
        if (dest < 0 || dest > nnz - length || dest + length != ptr[j+1]) {
            valid = 0; break;
        }
        for (int k = first; k < stop; ++k) {
            const double *dict = x->values + x->spans[k].base;
            for (int i = x->spans[k].start; i < x->spans[k+1].start; ++i) {
                uint16_t code = x->codes[i];
                rows[dest] = code & mask;
                out[dest++] = dict[code >> x->shift];
            }
        }
    }
    Py_END_ALLOW_THREADS
    REQUIRE(valid);
    release(b, 4); Py_RETURN_NONE;
fail:
    release(b, 4); return NULL;
}
