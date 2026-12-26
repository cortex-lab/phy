/* Optional exact sweep. CPython buffer protocol only; no NumPy C API. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <limits.h>
#include <string.h>

static int int64_buffer(PyObject *object, Py_buffer *view, int ndim, int writable) {
    if (PyObject_GetBuffer(object, view, PyBUF_FORMAT | PyBUF_C_CONTIGUOUS |
                          (writable ? PyBUF_WRITABLE : 0)) < 0) return 0;
    if (view->ndim != ndim || view->itemsize != 8 || !view->format ||
        !((strcmp(view->format, "q") == 0 && sizeof(long long) == 8) ||
          (strcmp(view->format, "l") == 0 && sizeof(long) == 8)) ||
        (uintptr_t)view->buf % sizeof(int64_t) != 0) {
        PyErr_SetString(PyExc_ValueError, "Native sweep requires aligned contiguous native int64 buffers.");
        return 0;
    }
    Py_ssize_t bytes = 8;
    if (!view->shape || (view->len && !view->buf)) {
        PyErr_SetString(PyExc_ValueError, "Invalid native sweep buffer metadata.");
        return 0;
    }
    for (int i = 0; i < ndim; ++i) {
        if (view->shape[i] < 0 || (bytes && view->shape[i] > PY_SSIZE_T_MAX / bytes)) {
            PyErr_SetString(PyExc_ValueError, "Native sweep buffer size overflows.");
            return 0;
        }
        bytes *= view->shape[i];
    }
    if (bytes != view->len) {
        PyErr_SetString(PyExc_ValueError, "Native sweep buffer shape and size disagree.");
        return 0;
    }
    return 1;
}

static PyObject *sweep(PyObject *self, PyObject *args) {
    PyObject *objects[4], *result = NULL;
    Py_buffer v[4] = {{0}};
    Py_ssize_t owned;
    long long lag, numerator, denominator, exclusion;
    int auto_exclude, cross_exclude;
    if (!PyArg_ParseTuple(args, "OOOOnLLLLpp", &objects[0], &objects[1], &objects[2],
                          &objects[3], &owned, &lag, &numerator, &denominator,
                          &exclusion, &auto_exclude, &cross_exclude)) return NULL;
    for (int i = 0; i < 4; ++i)
        if (!int64_buffer(objects[i], &v[i], i < 2 ? 1 : 2, i == 3)) goto done;
    Py_ssize_t n = v[0].shape[0], units = v[2].shape[0];
    Py_ssize_t pairs = v[3].shape[0], bins = v[3].shape[1], center = bins / 2;
    int64_t *ticks = v[0].buf, *labels = v[1].buf;
    int64_t *lookup = v[2].buf, *counts = v[3].buf;
    if (owned < 0 || owned > n || v[1].shape[0] != n ||
        v[2].shape[1] != units || bins < 1 || bins % 2 != 1 ||
        lag < 0 || numerator <= 0 || numerator > INT64_MAX / 2 || denominator <= 0 ||
        lag > (INT64_MAX - numerator) / 2 / denominator || exclusion < 0 ||
        (2 * lag * denominator + numerator) / (2 * numerator) > center) {
        PyErr_SetString(PyExc_ValueError, "Invalid native sweep bounds or rational grid.");
        goto done;
    }
    for (Py_ssize_t i = 0; i < n; ++i) {
        if (ticks[i] < 0 || (i && ticks[i] < ticks[i-1]) ||
            labels[i] < 0 || labels[i] >= units) {
            PyErr_SetString(PyExc_ValueError, "Invalid native sweep timestamps or labels.");
            goto done;
        }
    }
    for (Py_ssize_t i = 0; i < v[2].len / 8; ++i) {
        if (lookup[i] < -1 || lookup[i] >= pairs) {
            PyErr_SetString(PyExc_ValueError, "Native sweep pair index outside output.");
            goto done;
        }
    }
    for (Py_ssize_t i = 0; i < v[3].len / 8; ++i) {
        if (counts[i] < 0) {
            PyErr_SetString(PyExc_ValueError, "Negative native sweep counts.");
            goto done;
        }
    }
    int overflow = 0;
    int64_t examined = 0, kept = 0;
    /* Callers keep batches bounded and check cancellation before and after.
       Buffers must not be mutated concurrently while the GIL is released. */
    Py_BEGIN_ALLOW_THREADS
    Py_ssize_t start = 0;
    for (Py_ssize_t j = owned; j < n && !overflow; ++j) {
        while (start < j && ticks[j] - ticks[start] > lag) ++start;
        for (Py_ssize_t i = start; i < j; ++i) {
            if (examined == INT64_MAX) { overflow = 1; break; }
            ++examined;
            int64_t a = labels[i], b = labels[j], delta = ticks[j] - ticks[i];
            int same = a == b;
            if (delta <= exclusion && (same ? auto_exclude : cross_exclude)) continue;
            int64_t pair = lookup[a * units + b];
            if (pair < 0) continue;
            int64_t offset = (2 * delta * denominator + numerator) / (2 * numerator);
            Py_ssize_t index = pair * bins + center + (a <= b ? offset : -offset);
            Py_ssize_t reverse = pair * bins + center - offset;
            if (counts[index] == INT64_MAX || kept == INT64_MAX ||
                (same && offset && counts[reverse] == INT64_MAX)) {
                overflow = 1; break;
            }
            ++counts[index];
            if (same && offset) ++counts[reverse];
            ++kept;
        }
    }
    Py_END_ALLOW_THREADS
    if (overflow) PyErr_SetString(PyExc_OverflowError, "Correlogram counts exceed int64.");
    else result = Py_BuildValue("LL", (long long)examined, (long long)kept);
done:
    for (int i = 0; i < 4; ++i) if (v[i].obj) PyBuffer_Release(&v[i]);
    return result;
}

/* Private prepared-worker state: copy the validated lookup so later Python
   mutations cannot turn a cached index into an unchecked native write. Output
   buffers are pinned for the state's lifetime; callers must not mutate them
   concurrently. Each touched counter remains checked, including both mirrors
   and the deduplicated output, before any increment for that pair. */
typedef struct {
    Py_buffer raw, autos, near;
    int64_t *lookup;
    Py_ssize_t units, pairs, bins;
    long long lag, numerator, denominator;
    long long radius;
    Py_ssize_t near_bins;
    int busy;
} Prepared;

static void free_prepared(Prepared *s) {
    if (!s) return;
    if (s->raw.obj) PyBuffer_Release(&s->raw);
    if (s->autos.obj) PyBuffer_Release(&s->autos);
    if (s->near.obj) PyBuffer_Release(&s->near);
    PyMem_Free(s->lookup);
    PyMem_Free(s);
}
static void destroy_prepared(PyObject *capsule) {
    free_prepared(PyCapsule_GetPointer(capsule, "phy.prepared_sweep"));
}
static PyObject *prepare_impl(PyObject *args, int with_near) {
    PyObject *lookup, *raw, *autos=NULL, *near=NULL, *result = NULL;
    Py_buffer view = {0};
    Prepared *s = PyMem_Calloc(1, sizeof(Prepared));
    if (!s) return PyErr_NoMemory();
    if (with_near == 2) {
        if (!PyArg_ParseTuple(args,"OOOLLLL",&lookup,&raw,&near,
                &s->lag,&s->numerator,&s->denominator,&s->radius)) goto done;
    } else if (with_near) {
        if (!PyArg_ParseTuple(args,"OOOOLLLL",&lookup,&raw,&autos,&near,
                &s->lag,&s->numerator,&s->denominator,&s->radius)) goto done;
    } else if (!PyArg_ParseTuple(args, "OOOLLL", &lookup, &raw, &autos,
                                &s->lag, &s->numerator, &s->denominator)) goto done;
    if (!int64_buffer(lookup, &view, 2, 0) ||
        !int64_buffer(raw, &s->raw, 2, 1) ||
        (autos && !int64_buffer(autos, &s->autos, 2, 1))) goto done;
    s->units = view.shape[0]; s->pairs = s->raw.shape[0]; s->bins = s->raw.shape[1];
    if (view.shape[1] != s->units || (autos && (s->autos.shape[0] != s->units ||
        s->autos.shape[1] != s->bins)) || s->bins < 1 || !(s->bins % 2) ||
        s->lag < 0 || s->numerator <= 0 || s->numerator > INT64_MAX/2 ||
        s->denominator <= 0 || s->lag > (INT64_MAX-s->numerator)/2/s->denominator ||
        (2*s->lag*s->denominator+s->numerator)/(2*s->numerator) > s->bins/2) {
        PyErr_SetString(PyExc_ValueError, "Invalid prepared sweep geometry."); goto done;
    }
    if (with_near) {
        if (!int64_buffer(near,&s->near,2,1)) goto done;
        if (s->radius<0 || s->radius>s->lag || s->near.shape[0]!=s->pairs ||
            s->near.shape[1]!=2*((2*s->radius*s->denominator+s->numerator)/(2*s->numerator))+1) {
            PyErr_SetString(PyExc_ValueError,"Invalid near-correction geometry."); goto done;
        }
        s->near_bins=s->near.shape[1];
        uintptr_t z=(uintptr_t)s->near.buf;
        Py_buffer *others[2]={&s->raw,&s->autos};
        for (int i=0;i<2;++i) {
            uintptr_t q=(uintptr_t)others[i]->buf;
            if (s->near.len && others[i]->len &&
                (q<=z ? z-q<(uintptr_t)others[i]->len : q-z<(uintptr_t)s->near.len)) {
                PyErr_SetString(PyExc_ValueError,"Prepared outputs must not overlap."); goto done;
            }
        }
    }
    uintptr_t a = (uintptr_t)s->raw.buf, b = (uintptr_t)s->autos.buf;
    if (s->raw.len && s->autos.len &&
        (a <= b ? b-a < (uintptr_t)s->raw.len : a-b < (uintptr_t)s->autos.len)) {
        PyErr_SetString(PyExc_ValueError, "Prepared outputs must not overlap."); goto done;
    }
    int64_t *indices = view.buf;
    for (Py_ssize_t i=0; i<view.len/8; ++i) {
        if (indices[i] < -1 || indices[i] >= s->pairs) {
            PyErr_SetString(PyExc_ValueError, "Prepared pair index outside output."); goto done;
        }
    }
    for (int output=0; output<(with_near?3:2); ++output) {
        Py_buffer *v = output==2 ? &s->near : output ? &s->autos : &s->raw;
        for (Py_ssize_t i=0; i<v->len/8; ++i) {
            if (((int64_t*)v->buf)[i] < 0) {
                PyErr_SetString(PyExc_ValueError, "Negative prepared counts."); goto done;
            }
        }
    }
    if (view.len) {
        s->lookup = PyMem_Malloc(view.len);
        if (!s->lookup) { PyErr_NoMemory(); goto done; }
        memcpy(s->lookup, view.buf, view.len);
    }
    result = PyCapsule_New(s, "phy.prepared_sweep", destroy_prepared);
done:
    if (view.obj) PyBuffer_Release(&view);
    if (!result) free_prepared(s);
    return result;
}
static PyObject *prepare(PyObject *self, PyObject *args) { return prepare_impl(args,0); }
static PyObject *prepare_near(PyObject *self, PyObject *args) { return prepare_impl(args,1); }
static PyObject *prepare_raw_near(PyObject *self, PyObject *args) { return prepare_impl(args,2); }

/* Separate common-grid loops let the compiler replace constant integer division
   without using floating-point bins or changing the general rational path. */
#define FUSED_LOOP(NAME, OFFSET) \
static int NAME(Prepared *s, const int64_t *ticks, const int64_t *labels, \
                const unsigned char *keep, Py_ssize_t n, Py_ssize_t owned, int64_t *stats) { \
    int64_t *raw=s->raw.buf, *autos=s->autos.buf, *near=s->near.buf; \
    Py_ssize_t first=0, center=s->bins/2; \
    for (Py_ssize_t j=owned; j<n; ++j) { \
        while (first<j && ticks[j]-ticks[first]>s->lag) ++first; \
        for (Py_ssize_t i=first; i<j; ++i) { \
            if (stats[0]==INT64_MAX) return 1; \
            ++stats[0]; \
            int64_t a=labels[i], b=labels[j], pair=s->lookup[a*s->units+b]; \
            int filtered=(autos && a==b && keep[i] && keep[j]); \
            if (filtered) { if (stats[2]==INT64_MAX) return 1; ++stats[2]; } \
            if (pair<0 && !filtered) continue; \
            int64_t delta=ticks[j]-ticks[i], k=(OFFSET); \
            Py_ssize_t index=0, mirror=0, ai=a*s->bins+center+k, am=a*s->bins+center-k; \
            Py_ssize_t ni=0,nm=0; int correction=(near && pair>=0 && delta<=s->radius); \
            if (pair>=0) { \
                index=pair*s->bins+center+(a<=b?k:-k); mirror=pair*s->bins+center-k; \
                if (raw[index]<0 || (a==b && k && raw[mirror]<0)) return 2; \
                if (raw[index]==INT64_MAX || stats[1]==INT64_MAX || \
                    (a==b && k && raw[mirror]==INT64_MAX)) return 1; \
            } \
            if (filtered) { \
                if (autos[ai]<0 || (k && autos[am]<0)) return 2; \
                if (autos[ai]==INT64_MAX || (k && autos[am]==INT64_MAX)) return 1; \
            } \
            if (correction) { \
                ni=pair*s->near_bins+s->near_bins/2+(a<=b?k:-k); \
                nm=pair*s->near_bins+s->near_bins/2-k; \
                if (near[ni]<0 || (a==b && k && near[nm]<0)) return 2; \
                if (near[ni]==INT64_MAX || (a==b && k && near[nm]==INT64_MAX)) return 1; \
            } \
            if (pair>=0) { ++raw[index]; if (a==b && k) ++raw[mirror]; ++stats[1]; } \
            if (filtered) { ++autos[ai]; if (k) ++autos[am]; } \
            if (correction) { ++near[ni]; if (a==b && k) ++near[nm]; } \
        } \
    } \
    return 0; \
}
FUSED_LOOP(fused_six, (delta+3)/6)
FUSED_LOOP(fused_seven_half, (4*delta+15)/30)
FUSED_LOOP(fused_general, (2*delta*s->denominator+s->numerator)/(2*s->numerator))

static PyObject *prepared_sweep(PyObject *self, PyObject *args) {
    PyObject *capsule, *ticks, *labels, *keep, *result=NULL;
    Py_buffer v[3]={{0}};
    Py_ssize_t owned;
    if (!PyArg_ParseTuple(args, "OOOOn", &capsule, &ticks, &labels, &keep, &owned)) return NULL;
    Prepared *s=PyCapsule_GetPointer(capsule, "phy.prepared_sweep");
    if (!s) return NULL;
    if (s->busy) { PyErr_SetString(PyExc_RuntimeError, "Prepared sweep already running."); return NULL; }
    if (!int64_buffer(ticks, &v[0], 1, 0) || !int64_buffer(labels, &v[1], 1, 0) ||
        PyObject_GetBuffer(keep, &v[2], PyBUF_FORMAT|PyBUF_C_CONTIGUOUS)<0) goto done;
    Py_ssize_t n=v[0].shape[0];
    if (owned<0 || owned>n || v[1].shape[0]!=n || v[2].ndim!=1 ||
        v[2].itemsize!=1 || !v[2].format || strcmp(v[2].format,"B") ||
        !v[2].shape || v[2].shape[0]!=n || v[2].len!=n || (n && !v[2].buf)) {
        PyErr_SetString(PyExc_ValueError,"Invalid prepared input shapes or keep bytes."); goto done;
    }
    int64_t *t=v[0].buf, *u=v[1].buf;
    unsigned char *flags=v[2].buf;
    for (Py_ssize_t i=0;i<n;++i) {
        if (t[i]<0 || (i && t[i]<t[i-1]) || u[i]<0 || u[i]>=s->units || flags[i]>1) {
            PyErr_SetString(PyExc_ValueError,"Invalid prepared timestamps, labels or keep flags."); goto done;
        }
    }
    int64_t stats[3]={0}; int error;
    s->busy=1;
    Py_BEGIN_ALLOW_THREADS
    if (s->numerator==6 && s->denominator==1 && s->lag<=INT64_MAX-3)
        error=fused_six(s,t,u,flags,n,owned,stats);
    else if (s->numerator==15 && s->denominator==2)
        error=fused_seven_half(s,t,u,flags,n,owned,stats);
    else error=fused_general(s,t,u,flags,n,owned,stats);
    Py_END_ALLOW_THREADS
    s->busy=0;
    if (error==1) PyErr_SetString(PyExc_OverflowError,"Prepared correlogram counts exceed int64.");
    else if (error==2) PyErr_SetString(PyExc_ValueError,"Negative prepared counts.");
    else result=Py_BuildValue("LLL",(long long)stats[0],(long long)stats[1],(long long)stats[2]);
done:
    for (int i=0;i<3;++i) if (v[i].obj) PyBuffer_Release(&v[i]);
    return result;
}

/* Each earlier spike owns its pairs, including partners in the lookahead.
   Collapse ties to avoid quadratic work on duplicated timestamps. The two
   rows of the private result are observed counts and integer weight sums. */
static int jitter_sweep(const int64_t *x, Py_ssize_t n, Py_ssize_t owned,
                        const int64_t *table, Py_ssize_t reach, int64_t censor,
                        int64_t viol, int64_t width, int64_t base, Py_ssize_t bins,
                        int64_t *obs, int64_t *exp) {
    for (Py_ssize_t i = 0; i < owned;) {
        int64_t first = x[i];
        if (first < 0 || base < 0) return 1;
        int64_t bin = first / width - base;
        if (bin < 0 || bin >= bins) return 1;
        Py_ssize_t end = i + 1;
        while (end < n && x[end] == first) ++end;
        int64_t count = (end < owned ? end : owned) - i;
        for (Py_ssize_t j = i; j < n;) {
            uint64_t dt = (uint64_t)x[j] - (uint64_t)first;
            if (dt > (uint64_t)reach) break;
            Py_ssize_t next = j + 1;
            while (next < n && x[next] == x[j]) ++next;
            /* Within a tie, exclude self and preceding partners. */
            int64_t pairs = count * (next - j);
            if (j == i) pairs -= count * (count + 1) / 2;
            int64_t weight = table[dt];
            if (weight < 0 || (pairs && weight > (INT64_MAX - exp[bin]) / pairs)) {
                return 2;
            }
            exp[bin] += pairs * weight;
            if (dt >= (uint64_t)censor && dt <= (uint64_t)viol) obs[bin] += pairs;
            j = next;
        }
        i = end;
    }
    return 0;
}

static PyObject *jitter_pairs(PyObject *self, PyObject *args) {
    PyObject *ticks, *weights, *result = NULL;
    Py_buffer t = {0}, w = {0};
    Py_ssize_t owned, bins;
    long long censor, viol, width;
    if (!PyArg_ParseTuple(args, "OnOLLLn", &ticks, &owned, &weights,
                          &censor, &viol, &width, &bins)) return NULL;
    if (!int64_buffer(ticks, &t, 1, 0) || !int64_buffer(weights, &w, 1, 0)) goto done;
    Py_ssize_t n = t.shape[0], reach = w.shape[0] - 1;
    if (owned < 0 || owned > n || n > INT32_MAX || censor < 0 || viol < censor ||
        reach < viol || width <= 0 || bins < 1 || bins > 200000) {
        PyErr_SetString(PyExc_ValueError, "Invalid jitter pair geometry.");
        goto done;
    }
    const int64_t *x = t.buf, *table = w.buf;
    Py_ssize_t bytes = bins * 2 * sizeof(int64_t);
    result = PyBytes_FromStringAndSize(NULL, bytes);
    if (!result) goto done;
    int64_t *obs = (int64_t *)PyBytes_AS_STRING(result), *exp = obs + bins;
    memset(obs, 0, bytes);
    int error = 0;
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t i = 0; i < n; ++i) {
        if (x[i] < 0 || (i && x[i] < x[i-1])) { error = 1; break; }
    }
    if (!error && owned)
        error = jitter_sweep(x, n, owned, table, reach, censor, viol, width, x[0] / width,
                             bins, obs, exp);
    Py_END_ALLOW_THREADS
    if (error) {
        Py_CLEAR(result);
        if (error == 1) PyErr_SetString(PyExc_ValueError, "Invalid jitter spike ticks.");
        else PyErr_SetString(PyExc_OverflowError, "Invalid jitter weight sum.");
    }
done:
    if (w.obj) PyBuffer_Release(&w);
    if (t.obj) PyBuffer_Release(&t);
    return result;
}

/* Group a bounded chronological batch by unit in linear time. Each unit's
   segment is chronological and owns a prefix of earlier spikes. */
static PyObject *jitter_groups(PyObject *self, PyObject *args) {
    PyObject *ticks, *units, *weights, *result = NULL;
    Py_buffer t = {0}, u = {0}, w = {0};
    Py_ssize_t owned, bins, groups;
    long long censor, viol, width;
    Py_ssize_t *offset = NULL, *counts = NULL;
    int64_t *sorted = NULL;
    if (!PyArg_ParseTuple(args, "OOnOLLLnn", &ticks, &units, &owned, &weights,
                          &censor, &viol, &width, &bins, &groups)) return NULL;
    if (!int64_buffer(ticks, &t, 1, 0) || !int64_buffer(units, &u, 1, 0) ||
        !int64_buffer(weights, &w, 1, 0)) goto done;
    Py_ssize_t n = t.shape[0], reach = w.shape[0] - 1;
    if (owned <= 0 || owned > n || n > INT32_MAX || u.shape[0] != n ||
        censor < 0 || viol < censor || reach < viol || width <= 0 ||
        bins < 1 || groups < 1 || groups > 1048576 / bins) {
        PyErr_SetString(PyExc_ValueError, "Invalid grouped jitter geometry.");
        goto done;
    }
    const int64_t *x = t.buf, *labels = u.buf;
    Py_ssize_t bytes = bins * groups * 2 * sizeof(int64_t);
    result = PyBytes_FromStringAndSize(NULL, bytes);
    if (!result) goto done;
    offset = PyMem_Calloc(2 * (groups + 1), sizeof(*offset));
    counts = PyMem_Calloc(groups, sizeof(*counts));
    sorted = PyMem_Malloc(t.len);
    if (!offset || !counts || !sorted) {
        Py_CLEAR(result);
        PyErr_NoMemory();
        goto done;
    }
    int64_t *obs = (int64_t *)PyBytes_AS_STRING(result), *exp = obs + bins * groups;
    memset(obs, 0, bytes);
    int error = 0;
    int64_t base = x[0] / width;
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t i = 0; i < n; ++i) {
        int64_t id = labels[i];
        if (id < 0 || id >= groups || x[i] < 0 || (i && x[i] < x[i-1])) {
            error = 1; break;
        }
        ++offset[id];
        if (i < owned) ++counts[id];
    }
    for (Py_ssize_t k = 1; k <= groups; ++k) offset[k] += offset[k-1];
    Py_ssize_t *limits = offset + groups + 1;
    memcpy(limits, offset, groups * sizeof(*limits));
    /* Fill backwards so offsets become start indices. Guard against mutation
       of the input buffer between the two passes. */
    for (Py_ssize_t i = n; !error && i > 0; --i) {
        int64_t id = labels[i-1];
        if (id < 0 || id >= groups || offset[id] <= (id ? limits[id-1] : 0)) {
            error = 1; break;
        }
        sorted[--offset[id]] = x[i-1];
    }
    for (Py_ssize_t k = 0; !error && k < groups; ++k) {
        Py_ssize_t size = offset[k+1] - offset[k];
        if (size < counts[k]) { error = 1; break; }
        error = jitter_sweep(sorted + offset[k], size, counts[k], w.buf, reach,
                             censor, viol, width, base, bins, obs + k*bins, exp + k*bins);
    }
    Py_END_ALLOW_THREADS
    if (error) {
        Py_CLEAR(result);
        if (error == 1) PyErr_SetString(PyExc_ValueError, "Invalid grouped jitter rows.");
        else PyErr_SetString(PyExc_OverflowError, "Invalid jitter weight sum.");
    }
done:
    PyMem_Free(sorted);
    PyMem_Free(counts);
    PyMem_Free(offset);
    if (w.obj) PyBuffer_Release(&w);
    if (u.obj) PyBuffer_Release(&u);
    if (t.obj) PyBuffer_Release(&t);
    return result;
}

static PyMethodDef methods[] = {
    {"_jitter_groups", jitter_groups, METH_VARARGS, "Private grouped jitter sweep."},
    {"_jitter_pairs", jitter_pairs, METH_VARARGS, "Private weighted within-unit jitter sweep."},
    {"sweep", sweep, METH_VARARGS, "Accumulate one bounded batch; errors may leave partial counts."},
    {"_prepare", prepare, METH_VARARGS, "Private prepared-worker graph and output binding."},
    {"_prepare_near", prepare_near, METH_VARARGS, "Private raw/dedup/near product binding."},
    {"_prepare_raw_near", prepare_raw_near, METH_VARARGS, "Private raw/near demand product binding."},
    {"_prepared_sweep", prepared_sweep, METH_VARARGS, "Private fused raw/dedup worker sweep."},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_correlograms", NULL, -1, methods};
PyMODINIT_FUNC PyInit__correlograms(void) { return PyModule_Create(&module); }
