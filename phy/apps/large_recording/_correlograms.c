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

static PyMethodDef methods[] = {
    {"sweep", sweep, METH_VARARGS, "Accumulate one bounded batch; errors may leave partial counts."},
    {NULL, NULL, 0, NULL}
};
static struct PyModuleDef module = {PyModuleDef_HEAD_INIT, "_correlograms", NULL, -1, methods};
PyMODINIT_FUNC PyInit__correlograms(void) { return PyModule_Create(&module); }
