/* Independent empty-coalition ridge gains. No feature-pair products are formed. */
#include <float.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

/* Defined in the paper's all_peers.c and shared by both selectors. */
void sample_rows(int64_t n, int m, uint64_t seed, int64_t *rows);

static inline double value_at(const char *ptr, int size) {
    if (size == 4) {
        float value;
        memcpy(&value, ptr, sizeof(value));
        return value;
    }
    double value;
    memcpy(&value, ptr, sizeof(value));
    return value;
}

static inline int64_t index_at(const void *data, int size, int64_t index) {
    return size == 4 ? ((const int32_t *)data)[index] : ((const int64_t *)data)[index];
}

/* For p<=32 the original implementation sums classes in their order of first
   appearance, centers the response in the kernel and computes K serially. */
EXPORT int narrow_marginal(const char *x, ptrdiff_t row_step, ptrdiff_t col_step,
                           int item_size, const char *y, ptrdiff_t y_step, int64_t n,
                           int p, int classification, uint64_t seed, int fixed_width,
                           double *scores, int64_t *cols) {
    enum { MAX_ROWS = 768, MAX_P = 32 };
    if (p <= 0 || p > MAX_P || n < 1 || fixed_width > p || fixed_width < 0) return -1;
    int m = n < MAX_ROWS ? (int)n : MAX_ROWS;
    int64_t rows[MAX_ROWS];
    sample_rows(n, m, seed, rows);
    double target[MAX_ROWS], labels[MAX_ROWS], amplitude = 0.;
    int class_id[MAX_ROWS], counts[MAX_ROWS] = {0}, classes = 0;
    for (int i = 0; i < m; ++i) {
        target[i] = value_at(y + rows[i] * y_step, 8);
        if (!isfinite(target[i])) return -1;
        if (classification) {
            int c = 0;
            while (c < classes && labels[c] != target[i]) ++c;
            if (c == classes) labels[classes++] = target[i];
            class_id[i] = c;
            ++counts[c];
        } else {
            amplitude = fmax(amplitude, fabs(target[i]));
        }
    }
    if (!classification) classes = 1;
    double rhs[MAX_ROWS][MAX_P], origin[MAX_P], sums[MAX_P] = {0}, sq[MAX_P] = {0};
    memset(rhs, 0, classes * sizeof(rhs[0]));
    const char *first = x + rows[0] * row_step;
    for (int j = 0; j < p; ++j) origin[j] = value_at(first + j * col_step, item_size);
    double target_sum = 0., target_sq = 0.;
    for (int i = 0; i < m; ++i) {
        const char *row = x + rows[i] * row_step;
        double weight = 1.;
        if (!classification) {
            weight = amplitude ? target[i] / amplitude - target[0] / amplitude : 0.;
            target_sum += weight;
            target_sq += weight * weight;
        }
        double *products = rhs[classification ? class_id[i] : 0];
        for (int j = 0; j < p; ++j) {
            const double delta = value_at(row + j * col_step, item_size) - origin[j];
            sums[j] += delta;
            sq[j] += delta * delta;
            products[j] += delta * weight;
        }
    }
    double target_ss = fmax(0., target_sq - target_sum * target_sum / m);
    double target_scale = !classification && target_ss > 0. ? sqrt(m / target_ss) : 1.;
    const double penalty = sqrt((double)m);
    int order[MAX_P];
    for (int j = 0; j < p; ++j) {
        double ss = sq[j] - sums[j] * sums[j] / m;
        if (!isfinite(ss)) return -1;
        double scale = ss > 0. ? sqrt(m / ss) : 0.;
        double norm = 0.;
        for (int c = 0; c < classes; ++c) {
            double center = classification ? counts[c] : target_sum;
            double b = ((rhs[c][j] - center * sums[j] / m) * scale) * target_scale;
            norm += b * b;
        }
        scores[j] = norm / ((scale > 0. ? m : 0.) + penalty);
        if (!isfinite(scores[j])) return -1;
        int k = j;
        while (k && scores[order[k-1]] < scores[j]) {
            order[k] = order[k-1];
            --k;
        }
        order[k] = j;
    }
    int width = fixed_width;
    if (!width) {
        width = p;
        if (scores[order[0]] > 0.) {
            double total = 0., squares = 0.;
            for (int j = 0; j < p; ++j) {
                double w = scores[j] / scores[order[0]];
                total += w;
                squares += w * w;
            }
            width = (int)ceil(total * total / squares);
            if (width > p) width = p;
        }
    }
    int selected[MAX_P] = {0}, count = 0;
    for (int i = 0; i < width; ++i) selected[order[i]] = 1;
    for (int j = 0; j < p; ++j) if (selected[j]) cols[count++] = j;
    return width;
}

/* Wide inputs use the same response encoding and accumulation order as the
   panel kernel. Work holds column sums, squared sums and response products. */
EXPORT void dense_marginal(const char *x, ptrdiff_t row_step, ptrdiff_t col_step,
                           int item_size, const int64_t *rows, int m, int p,
                           const double *target, int classes, double *work,
                           double *origin) {
    const char *first = x + rows[0] * row_step;
    for (int j = 0; j < p; ++j) origin[j] = value_at(first + j * col_step, item_size);
    for (int i = 0; i < m; ++i) {
        const char *row = x + rows[i] * row_step;
        double *rhs = work + (2 + (classes ? (int)target[i] : 0)) * (size_t)p;
        double weight = classes ? 1. : target[i];
        for (int j = 0; j < p; ++j) {
            double v = value_at(row + j * col_step, item_size) - origin[j];
            work[j] += v;
            work[p+j] += v * v;
            rhs[j] += v * weight;
        }
    }
}

EXPORT void sparse_marginal(const char *data, int item_size, const void *indices,
                            int index_size, const void *indptr, int indptr_size,
                            const int64_t *rows, int m, int p, const double *target,
                            int classes, double *work) {
    for (int i = 0; i < m; ++i) {
        int64_t start = index_at(indptr, indptr_size, rows[i]);
        int64_t stop = index_at(indptr, indptr_size, rows[i] + 1);
        double *rhs = work + (2 + (classes ? (int)target[i] : 0)) * (size_t)p;
        double weight = classes ? 1. : target[i];
        for (int64_t k = start; k < stop; ++k) {
            int64_t j = index_at(indices, index_size, k);
            double v = value_at(data + k * item_size, item_size);
            work[j] += v;
            work[p+j] += v * v;
            rhs[j] += v * weight;
        }
    }
}

EXPORT int wide_scores(const double *work, int p, int m, const double *ysum,
                       int c, int sparse_input, double *scores) {
    const double diagonal = m + sqrt((double)m);
    for (int j = 0; j < p; ++j) {
        double sum = work[j], sq = work[p+j], ss = sq - sum * (sum / m);
        if (!isfinite(ss)) return -1;
        if (sparse_input && sq > 0. && ss <= 64. * DBL_EPSILON * sq) return 1;
        double scale = ss > 0. ? sqrt(m / ss) : 0.;
        double norm = 0.;
        for (int t = 0; t < c; ++t) {
            double b = (work[(2+t)*(size_t)p+j] - ysum[t] * (sum / m)) * scale;
            norm += b * b;
        }
        scores[j] = norm / diagonal;
        if (!isfinite(scores[j])) return -1;
    }
    return 0;
}
