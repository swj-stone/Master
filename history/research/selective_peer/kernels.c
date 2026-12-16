/* V2 uses the independent marginal accumulator. Only unresolved columns need
   conditional gains. Compile with all_peers.c for the shared row sampler. */
#include "../peer_validation/marginal.c"
#include <stdlib.h>

typedef struct {
    const char *data;
    ptrdiff_t row_step, col_step;
    const void *indices, *indptr;
    int item_size, index_size, ptr_size;
} Matrix;

static inline double dense_at(const Matrix *x, int64_t i, int j) {
    return value_at(x->data + i*x->row_step + j*x->col_step, x->item_size);
}

static inline int64_t start(const Matrix *x, int64_t i) {
    return index_at(x->indptr, x->ptr_size, i);
}

static inline int column(const Matrix *x, int64_t pos) {
    return (int)index_at(x->indices, x->index_size, pos);
}

static inline double entry(const Matrix *x, int64_t pos) {
    return value_at(x->data + pos*x->item_size, x->item_size);
}

/* If a sampled column has even one implicit zero, Cauchy-Schwarz gives
   centered_ss / raw_ss >= 1/m. At m <= 384 every flagged column below is
   present in every row. Shift only those columns, keeping the matrix sparse. */
static void repair_offsets(const Matrix *x, const int64_t *rows, int m, int p,
                           const double *target, int classes, double *work, double *origin) {
    int repair = 0;
    int c = classes ? classes : 1;
    for (int64_t pos=start(x, rows[0]); pos<start(x, rows[0]+1); ++pos) {
        int j = column(x, pos);
        double sq = work[p+j];
        if (sq > 0. && sq - work[j]*(work[j]/m) <= 1.e-4*sq) {
            origin[j] = entry(x, pos);
            if (origin[j] == 0.) continue;
            for (int t=0; t<c+2; ++t) work[t*(size_t)p+j] = 0.;
            repair = 1;
        }
    }
    if (!repair) return;
    for (int i=0; i<m; ++i) {
        double *rhs = work + (2 + (classes ? (int)target[i] : 0))*(size_t)p;
        double weight = classes ? 1. : target[i];
        for (int64_t pos=start(x, rows[i]); pos<start(x, rows[i]+1); ++pos) {
            int j = column(x, pos);
            if (origin[j] == 0.) continue;
            double delta = entry(x, pos) - origin[j];
            work[j] += delta;
            work[p+j] += delta*delta;
            rhs[j] += delta*weight;
        }
    }
}

/* The same rounding policy applies to both marginal controls and both peer paths.
   All-zero training signal retains the full input. Fixed K is a supplied budget. */
EXPORT int choose_width(double *gain, int p, double floor, double reference,
                        int fixed, int *positive) {
    int count = 0;
    double high = 0.;
    for (int j=0; j<p; ++j) {
        if (!isfinite(gain[j])) return -1;
        if (gain[j] <= floor) gain[j] = 0.;
        if (gain[j] > high) high = gain[j];
        count += gain[j] > 0.;
    }
    *positive = count;
    if (fixed) return fixed;
    if (!count) return p;
    long double total = 0., squares = 0.;
    for (int j=0; j<p; ++j) {
        double w = gain[j] / high;
        if (reference > 0.) w *= gain[j] / (gain[j] + reference);
        total += w;
        squares += (long double)w*w;
    }
    long double effective = total*total/squares;
    long double nearest = roundl(effective);
    if (fabsl(effective-nearest) <= 64.*DBL_EPSILON*effective) effective = nearest;
    int k = (int)ceill(effective);
    return k > count ? count : k;
}

/* work is zero-initialized and laid out as sums, scales, response products, origin. */
EXPORT int moments(const Matrix *x, const int64_t *rows, int m, int p, const double *target,
                   int classes, const double *ysum, double *work, double *gain) {
    int c = classes ? classes : 1;
    double *origin = work + (2+c)*(size_t)p;
    if (x->indptr) {
        sparse_marginal(x->data, x->item_size, x->indices, x->index_size, x->indptr,
                        x->ptr_size, rows, m, p, target, classes, work);
        repair_offsets(x, rows, m, p, target, classes, work, origin);
    } else {
        dense_marginal(x->data, x->row_step, x->col_step, x->item_size, rows, m, p,
                       target, classes, work, origin);
    }
    double diagonal = m + sqrt((double)m);
    for (int j=0; j<p; ++j) {
        double mean = work[j]/m;
        double ss = work[p+j] - work[j]*mean;
        if (!isfinite(ss)) return -1;
        double scale = ss > 0. ? sqrt(m/ss) : 0.;
        work[p+j] = scale;
        double norm = 0.;
        for (int t=0; t<c; ++t) {
            double *rhs = work + (2+t)*(size_t)p;
            rhs[j] = (rhs[j] - ysum[t]*mean)*scale;
            norm += rhs[j]*rhs[j];
        }
        gain[j] = norm/diagonal;
    }
    return 0;
}

/* Let f(x) = mean (x-g_peer)_+. It lower-bounds the score even for a
   panel member: keeping its zero self term can only decrease the bound.
   With sorted peer gains and prefix sums P_r, h*f(x)=max_r(r*x-P_r).
   Invert that envelope once instead of computing p separate bounds. */
EXPORT int screen(const double *gain, int p, const int64_t *peers, int h,
                  double kth, double next, double guard, int64_t *ids) {
    double sorted[8];
    if (h < 1 || h > 8) return -1;
    double lower = 0.;
    for (int a=0; a<h; ++a) {
        double g = gain[peers[a]];
        if (kth > g) lower += kth-g;
        int b = a;
        while (b > 0 && sorted[b-1] > g) {
            sorted[b] = sorted[b-1];
            --b;
        }
        sorted[b] = g;
    }
    lower = lower/h - guard;
    double upper = INFINITY, prefix = 0.;
    for (int r=1; r<=h; ++r) {
        prefix += sorted[r-1];
        upper = fmin(upper, (h*(next+guard)+prefix)/r);
    }
    int n = 0;
    for (int j=0; j<p; ++j) {
        if (gain[j] >= lower && gain[j] <= upper) ids[n++] = j;
    }
    return n;
}

/* Compact the candidates in input order. The sparse path skips rows with
   zero loadings and writes products only for stored candidate entries. */
static int products(const Matrix *x, const int64_t *rows, int m, int p,
                    const int64_t *peers, int h, const int64_t *ids, int n,
                    const double *origin, double *cross) {
    int *slot = NULL;
    double *values = malloc((size_t)(n+h)*sizeof(double));
    int *active = malloc((size_t)n*sizeof(int));
    if (x->indptr) slot = calloc(2*(size_t)p, sizeof(int));
    if (!values || !active || (x->indptr && !slot)) {
        free(values); free(active); free(slot);
        return -1;
    }
    double *load = values+n;
    if (slot) {
        for (int t=0; t<n; ++t) slot[ids[t]] = t+1;
        /* A sampled peer can also be a candidate. Keep both mappings. */
        for (int a=0; a<h; ++a) slot[p+peers[a]] = a+1;
    }
    for (int i=0; i<m; ++i) {
        int64_t row = rows[i];
        if (slot) {
            int64_t end = start(x, row+1);
            int count = 0;
            memset(load, 0, h*sizeof(double));
            for (int64_t pos=start(x, row); pos<end; ++pos) {
                int j = column(x, pos);
                int at = slot[j];
                if (slot[p+j]) load[slot[p+j]-1] = entry(x, pos)-origin[j];
                if (at > 0) {
                    active[count] = at-1;
                    values[count++] = entry(x, pos)-origin[j];
                }
            }
            for (int a=0; a<h; ++a) {
                if (load[a] == 0.) continue;
                double *dest = cross + (size_t)a*n;
                for (int t=0; t<count; ++t) dest[active[t]] += load[a]*values[t];
            }
        } else {
            for (int t=0; t<n; ++t) {
                int j = (int)ids[t];
                values[t] = dense_at(x,row,j)-origin[j];
            }
            for (int a=0; a<h; ++a) {
                int j = (int)peers[a];
                double v = dense_at(x,row,j)-origin[j];
                if (v == 0.) continue;
                double *dest = cross + (size_t)a*n;
                for (int t=0; t<n; ++t) dest[t] += v*values[t];
            }
        }
    }
    free(values);
    free(active);
    free(slot);
    return 0;
}

EXPORT int conditional(const Matrix *x, const int64_t *rows, int m, int p, int c,
                       const double *work, const int64_t *peers, int h,
                       const int64_t *ids, int n, double *scores) {
    const double *scale = work+p, *rhs = work+2*(size_t)p;
    const double *origin = rhs + c*(size_t)p;
    double *cross = calloc((size_t)n*h, sizeof(double));
    if (!cross) return -1;
    if (products(x, rows, m, p, peers, h, ids, n, origin, cross)) {
        free(cross);
        return -1;
    }
    const double penalty = sqrt((double)m), diagonal = m+penalty;
    for (int t=0; t<n; ++t) {
        int j = (int)ids[t], count = 0;
        double total = 0.;
        for (int a=0; a<h; ++a) {
            int k = (int)peers[a];
            if (j == k) continue;
            ++count;
            if (scale[k] == 0.) { total += scores[j]; continue; }
            double raw = cross[(size_t)a*n+t];
            double dot = (raw-work[j]*(work[k]/m))*scale[j]*scale[k];
            double proj = dot/diagonal, norm = 0.;
            for (int q=0; q<c; ++q) {
                const double *b = rhs+q*(size_t)p;
                double residual = b[j]-proj*b[k];
                norm += residual*residual;
            }
            total += norm/fmax(penalty, diagonal-dot*proj);
        }
        if (!isfinite(total)) { free(cross); return -2; }
        scores[j] = fmin(scores[j], total/count);
    }
    free(cross);
    return 0;
}
