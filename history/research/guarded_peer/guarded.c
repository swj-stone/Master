/* V10 inherits the V4/V6 scan and the V9 leader probe. All updates after
   the pooled projection run on a bounded set of columns. */
#include "../consensus_peer/consensus.c"

enum { STEPS=NATIVE+1, SCREENED, WIDTH=32, LIMIT=8, MAX_POOL=WIDTH+2*LIMIT };
enum { INCOMING, STRONG, WEAK, USED };

static void sample_column(const Matrix *x, const int64_t *rows, int m, int p, int j,
                          const double *work, const double *origin, double *a) {
    double shift=x->indptr ? origin[j] : dense_at(x,rows[0],j);
    double mean=work[j]/m, scale=work[p+j];
    for (int i=0; i<m; ++i) a[i]=(read_at(x,rows[i],j)-shift-mean)*scale;
}

static double inner(const double *a, const double *b, int n) {
    double v=0.;
    for (int i=0; i<n; ++i) v+=a[i]*b[i];
    return v;
}

/* Only the protected half of the detected group enters the projection.
   Thus every candidate for deletion is scored outside its own basis. */
static void pool_direction(const Matrix *x, const int64_t *rows, int m, int p,
                           const double *work, const double *origin, const int64_t *ids,
                           int fixed, double *w) {
    double first[384], col[384];
    sample_column(x,rows,m,p,(int)ids[0],work,origin,first);
    memcpy(w,first,(size_t)m*sizeof(double));
    for (int a=1; a<fixed; ++a) {
        sample_column(x,rows,m,p,(int)ids[a],work,origin,col);
        double sign=inner(first,col,m)<0. ? -1. : 1.;
        for (int i=0; i<m; ++i) w[i]+=sign*col[i];
    }
    double sum=0.;
    for (int i=0; i<m; ++i) sum+=w[i];
    for (int i=0; i<m; ++i) w[i]-=sum/m;
    double scale=sqrt(m/inner(w,w,m));
    for (int i=0; i<m; ++i) w[i]*=scale;
}

/* Keep the highest keys. Negate both fields for the weakest incumbents. */
static void offer(Option *list, int *size, int cap, double key, int j, int weak) {
    Option item={weak ? -key : key, weak ? -j : j};
    int pos=*size;
    if (pos==cap && descending(&item,&list[pos-1])>=0) return;
    while (pos && descending(&item,&list[pos-1])<0) {
        if (pos<cap) list[pos]=list[pos-1];
        --pos;
    }
    list[pos]=item;
    if (*size<cap) ++*size;
}

typedef struct {
    int j, type;
    double diag, gain, initial, prev[LIMIT];
} Candidate;

static double conditioned(const double *rhs, int c, int p, int j, const double *coef,
                          double dot, double diag, double floor, double *out) {
    double g=0.;
    for (int l=0; l<c; ++l) {
        double v=rhs[(size_t)l*p+j]-dot*coef[l];
        if (out) out[l]=v;
        g+=v*v;
    }
    g/=diag;
    return g<=floor ? 0. : g;
}

/* A direction from S is unpenalized. Every subsequently protected or
   incoming pivot is regularized by sqrt(m), as in the single-peer votes. */
static int guarded_sequence(const Matrix *x, const int64_t *rows, int m, int p,
                       const double *work, const double *origin, const double *rhs,
                       const double *target, int classes, const double *sums,
                       const int64_t *ids, int n, double rho, double penalty, double energy,
                       int64_t *cols, int k, int *stats, double *dot) {
    int fixed=(n+1)/2, c=classes ? classes : 1;
    double w[384], coef[384]={0.}, sw=0., loss=0.;
    pool_direction(x,rows,m,p,work,origin,ids,fixed,w);
    for (int i=0; i<m; ++i) {
        sw+=w[i];
        if (classes) coef[(int)target[i]]+=w[i];
        else coef[0]+=w[i]*target[i];
    }
    for (int l=0; l<c; ++l) {
        double mean=sums[l]/m;
        coef[l]=(coef[l]-mean*sw)/m;
        for (int i=0; i<m; ++i) {
            double y=classes ? (target[i]==l) : target[i];
            double r=y-mean-w[i]*coef[l];
            loss+=r*r;
        }
    }
    const double lambda=sqrt((double)m), D=m+lambda;
    const double floor=64.*DBL_EPSILON*fmax(1.,energy);
    const double noise=m*loss/((m-1)*D);
    const double fee=(1.+penalty*log1p((double)(p-k)))*noise;
    if (!isfinite(fee)) return -2;
    projection(x,rows,m,p,work,origin,w,dot);
    Option options[3][WIDTH];
    int count[3]={0}, pos=0;
    for (int j=0; j<p; ++j) {
        int inside=pos<k && cols[pos]==j;
        if (inside) ++pos;
        int covered=fabs(dot[j])>=rho*m;
        if (!inside && covered) continue;
        if (inside) {
            int keep=0;
            for (int a=0; a<fixed; ++a) keep|=ids[a]==j;
            if (keep) continue;
        }
        double d=fmax(lambda,D-dot[j]*dot[j]/m);
        double g=conditioned(rhs,c,p,j,coef,dot[j],d,floor,NULL);
        if (!isfinite(g)) return -2;
        int type=inside ? (g>noise ? STRONG : WEAK) : INCOMING;
        if (type==WEAK && !covered) continue;
        offer(options[type],&count[type],type==INCOMING ? WIDTH : LIMIT,g,j,type==WEAK);
    }
    int cap=count[WEAK]<k/2 ? count[WEAK] : k/2;
    if (cap>count[INCOMING]) cap=count[INCOMING];
    stats[CAP]=cap;
    stats[SCREENED]=count[INCOMING];
    if (!cap || options[INCOMING][0].gain<=fee-options[WEAK][0].gain) return 0;

    Candidate pool[MAX_POOL];
    int size=count[INCOMING]+count[STRONG]+count[WEAK], a=0;
    /* Allocate only after the first feasible gain has cleared the fee. */
    double *data=malloc((size_t)size*(m+c)*sizeof(double));
    if (!data) return -1;
    double *b=data+size*m;
    for (int type=0; type<3; ++type) {
        for (int t=0; t<count[type]; ++t,++a) {
            int j=type==WEAK ? -options[type][t].j : options[type][t].j;
            double d=fmax(lambda,D-dot[j]*dot[j]/m);
            double g=conditioned(rhs,c,p,j,coef,dot[j],d,floor,b+a*c);
            pool[a]=(Candidate){.j=j,.type=type,.diag=d,.gain=g,.initial=g};
            sample_column(x,rows,m,p,j,work,origin,data+a*m);
        }
    }
    int status=0;
    for (int step=0; step<LIMIT; ++step) {
        int pick[3]={-1,-1,-1};
        double cost=DBL_MAX;
        for (int i=0; i<size; ++i) {
            Candidate *z=&pool[i];
            int type=z->type;
            if (type==USED) continue;
            int prev=pick[type];
            if (type==WEAK) {
                double u=fmax(z->initial,z->gain);
                if (u<=noise && (u<cost || (u==cost && (prev<0 || z->j>pool[prev].j)))) {
                    pick[type]=i;
                    cost=u;
                }
            } else if (prev<0 || z->gain>pool[prev].gain ||
                       (z->gain==pool[prev].gain && z->j<pool[prev].j)) pick[type]=i;
        }
        int next=pick[INCOMING], keep=pick[STRONG], drop=pick[WEAK];
        if (next<0 || drop<0 || pool[next].gain<=cost+fee) break;
        if (keep>=0 && pool[keep].gain>=pool[next].gain) next=keep;
        else {
            int t=0;
            while (t<k && cols[t]!=pool[drop].j) ++t;
            if (t==k) { status=-2; break; }
            cols[t]=pool[next].j;
            while (t>0 && cols[t]<cols[t-1]) { cols[t]=cols[t-1]; cols[--t]=pool[next].j; }
            while (t+1<k && cols[t]>cols[t+1]) { cols[t]=cols[t+1]; cols[++t]=pool[next].j; }
            pool[drop].type=USED;
            ++stats[CHANGES];
        }
        Candidate *pivot=&pool[next];
        pivot->type=USED;
        ++stats[STEPS];
        if (stats[CHANGES]==cap || step+1==LIMIT) break;
        double inv=1./sqrt(pivot->diag);
        for (int i=0; i<size; ++i) {
            Candidate *z=&pool[i];
            if (z->type==USED) continue;
            double raw=inner(data+i*m,data+next*m,m);
            if (z->type==INCOMING && fabs(raw)>=.95*m) { z->type=USED; continue; }
            double h=raw-dot[z->j]*dot[pivot->j]/m-inner(z->prev,pivot->prev,step);
            z->prev[step]=h*inv;
            z->diag=fmax(lambda,z->diag-z->prev[step]*z->prev[step]);
            double norm=0.;
            for (int l=0; l<c; ++l) {
                b[i*c+l]-=z->prev[step]*inv*b[next*c+l];
                norm+=b[i*c+l]*b[i*c+l];
            }
            z->gain=norm/z->diag;
            if (!isfinite(z->gain)) { free(data); return -2; }
            if (z->gain<=floor) z->gain=0.;
        }
    }
    free(data);
    return status;
}

EXPORT int guarded(const Matrix *x, const int64_t *rows, int m, int p,
                    const double *target, int classes, const double *sums,
                    const int64_t *peers, double energy, double rho, double penalty,
                    double *scores, int64_t *cols, int *stats, int64_t *ids) {
    if (m<1 || m>384 || classes<0 || classes>m || p<=32) return -2;
    int c=classes ? classes : 1, status=-1;
    double *work=calloc((size_t)p*(4+c+H),sizeof(double));
    if (!work) return -1;
    if (scan(x,rows,m,p,target,classes,peers,work,cols)) goto done;
    double *scale=work+p, *rhs=scale+p, *origin=rhs+(c+H)*(size_t)p, *scratch=origin+p;
    const double diag=m+sqrt((double)m), b=m>1 ? m*energy/((m-1)*diag) : 0.;
    const double noise=32.*m*DBL_EPSILON, floor=noise*noise*fmax(1.,energy);
    status=-2;
    for (int j=0; j<p; ++j) {
        double mean=work[j]/m, ss=scale[j]-work[j]*mean;
        if (!isfinite(ss)) goto done;
        scale[j]=ss>0. ? sqrt(m/ss) : 0.;
        double norm=0.;
        for (int t=0; t<c; ++t) {
            double *a=rhs+t*(size_t)p;
            a[j]=(a[j]-sums[t]*mean)*scale[j];
            norm+=a[j]*a[j];
        }
        if (!isfinite(norm)) goto done;
        double g=norm/diag;
        scores[j]=g>floor && energy>0. ? g : 0.;
    }
    /* Complete the votes rather than pruning outsiders. A column below
       the initial cutoff may still be useful after projection. */
    for (int j=0; j<p; ++j) if (scores[j]>0.) {
        double d=peer_mean(work,peers,j,scores[j],p,m,c);
        if (!isfinite(d)) goto done;
        scores[j]=fmin(scores[j],d);
    }
    int ignored, k=choose_width(scores,p,floor,b,0,&ignored);
    if (k<1) goto done;
    stats[NATIVE]=support(scores,scratch,p,k,cols);
    if (stats[NATIVE] && k>=3 && k<p && m>1 && energy>0.) {
        double w[384]={0.};
        stats[PROBED]=1;
        int n=leaders(x,rows,m,p,work,origin,scores,cols,k,rho,ids,w);
        if (n<0) goto done;
        if (n) {
            stats[ADAPTIVE]=1;
            stats[ANCHOR_COUNT]=n;
            int rc=guarded_sequence(x,rows,m,p,work,origin,rhs,target,classes,sums,
                               ids,n,rho,penalty,energy,cols,k,stats,scratch);
            if (rc) {status=rc; goto done;}
        } else {
            int prior[3]={0};
            int rc=refine(work,peers,p,m,c,k,energy,0,scores,scratch,cols,prior);
            if (rc) {status=rc; goto done;}
            if (prior[ACTIVATED]) {
                stats[CAP]=prior[BUDGET];
                stats[CHANGES]=prior[EXCHANGED];
                /* Only originally selected, nonconstant peer columns are
                   protected. Recover these from their protected rank. */
                for (int i=0; i<H; ++i) {
                    int j=(int)peers[i];
                    if (scale[j] && scores[j]==DBL_MAX) ids[stats[ANCHOR_COUNT]++]=j;
                }
            }
        }
    }
    status=k;
done:
    free(work);
    return status;
}
