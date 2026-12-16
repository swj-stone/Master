/* V14 shares V8's score/width/initial support, and reuses the projection
   and exchange proposal in V13.  Keep these routines in one translation
   unit to avoid repeating the sampled moment scan. */
#include "../press_peer/press.c"

enum { SEARCHED=4, OFFERS=5 };
EXPORT int propose_joint(const Matrix *x, const int64_t *rows, int m, int p,
                    const double *target, int classes, const double *sums,
                    const int64_t *peers, double energy,
                    double *scores, int64_t *cols, int *stats, int64_t *context) {
    if (m!=384 || classes<0 || classes>m || p<=32) return -2;
    int c=classes ? classes : 1, status=-1;
    double *work=calloc((size_t)p*(4+c+H),sizeof(double));
    if (!work) return -1;
    if (scan(x,rows,m,p,target,classes,peers,work,cols)) goto done;
    double *scale=work+p, *rhs=scale+p, *origin=rhs+(c+H)*(size_t)p, *scratch=origin+p;
    const double diag=m+sqrt((double)m), b=m*energy/((m-1)*diag);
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
    for (int j=0; j<p; ++j) if (scores[j]>0.) {
        double d=peer_mean(work,peers,j,scores[j],p,m,c);
        if (!isfinite(d)) goto done;
        scores[j]=fmin(scores[j],d);
    }
    int ignored, k=choose_width(scores,p,floor,b,0,&ignored);
    if (k<1) goto done;
    stats[3]=support(scores,scratch,p,k,cols);
    if (stats[3] && k>=3 && k<p && energy>0.) {
        memcpy(cols+p,cols,(size_t)k*sizeof(*cols));
        int rc=refine(work,peers,p,m,c,k,energy,0,scores,scratch,cols+p,stats);
        if (rc) {status=rc; goto done;}
        /* An active V8 refinement overwrites scores. Leave its entire
           decision, including a zero-change refinement, to V8. */
        if (!stats[ACTIVATED] && k>H) {
            int nc=common(cols,NULL,k,scores,context);
            /* Heuristic gate for the cost of an extra full-width projection.
               The exact subset bound below applies AFTER this gate. */
            if (nc && scores[context[0]]>2.*log1p(p-k)*b) {
                stats[SEARCHED]=1;
                context[H]=nc;
                int q=expand(x,rows,m,p,work,origin,rhs,c,energy,scratch,scores,cols,k,
                             context,nc,k/2<H ? k/2 : H,cols+p,cols+2*(size_t)p);
                if (q<0) {status=q; goto done;}
                stats[OFFERS]=q;
            }
        }
    }
    status=k;
done:
    free(work);
    return status;
}

/* Maximize sum_i B_ii t_i + sum_{i<j} B_ij t_i t_j.
   Traverse higher bits first, exclude before include. The empty choice
   wins a zero tie and exact positive ties use the smallest mask. */
typedef struct {
    const double *B;
    int n, prune, best, skipped;
    double value;
} Search;

static void visit(Search *s, int h, int mask, double value) {
    if (!h) {
        if (value>s->value) {s->best=mask; s->value=value;}
        return;
    }
    const double *B=s->B;
    int n=s->n;
    /* Allocate half of every positive free interaction to each endpoint.
       Once their contributions have been credited, optimize each bit alone. */
    if (s->prune) {
        double bound=value, magnitude=fabs(value);
        for (int i=0; i<h; ++i) {
            double u=B[i*n+i];
            magnitude+=fabs(u);
            for (int j=h; j<n; ++j) if (mask&(1<<j)) {
                u+=B[i*n+j];
                magnitude+=fabs(B[i*n+j]);
            }
            for (int j=0; j<h; ++j) if (i!=j && B[i*n+j]>0.) {
                u+=.5*B[i*n+j];
                magnitude+=B[i*n+j];
            }
            if (u>0.) bound+=u;
        }
        if (bound+256.*DBL_EPSILON*(1.+magnitude)<s->value) {
            s->skipped+=(1<<h)-(mask==0);
            return;
        }
    }
    int i=h-1;
    visit(s,i,mask,value);
    double delta=B[i*n+i];
    for (int j=h; j<n; ++j) if (mask&(1<<j)) delta+=B[i*n+j];
    visit(s,i,mask|(1<<i),value+delta);
}

EXPORT int maximize(const double *B,int n,int prune,int *skipped) {
    if (n<1 || n>H) return -2;
    if (prune) {
        int positive=0;
        for (int i=0; i<n*n && !positive; ++i) positive=B[i]>0.;
        if (!positive) { *skipped=(1<<n)-1; return 0; }
    }
    Search s={B,n,prune,0,0,0.};
    visit(&s,n,0,0.);
    *skipped=s.skipped;
    return s.best;
}

/* Apply the same triangular transform in the fitting and validation
   samples, using only the first m rows to determine offsets and scales. */
static int extend(const Matrix *x,const int64_t *rows,int m,int n,int j,
                  const double *Q,int h,double *v) {
    double z[768], sum=0., a=read_at(x,rows[0],j);
    for (int i=0; i<n; ++i) {
        z[i]=read_at(x,rows[i],j)-a;
        if (i<m) sum+=z[i];
    }
    for (int i=0; i<n; ++i) z[i]-=sum/m;
    double ss=inner(z,z,m);
    if (!isfinite(ss)) return -2;
    double scale=ss>0. ? sqrt(m/ss) : 0.;
    for (int i=0; i<n; ++i) v[i]=z[i]*=scale;
    for (int t=0; t<h; ++t) {
        const double *u=Q+t*n;
        double coeff=inner(u,z,m);
        for (int i=0; i<n; ++i) v[i]-=coeff*u[i];
    }
    double denom=sqrt((double)m)+inner(z,v,m);
    if (!(denom>0.) || !isfinite(denom)) return -2;
    double f=1./sqrt(denom);
    for (int i=0; i<n; ++i) v[i]*=f;
    return 0;
}

/* For each pair evaluate the independent contribution of each column
   relative to the same fitted core. Encode all pairwise overlaps of the
   incoming predictions exactly, using two small Gram matrices. */
EXPORT int objective(const Matrix *x,const int64_t *rows,int m,int n,
                     const double *target,int classes,const int64_t *context,
                     const int64_t *old,const int64_t *in,int q,double *B) {
    int c=classes ? classes : 1, h=(int)context[H], l=n-m;
    if (q<1 || q>H || h<1 || h>H || m!=384 || l<1 || l>m || c<1 || c>n) return -2;
    double Q[H*768], V[H*768], tmp[768];
    double *buf=malloc((size_t)c*(n+H+1)*sizeof(double));
    if (!buf) return -1;
    double *Y=buf, *E=Y+m*c, *weights=E+l*c;
    int status=-2;
    double rss=0.;
    for (int a=0; a<h; ++a)
        if (extend(x,rows,m,n,(int)context[a],Q,a,Q+a*n)) goto done;
    for (int t=0; t<c; ++t) {
        double *y=Y+t*m, *e=E+t*l;
        double mean=0.;
        for (int i=0; i<m; ++i) {
            y[i]=classes ? target[i]==t : target[i]-target[0];
            mean+=y[i];
        }
        mean/=m;
        for (int i=0; i<m; ++i) y[i]-=mean;
        for (int i=0; i<l; ++i)
            e[i]=(classes ? target[m+i]==t : target[m+i]-target[0])-mean;
        for (int a=0; a<h; ++a) {
            double b=inner(Q+a*n,y,m);
            for (int i=0; i<l; ++i) e[i]-=b*Q[a*n+m+i];
        }
        rss+=inner(e,e,l);
    }
    if (!isfinite(rss)) goto done;
    double fee=log1p((double)q)*rss/l;
    for (int i=0; i<q; ++i) {
        double cost=0.;
        for (int side=0; side<2; ++side) {
            double *v=side ? V+i*n : tmp;
            if (extend(x,rows,m,n,(int)(side ? in[i] : old[i]),Q,h,v)) goto done;
            double *w=weights+(side ? i : H)*c;
            double sq=inner(v+m,v+m,l), gain=0.;
            for (int t=0; t<c; ++t) {
                w[t]=inner(v,Y+t*m,m);
                gain+=w[t]*(2.*inner(E+t*l,v+m,l)-w[t]*sq);
            }
            if (!isfinite(gain)) goto done;
            if (!side) cost=fmax(0.,gain);
            else B[i*q+i]=gain-cost-fee;
        }
        for (int j=0; j<i; ++j) {
            double cross=-2.*inner(V+i*n+m,V+j*n+m,l)*inner(weights+i*c,weights+j*c,c);
            if (!isfinite(cross)) goto done;
            B[i*q+j]=B[j*q+i]=cross;
        }
    }
    status=0;
done:
    free(buf);
    return status;
}
