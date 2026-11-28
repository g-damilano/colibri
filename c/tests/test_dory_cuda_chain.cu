/* Dory's optional chain ABI: device execution, offsets/strides, bounds and
 * alias guards. The standalone kernel test covers broader shape arithmetic. */
#include "../cuda_chain.h"
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

static int checks;
static void ck(int value, const char *name) {
    checks++;
    if (!value) { std::fprintf(stderr, "FAIL %s\n", name); std::exit(1); }
}
static void norm(float *x, int n, float eps) {
    double sum = 0;
    for (int i = 0; i < n; i++) sum += (double)(x[i] * x[i]);
    float r = 1.f / sqrtf((float)(sum / n) + eps / n), scale = 1.f / sqrtf((float)n);
    for (int i = 0; i < n; i++) { x[i] *= r; x[i] *= scale; }
}
static int equal(const std::vector<float> &a, const std::vector<float> &b) {
    return a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * sizeof(float));
}
static void attention_test(int hd, int heads, int kvh, int cap, int window, int steps) {
    const int qn=heads*hd, kn=kvh*hd;
    std::vector<float> q(qn), k(kn), v(kn), got(qn), want(qn);
    std::vector<float> got_scores((size_t)cap*heads);
    std::vector<float> kh((size_t)steps*kn), vh(kh.size());
    CcBuf *qb=cc_buf(qn*4,CC_DEV), *kb=cc_buf(kn*4,CC_DEV), *vb=cc_buf(kn*4,CC_DEV);
    CcBuf *kc=cc_buf((size_t)cap*kn*4,CC_DEV), *vc=cc_buf((size_t)cap*kn*4,CC_DEV);
    CcBuf *sc=cc_buf((size_t)cap*heads*4,CC_DEV), *ob=cc_buf(qn*4,CC_DEV);
    ck(qb && kb && vb && kc && vc && sc && ob,"attention buffers");
    double maxerr=0, squared=0, normgot=0, normwant=0, dot=0, score_maxerr=0;
    for (int pos=0;pos<steps;pos++) {
        for (int j=0;j<qn;j++) q[j]=(float)((j*7+pos*3)%31-15)/17.f;
        for (int j=0;j<kn;j++) {
            k[j]=(float)((j*11+pos*5)%29-14)/19.f;
            v[j]=(float)((j*13+pos*7)%37-18)/23.f;
            kh[(size_t)pos*kn+j]=k[j]; vh[(size_t)pos*kn+j]=v[j];
        }
        CcDoryAttention p={heads,kvh,hd,pos,cap,window,0,0,0,0,0,0,0,sqrtf((float)hd)};
        ck(cc_begin() && cc_write(qb,0,q.data(),qn*4) && cc_write(kb,0,k.data(),kn*4) &&
           cc_write(vb,0,v.data(),kn*4),"attention inputs");
        if (!pos) {
            auto bad=p; bad.cap=cap+1;
            ck(!cc_dory_attention(qb,kb,vb,kc,vc,sc,ob,&bad),"attention cache bounds");
            bad=p; bad.q_off=SIZE_MAX;
            ck(!cc_dory_attention(qb,kb,vb,kc,vc,sc,ob,&bad),"attention offset overflow");
            ck(!cc_dory_attention(qb,kb,vb,kc,kc,sc,ob,&p),"attention alias refused");
            bad=p; bad.sqrt_hd=std::numeric_limits<float>::quiet_NaN();
            ck(!cc_dory_attention(qb,kb,vb,kc,vc,sc,ob,&bad),"attention invalid scale");
        }
        ck(cc_dory_attention(qb,kb,vb,kc,vc,sc,ob,&p) && cc_submit(1) &&
           cc_read(ob,0,got.data(),qn*4) &&
           cc_read(sc,0,got_scores.data(),got_scores.size()*4),"attention execution");
        int first=window && pos+1>window ? pos+1-window : 0;
        for(int h=0;h<heads;h++) {
            std::vector<float> scores(pos+1); float mx=-std::numeric_limits<float>::infinity(); double total=0;
            for(int t=first;t<=pos;t++) {
                float sum=0;
                for(int j=0;j<hd;j++) sum+=q[h*hd+j]*kh[(size_t)t*kn+(h/(heads/kvh))*hd+j];
                scores[t]=sum/p.sqrt_hd; mx=fmaxf(mx,scores[t]);
            }
            for(int t=first;t<=pos;t++) { scores[t]=expf(scores[t]-mx); total+=scores[t]; }
            for(int t=first;t<=pos;t++)
                score_maxerr=fmax(score_maxerr,fabs((double)(scores[t]/(float)total)-
                    got_scores[(size_t)h*cap+t-first]));
            for(int j=0;j<hd;j++) {
                float sum=0;
                for(int t=first;t<=pos;t++) sum+=(scores[t]/(float)total)*vh[(size_t)t*kn+(h/(heads/kvh))*hd+j];
                want[h*hd+j]=sum;
            }
        }
        for(int j=0;j<qn;j++) {
            double err=(double)want[j]-got[j]; maxerr=fmax(maxerr,fabs(err)); squared+=err*err;
            normgot+=(double)got[j]*got[j]; normwant+=(double)want[j]*want[j]; dot+=(double)got[j]*want[j];
        }
    }
    double rmse=sqrt(squared/((double)steps*qn)), cosine=dot/sqrt(normgot*normwant);
    ck(maxerr<=.001 && rmse<=.0001 && cosine>=.99999999,"attention numerical gates");
    ck(score_maxerr<=.000001,"attention probability scratch preserved");
    std::printf("PASS Dory attention hd=%d H=%d KVH=%d cap=%d window=%d steps=%d max=%.9g rmse=%.9g cosine=%.12g\n",
                hd,heads,kvh,cap,window,steps,maxerr,rmse,cosine);
    for(CcBuf *b:{qb,kb,vb,kc,vc,sc,ob}) cc_free(b);
}
int main(void) {
    int device = 0;
    ck(coli_cuda_init(&device, 1), "backend init");
    ck(cc_init(device), "chain init");
    ck(cc_dory_ready(), "Dory optional operations present");
    ck(cc_dory_resident_ready(), "Dory resident operations present");
    ck(cc_dory_timing_ready(), "Dory diagnostic timing operations present");
    ck(!cc_dory_timing_config(-1), "negative marker capacity refused");
    ck(cc_dory_timing_config(8), "timing event pool allocation");
    ck(!cc_dory_timing_mark(CC_DT_MATRIX), "marker outside frame refused");
    CcBuf *timed=cc_buf(7*4,CC_DEV);
    float input[7]={1,2,3,4,5,6,7};
    CcDoryNorm tn={1,7,7,7,0,0,1e-6f};
    CcDoryTiming measurement={};
    ck(timed && cc_begin() && cc_write(timed,0,input,sizeof input), "timing fixture");
    ck(!cc_dory_timing_config(16) && !cc_dory_timing_mark(-1) &&
       !cc_dory_timing_mark(CC_DORY_TIMING_BUCKETS), "timing frame/empty/invalid guards");
    ck(cc_dory_timing_mark(CC_DT_NORM) && cc_dory_norm(timed,timed,&tn) &&
       cc_dory_timing_mark(CC_DT_POINT) && cc_dory_norm(timed,timed,&tn) &&
       cc_dory_timing_mark(-1), "stream interval markers");
    ck(!cc_dory_timing_mark(CC_DT_NORM) && !cc_dory_timing_collect(&measurement),
       "ended marker and unfinished frame guards");
    ck(cc_submit(1) && cc_dory_timing_collect(&measurement), "completed intervals collected");
    ck(measurement.intervals[CC_DT_NORM]==1 && measurement.intervals[CC_DT_POINT]==1 &&
       measurement.ms[CC_DT_NORM]>=0 && measurement.ms[CC_DT_POINT]>=0, "timing buckets/counts");
    ck(!cc_dory_timing_collect(&measurement) && cc_dory_timing_config(0), "collection consumes pool; disabled cleanup");
    cc_free(timed);
    for(int hd:{7,64,128,256}) {
        attention_test(hd,4,2,17,0,17);
        attention_test(hd,4,1,5,5,19);
        attention_test(hd,2,2,1,1,7);
    }
    /* Cross the softmax's 256-thread stride and wrap a non-power-of-two ring.
     * Also cover the fused candidate's 32 KiB shared-capacity fallback. */
    attention_test(32,4,1,257,0,257);
    attention_test(32,4,1,257,257,260);
    attention_test(8192,2,1,1,1,2);
    for (int width : {7, 256, 2560, 16384}) {
        const int rows = 3, stride = width + 5, ys = width + 7;
        const size_t off = 3, yoff = 4;
        std::vector<float> r(off + (size_t)rows * stride, -123.f), b = r;
        std::vector<float> a((size_t)width + 2, .2f), y(yoff + (size_t)rows * ys, -123.f);
        for (int row = 0; row < rows; row++) for (int col = 0; col < width; col++) {
            r[off + (size_t)row * stride + col] = (float)(col % 17 - 8) / 19.f;
            b[off + (size_t)row * stride + col] = (float)(col % 23 - 11) / 13.f;
        }
        CcBuf *rb = cc_buf(r.size() * sizeof(float), CC_DEV);
        CcBuf *bb = cc_buf(b.size() * sizeof(float), CC_DEV);
        CcBuf *ab = cc_buf(a.size() * sizeof(float), CC_DEV);
        CcBuf *yb = cc_buf(y.size() * sizeof(float), CC_DEV);
        ck(rb && bb && ab && yb, "buffers");
        CcDoryNorm p = {rows, width, stride, ys, off, yoff, 1e-6f};
        ck(!cc_dory_norm(rb, yb, &p), "outside frame refused");
        ck(cc_begin() && cc_write(rb, 0, r.data(), r.size() * 4) &&
           cc_write(bb, 0, b.data(), b.size() * 4) &&
           cc_write(ab, 0, a.data(), a.size() * 4) &&
           cc_write(yb, 0, y.data(), y.size() * 4), "upload");
        CcDoryNorm bad = p;
        bad.x_off = std::numeric_limits<size_t>::max();
        ck(!cc_dory_norm(rb, yb, &bad), "overflowing offset refused");
        bad = p; bad.rows = 0;
        ck(!cc_dory_norm(rb, yb, &bad), "zero rows refused");
        bad = p; bad.width = 0;
        ck(!cc_dory_norm(rb, yb, &bad), "zero width refused");
        bad = p; bad.x_stride = width - 1;
        ck(!cc_dory_norm(rb, yb, &bad), "overlapping rows refused");
        for (float eps : {0.f, -1.f, std::numeric_limits<float>::infinity(),
                          std::numeric_limits<float>::quiet_NaN(),
                          std::numeric_limits<float>::denorm_min()}) {
            bad = p; bad.eps = eps;
            ck(!cc_dory_norm(rb, yb, &bad), "invalid/underflow epsilon refused");
        }
        bad = p; bad.y_off = off + 1; bad.y_stride = stride;
        ck(!cc_dory_norm(rb, rb, &bad), "shifted alias refused");
        ck(!cc_dory_norm(nullptr, yb, &p) && !cc_dory_norm(rb, yb, nullptr), "null inputs refused");
        ck(cc_dory_norm(rb, yb, &p) && cc_submit(1), "normalization issued");
        std::vector<float> expected = y, actual = y;
        for (int row = 0; row < rows; row++) {
            std::memcpy(expected.data() + yoff + (size_t)row * ys,
                        r.data() + off + (size_t)row * stride, (size_t)width * 4);
            norm(expected.data() + yoff + (size_t)row * ys, width, p.eps);
        }
        ck(cc_read(yb, 0, actual.data(), actual.size() * 4) && equal(actual, expected),
           "norm exact with distinct offsets and strides");
        std::vector<float> rn = r, bn = b, want = r;
        for (int row = 0; row < rows; row++) {
            size_t base = off + (size_t)row * stride;
            norm(rn.data() + base, width, p.eps); norm(bn.data() + base, width, p.eps);
            for (int col = 0; col < width; col++)
                want[base + col] = rn[base + col] + (bn[base + col] - rn[base + col]) * a[col + 1];
            norm(want.data() + base, width, p.eps);
        }
        CcDoryResidual rp = {rows, width, stride, off, off, 1, off, p.eps};
        ck(cc_begin(), "residual frame");
        CcDoryResidual br = rp; br.y_off++;
        ck(!cc_dory_residual(rb, bb, ab, rb, &br), "shifted residual alias refused");
        br = rp; br.rows = 1; br.y_off = br.alpha_off;
        ck(!cc_dory_residual(rb, bb, ab, ab, &br), "alpha output overlap refused");
        ck(cc_dory_residual(rb, bb, ab, rb, &rp) && cc_submit(1), "fused residual issued");
        ck(cc_read(rb, 0, r.data(), r.size() * 4) && equal(r, want), "fused residual exact in-place");
        cc_free(rb); cc_free(bb); cc_free(ab); cc_free(yb);
        std::printf("PASS Dory chain width=%d offsets/strides/alias/bounds/exactness\n", width);
    }
    cc_shutdown(); coli_cuda_shutdown();
    std::printf("DORY_CHAIN checks=%d failures=0\n", checks);
    return 0;
}
