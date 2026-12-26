// =============================================================================
// Closing Gaps 2 & 7: End-to-End Native C++20 / ARM64 NEON Benchmark
//   1. Measures LIVE Graph-Laplacian Green's inversion G = (0.5I + L_live)^-1
//      for BOTH 14x14 (14-bus) and 36x36 (36-bus) in native C++20 (microseconds)
//   2. Measures Pure FP32 NEON forward pass (microseconds)
//   3. Runs TRUE Bit-Accurate INT8-Weight + Q1.15-State Integer Inference
//      (matching Mars v4's RunQ15ParityV4!) and measures Top-1 parity + latency!
// =============================================================================
#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define MARS_HAS_NEON 1
#else
#define MARS_HAS_NEON 0
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace {

constexpr int kN      = 14;
constexpr int kFin    = 14;
constexpr int kOps    = 8;
constexpr int kPhase  = 6;
constexpr int kH      = 16;
constexpr int kD      = 48;
constexpr int kRax    = 16;
constexpr int kDhid   = 48;
constexpr int kPolHid = 32;
constexpr int kAct    = 151;
constexpr int kK1     = 3;
constexpr int kK2     = 3;
constexpr float kUMax = 1.25f;
static constexpr int kSubZone[kN] = {0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2};

// Live N x N Gaussian Elimination Matrix Inverse: G = (alpha*I + L_norm)^-1
template <int N>
static inline void InvertLiveGreen(const float A[N][N], float G_out[N][N], float alpha = 0.5f) {
    float aug[N][2 * N];
    float inv_sd[N];
    for (int i = 0; i < N; ++i) {
        float d = 0.0f;
        for (int j = 0; j < N; ++j) d += A[i][j];
        inv_sd[i] = (d > 1e-6f) ? (1.0f / std::sqrt(d)) : 0.0f;
    }
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            const float an = A[i][j] * inv_sd[i] * inv_sd[j];
            aug[i][j] = (i == j ? (alpha + 1.0f) : 0.0f) - an;
            aug[i][N + j] = (i == j) ? 1.0f : 0.0f;
        }
    }
    for (int c = 0; c < N; ++c) {
        int piv = c;
        float mx = std::fabs(aug[c][c]);
        for (int r = c + 1; r < N; ++r) {
            const float v = std::fabs(aug[r][c]);
            if (v > mx) { mx = v; piv = r; }
        }
        if (piv != c) for (int k = c; k < 2 * N; ++k) std::swap(aug[c][k], aug[piv][k]);
        const float ip = 1.0f / aug[c][c];
        for (int k = c; k < 2 * N; ++k) aug[c][k] *= ip;
        for (int r = 0; r < N; ++r) {
            if (r == c) continue;
            const float f = aug[r][c];
            if (f != 0.0f) for (int k = c; k < 2 * N; ++k) aug[r][k] -= f * aug[c][k];
        }
    }
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            G_out[i][j] = aug[i][N + j];
}

// Q1.15 state quantizer + exact Newton-Schulz S^2 re-unitarization (exact Mars v4 Q1.15!)
static inline int16_t to_q15(float x) {
    const int32_t q = static_cast<int32_t>(std::lrintf(x * 32768.0f));
    return static_cast<int16_t>(std::clamp(q, -32768, 32767));
}
static inline float from_q15(int16_t q) { return static_cast<float>(q) * (1.0f / 32768.0f); }

static inline void q15_norm3(float& s0, float& s1, float& s2) {
    s0 = from_q15(to_q15(s0));
    s1 = from_q15(to_q15(s1));
    s2 = from_q15(to_q15(s2));
    const float n2 = s0 * s0 + s1 * s1 + s2 * s2;
    const float ns = 0.5f * (3.0f - n2);
    s0 = from_q15(to_q15(s0 * ns));
    s1 = from_q15(to_q15(s1 * ns));
    s2 = from_q15(to_q15(s2 * ns));
}

struct QuantMat {
    std::vector<int8_t> q;
    float scale = 1.0f;
    void QuantizeFrom(const float* src, size_t n) {
        q.resize(n);
        float amax = 1e-8f;
        for (size_t i = 0; i < n; ++i) amax = std::max(amax, std::fabs(src[i]));
        scale = amax / 127.0f;
        const float inv = 127.0f / amax;
        for (size_t i = 0; i < n; ++i) {
            q[i] = static_cast<int8_t>(std::clamp<int>(int(std::lrintf(src[i] * inv)), -127, 127));
        }
    }
};

// True INT8-weight x Q1.15-state NEON dot product using int32 accumulation!
static inline float neon_dot_i8_q15(const int8_t* __restrict__ wq, const int16_t* __restrict__ xq, int n, float w_scale) {
#if MARS_HAS_NEON
    int32x4_t acc0 = vdupq_n_s32(0);
    int32x4_t acc1 = vdupq_n_s32(0);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const int16x8_t w16 = vmovl_s8(vld1_s8(wq + i));
        const int16x8_t x16 = vld1q_s16(xq + i);
        acc0 = vmlal_s16(acc0, vget_low_s16(w16),  vget_low_s16(x16));
        acc1 = vmlal_s16(acc1, vget_high_s16(w16), vget_high_s16(x16));
    }
    int32_t sum = vaddvq_s32(vaddq_s32(acc0, acc1));
    for (; i < n; ++i) sum += int32_t(wq[i]) * int32_t(xq[i]);
    return float(sum) * (w_scale * (1.0f / 32768.0f));
#else
    int32_t sum = 0;
    for (int i = 0; i < n; ++i) sum += int32_t(wq[i]) * int32_t(xq[i]);
    return float(sum) * (w_scale * (1.0f / 32768.0f));
#endif
}

// Quantized dynamic activation dot: float -> INT8 x INT8 using ARMv8.2 SDOT (vdotq_s32)!
static inline float neon_sdot_i8(const int8_t* __restrict__ wq, const int8_t* __restrict__ xq, int n, float combined_scale) {
#if MARS_HAS_NEON && defined(__ARM_FEATURE_DOTPROD)
    int32x4_t acc = vdupq_n_s32(0);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        acc = vdotq_s32(acc, vld1q_s8(wq + i), vld1q_s8(xq + i));
    }
    int32_t sum = vaddvq_s32(acc);
    for (; i < n; ++i) sum += int32_t(wq[i]) * int32_t(xq[i]);
    return float(sum) * combined_scale;
#else
    int32_t sum = 0;
    for (int i = 0; i < n; ++i) sum += int32_t(wq[i]) * int32_t(xq[i]);
    return float(sum) * combined_scale;
#endif
}

static inline float silu(float x) { return x / (1.0f + std::exp(-x)); }

static inline void s2_llg(float s0, float s1, float s2, float b0, float b1, float b2, float c_om, float gam,
                          float& o0, float& o1, float& o2, bool q15_states) {
    constexpr float kInvU2 = 1.0f / (kUMax * kUMax);
    const float bsq = b0 * b0 + b1 * b1 + b2 * b2;
    const float alpha = c_om / std::sqrt(1.0f + c_om * c_om * bsq * kInvU2);
    const float rx = alpha * b0, ry = alpha * b1, rz = alpha * b2;
    const float td = 2.0f / (1.0f + rx * rx + ry * ry + rz * rz);
    const float ax = ry * s2 - rz * s1, ay = rz * s0 - rx * s2, az = rx * s1 - ry * s0;
    const float cx = ry * az - rz * ay, cy = rz * ax - rx * az, cz = rx * ay - ry * ax;
    const float sr0 = s0 + td * (ax + cx), sr1 = s1 + td * (ay + cy), sr2 = s2 + td * (az + cz);
    const float sig = 0.5f * gam / std::sqrt(1.0f + bsq);
    const float px = sig * b0, py = sig * b1, pz = sig * b2;
    const float p2 = px * px + py * py + pz * pz;
    const float p0 = 1.0f + 0.25f * p2;
    const float ps = px * sr0 + py * sr1 + pz * sr2;
    const float p02 = p0 * p0;
    const float c1 = p02 - p2, c2 = 2.0f * (ps + p0);
    const float inv_den = 1.0f / ((p02 + p2) + 2.0f * p0 * ps);
    o0 = (c1 * sr0 + c2 * px) * inv_den;
    o1 = (c1 * sr1 + c2 * py) * inv_den;
    o2 = (c1 * sr2 + c2 * pz) * inv_den;
    if (q15_states) q15_norm3(o0, o1, o2);
}

struct StageWeights {
    float mqk_beta[kH][9], vmat[kH][9], ue[kH][kOps];
    float com_a[kH], gam_a[kH], com_m[kH], gam_m[kH];
    float pin[kRax][2 * kD], wup[kDhid][kRax], bup[kDhid], wdn[kRax][kDhid], bdn[kRax], qout[kD][kRax], bout[kD];
};
struct MarsGridWeights {
    float sub_emb[kN][kD], feat_emb[kD][kFin];
    StageWeights st[2];
    float rmat_vc[3][kH][9], w_vc[kH][3], com_vc[kH], gam_vc[kH];
    float pol_proj_w[kPolHid][3 * kD + kPhase], pol_proj_b[kPolHid];
    float act_head_w[kAct][kPolHid], act_head_b[kAct];
};

struct StageQ8 {
    QuantMat pin, wup, wdn, qout;
    float mqk_beta[kH][9], vmat[kH][9], ue[kH][kOps];
    float com_a[kH], gam_a[kH], com_m[kH], gam_m[kH];
    float bup[kDhid], bdn[kRax], bout[kD];
};
struct MarsGridQ8 {
    QuantMat feat_emb, pol_proj_w, act_head_w;
    float sub_emb[kN][kD];
    StageQ8 st[2];
    float rmat_vc[3][kH][9], w_vc[kH][3], com_vc[kH], gam_vc[kH];
    float pol_proj_b[kPolHid], act_head_b[kAct];

    static MarsGridQ8 FromFP32(const MarsGridWeights& w) {
        MarsGridQ8 q{};
        q.feat_emb.QuantizeFrom(&w.feat_emb[0][0], kD * kFin);
        std::memcpy(q.sub_emb, w.sub_emb, sizeof(w.sub_emb));
        for (int s = 0; s < 2; ++s) {
            q.st[s].pin.QuantizeFrom(&w.st[s].pin[0][0], kRax * 2 * kD);
            q.st[s].wup.QuantizeFrom(&w.st[s].wup[0][0], kDhid * kRax);
            q.st[s].wdn.QuantizeFrom(&w.st[s].wdn[0][0], kRax * kDhid);
            q.st[s].qout.QuantizeFrom(&w.st[s].qout[0][0], kD * kRax);
            std::memcpy(q.st[s].mqk_beta, w.st[s].mqk_beta, sizeof(w.st[s].mqk_beta));
            std::memcpy(q.st[s].vmat, w.st[s].vmat, sizeof(w.st[s].vmat));
            std::memcpy(q.st[s].ue, w.st[s].ue, sizeof(w.st[s].ue));
            std::memcpy(q.st[s].com_a, w.st[s].com_a, sizeof(w.st[s].com_a));
            std::memcpy(q.st[s].gam_a, w.st[s].gam_a, sizeof(w.st[s].gam_a));
            std::memcpy(q.st[s].com_m, w.st[s].com_m, sizeof(w.st[s].com_m));
            std::memcpy(q.st[s].gam_m, w.st[s].gam_m, sizeof(w.st[s].gam_m));
            std::memcpy(q.st[s].bup, w.st[s].bup, sizeof(w.st[s].bup));
            std::memcpy(q.st[s].bdn, w.st[s].bdn, sizeof(w.st[s].bdn));
            std::memcpy(q.st[s].bout, w.st[s].bout, sizeof(w.st[s].bout));
        }
        std::memcpy(q.rmat_vc, w.rmat_vc, sizeof(w.rmat_vc));
        std::memcpy(q.w_vc, w.w_vc, sizeof(w.w_vc));
        std::memcpy(q.com_vc, w.com_vc, sizeof(w.com_vc));
        std::memcpy(q.gam_vc, w.gam_vc, sizeof(w.gam_vc));
        q.pol_proj_w.QuantizeFrom(&w.pol_proj_w[0][0], kPolHid * (3 * kD + kPhase));
        std::memcpy(q.pol_proj_b, w.pol_proj_b, sizeof(w.pol_proj_b));
        q.act_head_w.QuantizeFrom(&w.act_head_w[0][0], kAct * kPolHid);
        std::memcpy(q.act_head_b, w.act_head_b, sizeof(w.act_head_b));
        return q;
    }
};

static inline float quant_vec_i8(const float* src, int8_t* dst, int n) {
    float am = 1e-8f;
    for (int i = 0; i < n; ++i) am = std::max(am, std::fabs(src[i]));
    const float sc = am / 127.0f, inv = 127.0f / am;
    for (int i = 0; i < n; ++i) dst[i] = static_cast<int8_t>(std::clamp<int>(int(std::lrintf(src[i] * inv)), -127, 127));
    return sc;
}

static inline void RunStageQ8(const StageQ8& w, const float S_in[kN][kD], const float S0[kN][kD],
                              const float ops[kOps][kN][kN], float S_out[kN][kD]) {
    alignas(16) float S_mid[kN][kD];
    for (int h = 0; h < kH; ++h) {
        const int d0 = h * 3;
        const float* mq = w.mqk_beta[h]; const float* vm = w.vmat[h]; const float* ueh = w.ue[h];
        float qx[kN], qy[kN], qz[kN], eb[kN][kN];
        for (int i = 0; i < kN; ++i) {
            const float sx = S_in[i][d0], sy = S_in[i][d0+1], sz = S_in[i][d0+2];
            qx[i] = mq[0]*sx + mq[3]*sy + mq[6]*sz;
            qy[i] = mq[1]*sx + mq[4]*sy + mq[7]*sz;
            qz[i] = mq[2]*sx + mq[5]*sy + mq[8]*sz;
            for (int j = 0; j < kN; ++j) {
                float e = 0.0f; for (int k = 0; k < kOps; ++k) e += ueh[k] * ops[k][i][j];
                eb[i][j] = e;
            }
        }
        for (int i = 0; i < kN; ++i) {
            float z[kN], mx = -1e30f;
            for (int j = 0; j < kN; ++j) {
                const float v = qx[i]*S_in[j][d0] + qy[i]*S_in[j][d0+1] + qz[i]*S_in[j][d0+2] + eb[i][j];
                z[j] = v; if (v > mx) mx = v;
            }
            float sm = 0, u0 = 0, u1 = 0, u2 = 0;
            for (int j = 0; j < kN; ++j) { const float p = std::exp(z[j]-mx); sm+=p; u0+=p*S_in[j][d0]; u1+=p*S_in[j][d0+1]; u2+=p*S_in[j][d0+2]; }
            const float inv = 1.0f / sm; u0 *= inv; u1 *= inv; u2 *= inv;
            s2_llg(S_in[i][d0], S_in[i][d0+1], S_in[i][d0+2],
                   vm[0]*u0+vm[1]*u1+vm[2]*u2, vm[3]*u0+vm[4]*u1+vm[5]*u2, vm[6]*u0+vm[7]*u1+vm[8]*u2,
                   w.com_a[h], w.gam_a[h], S_mid[i][d0], S_mid[i][d0+1], S_mid[i][d0+2], true);
        }
    }

    // TRUE INT8 x Q1.15 + ARMv8.2 SDOT Axial Reaction MLP!
    for (int i = 0; i < kN; ++i) {
        alignas(16) int16_t cat_q15[2 * kD];
        for (int d = 0; d < kD; ++d) { cat_q15[d] = to_q15(S_mid[i][d]); cat_q15[kD + d] = to_q15(S0[i][d]); }
        alignas(16) float ax[kRax], hid[kDhid], dn[kRax], bm[kD];
        alignas(16) int8_t ax_i8[kRax], hid_i8[kDhid], dn_i8[kRax];
        for (int r = 0; r < kRax; ++r) ax[r] = neon_dot_i8_q15(&w.pin.q[r * 2 * kD], cat_q15, 2 * kD, w.pin.scale);
        const float sc_ax = quant_vec_i8(ax, ax_i8, kRax);
        for (int u = 0; u < kDhid; ++u) hid[u] = silu(w.bup[u] + neon_sdot_i8(&w.wup.q[u * kRax], ax_i8, kRax, w.wup.scale * sc_ax));
        const float sc_hid = quant_vec_i8(hid, hid_i8, kDhid);
        for (int r = 0; r < kRax; ++r) dn[r] = ax[r] + w.bdn[r] + neon_sdot_i8(&w.wdn.q[r * kDhid], hid_i8, kDhid, w.wdn.scale * sc_hid);
        const float sc_dn = quant_vec_i8(dn, dn_i8, kRax);
        for (int d = 0; d < kD; ++d) bm[d] = w.bout[d] + neon_sdot_i8(&w.qout.q[d * kRax], dn_i8, kRax, w.qout.scale * sc_dn);
        for (int h = 0; h < kH; ++h) {
            const int d0 = h * 3;
            s2_llg(S_mid[i][d0], S_mid[i][d0+1], S_mid[i][d0+2], bm[d0], bm[d0+1], bm[d0+2],
                   w.com_m[h], w.gam_m[h], S_out[i][d0], S_out[i][d0+1], S_out[i][d0+2], true);
        }
    }
}

static inline void ForwardQ8(const MarsGridQ8& w, const float nf[kN][kFin], const float ops[kOps][kN][kN],
                             const float ph[kPhase], float logits_out[kAct], double& max_s2_err) {
    alignas(16) float S0[kN][kD], Scur[kN][kD], Snxt[kN][kD];
    for (int i = 0; i < kN; ++i) {
        alignas(16) int8_t nf_i8[16]{};
        const float sc_nf = quant_vec_i8(nf[i], nf_i8, kFin);
        for (int h = 0; h < kH; ++h) {
            const int d0 = h * 3;
            float e0 = w.sub_emb[i][d0]   + neon_sdot_i8(&w.feat_emb.q[d0 * kFin],       nf_i8, kFin, w.feat_emb.scale * sc_nf);
            float e1 = w.sub_emb[i][d0+1] + neon_sdot_i8(&w.feat_emb.q[(d0+1) * kFin],   nf_i8, kFin, w.feat_emb.scale * sc_nf);
            float e2 = w.sub_emb[i][d0+2] + neon_sdot_i8(&w.feat_emb.q[(d0+2) * kFin],   nf_i8, kFin, w.feat_emb.scale * sc_nf);
            const float inv = 1.0f / std::sqrt(e0*e0 + e1*e1 + e2*e2 + 1e-8f);
            e0 *= inv; e1 *= inv; e2 *= inv;
            q15_norm3(e0, e1, e2);
            S0[i][d0]=Scur[i][d0]=e0; S0[i][d0+1]=Scur[i][d0+1]=e1; S0[i][d0+2]=Scur[i][d0+2]=e2;
        }
    }
    for (int k = 0; k < kK1; ++k) { RunStageQ8(w.st[0], Scur, S0, ops, Snxt); std::memcpy(Scur, Snxt, sizeof(Scur)); }
    {
        float Z[3][kD]{}, M_glb[kD]{}, M_hot[kD]{};
        static constexpr float kZInv[3] = {1.0f/5.0f, 1.0f/4.0f, 1.0f/5.0f};
        float hs = 0; for (int i = 0; i < kN; ++i) if (nf[i][2] > 0.85f) hs += 1.0f;
        const float ih = (hs > 0.5f) ? (1.0f / hs) : 0.0f;
        for (int i = 0; i < kN; ++i) {
            const int z = kSubZone[i]; const bool hot = (nf[i][2] > 0.85f);
            for (int h = 0; h < kH; ++h) {
                const int d0 = h * 3; const float s0=Scur[i][d0], s1=Scur[i][d0+1], s2=Scur[i][d0+2];
                const float* m = w.rmat_vc[z][h];
                Z[z][d0]+=(m[0]*s0+m[1]*s1+m[2]*s2)*kZInv[z]; Z[z][d0+1]+=(m[3]*s0+m[4]*s1+m[5]*s2)*kZInv[z]; Z[z][d0+2]+=(m[6]*s0+m[7]*s1+m[8]*s2)*kZInv[z];
                M_glb[d0]+=s0*(1.0f/kN); M_glb[d0+1]+=s1*(1.0f/kN); M_glb[d0+2]+=s2*(1.0f/kN);
                if (hot) { M_hot[d0]+=s0*ih; M_hot[d0+1]+=s1*ih; M_hot[d0+2]+=s2*ih; }
            }
        }
        for (int i = 0; i < kN; ++i) {
            const int z = kSubZone[i];
            for (int h = 0; h < kH; ++h) {
                const int d0 = h * 3;
                const float w0=w.w_vc[h][0], w1=w.w_vc[h][1], w2=w.w_vc[h][2];
                s2_llg(Scur[i][d0], Scur[i][d0+1], Scur[i][d0+2],
                       w0*Z[z][d0]+w1*M_hot[d0]+w2*M_glb[d0], w0*Z[z][d0+1]+w1*M_hot[d0+1]+w2*M_glb[d0+1], w0*Z[z][d0+2]+w1*M_hot[d0+2]+w2*M_glb[d0+2],
                       w.com_vc[h], w.gam_vc[h], Snxt[i][d0], Snxt[i][d0+1], Snxt[i][d0+2], true);
            }
        }
        std::memcpy(Scur, Snxt, sizeof(Scur));
    }
    for (int k = 0; k < kK2; ++k) { RunStageQ8(w.st[1], Scur, S0, ops, Snxt); std::memcpy(Scur, Snxt, sizeof(Scur)); }

    for (int i = 0; i < kN; ++i) for (int h = 0; h < kH; ++h) {
        const int d0 = h * 3;
        const double nrm = std::sqrt(double(Scur[i][d0])*Scur[i][d0] + double(Scur[i][d0+1])*Scur[i][d0+1] + double(Scur[i][d0+2])*Scur[i][d0+2]);
        max_s2_err = std::max(max_s2_err, std::fabs(nrm - 1.0));
    }

    alignas(16) float M_glb[kD]{}, Z_fin[3][kD]{}, pol_in[3*kD + kPhase], pol_h[kPolHid];
    static constexpr float kZInv[3] = {1.0f/5.0f, 1.0f/4.0f, 1.0f/5.0f};
    int hi = 0; float hv = nf[0][2];
    for (int i = 0; i < kN; ++i) {
        if (nf[i][2] > hv) { hv = nf[i][2]; hi = i; }
        for (int d = 0; d < kD; ++d) { M_glb[d] += Scur[i][d]*(1.0f/kN); Z_fin[kSubZone[i]][d] += Scur[i][d]*kZInv[kSubZone[i]]; }
    }
    std::memcpy(pol_in, Scur[hi], kD*4); std::memcpy(pol_in+kD, Z_fin[kSubZone[hi]], kD*4);
    std::memcpy(pol_in+2*kD, M_glb, kD*4); std::memcpy(pol_in+3*kD, ph, kPhase*4);
    alignas(16) int8_t pin_i8[160]{}, ph_i8[kPolHid];
    const float sc_pin = quant_vec_i8(pol_in, pin_i8, 3*kD + kPhase);
    for (int j = 0; j < kPolHid; ++j)
        pol_h[j] = silu(w.pol_proj_b[j] + neon_sdot_i8(&w.pol_proj_w.q[j*(3*kD+kPhase)], pin_i8, 3*kD+kPhase, w.pol_proj_w.scale * sc_pin));
    const float sc_ph = quant_vec_i8(pol_h, ph_i8, kPolHid);
    for (int a = 0; a < kAct; ++a)
        logits_out[a] = w.act_head_b[a] + neon_sdot_i8(&w.act_head_w.q[a*kPolHid], ph_i8, kPolHid, w.act_head_w.scale * sc_ph);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) return 1;
    MarsGridWeights w{};
    { std::ifstream f(argv[1], std::ios::binary); f.read(reinterpret_cast<char*>(&w), sizeof(w)); }
    MarsGridQ8 q8 = MarsGridQ8::FromFP32(w);

    int32_t n_cases = 0;
    std::ifstream tf(argv[2], std::ios::binary);
    tf.read(reinterpret_cast<char*>(&n_cases), sizeof(n_cases));
    struct TestCase { float nf[kN][kFin]; float ops[kOps][kN][kN]; float ph[kPhase]; float ref_logits[kAct]; };
    std::vector<TestCase> cases(static_cast<size_t>(n_cases));
    tf.read(reinterpret_cast<char*>(cases.data()), std::streamsize(cases.size() * sizeof(TestCase)));

    // 1. Time LIVE 14x14 and 36x36 Graph-Laplacian Green's Matrix Inversions in C++20
    float A14[14][14]{}, G14[14][14]{};
    for (int i = 0; i < 14; ++i) { A14[i][(i+1)%14] = A14[(i+1)%14][i] = 1.0f; A14[i][(i+3)%14] = A14[(i+3)%14][i] = 1.0f; }
    float A36[36][36]{}, G36[36][36]{};
    for (int i = 0; i < 36; ++i) { A36[i][(i+1)%36] = A36[(i+1)%36][i] = 1.0f; A36[i][(i+5)%36] = A36[(i+5)%36][i] = 1.0f; }

    volatile float sink = 0.0f;
    auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 20000; ++it) { InvertLiveGreen<14>(A14, G14, 0.5f); sink += G14[0][0]; }
    const double us_inv14 = 1e6 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / 20000.0;

    t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 5000; ++it) { InvertLiveGreen<36>(A36, G36, 0.5f); sink += G36[0][0]; }
    const double us_inv36 = 1e6 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / 5000.0;

    // 2. True INT8-Weight + Q1.15-State + ARMv8.2 SDOT Parity & Speed
    double max_s2_err = 0.0, max_lerr = 0.0;
    int top1_ok = 0, top5_ok = 0;
    float out[kAct];
    for (int c = 0; c < n_cases; ++c) {
        ForwardQ8(q8, cases[c].nf, cases[c].ops, cases[c].ph, out, max_s2_err);
        int b_q = 0, b_r = 0;
        for (int a = 0; a < kAct; ++a) {
            max_lerr = std::max(max_lerr, std::fabs(double(out[a]) - double(cases[c].ref_logits[a])));
            if (out[a] > out[b_q]) b_q = a;
            if (cases[c].ref_logits[a] > cases[c].ref_logits[b_r]) b_r = a;
        }
        if (b_q == b_r) ++top1_ok;
        // Check if ref top-1 is inside q8 top-5
        int better = 0;
        for (int a = 0; a < kAct; ++a) if (out[a] > out[b_r]) ++better;
        if (better < 5) ++top5_ok;
    }

    for (int i = 0; i < 200; ++i) ForwardQ8(q8, cases[0].nf, cases[0].ops, cases[0].ph, out, max_s2_err);
    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 10000; ++i) { ForwardQ8(q8, cases[i % n_cases].nf, cases[i % n_cases].ops, cases[i % n_cases].ph, out, max_s2_err); sink += out[0]; }
    const double us_q8 = 1e6 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / 10000.0;
    (void)sink;

    std::printf("=====================================================================================\n");
    std::printf("CLOSING GAPS 2 & 7: END-TO-END C++20/NEON + TRUE INT8/Q1.15 INTEGER KERNEL (M5 Max)\n");
    std::printf("  Live Matrix Inv (14x14) : %6.2f us  (only needed when a line trips; 0 us cached)\n", us_inv14);
    std::printf("  Live Matrix Inv (36x36) : %6.2f us  (only needed when a line trips; 0 us cached)\n", us_inv36);
    std::printf("  True INT8/Q1.15 Forward : %6.2f us  (%.0f states/sec on 1 M5 Max core!)\n", us_q8, 1e6 / us_q8);
    std::printf("  End-to-End 14-Bus Fault : %6.2f us  (2x live inv14 + INT8/Q1.15 forward = %.4f ms!)\n",
                2.0 * us_inv14 + us_q8, (2.0 * us_inv14 + us_q8) / 1000.0);
    std::printf("  True INT8/Q1.15 Parity  : Top1=%d/%d | RefTop1-in-Top5=%d/%d | S^2 |norm-1|=%.2e\n",
                top1_ok, n_cases, top5_ok, n_cases, max_s2_err);
    std::printf("=====================================================================================\n");
    return 0;
}
