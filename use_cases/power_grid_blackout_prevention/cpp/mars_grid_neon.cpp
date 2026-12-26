// =============================================================================
// Mars-Grid Native C++20 / ARM64 NEON Microsecond Inference Engine (Apple M5 Max)
// Zero PyTorch / Zero Python / Zero external dependencies.
// Runs the exact trained MarsGridNet (14 substations, H=16 x S^2, K1=3 + VC + K2=3)
// with exact Cayley-Mobius S^2 LLG integrator and verifies parity vs PyTorch.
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
constexpr int kD      = 48;  // 3 * H
constexpr int kRax    = 16;
constexpr int kDhid   = 48;
constexpr int kPolHid = 32;
constexpr int kAct    = 151;
constexpr int kK1     = 3;
constexpr int kK2     = 3;
constexpr float kUMax = 1.25f;

static constexpr int kSubZone[kN] = {0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2};

static inline float silu(float x) {
    return x / (1.0f + std::exp(-x));
}

// Exact Mars v4 Cayley SO(3) + Mobius Gilbert damping on S^2
static inline void s2_llg(
    float s0, float s1, float s2,
    float b0, float b1, float b2,
    float c_om, float gam,
    float& o0, float& o1, float& o2)
{
    constexpr float kInvU2 = 1.0f / (kUMax * kUMax);
    const float bsq = b0 * b0 + b1 * b1 + b2 * b2;
    const float alpha = c_om / std::sqrt(1.0f + c_om * c_om * bsq * kInvU2);
    const float rx = alpha * b0, ry = alpha * b1, rz = alpha * b2;
    const float td = 2.0f / (1.0f + rx * rx + ry * ry + rz * rz);
    const float ax = ry * s2 - rz * s1, ay = rz * s0 - rx * s2, az = rx * s1 - ry * s0;
    const float cx = ry * az - rz * ay, cy = rz * ax - rx * az, cz = rx * ay - ry * ax;
    const float sr0 = s0 + td * (ax + cx);
    const float sr1 = s1 + td * (ay + cy);
    const float sr2 = s2 + td * (az + cz);

    const float sig = 0.5f * gam / std::sqrt(1.0f + bsq);
    const float px = sig * b0, py = sig * b1, pz = sig * b2;
    const float p2 = px * px + py * py + pz * pz;
    const float p0 = 1.0f + 0.25f * p2;
    const float ps = px * sr0 + py * sr1 + pz * sr2;
    const float p02 = p0 * p0;
    const float c1 = p02 - p2;
    const float c2 = 2.0f * (ps + p0);
    const float inv_den = 1.0f / ((p02 + p2) + 2.0f * p0 * ps);
    o0 = (c1 * sr0 + c2 * px) * inv_den;
    o1 = (c1 * sr1 + c2 * py) * inv_den;
    o2 = (c1 * sr2 + c2 * pz) * inv_den;
}

// NEON FP32 dot product for multiples of 4
static inline float neon_dot(const float* __restrict__ a, const float* __restrict__ b, int n) {
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i),     vld1q_f32(b + i));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    for (; i + 4 <= n; i += 4) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + i), vld1q_f32(b + i));
    }
    float res = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < n; ++i) res += a[i] * b[i];
    return res;
}

struct StageWeights {
    float mqk_beta[kH][9];  // pre-folded beta * M_qk [H][3x3]
    float vmat[kH][9];      // pre-folded v_scale * R(r_V) [H][3x3]
    float ue[kH][kOps];
    float com_a[kH], gam_a[kH], com_m[kH], gam_m[kH];
    float pin[kRax][2 * kD];
    float wup[kDhid][kRax], bup[kDhid];
    float wdn[kRax][kDhid], bdn[kRax];
    float qout[kD][kRax],   bout[kD];
};

struct MarsGridWeights {
    float sub_emb[kN][kD];
    float feat_emb[kD][kFin];
    StageWeights st[2];
    float rmat_vc[3][kH][9];
    float w_vc[kH][3];
    float com_vc[kH], gam_vc[kH];
    float pol_proj_w[kPolHid][3 * kD + kPhase];
    float pol_proj_b[kPolHid];
    float act_head_w[kAct][kPolHid];
    float act_head_b[kAct];
};

static inline void RunStage(
    const StageWeights& w,
    const float S_in[kN][kD],
    const float S0[kN][kD],
    const float ops[kOps][kN][kN],
    float S_out[kN][kD])
{
    alignas(16) float S_mid[kN][kD];

    // 1. Spinor Attention + LLG
    for (int h = 0; h < kH; ++h) {
        const int d0 = h * 3;
        const float* mq = w.mqk_beta[h];
        const float* vm = w.vmat[h];
        const float* ueh = w.ue[h];
        float qx[kN], qy[kN], qz[kN];
        for (int i = 0; i < kN; ++i) {
            const float sx = S_in[i][d0], sy = S_in[i][d0 + 1], sz = S_in[i][d0 + 2];
            qx[i] = mq[0] * sx + mq[3] * sy + mq[6] * sz;
            qy[i] = mq[1] * sx + mq[4] * sy + mq[7] * sz;
            qz[i] = mq[2] * sx + mq[5] * sy + mq[8] * sz;
        }
        // Precompute spatial operator bias for head h
        float eb[kN][kN];
        for (int i = 0; i < kN; ++i) {
            for (int j = 0; j < kN; ++j) {
                float e = 0.0f;
                for (int k = 0; k < kOps; ++k) e += ueh[k] * ops[k][i][j];
                eb[i][j] = e;
            }
        }
        const float ca = w.com_a[h], ga = w.gam_a[h];
        for (int i = 0; i < kN; ++i) {
            float z[kN], mx = -1e30f;
            for (int j = 0; j < kN; ++j) {
                const float v = qx[i] * S_in[j][d0] + qy[i] * S_in[j][d0 + 1] + qz[i] * S_in[j][d0 + 2] + eb[i][j];
                z[j] = v;
                if (v > mx) mx = v;
            }
            float sm = 0.0f, u0 = 0.0f, u1 = 0.0f, u2 = 0.0f;
            for (int j = 0; j < kN; ++j) {
                const float p = std::exp(z[j] - mx);
                sm += p;
                u0 += p * S_in[j][d0];
                u1 += p * S_in[j][d0 + 1];
                u2 += p * S_in[j][d0 + 2];
            }
            const float inv = 1.0f / sm;
            u0 *= inv; u1 *= inv; u2 *= inv;
            const float b0 = vm[0] * u0 + vm[1] * u1 + vm[2] * u2;
            const float b1 = vm[3] * u0 + vm[4] * u1 + vm[5] * u2;
            const float b2 = vm[6] * u0 + vm[7] * u1 + vm[8] * u2;
            s2_llg(S_in[i][d0], S_in[i][d0 + 1], S_in[i][d0 + 2], b0, b1, b2, ca, ga,
                   S_mid[i][d0], S_mid[i][d0 + 1], S_mid[i][d0 + 2]);
        }
    }

    // 2. Axial Reaction MLP (96 -> 16 -> 48 -> 16 -> 48) + S^2 Mix-LLG
    for (int i = 0; i < kN; ++i) {
        alignas(16) float cat[2 * kD];
        std::memcpy(cat, S_mid[i], kD * sizeof(float));
        std::memcpy(cat + kD, S0[i], kD * sizeof(float));

        alignas(16) float ax[kRax], hid[kDhid], dn[kRax], bm[kD];
        for (int r = 0; r < kRax; ++r) ax[r] = neon_dot(w.pin[r], cat, 2 * kD);
        for (int u = 0; u < kDhid; ++u) hid[u] = silu(w.bup[u] + neon_dot(w.wup[u], ax, kRax));
        for (int r = 0; r < kRax; ++r) dn[r] = ax[r] + w.bdn[r] + neon_dot(w.wdn[r], hid, kDhid);
        for (int d = 0; d < kD; ++d) bm[d] = w.bout[d] + neon_dot(w.qout[d], dn, kRax);

        for (int h = 0; h < kH; ++h) {
            const int d0 = h * 3;
            s2_llg(S_mid[i][d0], S_mid[i][d0 + 1], S_mid[i][d0 + 2],
                   bm[d0], bm[d0 + 1], bm[d0 + 2], w.com_m[h], w.gam_m[h],
                   S_out[i][d0], S_out[i][d0 + 1], S_out[i][d0 + 2]);
        }
    }
}

static inline void ForwardMarsGrid(
    const MarsGridWeights& w,
    const float nf[kN][kFin],
    const float ops[kOps][kN][kN],
    const float ph[kPhase],
    float logits_out[kAct])
{
    alignas(16) float S0[kN][kD], Scur[kN][kD], Snxt[kN][kD];

    // Layer-0 S^2 Embedding
    for (int i = 0; i < kN; ++i) {
        for (int h = 0; h < kH; ++h) {
            const int d0 = h * 3;
            float e0 = w.sub_emb[i][d0]     + neon_dot(w.feat_emb[d0],     nf[i], kFin);
            float e1 = w.sub_emb[i][d0 + 1] + neon_dot(w.feat_emb[d0 + 1], nf[i], kFin);
            float e2 = w.sub_emb[i][d0 + 2] + neon_dot(w.feat_emb[d0 + 2], nf[i], kFin);
            const float inv = 1.0f / std::sqrt(e0 * e0 + e1 * e1 + e2 * e2 + 1e-8f);
            S0[i][d0] = Scur[i][d0] = e0 * inv;
            S0[i][d0 + 1] = Scur[i][d0 + 1] = e1 * inv;
            S0[i][d0 + 2] = Scur[i][d0 + 2] = e2 * inv;
        }
    }

    // Stage 0 (K1=3 weight-tied ticks)
    for (int k = 0; k < kK1; ++k) {
        RunStage(w.st[0], Scur, S0, ops, Snxt);
        std::memcpy(Scur, Snxt, sizeof(Scur));
    }

    // 2-Level Regional V-Cycle (14 -> 3 zones + hot pool + global -> 14)
    {
        float Z[3][kD]{}, M_glb[kD]{}, M_hot[kD]{};
        static constexpr float kZInv[3] = {1.0f / 5.0f, 1.0f / 4.0f, 1.0f / 5.0f};
        float hot_sum = 0.0f;
        for (int i = 0; i < kN; ++i) if (nf[i][2] > 0.85f) hot_sum += 1.0f;
        const float inv_hot = (hot_sum > 0.5f) ? (1.0f / hot_sum) : 0.0f;

        for (int i = 0; i < kN; ++i) {
            const int z = kSubZone[i];
            const bool is_hot = (nf[i][2] > 0.85f);
            for (int h = 0; h < kH; ++h) {
                const int d0 = h * 3;
                const float s0 = Scur[i][d0], s1 = Scur[i][d0 + 1], s2 = Scur[i][d0 + 2];
                const float* m = w.rmat_vc[z][h];
                // einsum("bnhc,nhdc->bnhd"): row d dots with s
                Z[z][d0]     += (m[0] * s0 + m[1] * s1 + m[2] * s2) * kZInv[z];
                Z[z][d0 + 1] += (m[3] * s0 + m[4] * s1 + m[5] * s2) * kZInv[z];
                Z[z][d0 + 2] += (m[6] * s0 + m[7] * s1 + m[8] * s2) * kZInv[z];
                M_glb[d0]     += s0 * (1.0f / kN);
                M_glb[d0 + 1] += s1 * (1.0f / kN);
                M_glb[d0 + 2] += s2 * (1.0f / kN);
                if (is_hot) {
                    M_hot[d0]     += s0 * inv_hot;
                    M_hot[d0 + 1] += s1 * inv_hot;
                    M_hot[d0 + 2] += s2 * inv_hot;
                }
            }
        }
        for (int i = 0; i < kN; ++i) {
            const int z = kSubZone[i];
            for (int h = 0; h < kH; ++h) {
                const int d0 = h * 3;
                const float w0 = w.w_vc[h][0], w1 = w.w_vc[h][1], w2 = w.w_vc[h][2];
                const float b0 = w0 * Z[z][d0]     + w1 * M_hot[d0]     + w2 * M_glb[d0];
                const float b1 = w0 * Z[z][d0 + 1] + w1 * M_hot[d0 + 1] + w2 * M_glb[d0 + 1];
                const float b2 = w0 * Z[z][d0 + 2] + w1 * M_hot[d0 + 2] + w2 * M_glb[d0 + 2];
                s2_llg(Scur[i][d0], Scur[i][d0 + 1], Scur[i][d0 + 2], b0, b1, b2,
                       w.com_vc[h], w.gam_vc[h], Snxt[i][d0], Snxt[i][d0 + 1], Snxt[i][d0 + 2]);
            }
        }
        std::memcpy(Scur, Snxt, sizeof(Scur));
    }

    // Stage 1 (K2=3 weight-tied ticks)
    for (int k = 0; k < kK2; ++k) {
        RunStage(w.st[1], Scur, S0, ops, Snxt);
        std::memcpy(Scur, Snxt, sizeof(Scur));
    }

    // Thin Policy Readout
    alignas(16) float M_glb[kD]{}, Z_fin[3][kD]{};
    static constexpr float kZInv[3] = {1.0f / 5.0f, 1.0f / 4.0f, 1.0f / 5.0f};
    int hot_idx = 0;
    float hot_val = nf[0][2];
    for (int i = 0; i < kN; ++i) {
        if (nf[i][2] > hot_val) { hot_val = nf[i][2]; hot_idx = i; }
        const int z = kSubZone[i];
        for (int d = 0; d < kD; ++d) {
            M_glb[d]    += Scur[i][d] * (1.0f / kN);
            Z_fin[z][d] += Scur[i][d] * kZInv[z];
        }
    }
    alignas(16) float pol_in[3 * kD + kPhase];
    std::memcpy(pol_in,          Scur[hot_idx],          kD * sizeof(float));
    std::memcpy(pol_in + kD,     Z_fin[kSubZone[hot_idx]], kD * sizeof(float));
    std::memcpy(pol_in + 2 * kD, M_glb,                  kD * sizeof(float));
    std::memcpy(pol_in + 3 * kD, ph,                     kPhase * sizeof(float));

    alignas(16) float pol_h[kPolHid];
    for (int j = 0; j < kPolHid; ++j) {
        pol_h[j] = silu(w.pol_proj_b[j] + neon_dot(w.pol_proj_w[j], pol_in, 3 * kD + kPhase));
    }
    for (int a = 0; a < kAct; ++a) {
        logits_out[a] = w.act_head_b[a] + neon_dot(w.act_head_w[a], pol_h, kPolHid);
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <weights.bin> <test_states.bin>\n", argv[0]);
        return 1;
    }
    MarsGridWeights w{};
    {
        std::ifstream f(argv[1], std::ios::binary);
        if (!f) throw std::runtime_error("Failed to open weights");
        f.read(reinterpret_cast<char*>(&w), sizeof(w));
    }

    int32_t n_cases = 0;
    std::ifstream tf(argv[2], std::ios::binary);
    if (!tf) throw std::runtime_error("Failed to open test states");
    tf.read(reinterpret_cast<char*>(&n_cases), sizeof(n_cases));

    struct TestCase {
        float nf[kN][kFin];
        float ops[kOps][kN][kN];
        float ph[kPhase];
        float ref_logits[kAct];
    };
    std::vector<TestCase> cases(static_cast<size_t>(n_cases));
    tf.read(reinterpret_cast<char*>(cases.data()), std::streamsize(cases.size() * sizeof(TestCase)));

    // 1. Exact C++ vs PyTorch Parity Check
    double max_err = 0.0;
    int top1_match = 0;
    float out[kAct];
    for (int c = 0; c < n_cases; ++c) {
        ForwardMarsGrid(w, cases[c].nf, cases[c].ops, cases[c].ph, out);
        int b_cpp = 0, b_ref = 0;
        for (int a = 0; a < kAct; ++a) {
            max_err = std::max(max_err, std::fabs(double(out[a]) - double(cases[c].ref_logits[a])));
            if (out[a] > out[b_cpp]) b_cpp = a;
            if (cases[c].ref_logits[a] > cases[c].ref_logits[b_ref]) b_ref = a;
        }
        if (b_cpp == b_ref) ++top1_match;
    }

    // 2. Microsecond Latency Benchmark (10,000 inferences on 1 M5 Max Super core)
    const int iters = 10000;
    for (int i = 0; i < 200; ++i) ForwardMarsGrid(w, cases[0].nf, cases[0].ops, cases[0].ph, out);
    volatile float sink = 0.0f;
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        ForwardMarsGrid(w, cases[i % n_cases].nf, cases[i % n_cases].ops, cases[i % n_cases].ph, out);
        sink += out[0];
    }
    const double us = 1e6 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / double(iters);
    (void)sink;

    std::printf("================================================================================\n");
    std::printf("MARS-GRID NATIVE C++20 / ARM64 NEON BENCHMARK (Apple M5 Max, 1 Core)\n");
    std::printf("  PyTorch Parity   : n=%d | Top1=%d/%d | max|dLogit|=%.2e -> [%s]\n",
                n_cases, top1_match, n_cases, max_err, (max_err < 1e-4 && top1_match == n_cases) ? "PASS" : "FAIL");
    std::printf("  1-Core Latency   : %.2f microseconds/state (%.4f ms | %.0f states/sec!)\n",
                us, us / 1000.0, 1e6 / us);
    std::printf("  vs Brute-Force AC: %.0fx faster than 87.67 ms AC brute-force!\n", 87670.0 / us);
    std::printf("================================================================================\n");
    return (max_err < 1e-4 && top1_match == n_cases) ? 0 : 1;
}
