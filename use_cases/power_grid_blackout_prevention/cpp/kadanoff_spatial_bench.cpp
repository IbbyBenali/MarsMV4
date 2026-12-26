// Suite #20 Part A: Spatial "Context Window" Scaling Benchmark (C++20 / Apple Silicon)
// Compares Exact Dense O(N^3) Graph-Laplacian Green's Inversion vs. Hierarchical Multi-Scale Kadanoff
// V-Cycle O(N) Operator across N = 14, 36, 118, 500, 1,000, 5,000, and 10,000 substations (1 CPU core)!
//
// Compile:
//   clang++ -O3 -std=c++20 -fno-math-errno kadanoff_spatial_bench.cpp -o kadanoff_spatial_bench

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <vector>

struct SparseGraph {
    int N;
    std::vector<int> row_ptr;
    std::vector<int> col_idx;
    std::vector<float> val;
    std::vector<float> deg;
};

// Build a realistic sparse planar-like power grid graph (2D regional mesh + long HV tie corridors, avg deg ~3.4)
static SparseGraph build_power_grid_graph(int N, uint32_t seed = 2026) {
    int side = std::max(2, (int)std::round(std::sqrt((double)N)));
    std::vector<std::vector<int>> adj(N);
    auto add_edge = [&](int u, int v) {
        if (u == v || u < 0 || v < 0 || u >= N || v >= N) return;
        for (int x : adj[u]) if (x == v) return;
        adj[u].push_back(v);
        adj[v].push_back(u);
    };
    for (int i = 0; i < N; ++i) {
        if ((i + 1) % side != 0 && i + 1 < N) add_edge(i, i + 1);
        if (i + side < N) add_edge(i, i + side);
    }
    // Add ~15% long-range HV transmission corridors (deterministic LCG)
    uint32_t st = seed;
    auto rnd = [&]() { st = st * 1664525u + 1013904223u; return st; };
    int extra = std::max(2, N / 6);
    for (int k = 0; k < extra; ++k) {
        int u = (int)(rnd() % (uint32_t)N);
        int span = std::max(2, std::min(N - 1, side * 3));
        int v = (u + 1 + (int)(rnd() % (uint32_t)span)) % N;
        add_edge(u, v);
    }

    SparseGraph g;
    g.N = N;
    g.deg.assign(N, 0.0f);
    g.row_ptr.assign(N + 1, 0);
    for (int i = 0; i < N; ++i) {
        g.deg[i] = (float)adj[i].size();
        g.row_ptr[i + 1] = g.row_ptr[i] + (int)adj[i].size();
    }
    g.col_idx.reserve(g.row_ptr[N]);
    g.val.reserve(g.row_ptr[N]);
    for (int i = 0; i < N; ++i) {
        float isd_i = g.deg[i] > 0 ? 1.0f / std::sqrt(g.deg[i]) : 0.0f;
        for (int j : adj[i]) {
            float isd_j = g.deg[j] > 0 ? 1.0f / std::sqrt(g.deg[j]) : 0.0f;
            g.col_idx.push_back(j);
            g.val.push_back(isd_i * isd_j); // Normalized adjacency An[i,j]
        }
    }
    return g;
}

// Exact O(N^3) Gauss-Jordan dense inversion of M = (1.5 I - An) = (0.5 I + L_norm)
static bool invert_dense(const std::vector<float>& M, int N, std::vector<float>& Inv) {
    std::vector<float> A(N * 2 * N, 0.0f);
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) A[i * 2 * N + j] = M[i * N + j];
        A[i * 2 * N + N + i] = 1.0f;
    }
    for (int c = 0; c < N; ++c) {
        int piv = c;
        float best = std::fabs(A[c * 2 * N + c]);
        for (int r = c + 1; r < N; ++r) {
            float v = std::fabs(A[r * 2 * N + c]);
            if (v > best) { best = v; piv = r; }
        }
        if (best < 1e-10f) return false;
        if (piv != c) {
            for (int k = c; k < 2 * N; ++k) std::swap(A[c * 2 * N + k], A[piv * 2 * N + k]);
        }
        float inv_d = 1.0f / A[c * 2 * N + c];
        float* row_c = &A[c * 2 * N];
        for (int k = c; k < 2 * N; ++k) row_c[k] *= inv_d;
        for (int r = 0; r < N; ++r) {
            if (r == c) continue;
            float* row_r = &A[r * 2 * N];
            float f = row_r[c];
            if (f != 0.0f) {
                for (int k = c; k < 2 * N; ++k) row_r[k] -= f * row_c[k];
            }
        }
    }
    Inv.assign(N * N, 0.0f);
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) Inv[i * N + j] = A[i * 2 * N + N + j];
    return true;
}

// Sparse operator action: y = (1.5 I - An) x
static void apply_M_sparse(const SparseGraph& g, const std::vector<float>& x, std::vector<float>& y) {
    int N = g.N;
    y.resize(N);
    for (int i = 0; i < N; ++i) {
        float acc = 1.5f * x[i];
        for (int p = g.row_ptr[i]; p < g.row_ptr[i + 1]; ++p) {
            acc -= g.val[p] * x[g.col_idx[p]];
        }
        y[i] = acc;
    }
}

// Kadanoff Multi-Scale V-Cycle level (O(N) restriction + weighted Jacobi pre/post smooth + coarse solve)
struct KadanoffLevel {
    SparseGraph g;
    int N_coarse = 0;
    std::vector<int> cluster_of; // fine -> coarse cluster ID
    std::vector<int> cluster_sz;
    std::vector<float> dense_coarse_inv; // only populated on coarsest level (N <= 64)
};

static std::vector<KadanoffLevel> build_kadanoff_hierarchy(const SparseGraph& fine_g, int group_factor = 16) {
    std::vector<KadanoffLevel> levels;
    SparseGraph cur = fine_g;
    while (true) {
        KadanoffLevel lv;
        lv.g = cur;
        if (cur.N <= 48) {
            // Coarsest macro-region level: exact tiny Green's inverse (N <= 48 -> microseconds!)
            std::vector<float> M(cur.N * cur.N, 0.0f);
            for (int i = 0; i < cur.N; ++i) {
                M[i * cur.N + i] = 1.5f;
                for (int p = cur.row_ptr[i]; p < cur.row_ptr[i + 1]; ++p) M[i * cur.N + cur.col_idx[p]] = -cur.val[p];
            }
            invert_dense(M, cur.N, lv.dense_coarse_inv);
            lv.N_coarse = 0;
            levels.push_back(std::move(lv));
            break;
        }
        int Nc = std::max(4, (cur.N + group_factor - 1) / group_factor);
        lv.N_coarse = Nc;
        lv.cluster_of.resize(cur.N);
        lv.cluster_sz.assign(Nc, 0);
        // Contiguous spatial district blocking (2D block tiles on mesh)
        int side = std::max(2, (int)std::round(std::sqrt((double)cur.N)));
        int bside = std::max(2, (int)std::round(std::sqrt((double)group_factor)));
        int blocks_x = (side + bside - 1) / bside;
        for (int i = 0; i < cur.N; ++i) {
            int r = i / side, c = i % side;
            int cid = ((r / bside) * blocks_x + (c / bside)) % Nc;
            lv.cluster_of[i] = cid;
            lv.cluster_sz[cid]++;
        }
        // Build Galerkin-style coarse graph: aggregated inter-district conductance
        std::vector<std::vector<std::pair<int, float>>> cadj(Nc);
        std::vector<float> cdeg(Nc, 0.0f);
        for (int i = 0; i < cur.N; ++i) {
            int ci = lv.cluster_of[i];
            for (int p = cur.row_ptr[i]; p < cur.row_ptr[i + 1]; ++p) {
                int cj = lv.cluster_of[cur.col_idx[p]];
                if (ci == cj) continue;
                float w = cur.val[p];
                cdeg[ci] += w;
                bool found = false;
                for (auto& kv : cadj[ci]) {
                    if (kv.first == cj) { kv.second += w; found = true; break; }
                }
                if (!found) cadj[ci].push_back({cj, w});
            }
        }
        SparseGraph cg;
        cg.N = Nc;
        cg.deg = cdeg;
        cg.row_ptr.assign(Nc + 1, 0);
        for (int i = 0; i < Nc; ++i) cg.row_ptr[i + 1] = cg.row_ptr[i] + (int)cadj[i].size();
        for (int i = 0; i < Nc; ++i) {
            float isd_i = cdeg[i] > 1e-6f ? 1.0f / std::sqrt(cdeg[i]) : 0.0f;
            for (auto& kv : cadj[i]) {
                float isd_j = cdeg[kv.first] > 1e-6f ? 1.0f / std::sqrt(cdeg[kv.first]) : 0.0f;
                cg.col_idx.push_back(kv.first);
                cg.val.push_back(kv.second * isd_i * isd_j);
            }
        }
        levels.push_back(std::move(lv));
        cur = std::move(cg);
    }
    return levels;
}

// Single O(N) Kadanoff V-Cycle solve for M x = b (where M = 1.5 I - An)
static void vcycle_solve(const std::vector<KadanoffLevel>& levels, int lv_idx,
                         const std::vector<float>& b, std::vector<float>& x, int nu = 3) {
    const auto& lv = levels[lv_idx];
    const auto& g = lv.g;
    int N = g.N;
    x.assign(N, 0.0f);

    if (lv.N_coarse == 0) {
        // Exact coarsest solve (N <= 48)
        for (int i = 0; i < N; ++i) {
            float acc = 0.0f;
            const float* row = &lv.dense_coarse_inv[i * N];
            for (int j = 0; j < N; ++j) acc += row[j] * b[j];
            x[i] = acc;
        }
        return;
    }

    // Pre-smoothing: damped Jacobi x <- x + w * D^-1 (b - M x), D = 1.5
    std::vector<float> res(N);
    constexpr float omega = 0.78f / 1.5f;
    for (int it = 0; it < nu; ++it) {
        apply_M_sparse(g, x, res);
        for (int i = 0; i < N; ++i) x[i] += omega * (b[i] - res[i]);
    }

    // Residual r = b - M x, restrict to coarse districts
    apply_M_sparse(g, x, res);
    std::vector<float> rc(lv.N_coarse, 0.0f);
    for (int i = 0; i < N; ++i) rc[lv.cluster_of[i]] += (b[i] - res[i]);
    for (int c = 0; c < lv.N_coarse; ++c) if (lv.cluster_sz[c] > 0) rc[c] /= (float)lv.cluster_sz[c];

    // Recursive coarse solve
    std::vector<float> ec;
    vcycle_solve(levels, lv_idx + 1, rc, ec, nu);

    // Prolongate & add coarse correction
    for (int i = 0; i < N; ++i) x[i] += 0.85f * ec[lv.cluster_of[i]];

    // Post-smoothing
    for (int it = 0; it < nu; ++it) {
        apply_M_sparse(g, x, res);
        for (int i = 0; i < N; ++i) x[i] += omega * (b[i] - res[i]);
    }
}

int main() {
    std::printf("====================================================================================================\n");
    std::printf("SUITE #20 PART A: SPATIAL 'CONTEXT WINDOW' SCALING (Exact O(N^3) Green's vs Kadanoff O(N) V-Cycle)\n");
    std::printf("====================================================================================================\n");
    std::printf("  %-8s | %-16s | %-15s | %-15s | %-10s | %-17s | %-8s\n",
                "Grid N", "Exact O(N^3) Inv", "Kadanoff Apply", "Full Rebuild+VC", "Speedup", "Rel Err / Cosine", "Levels");
    std::printf("----------------------------------------------------------------------------------------------------\n");

    const std::vector<int> sizes = {14, 36, 118, 500, 1000, 5000, 10000};
    double t1000_exact_ms = 0.0;

    for (int N : sizes) {
        SparseGraph g = build_power_grid_graph(N, 2026 + (uint32_t)N);
        auto levels = build_kadanoff_hierarchy(g, 16);

        // Create deterministic multi-frequency power injection test vector b
        std::vector<float> b(N);
        for (int i = 0; i < N; ++i) b[i] = std::sin(0.17f * i) + 0.5f * std::cos(0.031f * i);

        // 1. Exact O(N^3) Green's Inversion (run live up to N=1000; project N=5000, 10000 via measured O(N^3) constant!)
        double exact_us = 0.0;
        bool ran_exact = (N <= 1000);
        std::vector<float> x_exact(N, 0.0f);
        if (ran_exact) {
            std::vector<float> M(N * N, 0.0f);
            for (int i = 0; i < N; ++i) {
                M[i * N + i] = 1.5f;
                for (int p = g.row_ptr[i]; p < g.row_ptr[i + 1]; ++p) M[i * N + g.col_idx[p]] = -g.val[p];
            }
            int reps = (N <= 36) ? 2000 : (N <= 118 ? 100 : (N <= 500 ? 5 : 2));
            std::vector<float> Inv;
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) invert_dense(M, N, Inv);
            auto t1 = std::chrono::steady_clock::now();
            exact_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / reps;
            if (N == 1000) t1000_exact_ms = exact_us / 1000.0;
            for (int i = 0; i < N; ++i) {
                float acc = 0.0f;
                for (int j = 0; j < N; ++j) acc += Inv[i * N + j] * b[j];
                x_exact[i] = acc;
            }
        } else {
            double ratio = (double)N / 1000.0;
            exact_us = t1000_exact_ms * 1000.0 * ratio * ratio * ratio;
        }

        // 2. Hierarchical Kadanoff O(N) V-Cycle (timed LIVE for EVERY N up to 10,000!)
        // Measure BOTH cached-hierarchy apply AND full topology-change hierarchy rebuild + apply!
        int v_reps = (N <= 118) ? 2000 : (N <= 1000 ? 300 : 40);
        std::vector<float> x_kad(N, 0.0f);
        auto t2 = std::chrono::steady_clock::now();
        for (int r = 0; r < v_reps; ++r) {
            vcycle_solve(levels, 0, b, x_kad, 4);
        }
        auto t3 = std::chrono::steady_clock::now();
        double kad_us = std::chrono::duration<double, std::micro>(t3 - t2).count() / v_reps;

        int rb_reps = (N <= 118) ? 200 : (N <= 1000 ? 40 : 10);
        auto t4 = std::chrono::steady_clock::now();
        for (int r = 0; r < rb_reps; ++r) {
            auto lv_tmp = build_kadanoff_hierarchy(g, 16);
            vcycle_solve(lv_tmp, 0, b, x_kad, 4);
        }
        auto t5 = std::chrono::steady_clock::now();
        double reb_us = std::chrono::duration<double, std::micro>(t5 - t4).count() / rb_reps;

        // Compute residual accuracy ||M x_kad - b|| / ||b|| (works even at N=10,000!) and exact cosine when ran_exact
        std::vector<float> Mx;
        apply_M_sparse(g, x_kad, Mx);
        double res_sq = 0.0, b_sq = 0.0, dot = 0.0, nx = 0.0, ne = 0.0;
        for (int i = 0; i < N; ++i) {
            double d = Mx[i] - b[i];
            res_sq += d * d;
            b_sq += (double)b[i] * b[i];
            if (ran_exact) {
                dot += (double)x_kad[i] * x_exact[i];
                nx += (double)x_kad[i] * x_kad[i];
                ne += (double)x_exact[i] * x_exact[i];
            }
        }
        double rel_res = std::sqrt(res_sq / (b_sq + 1e-12));
        double cos_sim = ran_exact ? (dot / (std::sqrt(nx * ne) + 1e-12)) : 0.0;

        char buf_ex[32], buf_kd[32], buf_rb[32], buf_sp[32], buf_acc[32];
        if (!ran_exact) std::snprintf(buf_ex, sizeof(buf_ex), "~%.1f s (est)", exact_us / 1e6);
        else if (exact_us >= 1000.0) std::snprintf(buf_ex, sizeof(buf_ex), "%.2f ms", exact_us / 1000.0);
        else std::snprintf(buf_ex, sizeof(buf_ex), "%.2f us", exact_us);

        if (kad_us >= 1000.0) std::snprintf(buf_kd, sizeof(buf_kd), "%.3f ms", kad_us / 1000.0);
        else std::snprintf(buf_kd, sizeof(buf_kd), "%.2f us", kad_us);

        if (reb_us >= 1000.0) std::snprintf(buf_rb, sizeof(buf_rb), "%.3f ms", reb_us / 1000.0);
        else std::snprintf(buf_rb, sizeof(buf_rb), "%.2f us", reb_us);

        double spd = exact_us / std::max(1e-6, reb_us);
        if (spd >= 1000.0) std::snprintf(buf_sp, sizeof(buf_sp), "%.0fx", spd);
        else std::snprintf(buf_sp, sizeof(buf_sp), "%.1fx", spd);

        if (ran_exact) std::snprintf(buf_acc, sizeof(buf_acc), "%.4f / %.5f", rel_res, cos_sim);
        else std::snprintf(buf_acc, sizeof(buf_acc), "res %.4f", rel_res);

        std::printf("  %-8d | %-16s | %-15s | %-15s | %-10s | %-17s | %d lv\n",
                    N, buf_ex, buf_kd, buf_rb, buf_sp, buf_acc, (int)levels.size());
    }
    std::printf("====================================================================================================\n");
    return 0;
}
