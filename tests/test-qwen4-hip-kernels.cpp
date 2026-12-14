// Numerical verification suite for Qwen4 gfx1100 (HIP/RDNA3) kernels against GGML CPU reference.
// Validates max_abs_err < 1e-3 for:
//   1. Gated DeltaNet (S_v=128, H_k=16, H_v=32, decode n_tokens=1..8, multi-seq, prefill n_tokens=64,512)
//   2. Fused build_norm_gated (RMS_NORM -> MUL -> VIEW(strided z_2d) -> SIGMOID -> MUL)
//   3. QSA Sparse FlashAttention (q8_0 & q4_0 KV cache, DKQ=128/256, n_kv=8192, n_kv_max=2048)
//   4. Dense MUL_MAT (Q3_K & Q4_K, n_tokens=1,3,8,16 covering MMVQ 2-row & WMMA mmq-few)
//   5. MoE MUL_MAT_ID (Q3_K & Q4_K, 256 experts, top-8, gate/up K-split & down row-split, n_tokens=1..64)
//   6. BF16 MUL_MAT (ssm_beta_alpha_cat & hc_down_inject shapes)
//   7. DSV4_HC_PRE (gated) & DSV4_HC_POST (sigmoid*2 gate)

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

namespace {

constexpr float MAX_ABS_ERR_TOL = 1e-3f;

void fill_random_f32(std::vector<float> & dst, std::mt19937 & rng, float lo = -1.0f, float hi = 1.0f) {
    std::uniform_real_distribution<float> dist(lo, hi);
    for (float & v : dst) {
        v = dist(rng);
    }
}

void set_tensor_f32(ggml_tensor * t, const std::vector<float> & src) {
    GGML_ASSERT(ggml_nbytes(t) == src.size() * sizeof(float));
    ggml_backend_tensor_set(t, src.data(), 0, ggml_nbytes(t));
}

void set_tensor_bf16(ggml_tensor * t, const std::vector<float> & src) {
    GGML_ASSERT(ggml_nelements(t) == (int64_t) src.size());
    std::vector<ggml_bf16_t> buf(src.size());
    ggml_fp32_to_bf16_row(src.data(), buf.data(), (int64_t) src.size());
    ggml_backend_tensor_set(t, buf.data(), 0, buf.size() * sizeof(ggml_bf16_t));
}

void set_tensor_quantized(ggml_tensor * t, const std::vector<float> & src_f32) {
    GGML_ASSERT(ggml_nelements(t) == (int64_t) src_f32.size());
    std::vector<uint8_t> qbuf(ggml_nbytes(t));
    ggml_quantize_chunk(t->type, src_f32.data(), qbuf.data(), 0,
                        ggml_nrows(t), t->ne[0], nullptr);
    ggml_backend_tensor_set(t, qbuf.data(), 0, qbuf.size());
}

float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    GGML_ASSERT(a.size() == b.size());
    float max_err = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const float err = std::fabs(a[i] - b[i]);
        if (std::isnan(err) || err > max_err) {
            max_err = err;
        }
    }
    return max_err;
}

bool run_and_compare(
        ggml_backend_t gpu,
        ggml_backend_t cpu,
        ggml_cgraph * gf,
        ggml_tensor * dst,
        const char * label,
        const std::vector<std::pair<ggml_tensor *, std::vector<float>>> & f32_inputs,
        const std::vector<std::pair<ggml_tensor *, std::vector<float>>> & quant_inputs,
        const std::vector<std::pair<ggml_tensor *, std::vector<int32_t>>> & i32_inputs = {},
        const std::vector<std::pair<ggml_tensor *, std::vector<ggml_fp16_t>>> & f16_inputs = {},
        const std::vector<std::pair<ggml_tensor *, std::vector<float>>> & bf16_inputs = {},
        const std::vector<std::pair<ggml_tensor *, const std::vector<uint8_t> *>> & raw_inputs = {}) {
    auto reset_tensor_alloc = [](ggml_tensor * t) {
        if (t) {
            t->buffer = nullptr;
            t->data = nullptr;
        }
    };
    auto alloc_and_run = [&](ggml_backend_t backend, std::vector<float> & out) {
        const int n_nodes = ggml_graph_n_nodes(gf);
        for (int i = 0; i < n_nodes; ++i) {
            ggml_tensor * node = ggml_graph_node(gf, i);
            reset_tensor_alloc(node);
            reset_tensor_alloc(node->view_src);
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                reset_tensor_alloc(node->src[j]);
                if (node->src[j]) {
                    reset_tensor_alloc(node->src[j]->view_src);
                }
            }
        }
        for (const auto & [t, v] : f32_inputs)   { reset_tensor_alloc(t); }
        for (const auto & [t, v] : quant_inputs) { reset_tensor_alloc(t); }
        for (const auto & [t, v] : i32_inputs)   { reset_tensor_alloc(t); }
        for (const auto & [t, v] : f16_inputs)   { reset_tensor_alloc(t); }
        for (const auto & [t, v] : bf16_inputs)  { reset_tensor_alloc(t); }
        for (const auto & [t, q] : raw_inputs)   { reset_tensor_alloc(t); }
        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        if (!ggml_gallocr_alloc_graph(alloc, gf)) {
            fprintf(stderr, "[FAIL] %s: gallocr failed\n", label);
            ggml_gallocr_free(alloc);
            return false;
        }
        for (const auto & [t, v] : f32_inputs) {
            set_tensor_f32(t, v);
        }
        for (const auto & [t, v] : quant_inputs) {
            set_tensor_quantized(t, v);
        }
        for (const auto & [t, v] : i32_inputs) {
            ggml_backend_tensor_set(t, v.data(), 0, v.size() * sizeof(int32_t));
        }
        for (const auto & [t, v] : f16_inputs) {
            ggml_backend_tensor_set(t, v.data(), 0, v.size() * sizeof(ggml_fp16_t));
        }
        for (const auto & [t, v] : bf16_inputs) {
            set_tensor_bf16(t, v);
        }
        for (const auto & [t, qbuf] : raw_inputs) {
            GGML_ASSERT(ggml_nbytes(t) == qbuf->size());
            ggml_backend_tensor_set(t, qbuf->data(), 0, qbuf->size());
        }
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "[FAIL] %s: graph_compute failed\n", label);
            ggml_gallocr_free(alloc);
            return false;
        }
        out.resize(ggml_nelements(dst));
        ggml_backend_tensor_get(dst, out.data(), 0, ggml_nbytes(dst));
        ggml_gallocr_free(alloc);
        return true;
    };

    std::vector<float> ref_out, gpu_out;
    if (!alloc_and_run(cpu, ref_out) || !alloc_and_run(gpu, gpu_out)) {
        return false;
    }

    const float err = max_abs_diff(ref_out, gpu_out);
    if (std::isnan(err) || err > 0.5f) {
        int printed = 0;
        for (size_t k = 0; k < ref_out.size() && printed < 8; ++k) {
            if (std::isnan(gpu_out[k]) || std::fabs(ref_out[k] - gpu_out[k]) > 0.5f) {
                printf("  MISMATCH idx=%zu (r=%lld, c=%lld): ref=%.6f gpu=%.6f\n",
                       k, (long long)(k % dst->ne[0]), (long long)(k / dst->ne[0]), ref_out[k], gpu_out[k]);
                printed++;
            }
        }
    }
    const bool ok = !std::isnan(err) && err < MAX_ABS_ERR_TOL;
    printf("[%s] %-62s max_abs_err = %.6e (tol %.1e)\n",
           ok ? "PASS" : "FAIL", label, err, MAX_ABS_ERR_TOL);
    return ok;
}

bool test_gated_delta_net(ggml_backend_t gpu, ggml_backend_t cpu, std::mt19937 & rng, int64_t n_tokens, int64_t n_seqs) {
    const int64_t S_v = 128;
    const int64_t H_k = 16;
    const int64_t H_v = 32;

    ggml_init_params ip = { 64 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * q     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, H_k, n_tokens, n_seqs);
    ggml_tensor * k     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, H_k, n_tokens, n_seqs);
    ggml_tensor * v     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, H_v, n_tokens, n_seqs);
    ggml_tensor * g     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,   H_v, n_tokens, n_seqs);
    ggml_tensor * beta  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,   H_v, n_tokens, n_seqs);
    ggml_tensor * state = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, S_v, H_v,      n_seqs);

    ggml_tensor * dst = ggml_gated_delta_net_ext(ctx, q, k, v, g, beta, state, nullptr, nullptr, nullptr, nullptr, false);
    ggml_cgraph * gf  = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst);

    std::vector<float> q_v(ggml_nelements(q));
    std::vector<float> k_v(ggml_nelements(k));
    std::vector<float> v_v(ggml_nelements(v));
    std::vector<float> g_v(ggml_nelements(g));
    std::vector<float> b_v(ggml_nelements(beta));
    std::vector<float> s_v(ggml_nelements(state));

    fill_random_f32(q_v, rng, -0.25f, 0.25f);
    fill_random_f32(k_v, rng, -0.25f, 0.25f);
    fill_random_f32(v_v, rng, -0.50f, 0.50f);
    fill_random_f32(g_v, rng, -1.50f, -0.05f);
    fill_random_f32(b_v, rng,  0.01f,  0.99f);
    fill_random_f32(s_v, rng, -0.10f,  0.10f);

    char label[96];
    snprintf(label, sizeof(label), "GatedDeltaNet (n_tokens=%lld, n_seqs=%lld)", (long long) n_tokens, (long long) n_seqs);

    const bool ok = run_and_compare(
        gpu, cpu, gf, dst, label,
        {{q, q_v}, {k, k_v}, {v, v_v}, {g, g_v}, {beta, b_v}, {state, s_v}},
        {});

    ggml_free(ctx);
    return ok;
}

bool test_build_norm_gated(ggml_backend_t gpu, ggml_backend_t cpu, std::mt19937 & rng, int64_t n_tokens) {
    const int64_t head_v_dim  = 128;
    const int64_t num_v_heads = 32;
    const int64_t n_qkv       = 4096;
    const int64_t n_z         = head_v_dim * num_v_heads;

    ggml_init_params ip = { 32 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * output = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_v_dim, num_v_heads, n_tokens, 1);
    ggml_tensor * weight = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, head_v_dim);
    ggml_tensor * qkvz   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_qkv + n_z, n_tokens);

    ggml_tensor * z = ggml_view_2d(ctx, qkvz, n_z, n_tokens, qkvz->nb[1], (size_t) n_qkv * sizeof(float));
    ggml_tensor * z_2d = ggml_view_4d(ctx, z, head_v_dim, num_v_heads, n_tokens, 1,
            head_v_dim * sizeof(float), z->nb[1], z->nb[1] * n_tokens, 0);

    ggml_tensor * norm   = ggml_rms_norm(ctx, output, 1e-6f);
    ggml_tensor * norm_w = ggml_mul(ctx, norm, weight);
    ggml_tensor * gated  = ggml_sigmoid(ctx, z_2d);
    ggml_tensor * dst    = ggml_mul(ctx, norm_w, gated);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst);

    std::vector<float> out_v(ggml_nelements(output));
    std::vector<float> w_v(ggml_nelements(weight));
    std::vector<float> qkvz_v(ggml_nelements(qkvz));
    fill_random_f32(out_v,  rng, -1.0f, 1.0f);
    fill_random_f32(w_v,    rng,  0.5f, 1.5f);
    fill_random_f32(qkvz_v, rng, -2.0f, 2.0f);

    char label[96];
    snprintf(label, sizeof(label), "Fused GDN norm_gated strided z (n_tokens=%lld)", (long long) n_tokens);

    const bool ok = run_and_compare(
        gpu, cpu, gf, dst, label,
        {{output, out_v}, {weight, w_v}, {qkvz, qkvz_v}},
        {});

    ggml_free(ctx);
    return ok;
}

bool test_qsa_sparse_fattn(
        ggml_backend_t gpu, ggml_backend_t cpu, std::mt19937 & rng,
        ggml_type kv_type, int64_t DKQ, int64_t n_q, int64_t n_kv) {
    const int64_t DV       = DKQ;
    const int64_t H_q      = 32;
    const int64_t H_kv     = 2;
    const int64_t n_kv_max = 2048;

    ggml_init_params ip = { 64 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * q    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, DKQ, n_q,  H_q,  1);
    ggml_tensor * k    = ggml_new_tensor_4d(ctx, kv_type,       DKQ, n_kv, H_kv, 1);
    ggml_tensor * v    = ggml_new_tensor_4d(ctx, kv_type,       DV,  n_kv, H_kv, 1);
    ggml_tensor * mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, n_q, 1,    1);

    ggml_tensor * dst = ggml_flash_attn_ext(ctx, q, k, v, mask, 1.0f / std::sqrt((float) DKQ), 0.0f, 0.0f);
    ggml_prec_set_acc(dst, GGML_PREC_F32);
    ggml_flash_attn_ext_set_n_kv_max(dst, (int32_t) n_kv_max);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst);

    std::vector<float> q_v(ggml_nelements(q));
    std::vector<float> k_v(ggml_nelements(k));
    std::vector<float> v_v(ggml_nelements(v));
    fill_random_f32(q_v, rng, -0.5f, 0.5f);
    fill_random_f32(k_v, rng, -0.5f, 0.5f);
    fill_random_f32(v_v, rng, -0.5f, 0.5f);

    std::vector<ggml_fp16_t> mask_v(ggml_nelements(mask), ggml_fp32_to_fp16(-INFINITY));
    for (int64_t iq = 0; iq < n_q; ++iq) {
        for (int64_t ik = 0; ik < n_kv_max; ++ik) {
            const int64_t sel_idx = (ik * (n_kv / n_kv_max) + iq) % n_kv;
            mask_v[iq * n_kv + sel_idx] = ggml_fp32_to_fp16(0.0f);
        }
    }

    char label[96];
    snprintf(label, sizeof(label), "QSA Sparse FAttn %s (D=%lld, n_q=%lld, n_kv=%lld)",
             ggml_type_name(kv_type), (long long) DKQ, (long long) n_q, (long long) n_kv);

    const bool ok = run_and_compare(
        gpu, cpu, gf, dst, label,
        {{q, q_v}},
        {{k, k_v}, {v, v_v}},
        {},
        {{mask, mask_v}});

    ggml_free(ctx);
    return ok;
}

bool test_mul_mat_q(ggml_backend_t gpu, ggml_backend_t cpu, std::mt19937 & rng, ggml_type wtype, int64_t n_tokens) {
    const int64_t n_embd = 2048;
    const int64_t n_out  = 512;

    ggml_init_params ip = { 32 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * w   = ggml_new_tensor_2d(ctx, wtype,         n_embd, n_out);
    ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_tensor * dst = ggml_mul_mat(ctx, w, x);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst);

    std::vector<float> w_v(ggml_nelements(w));
    std::vector<float> x_v(ggml_nelements(x));
    fill_random_f32(w_v, rng, -0.25f, 0.25f);
    fill_random_f32(x_v, rng, -0.50f, 0.50f);

    char label[96];
    snprintf(label, sizeof(label), "MUL_MAT %s (2048x512, n_tokens=%lld)", ggml_type_name(wtype), (long long) n_tokens);

    const bool ok = run_and_compare(
        gpu, cpu, gf, dst, label,
        {{x, x_v}},
        {{w, w_v}});

    ggml_free(ctx);
    return ok;
}

bool test_mul_mat_id_suite(
        ggml_backend_t gpu, ggml_backend_t cpu, std::mt19937 & rng,
        ggml_type wtype, int64_t n_in, int64_t n_out, const std::vector<int64_t> & n_tokens_list, const char * role) {
    const int64_t n_exp  = 256;
    const int64_t n_used = 8;

    // Quantize the 256-expert tensor once per (wtype, n_in, n_out) and reuse across batch sizes.
    std::vector<uint8_t> w_qbuf;
    {
        ggml_init_params qip = { 4 * 1024 * 1024, nullptr, true };
        ggml_context * qctx = ggml_init(qip);
        ggml_tensor * w_tmpl = ggml_new_tensor_3d(qctx, wtype, n_in, n_out, n_exp);
        std::vector<float> w_v(ggml_nelements(w_tmpl));
        fill_random_f32(w_v, rng, -0.25f, 0.25f);
        w_qbuf.resize(ggml_nbytes(w_tmpl));
        ggml_quantize_chunk(wtype, w_v.data(), w_qbuf.data(), 0, ggml_nrows(w_tmpl), n_in, nullptr);
        ggml_free(qctx);
    }

    bool all_ok = true;
    std::uniform_int_distribution<int32_t> edist(0, (int32_t) n_exp - 1);

    for (int64_t n_tokens : n_tokens_list) {
        ggml_init_params ip = { 64 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);

        ggml_tensor * w   = ggml_new_tensor_3d(ctx, wtype,         n_in,   n_out, n_exp);
        ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_in,   1,     n_tokens);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tokens);
        ggml_tensor * dst = ggml_mul_mat_id(ctx, w, x, ids);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, dst);

        std::vector<float> x_v(ggml_nelements(x));
        fill_random_f32(x_v, rng, -0.50f, 0.50f);

        std::vector<int32_t> ids_v(ggml_nelements(ids));
        std::vector<int32_t> exp_pool(n_exp);
        for (int64_t e = 0; e < n_exp; ++e) {
            exp_pool[e] = (int32_t) e;
        }
        for (int64_t t = 0; t < n_tokens; ++t) {
            std::shuffle(exp_pool.begin(), exp_pool.end(), rng);
            for (int64_t k = 0; k < n_used; ++k) {
                ids_v[t * n_used + k] = exp_pool[k];
            }
        }

        char label[96];
        snprintf(label, sizeof(label), "MUL_MAT_ID %s %s (%lld->%lld, n_tokens=%lld)",
                 ggml_type_name(wtype), role, (long long) n_in, (long long) n_out, (long long) n_tokens);

        all_ok &= run_and_compare(
            gpu, cpu, gf, dst, label,
            {{x, x_v}},
            {},
            {{ids, ids_v}},
            {},
            {},
            {{w, &w_qbuf}});

        ggml_free(ctx);
    }

    return all_ok;
}

bool test_mul_mat_bf16(ggml_backend_t gpu, ggml_backend_t cpu, std::mt19937 & rng, int64_t n_in, int64_t n_out, int64_t n_tokens, bool round_x_bf16 = false) {
    ggml_init_params ip = { 32 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * w   = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, n_in, n_out);
    ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  n_in, n_tokens);
    ggml_tensor * dst = ggml_mul_mat(ctx, w, x);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst);

    std::vector<float> w_v(ggml_nelements(w));
    std::vector<float> x_v(ggml_nelements(x));
    fill_random_f32(w_v, rng, -0.25f, 0.25f);
    fill_random_f32(x_v, rng, -0.50f, 0.50f);
    if (round_x_bf16) {
        std::vector<ggml_bf16_t> tmp(x_v.size());
        ggml_fp32_to_bf16_row(x_v.data(), tmp.data(), (int64_t) x_v.size());
        ggml_bf16_to_fp32_row(tmp.data(), x_v.data(), (int64_t) x_v.size());
    }

    char label[112];
    snprintf(label, sizeof(label), "MUL_MAT BF16%s (%lldx%lld, n_tokens=%lld)",
             round_x_bf16 ? " [mmvf exact]" : "",
             (long long) n_in, (long long) n_out, (long long) n_tokens);

    const bool ok = run_and_compare(
        gpu, cpu, gf, dst, label,
        {{x, x_v}},
        {},
        {},
        {},
        {{w, w_v}});

    ggml_free(ctx);
    return ok;
}

bool test_shexp_gate_add(ggml_backend_t gpu, ggml_backend_t cpu, std::mt19937 & rng, int64_t n_tokens) {
    ggml_init_params ip = { 32 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * w     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, 1);
    ggml_tensor * cur   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, n_tokens);
    ggml_tensor * moe   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, n_tokens);
    ggml_tensor * shexp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2048, n_tokens);

    ggml_tensor * gate = ggml_sigmoid(ctx, ggml_mul_mat(ctx, w, cur));
    ggml_tensor * dst  = ggml_add(ctx, moe, ggml_mul(ctx, shexp, gate));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst);

    std::vector<float> w_v(ggml_nelements(w));
    std::vector<float> cur_v(ggml_nelements(cur));
    std::vector<float> moe_v(ggml_nelements(moe));
    std::vector<float> shexp_v(ggml_nelements(shexp));
    fill_random_f32(w_v, rng, -0.25f, 0.25f);
    fill_random_f32(cur_v, rng, -0.5f, 0.5f);
    fill_random_f32(moe_v, rng, -0.5f, 0.5f);
    fill_random_f32(shexp_v, rng, -0.5f, 0.5f);

    char label[128];
    snprintf(label, sizeof(label), "Fused shexp gate+sig+mul+add (n_tokens=%lld)", (long long) n_tokens);
    const bool ok = run_and_compare(gpu, cpu, gf, dst, label,
        {{w, w_v}, {cur, cur_v}, {moe, moe_v}, {shexp, shexp_v}},
        {});

    ggml_free(ctx);
    return ok;
}

bool test_hc_down_scale_silu(ggml_backend_t gpu, ggml_backend_t cpu, std::mt19937 & rng, int64_t n_tokens, bool with_view) {
    ggml_init_params ip = { 32 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    const int64_t n_in  = with_view ? 8192 : 2048;
    const int64_t n_out = with_view ? 260 : 256;
    ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, n_in, n_out);
    ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  n_in, n_tokens);

    ggml_tensor * mm = ggml_scale(ctx, ggml_mul_mat(ctx, w, x), 0.25f);
    ggml_tensor * dst = nullptr;
    if (with_view) {
        ggml_tensor * lo_v   = ggml_view_2d(ctx, mm, 256, n_tokens, mm->nb[1], 0);
        ggml_tensor * inj_v  = ggml_view_2d(ctx, mm, 4,   n_tokens, mm->nb[1], 256 * sizeof(float));
        ggml_tensor * lo_sil = ggml_silu(ctx, lo_v);
        dst = ggml_concat(ctx, lo_sil, inj_v, 0);
    } else {
        dst = ggml_silu(ctx, mm);
    }

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst);

    std::vector<float> w_v(ggml_nelements(w));
    std::vector<float> x_v(ggml_nelements(x));
    fill_random_f32(w_v, rng, -0.2f, 0.2f);
    fill_random_f32(x_v, rng, -0.5f, 0.5f);
    {
        std::vector<ggml_bf16_t> tmp(x_v.size());
        ggml_fp32_to_bf16_row(x_v.data(), tmp.data(), (int64_t) x_v.size());
        ggml_bf16_to_fp32_row(tmp.data(), x_v.data(), (int64_t) x_v.size());
    }

    char label[128];
    snprintf(label, sizeof(label), "Fused hc down+scale+silu (%s, n_tokens=%lld)",
             with_view ? "view4" : "noview", (long long) n_tokens);
    const bool ok = run_and_compare(gpu, cpu, gf, dst, label, {{x, x_v}}, {}, {}, {}, {{w, w_v}});

    ggml_free(ctx);
    return ok;
}

bool test_dsv4_hc(ggml_backend_t gpu, ggml_backend_t cpu, std::mt19937 & rng, int64_t n_tokens) {
    const int64_t n_embd = 2048;
    const int64_t hc     = 4;
    bool ok = true;

    {
        ggml_init_params ip = { 32 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);

        ggml_tensor * x    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, hc, n_tokens);
        ggml_tensor * gate = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, hc, n_tokens);
        ggml_tensor * dst  = ggml_dsv4_hc_pre_gated(ctx, x, gate, 1.0f / (float) hc);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, dst);

        std::vector<float> x_v(ggml_nelements(x));
        std::vector<float> g_v(ggml_nelements(gate));
        fill_random_f32(x_v, rng, -1.0f, 1.0f);
        fill_random_f32(g_v, rng, -2.0f, 2.0f);

        char label[96];
        snprintf(label, sizeof(label), "DSV4_HC_PRE gated (n_tokens=%lld)", (long long) n_tokens);
        ok &= run_and_compare(gpu, cpu, gf, dst, label, {{x, x_v}, {gate, g_v}}, {});
        ggml_free(ctx);
    }

    {
        ggml_init_params ip = { 32 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);

        ggml_tensor * block_out = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens);
        ggml_tensor * residual  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, hc, n_tokens);
        ggml_tensor * inject    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hc, n_tokens);
        ggml_tensor * w         = ggml_scale(ctx, ggml_sigmoid(ctx, inject), 2.0f);
        ggml_tensor * dst       = ggml_dsv4_hc_post(ctx, block_out, residual, w, nullptr);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, dst);

        std::vector<float> b_v(ggml_nelements(block_out));
        std::vector<float> r_v(ggml_nelements(residual));
        std::vector<float> i_v(ggml_nelements(inject));
        fill_random_f32(b_v, rng, -1.0f, 1.0f);
        fill_random_f32(r_v, rng, -1.0f, 1.0f);
        fill_random_f32(i_v, rng, -2.0f, 2.0f);

        char label[96];
        snprintf(label, sizeof(label), "DSV4_HC_POST gated (n_tokens=%lld)", (long long) n_tokens);
        ok &= run_and_compare(gpu, cpu, gf, dst, label, {{block_out, b_v}, {residual, r_v}, {inject, i_v}}, {});
        ggml_free(ctx);
    }

    return ok;
}

bool test_top_k_large(ggml_backend_t gpu, ggml_backend_t cpu, std::mt19937 & rng) {
    struct top_k_case {
        int64_t ncols;
        int64_t nrows;
        int64_t k;
        bool    with_ties_and_neginf;
    };
    const std::vector<top_k_case> cases = {
        { 1024,    4,  128, false },
        { 2048,    2,  512, false },
        { 8192,    4, 2048, false },
        { 4096,    2, 1024, true  },
        { 65536,   2,  512, false },
        { 262144,  1,  512, false },
        { 1048576, 1, 2048, false },
    };

    bool ok = true;
    for (const auto & tc : cases) {
        ggml_init_params ip = { 8 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);

        ggml_tensor * src = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, tc.ncols, tc.nrows);
        ggml_tensor * dst = ggml_top_k(ctx, src, (int) tc.k);
        ggml_cgraph * gf  = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, dst);

        std::vector<float> src_v(ggml_nelements(src));
        fill_random_f32(src_v, rng, -50.0f, 50.0f);
        if (tc.with_ties_and_neginf) {
            for (int64_t r = 0; r < tc.nrows; ++r) {
                for (int64_t c = 0; c < tc.ncols; ++c) {
                    if (r == 1 || c % 5 == 0) {
                        src_v[r * tc.ncols + c] = -INFINITY;
                    } else if (c % 7 == 0) {
                        src_v[r * tc.ncols + c] = 12.5f;
                    }
                }
            }
        }

        auto run_top_k = [&](ggml_backend_t backend, std::vector<int32_t> & out) {
            const int n_nodes = ggml_graph_n_nodes(gf);
            for (int i = 0; i < n_nodes; ++i) {
                ggml_tensor * node = ggml_graph_node(gf, i);
                if (node) { node->buffer = nullptr; node->data = nullptr; }
            }
            src->buffer = nullptr; src->data = nullptr;
            dst->buffer = nullptr; dst->data = nullptr;
            ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
            if (!ggml_gallocr_alloc_graph(alloc, gf)) {
                ggml_gallocr_free(alloc);
                return false;
            }
            set_tensor_f32(src, src_v);
            if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
                ggml_gallocr_free(alloc);
                return false;
            }
            out.resize(ggml_nelements(dst));
            ggml_backend_tensor_get(dst, out.data(), 0, ggml_nbytes(dst));
            ggml_gallocr_free(alloc);
            return true;
        };

        std::vector<int32_t> ref_idx, gpu_idx;
        if (!run_top_k(cpu, ref_idx) || !run_top_k(gpu, gpu_idx)) {
            printf("[FAIL] TOP_K (ncols=%lld, nrows=%lld, k=%lld): compute failed\n",
                   (long long) tc.ncols, (long long) tc.nrows, (long long) tc.k);
            ggml_free(ctx);
            ok = false;
            continue;
        }

        float max_val_err = 0.0f;
        bool valid = true;
        std::vector<float> ref_vals(tc.k), gpu_vals(tc.k);
        std::vector<int32_t> sorted_idx(tc.k);
        for (int64_t r = 0; r < tc.nrows && valid; ++r) {
            for (int64_t j = 0; j < tc.k; ++j) {
                const int32_t ri = ref_idx[r * tc.k + j];
                const int32_t gi = gpu_idx[r * tc.k + j];
                if (gi < 0 || gi >= tc.ncols) {
                    valid = false;
                    break;
                }
                sorted_idx[j] = gi;
                ref_vals[j] = src_v[r * tc.ncols + ri];
                gpu_vals[j] = src_v[r * tc.ncols + gi];
            }
            std::sort(sorted_idx.begin(), sorted_idx.end());
            for (int64_t j = 1; j < tc.k; ++j) {
                if (sorted_idx[j] == sorted_idx[j - 1]) {
                    valid = false;
                    break;
                }
            }
            auto desc = [](float a, float b) { return a > b; };
            std::sort(ref_vals.begin(), ref_vals.end(), desc);
            std::sort(gpu_vals.begin(), gpu_vals.end(), desc);
            for (int64_t j = 0; j < tc.k; ++j) {
                if (std::isinf(ref_vals[j]) && std::isinf(gpu_vals[j]) &&
                        std::signbit(ref_vals[j]) == std::signbit(gpu_vals[j])) {
                    continue;
                }
                const float err = std::fabs(ref_vals[j] - gpu_vals[j]);
                if (std::isnan(err) || err > max_val_err) {
                    max_val_err = err;
                }
            }
        }
        const bool case_ok = valid && max_val_err < MAX_ABS_ERR_TOL;
        printf("[%s] TOP_K (ncols=%lld, nrows=%lld, k=%lld, ties=%d)       max_abs_err = %.6e\n",
               case_ok ? "PASS" : "FAIL",
               (long long) tc.ncols, (long long) tc.nrows, (long long) tc.k,
               tc.with_ties_and_neginf ? 1 : 0, max_val_err);
        ok &= case_ok;
        ggml_free(ctx);
    }
    return ok;
}

bool test_gdn_padded_state_stride(ggml_backend_t gpu, ggml_backend_t cpu, std::mt19937 & rng) {
    const int64_t S_v = 128;
    const int64_t H_k = 16;
    const int64_t H_v = 32;
    const int64_t n_tokens = 1;
    const int64_t n_seqs   = 1;
    const int64_t n_layers = 3;
    const size_t  pad_bytes = 4096;

    ggml_init_params gpu_ip = { 4 * 1024 * 1024, nullptr, true };
    ggml_context * rs_ctx = ggml_init(gpu_ip);
    std::vector<ggml_tensor *> s_layers(n_layers);
    for (int l = 0; l < n_layers; ++l) {
        s_layers[l] = ggml_new_tensor_2d(rs_ctx, GGML_TYPE_F32, S_v * S_v * H_v, n_seqs);
        ggml_new_tensor_1d(rs_ctx, GGML_TYPE_F32, pad_bytes / sizeof(float));
    }
    ggml_backend_buffer_t rs_buf = ggml_backend_alloc_ctx_tensors(rs_ctx, gpu);
    if (!rs_buf) {
        printf("[FAIL] GDN +4KB padded state stride: buffer alloc failed\n");
        ggml_free(rs_ctx);
        return false;
    }

    bool stride_ok = true;
    for (int l = 0; l < n_layers; ++l) {
        const uintptr_t addr = reinterpret_cast<uintptr_t>(s_layers[l]->data);
        if ((addr % 16) != 0) {
            stride_ok = false;
        }
        if (l > 0) {
            const uintptr_t prev = reinterpret_cast<uintptr_t>(s_layers[l - 1]->data);
            if (addr - prev < ggml_nbytes(s_layers[l - 1]) + pad_bytes) {
                stride_ok = false;
            }
        }
    }

    const int64_t target_layer = n_layers - 1;
    std::vector<float> q_v(S_v * H_k * n_tokens * n_seqs);
    std::vector<float> k_v(S_v * H_k * n_tokens * n_seqs);
    std::vector<float> v_v(S_v * H_v * n_tokens * n_seqs);
    std::vector<float> g_v(H_v * n_tokens * n_seqs);
    std::vector<float> b_v(H_v * n_tokens * n_seqs);
    std::vector<float> s_v(S_v * S_v * H_v * n_seqs);
    fill_random_f32(q_v, rng, -0.25f, 0.25f);
    fill_random_f32(k_v, rng, -0.25f, 0.25f);
    fill_random_f32(v_v, rng, -0.50f, 0.50f);
    fill_random_f32(g_v, rng, -1.50f, -0.05f);
    fill_random_f32(b_v, rng,  0.01f,  0.99f);
    fill_random_f32(s_v, rng, -0.10f,  0.10f);

    set_tensor_f32(s_layers[target_layer], s_v);

    std::vector<float> gpu_out, ref_out;
    {
        ggml_init_params gip = { 8 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(gip);
        ggml_tensor * q    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, H_k, n_tokens, n_seqs);
        ggml_tensor * k    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, H_k, n_tokens, n_seqs);
        ggml_tensor * v    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, H_v, n_tokens, n_seqs);
        ggml_tensor * g    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,   H_v, n_tokens, n_seqs);
        ggml_tensor * beta = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,   H_v, n_tokens, n_seqs);
        ggml_tensor * sv   = ggml_view_4d(ctx, s_layers[target_layer], S_v, S_v, H_v, n_seqs,
                                          S_v * sizeof(float), S_v * S_v * sizeof(float),
                                          S_v * S_v * H_v * sizeof(float), 0);
        ggml_tensor * dst  = ggml_gated_delta_net_ext(ctx, q, k, v, g, beta, sv, nullptr, nullptr, nullptr, nullptr, false);
        ggml_cgraph * gf   = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, dst);

        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu));
        stride_ok &= ggml_gallocr_alloc_graph(alloc, gf);
        if (stride_ok) {
            set_tensor_f32(q, q_v);
            set_tensor_f32(k, k_v);
            set_tensor_f32(v, v_v);
            set_tensor_f32(g, g_v);
            set_tensor_f32(beta, b_v);
            stride_ok &= (ggml_backend_graph_compute(gpu, gf) == GGML_STATUS_SUCCESS);
            gpu_out.resize(ggml_nelements(dst));
            ggml_backend_tensor_get(dst, gpu_out.data(), 0, ggml_nbytes(dst));
        }
        ggml_gallocr_free(alloc);
        ggml_free(ctx);
    }

    {
        ggml_init_params cip = { 8 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(cip);
        ggml_tensor * q     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, H_k, n_tokens, n_seqs);
        ggml_tensor * k     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, H_k, n_tokens, n_seqs);
        ggml_tensor * v     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, H_v, n_tokens, n_seqs);
        ggml_tensor * g     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,   H_v, n_tokens, n_seqs);
        ggml_tensor * beta  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,   H_v, n_tokens, n_seqs);
        ggml_tensor * state = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, S_v, S_v, H_v, n_seqs);
        ggml_tensor * dst   = ggml_gated_delta_net_ext(ctx, q, k, v, g, beta, state, nullptr, nullptr, nullptr, nullptr, false);
        ggml_cgraph * gf    = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, dst);

        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
        stride_ok &= ggml_gallocr_alloc_graph(alloc, gf);
        if (stride_ok) {
            set_tensor_f32(q, q_v);
            set_tensor_f32(k, k_v);
            set_tensor_f32(v, v_v);
            set_tensor_f32(g, g_v);
            set_tensor_f32(beta, b_v);
            set_tensor_f32(state, s_v);
            stride_ok &= (ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);
            ref_out.resize(ggml_nelements(dst));
            ggml_backend_tensor_get(dst, ref_out.data(), 0, ggml_nbytes(dst));
        }
        ggml_gallocr_free(alloc);
        ggml_free(ctx);
    }

    ggml_backend_buffer_free(rs_buf);
    ggml_free(rs_ctx);

    const float err = stride_ok ? max_abs_diff(ref_out, gpu_out) : NAN;
    const bool ok = stride_ok && !std::isnan(err) && err < MAX_ABS_ERR_TOL;
    printf("[%s] GDN +4KB padded state stride (3 layers)                 max_abs_err = %.6e (tol %.1e)\n",
           ok ? "PASS" : "FAIL", err, MAX_ABS_ERR_TOL);
    return ok;
}

bool test_moe_fused_gate_up_shared(
        ggml_backend_t gpu, ggml_backend_t cpu, std::mt19937 & rng,
        ggml_type routed_type, ggml_type shared_type, int64_t n_ff_shared, int64_t n_tokens) {
    const int64_t n_embd        = 2048;
    const int64_t n_ff_exp      = 512;
    const int64_t n_expert      = 32;
    const int64_t n_expert_used = 8;

    ggml_init_params ip = { 64 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * w_gate  = ggml_new_tensor_3d(ctx, routed_type, n_embd, n_ff_exp, n_expert);
    ggml_tensor * w_up    = ggml_new_tensor_3d(ctx, routed_type, n_embd, n_ff_exp, n_expert);
    ggml_tensor * w_down  = ggml_new_tensor_3d(ctx, routed_type, n_ff_exp, n_embd, n_expert);
    ggml_tensor * ws_gate = ggml_new_tensor_2d(ctx, shared_type, n_embd, n_ff_shared);
    ggml_tensor * ws_up   = ggml_new_tensor_2d(ctx, shared_type, n_embd, n_ff_shared);
    ggml_tensor * ws_down = ggml_new_tensor_2d(ctx, shared_type, n_ff_shared, n_embd);

    ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_expert_used, n_tokens);
    ggml_tensor * x_r = ggml_reshape_3d(ctx, x, n_embd, 1, n_tokens);

    ggml_tensor * routed_gate = ggml_mul_mat_id(ctx, w_gate, x_r, ids);
    ggml_tensor * routed_up   = ggml_mul_mat_id(ctx, w_up,   x_r, ids);
    ggml_tensor * routed_glu  = ggml_swiglu_split(ctx, routed_gate, routed_up);

    ggml_tensor * shared_gate = ggml_mul_mat(ctx, ws_gate, x);
    ggml_tensor * shared_up   = ggml_mul_mat(ctx, ws_up,   x);
    ggml_tensor * shared_glu  = ggml_swiglu_split(ctx, shared_gate, shared_up);

    ggml_tensor * routed_down = ggml_mul_mat_id(ctx, w_down, routed_glu, ids);
    ggml_tensor * routed_perm = ggml_cont(ctx, ggml_transpose(ctx, routed_down));
    ggml_tensor * routed_sum  = ggml_sum_rows(ctx, routed_perm);
    ggml_tensor * routed_out  = ggml_reshape_2d(ctx, routed_sum, n_embd, n_tokens);
    ggml_tensor * shared_out  = ggml_mul_mat(ctx, ws_down, shared_glu);
    ggml_tensor * dst         = ggml_add(ctx, routed_out, shared_out);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, routed_glu);
    ggml_build_forward_expand(gf, shared_glu);
    ggml_build_forward_expand(gf, dst);

    std::vector<float> wg_v(ggml_nelements(w_gate)), wu_v(ggml_nelements(w_up)), wd_v(ggml_nelements(w_down));
    std::vector<float> wsg_v(ggml_nelements(ws_gate)), wsu_v(ggml_nelements(ws_up)), wsd_v(ggml_nelements(ws_down));
    std::vector<float> x_v(ggml_nelements(x));
    fill_random_f32(wg_v,  rng, -0.05f, 0.05f);
    fill_random_f32(wu_v,  rng, -0.05f, 0.05f);
    fill_random_f32(wd_v,  rng, -0.05f, 0.05f);
    fill_random_f32(wsg_v, rng, -0.05f, 0.05f);
    fill_random_f32(wsu_v, rng, -0.05f, 0.05f);
    fill_random_f32(wsd_v, rng, -0.05f, 0.05f);
    fill_random_f32(x_v,   rng, -0.50f, 0.50f);

    std::vector<int32_t> ids_v(ggml_nelements(ids));
    for (int64_t t = 0; t < n_tokens; ++t) {
        for (int64_t k = 0; k < n_expert_used; ++k) {
            ids_v[t * n_expert_used + k] = (int32_t) ((t * 3 + k * 4) % n_expert);
        }
    }

    char label[96];
    snprintf(label, sizeof(label), "MoE fused gate+up+shared (%s/%s, ff=%lld, nt=%lld)",
             ggml_type_name(routed_type), ggml_type_name(shared_type),
             (long long) n_ff_shared, (long long) n_tokens);

    const bool ok = run_and_compare(
        gpu, cpu, gf, dst, label,
        {{x, x_v}},
        {{w_gate, wg_v}, {w_up, wu_v}, {w_down, wd_v}, {ws_gate, wsg_v}, {ws_up, wsu_v}, {ws_down, wsd_v}},
        {{ids, ids_v}});

    ggml_free(ctx);
    return ok;
}

bool test_q3k_mmq_fusion_diag(ggml_backend_t gpu, ggml_backend_t cpu, std::mt19937 & rng, ggml_type wtype, bool use_id, int64_t n_tokens, int64_t n_out = 512, int64_t n_exp_override = -1) {
    const int64_t n_in = 2048, n_exp = n_exp_override > 0 ? n_exp_override : (use_id ? 32 : 12), n_used = use_id ? 8 : 1;
    std::vector<float> wg_v(n_in * n_out * n_exp), wu_v, x_v(use_id ? n_in * n_tokens : n_in * n_tokens * n_exp);
    fill_random_f32(wg_v, rng, -0.05f, 0.05f);
    wu_v = wg_v;
    fill_random_f32(x_v,  rng, -0.50f, 0.50f);
    std::vector<int32_t> ids_v;
    if (use_id) {
        ids_v.resize(n_used * n_tokens);
        for (int64_t t = 0; t < n_tokens; ++t) {
            for (int64_t k = 0; k < n_used; ++k) {
                ids_v[t * n_used + k] = (int32_t) ((t * 3 + k * 4) % n_exp);
            }
        }
    }
    auto run_backend = [&](ggml_backend_t backend, std::vector<float> & out) {
        ggml_init_params w_ip = { 4 * 1024 * 1024, nullptr, true };
        ggml_context * w_ctx = ggml_init(w_ip);
        ggml_tensor * w_gate = ggml_new_tensor_3d(w_ctx, wtype, n_in, n_out, n_exp);
        ggml_tensor * w_up   = ggml_new_tensor_3d(w_ctx, wtype, n_in, n_out, n_exp);
        ggml_tensor * x      = use_id ? ggml_new_tensor_2d(w_ctx, GGML_TYPE_F32, n_in, n_tokens)
                                      : ggml_new_tensor_3d(w_ctx, GGML_TYPE_F32, n_in, n_tokens, n_exp);
        ggml_tensor * ids    = use_id ? ggml_new_tensor_2d(w_ctx, GGML_TYPE_I32, n_used, n_tokens) : nullptr;
        ggml_backend_buffer_t w_buf = ggml_backend_alloc_ctx_tensors(w_ctx, backend);
        set_tensor_quantized(w_gate, wg_v);
        set_tensor_quantized(w_up,   wu_v);
        set_tensor_f32(x, x_v);
        if (ids) {
            ggml_backend_tensor_set(ids, ids_v.data(), 0, ids_v.size() * sizeof(int32_t));
        }

        ggml_init_params g_ip = { 8 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(g_ip);
        ggml_tensor * x_r  = use_id ? ggml_reshape_3d(ctx, x, n_in, 1, n_tokens) : x;
        ggml_tensor * g    = use_id ? ggml_mul_mat_id(ctx, w_gate, x_r, ids) : ggml_mul_mat(ctx, w_gate, x_r);
        ggml_tensor * u    = use_id ? ggml_mul_mat_id(ctx, w_up,   x_r, ids) : ggml_mul_mat(ctx, w_up,   x_r);
        ggml_tensor * dst  = ggml_swiglu_split(ctx, g, u);
        ggml_cgraph * gf   = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, dst);
        ggml_gallocr_t alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
        ggml_gallocr_alloc_graph(alloc, gf);
        ggml_backend_graph_compute(backend, gf);
        out.resize(ggml_nelements(dst));
        ggml_backend_tensor_get(dst, out.data(), 0, ggml_nbytes(dst));
        ggml_gallocr_free(alloc);
        ggml_free(ctx);
        ggml_backend_buffer_free(w_buf);
        ggml_free(w_ctx);
    };
    std::vector<float> ref_out, gpu_out;
    run_backend(cpu, ref_out);
    run_backend(gpu, gpu_out);
    const float err = max_abs_diff(ref_out, gpu_out);
    char label[96];
    snprintf(label, sizeof(label), "DIAG %s MMQ (id=%d,out=%lld,exp=%lld,nt=%lld)", ggml_type_name(wtype), use_id ? 1 : 0, (long long) n_out, (long long) n_exp, (long long) n_tokens);
    const bool ok = !std::isnan(err) && err < 0.05f;
    printf("[%s] %-62s max_abs_err = %.6e\n", ok ? "PASS" : "FAIL", label, err);
    return ok;
}

bool test_multislot_hipgraph_buckets(ggml_backend_t gpu, ggml_backend_t cpu, std::mt19937 & rng) {
    const int64_t n_in  = 2048;
    const int64_t n_out = 512;
    const std::vector<int64_t> buckets = { 1, 2, 3, 4, 8, 16 };
    const int64_t max_nt = 16;

    ggml_init_params weight_ip = { 4 * 1024 * 1024, nullptr, true };
    ggml_context * w_ctx_gpu = ggml_init(weight_ip);
    ggml_tensor * w_gpu      = ggml_new_tensor_2d(w_ctx_gpu, GGML_TYPE_Q4_K, n_in, n_out);
    ggml_tensor * x_gpu_pool = ggml_new_tensor_2d(w_ctx_gpu, GGML_TYPE_F32, n_in, max_nt);
    ggml_backend_buffer_t gpu_buf = ggml_backend_alloc_ctx_tensors(w_ctx_gpu, gpu);

    ggml_context * w_ctx_cpu = ggml_init(weight_ip);
    ggml_tensor * w_cpu      = ggml_new_tensor_2d(w_ctx_cpu, GGML_TYPE_Q4_K, n_in, n_out);
    ggml_tensor * x_cpu_pool = ggml_new_tensor_2d(w_ctx_cpu, GGML_TYPE_F32, n_in, max_nt);
    ggml_backend_buffer_t cpu_buf = ggml_backend_alloc_ctx_tensors(w_ctx_cpu, cpu);

    if (!gpu_buf || !cpu_buf) {
        printf("[FAIL] Multi-slot hipGraph buckets: buffer alloc failed\n");
        if (gpu_buf) ggml_backend_buffer_free(gpu_buf);
        if (cpu_buf) ggml_backend_buffer_free(cpu_buf);
        ggml_free(w_ctx_gpu);
        ggml_free(w_ctx_cpu);
        return false;
    }

    std::vector<float> w_v(ggml_nelements(w_gpu));
    std::vector<float> x_v(ggml_nelements(x_gpu_pool));
    fill_random_f32(w_v, rng, -0.05f, 0.05f);
    fill_random_f32(x_v, rng, -0.50f, 0.50f);
    set_tensor_quantized(w_gpu, w_v);
    set_tensor_quantized(w_cpu, w_v);
    set_tensor_f32(x_gpu_pool, x_v);
    set_tensor_f32(x_cpu_pool, x_v);

    std::vector<uint8_t> graph_arena(4 * 1024 * 1024);
    ggml_gallocr_t gpu_alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(gpu));
    ggml_gallocr_t cpu_alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));

    {
        ggml_init_params max_ip = { graph_arena.size(), graph_arena.data(), true };
        ggml_context * ctx = ggml_init(max_ip);
        ggml_tensor * dst  = ggml_mul_mat(ctx, w_gpu, x_gpu_pool);
        ggml_cgraph * gf   = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, dst);
        ggml_gallocr_reserve(gpu_alloc, gf);
        ggml_free(ctx);
    }

    bool ok = true;
    float worst_err = 0.0f;
    for (int round = 0; round < 4; ++round) {
        for (int64_t nt : buckets) {
            std::vector<float> gpu_out, ref_out;
            {
                ggml_init_params gip = { graph_arena.size(), graph_arena.data(), true };
                ggml_context * ctx = ggml_init(gip);
                ggml_tensor * xv   = ggml_view_2d(ctx, x_gpu_pool, n_in, nt, x_gpu_pool->nb[1], 0);
                ggml_tensor * dst  = ggml_mul_mat(ctx, w_gpu, xv);
                ggml_cgraph * gf   = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, dst);

                if (!ggml_gallocr_alloc_graph(gpu_alloc, gf) ||
                        ggml_backend_graph_compute(gpu, gf) != GGML_STATUS_SUCCESS) {
                    ok = false;
                    ggml_free(ctx);
                    break;
                }
                gpu_out.resize(ggml_nelements(dst));
                ggml_backend_tensor_get(dst, gpu_out.data(), 0, ggml_nbytes(dst));
                ggml_free(ctx);
            }
            {
                ggml_init_params cip = { 4 * 1024 * 1024, nullptr, true };
                ggml_context * ctx = ggml_init(cip);
                ggml_tensor * xv   = ggml_view_2d(ctx, x_cpu_pool, n_in, nt, x_cpu_pool->nb[1], 0);
                ggml_tensor * dst  = ggml_mul_mat(ctx, w_cpu, xv);
                ggml_cgraph * gf   = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, dst);

                if (!ggml_gallocr_alloc_graph(cpu_alloc, gf) ||
                        ggml_backend_graph_compute(cpu, gf) != GGML_STATUS_SUCCESS) {
                    ok = false;
                    ggml_free(ctx);
                    break;
                }
                ref_out.resize(ggml_nelements(dst));
                ggml_backend_tensor_get(dst, ref_out.data(), 0, ggml_nbytes(dst));
                ggml_free(ctx);
            }
            const float err = max_abs_diff(ref_out, gpu_out);
            if (std::isnan(err) || err >= MAX_ABS_ERR_TOL) {
                ok = false;
            }
            if (!std::isnan(err) && err > worst_err) {
                worst_err = err;
            }
        }
    }

    ggml_gallocr_free(gpu_alloc);
    ggml_gallocr_free(cpu_alloc);
    ggml_backend_buffer_free(gpu_buf);
    ggml_backend_buffer_free(cpu_buf);
    ggml_free(w_ctx_gpu);
    ggml_free(w_ctx_cpu);

    printf("[%s] Multi-slot hipGraph buckets {1,2,3,4,8,16} x 4 rounds max_abs_err = %.6e (tol %.1e)\n",
           ok ? "PASS" : "FAIL", worst_err, MAX_ABS_ERR_TOL);
    return ok;
}

static bool test_hc_up_pre_gated(ggml_backend_t gpu, ggml_backend_t cpu, std::mt19937 & rng, int64_t nt) {
    const int64_t n_embd = 2048;
    const int64_t hc     = 4;
    const int64_t hc_lr  = 256;

    ggml_init_params p = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(p);

    ggml_tensor * w_up = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, hc_lr, n_embd * hc);
    ggml_tensor * lo   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hc_lr, nt);
    ggml_tensor * xn   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd * hc, nt);

    ggml_tensor * gate = ggml_mul_mat(ctx, w_up, lo);
    ggml_tensor * xn3  = ggml_reshape_3d(ctx, xn, n_embd, hc, nt);
    ggml_tensor * g3   = ggml_reshape_3d(ctx, gate, n_embd, hc, nt);
    ggml_tensor * out  = ggml_dsv4_hc_pre_gated(ctx, xn3, g3, 1.0f / (float) hc);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);

    std::vector<float> h_wf(n_embd * hc * hc_lr);
    fill_random_f32(h_wf, rng, -0.25f, 0.25f);
    std::vector<uint16_t> h_w(n_embd * hc * hc_lr);
    for (size_t i = 0; i < h_w.size(); ++i) {
        h_w[i] = ggml_fp32_to_bf16(h_wf[i]).bits;
    }
    std::vector<float> h_lo(hc_lr * nt), h_xn(n_embd * hc * nt);
    fill_random_f32(h_lo, rng, -0.5f, 0.5f);
    fill_random_f32(h_xn, rng, -0.5f, 0.5f);
    ggml_backend_tensor_set(w_up, h_w.data(), 0, ggml_nbytes(w_up));
    ggml_backend_tensor_set(lo,   h_lo.data(), 0, ggml_nbytes(lo));
    ggml_backend_tensor_set(xn,   h_xn.data(), 0, ggml_nbytes(xn));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_graph_compute(gpu, gf);
    ggml_backend_synchronize(gpu);

    std::vector<float> got(n_embd * nt);
    ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));

    std::vector<float> ref(n_embd * nt, 0.0f);
    for (int64_t t = 0; t < nt; ++t) {
        for (int64_t e = 0; e < n_embd; ++e) {
            float acc = 0.0f;
            for (int64_t s = 0; s < hc; ++s) {
                const int64_t row = e + s * n_embd;
                float g = 0.0f;
                for (int64_t k = 0; k < hc_lr; ++k) {
                    ggml_bf16_t bv;
                    bv.bits = h_w[row * hc_lr + k];
                    g += ggml_bf16_to_fp32(bv) * h_lo[t * hc_lr + k];
                }
                acc += h_xn[t * n_embd * hc + row] * (1.0f / (1.0f + expf(-g)));
            }
            ref[t * n_embd + e] = (1.0f / (float) hc) * acc;
        }
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    GGML_UNUSED(cpu);

    const float worst_err = max_abs_diff(ref, got);
    const bool ok = worst_err < MAX_ABS_ERR_TOL;
    printf("[%s] Fused hc_up+DSV4_HC_PRE_GATED (n_tokens=%lld)%*s max_abs_err = %.6e (tol %.1e)\n",
           ok ? "PASS" : "FAIL", (long long) nt, 16, "", worst_err, MAX_ABS_ERR_TOL);
    return ok;
}

static bool test_hc_post_rms_norm_mul(ggml_backend_t gpu, ggml_backend_t cpu, std::mt19937 & rng, int64_t nt, bool with_shexp) {
    const int64_t n_embd = 2048;
    const int64_t hc     = 4;
    const float   eps    = 1e-6f;

    ggml_init_params p = { ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(p);

    ggml_tensor * residual = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, hc, nt);
    ggml_tensor * inj_full = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 260, nt);
    ggml_tensor * w_norm   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, hc);
    ggml_tensor * moe      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, nt);
    ggml_tensor * shexp    = with_shexp ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, nt) : nullptr;
    ggml_tensor * w_sh     = with_shexp ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_embd) : nullptr;
    ggml_tensor * cur      = with_shexp ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, nt) : nullptr;

    ggml_tensor * x_in = moe;
    if (with_shexp) {
        ggml_tensor * sh_g = ggml_sigmoid(ctx, ggml_mul_mat(ctx, w_sh, cur));
        x_in = ggml_add(ctx, moe, ggml_mul(ctx, shexp, sh_g));
    }
    ggml_tensor * inj_v = ggml_view_2d(ctx, inj_full, hc, nt, inj_full->nb[1], 256 * sizeof(float));
    ggml_tensor * w_hc  = ggml_scale(ctx, ggml_sigmoid(ctx, inj_v), 2.0f);
    ggml_tensor * post  = ggml_dsv4_hc_post(ctx, x_in, residual, w_hc, nullptr);
    ggml_tensor * xn    = ggml_mul(ctx, ggml_rms_norm(ctx, post, eps), w_norm);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);

    std::vector<float> h_res(n_embd * hc * nt), h_inj(260 * nt), h_wn(n_embd * hc), h_moe(n_embd * nt);
    fill_random_f32(h_res, rng, -0.5f, 0.5f);
    fill_random_f32(h_inj, rng, -1.0f, 1.0f);
    fill_random_f32(h_wn,  rng,  0.5f, 1.5f);
    fill_random_f32(h_moe, rng, -0.5f, 0.5f);
    ggml_backend_tensor_set(residual, h_res.data(), 0, ggml_nbytes(residual));
    ggml_backend_tensor_set(inj_full, h_inj.data(), 0, ggml_nbytes(inj_full));
    ggml_backend_tensor_set(w_norm,   h_wn.data(),  0, ggml_nbytes(w_norm));
    ggml_backend_tensor_set(moe,      h_moe.data(), 0, ggml_nbytes(moe));

    std::vector<float> h_sh, h_wsh, h_cur;
    if (with_shexp) {
        h_sh.resize(n_embd * nt); h_wsh.resize(n_embd); h_cur.resize(n_embd * nt);
        fill_random_f32(h_sh,  rng, -0.5f, 0.5f);
        fill_random_f32(h_wsh, rng, -0.1f, 0.1f);
        fill_random_f32(h_cur, rng, -0.5f, 0.5f);
        ggml_backend_tensor_set(shexp, h_sh.data(),  0, ggml_nbytes(shexp));
        ggml_backend_tensor_set(w_sh,  h_wsh.data(), 0, ggml_nbytes(w_sh));
        ggml_backend_tensor_set(cur,   h_cur.data(), 0, ggml_nbytes(cur));
    }

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, post);
    ggml_build_forward_expand(gf, xn);
    ggml_backend_graph_compute(gpu, gf);
    ggml_backend_synchronize(gpu);

    std::vector<float> got_post(n_embd * hc * nt), got_xn(n_embd * hc * nt);
    ggml_backend_tensor_get(post, got_post.data(), 0, ggml_nbytes(post));
    ggml_backend_tensor_get(xn,   got_xn.data(),   0, ggml_nbytes(xn));

    std::vector<float> ref_post(n_embd * hc * nt), ref_xn(n_embd * hc * nt);
    for (int64_t t = 0; t < nt; ++t) {
        float sh_gate = 0.0f;
        if (with_shexp) {
            float d = 0.0f;
            for (int64_t e = 0; e < n_embd; ++e) d += h_wsh[e] * h_cur[t * n_embd + e];
            sh_gate = 1.0f / (1.0f + expf(-d));
        }
        for (int64_t s = 0; s < hc; ++s) {
            const float p = 2.0f / (1.0f + expf(-h_inj[t * 260 + 256 + s]));
            float sq = 0.0f;
            for (int64_t e = 0; e < n_embd; ++e) {
                const float xv = h_moe[t * n_embd + e] + (with_shexp ? h_sh[t * n_embd + e] * sh_gate : 0.0f);
                const size_t idx = (size_t) ((t * hc + s) * n_embd + e);
                ref_post[idx] = h_res[idx] + xv * p;
                sq += ref_post[idx] * ref_post[idx];
            }
            const float inv = 1.0f / sqrtf(sq / (float) n_embd + eps);
            for (int64_t e = 0; e < n_embd; ++e) {
                const size_t idx = (size_t) ((t * hc + s) * n_embd + e);
                ref_xn[idx] = ref_post[idx] * inv * h_wn[s * n_embd + e];
            }
        }
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    GGML_UNUSED(cpu);

    const float err = std::max(max_abs_diff(ref_post, got_post), max_abs_diff(ref_xn, got_xn));
    const bool ok = err < MAX_ABS_ERR_TOL;
    printf("[%s] Fused %sHC_POST+RMS_NORM+MUL (nt=%lld)  max_abs_err = %.6e (tol %.1e)\n",
           ok ? "PASS" : "FAIL", with_shexp ? "shexp+" : "", (long long) nt, err, MAX_ABS_ERR_TOL);
    return ok;
}

static bool test_moe_router_topk_256(ggml_backend_t gpu, ggml_backend_t cpu, std::mt19937 & rng, int64_t nt) {
    const int64_t n_embd = 2048;
    const int64_t n_exp  = 256;
    const int64_t k_used = 8;

    ggml_init_params p = { ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(p);

    ggml_tensor * w_gate = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_exp);
    ggml_tensor * cur    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, nt);
    ggml_tensor * logits = ggml_mul_mat(ctx, w_gate, cur);
    ggml_tensor * probs  = ggml_soft_max(ctx, logits);
    ggml_tensor * p3     = ggml_reshape_3d(ctx, probs, 1, n_exp, nt);
    ggml_tensor * args   = ggml_argsort(ctx, probs, GGML_SORT_ORDER_DESC);
    ggml_tensor * ids    = ggml_view_2d(ctx, args, k_used, nt, args->nb[1], 0);
    ggml_tensor * w_sel  = ggml_get_rows(ctx, p3, ids);
    ggml_tensor * w2     = ggml_reshape_2d(ctx, w_sel, k_used, nt);
    ggml_tensor * wsum   = ggml_sum_rows(ctx, w2);
    ggml_tensor * wclamp = ggml_clamp(ctx, wsum, 1e-6f, INFINITY);
    ggml_tensor * wnorm  = ggml_div(ctx, w2, wclamp);
    ggml_tensor * weights = ggml_reshape_3d(ctx, wnorm, 1, k_used, nt);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);

    std::vector<float> h_w(n_embd * n_exp), h_c(n_embd * nt);
    fill_random_f32(h_w, rng, -0.1f, 0.1f);
    fill_random_f32(h_c, rng, -0.5f, 0.5f);
    ggml_backend_tensor_set(w_gate, h_w.data(), 0, ggml_nbytes(w_gate));
    ggml_backend_tensor_set(cur,    h_c.data(), 0, ggml_nbytes(cur));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, ids);
    ggml_build_forward_expand(gf, weights);
    ggml_backend_graph_compute(gpu, gf);
    ggml_backend_synchronize(gpu);

    std::vector<int32_t> got_ids(n_exp * nt);
    std::vector<float>   got_w(k_used * nt);
    ggml_backend_tensor_get(args,    got_ids.data(), 0, ggml_nbytes(args));
    ggml_backend_tensor_get(weights, got_w.data(),   0, ggml_nbytes(weights));

    bool ok = true;
    float worst_err = 0.0f;
    for (int64_t t = 0; t < nt; ++t) {
        std::vector<float> lg(n_exp, 0.0f);
        float mx = -INFINITY;
        for (int64_t e = 0; e < n_exp; ++e) {
            float s = 0.0f;
            for (int64_t k = 0; k < n_embd; ++k) s += h_w[e * n_embd + k] * h_c[t * n_embd + k];
            lg[e] = s;
            mx = std::max(mx, s);
        }
        float sm = 0.0f;
        for (int64_t e = 0; e < n_exp; ++e) { lg[e] = expf(lg[e] - mx); sm += lg[e]; }
        for (int64_t e = 0; e < n_exp; ++e) lg[e] /= sm;
        std::vector<int32_t> ord(n_exp);
        for (int64_t e = 0; e < n_exp; ++e) ord[e] = (int32_t) e;
        std::partial_sort(ord.begin(), ord.begin() + k_used, ord.end(), [&](int32_t a, int32_t b) { return lg[a] > lg[b]; });
        float ws = 0.0f;
        for (int64_t k = 0; k < k_used; ++k) ws += lg[ord[k]];
        ws = std::max(ws, 1e-6f);
        for (int64_t k = 0; k < k_used; ++k) {
            if (got_ids[t * n_exp + k] != ord[k]) ok = false;
            worst_err = std::max(worst_err, fabsf(got_w[t * k_used + k] - lg[ord[k]] / ws));
        }
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    GGML_UNUSED(cpu);

    ok = ok && (worst_err < MAX_ABS_ERR_TOL);
    printf("[%s] Fused moe_router_topk_256 (nt=%lld)            max_abs_err = %.6e (tol %.1e)\n",
           ok ? "PASS" : "FAIL", (long long) nt, worst_err, MAX_ABS_ERR_TOL);
    return ok;
}

} // namespace

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    ggml_backend_load_all();

    ggml_backend_t gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!gpu || !cpu) {
        fprintf(stderr, "GPU or CPU backend unavailable; skipping test-qwen4-hip-kernels.\n");
        if (gpu) ggml_backend_free(gpu);
        if (cpu) ggml_backend_free(cpu);
        return 0;
    }

    std::mt19937 rng(42);
    if (argc > 1 && strcmp(argv[1], "--q3k-mmq-diag") == 0) {
        test_q3k_mmq_fusion_diag(gpu, cpu, rng, GGML_TYPE_Q4_K, false, 64, 3072, 1);
        test_q3k_mmq_fusion_diag(gpu, cpu, rng, GGML_TYPE_Q4_K, false, 64,  512, 6);
        test_q3k_mmq_fusion_diag(gpu, cpu, rng, GGML_TYPE_Q4_K, false, 64,  512, 12);
        test_q3k_mmq_fusion_diag(gpu, cpu, rng, GGML_TYPE_Q4_K, true, 256,  512, 32);
        test_q3k_mmq_fusion_diag(gpu, cpu, rng, GGML_TYPE_Q3_K, false, 64, 3072, 1);
        test_q3k_mmq_fusion_diag(gpu, cpu, rng, GGML_TYPE_Q3_K, false, 64,  512, 6);
        test_q3k_mmq_fusion_diag(gpu, cpu, rng, GGML_TYPE_Q3_K, true,  64,  512, 32);
        test_q3k_mmq_fusion_diag(gpu, cpu, rng, GGML_TYPE_Q3_K, true, 256,  512, 32);
        ggml_backend_free(gpu);
        ggml_backend_free(cpu);
        return 0;
    }
    bool all_ok = true;

    for (int64_t nt : {1, 3, 8, 64, 512}) {
        all_ok &= test_gated_delta_net(gpu, cpu, rng, nt, 1);
    }
    all_ok &= test_gated_delta_net(gpu, cpu, rng, 1, 8);

    for (int64_t nt : {1, 4, 8, 64}) {
        all_ok &= test_build_norm_gated(gpu, cpu, rng, nt);
    }

    for (ggml_type kt : {GGML_TYPE_Q8_0, GGML_TYPE_Q4_0, GGML_TYPE_F16}) {
        for (int64_t d : {128, 256}) {
            all_ok &= test_qsa_sparse_fattn(gpu, cpu, rng, kt, d, 1,  8192);
            all_ok &= test_qsa_sparse_fattn(gpu, cpu, rng, kt, d, 8,  20480);
            all_ok &= test_qsa_sparse_fattn(gpu, cpu, rng, kt, d, 32, 8192);
        }
    }

    const std::vector<int64_t> moe_nt_list = {1, 3, 4, 5, 8, 16, 64};
    for (ggml_type wt : {GGML_TYPE_Q3_K, GGML_TYPE_Q4_K}) {
        for (int64_t nt : {1, 3, 8, 16}) {
            all_ok &= test_mul_mat_q(gpu, cpu, rng, wt, nt);
        }
        all_ok &= test_mul_mat_id_suite(gpu, cpu, rng, wt, 2048, 512,  moe_nt_list, "gate_up");
        all_ok &= test_mul_mat_id_suite(gpu, cpu, rng, wt, 512,  2048, moe_nt_list, "down");
    }

    for (int64_t nt : {1, 2, 3, 4, 8}) {
        all_ok &= test_mul_mat_bf16(gpu, cpu, rng, 2048, 64, nt);
        all_ok &= test_mul_mat_bf16(gpu, cpu, rng, 8192, 68, nt);
        all_ok &= test_mul_mat_bf16(gpu, cpu, rng, 256, 8192, nt, true);
        all_ok &= test_mul_mat_bf16(gpu, cpu, rng, 8192, 260, nt, true);
        all_ok &= test_mul_mat_bf16(gpu, cpu, rng, 2048, 64, nt, true);
    }

    for (int64_t nt : {1, 8}) {
        all_ok &= test_dsv4_hc(gpu, cpu, rng, nt);
    }

    all_ok &= test_top_k_large(gpu, cpu, rng);
    all_ok &= test_gdn_padded_state_stride(gpu, cpu, rng);

    for (int64_t nt : {1, 2, 3, 4}) {
        all_ok &= test_moe_fused_gate_up_shared(gpu, cpu, rng, GGML_TYPE_Q3_K, GGML_TYPE_Q3_K, 512,  nt);
        all_ok &= test_moe_fused_gate_up_shared(gpu, cpu, rng, GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, 512,  nt);
        all_ok &= test_moe_fused_gate_up_shared(gpu, cpu, rng, GGML_TYPE_Q3_K, GGML_TYPE_Q4_K, 512,  nt);
        all_ok &= test_moe_fused_gate_up_shared(gpu, cpu, rng, GGML_TYPE_Q3_K, GGML_TYPE_Q6_K, 1024, nt);
    }

    for (int64_t nt : {1, 2, 3, 4}) {
        all_ok &= test_shexp_gate_add(gpu, cpu, rng, nt);
        if (nt <= 3) {
            all_ok &= test_hc_down_scale_silu(gpu, cpu, rng, nt, true);
            all_ok &= test_hc_down_scale_silu(gpu, cpu, rng, nt, false);
        }
    }
    for (int64_t nt : {1, 2, 3, 4, 8}) {
        all_ok &= test_hc_up_pre_gated(gpu, cpu, rng, nt);
    }
    for (int64_t nt : {1, 2, 3, 4}) {
        all_ok &= test_hc_post_rms_norm_mul(gpu, cpu, rng, nt, false);
        all_ok &= test_hc_post_rms_norm_mul(gpu, cpu, rng, nt, true);
        all_ok &= test_moe_router_topk_256(gpu, cpu, rng, nt);
    }

    all_ok &= test_multislot_hipgraph_buckets(gpu, cpu, rng);

    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
    return all_ok ? 0 : 1;
}
