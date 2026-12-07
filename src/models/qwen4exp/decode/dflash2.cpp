#include "basalt/models/qwen4exp/decode/dflash2.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"

#include "basalt/core/pinned.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace basalt::core {
namespace {

uint64_t q8_bytes(int64_t rows, int64_t cols) {
    return (uint64_t) rows * (uint64_t) (cols / 32) * 34ull;
}

uint64_t q4_bytes(int64_t rows, int64_t cols) {
    return (uint64_t) rows * (uint64_t) (cols / 32) * 18ull;
}

bool env_q4_mode() {
#ifdef _WIN32
    char* s = nullptr;
    size_t len = 0;
    if (_dupenv_s(&s, &len, "BASALT_DFLASH2_Q4") != 0 || s == nullptr) return true;
    const bool on = (*s != '0');
    std::free(s);
    return on;
#else
    const char* s = std::getenv("BASALT_DFLASH2_Q4");
    return s == nullptr || *s != '0';
#endif
}

int env_shift() {
#ifdef _WIN32
    char* s = nullptr;
    size_t len = 0;
    if (_dupenv_s(&s, &len, "BASALT_DFLASH2_SHIFT") != 0 || s == nullptr) return 1;
    const int val = (*s == '\0') ? 1 : std::atoi(s);
    std::free(s);
    return val;
#else
    const char* s = std::getenv("BASALT_DFLASH2_SHIFT");
    if (s == nullptr || *s == '\0') return 1;
    return std::atoi(s);
#endif
}

bool env_head_whole() {
#ifdef _WIN32
    char* s = nullptr;
    size_t len = 0;
    if (_dupenv_s(&s, &len, "BASALT_DFLASH2_HEAD") != 0 || s == nullptr) return false;
    const bool whole = (std::strcmp(s, "whole") == 0);
    std::free(s);
    return whole;
#else
    const char* s = std::getenv("BASALT_DFLASH2_HEAD");
    return s != nullptr && std::strcmp(s, "whole") == 0;
#endif
}

bool cells_apart(int64_t cpos, int n, int64_t bpos, int b, int64_t cap) {
    return bpos >= cpos + n ? bpos + b - cpos <= cap : cpos >= bpos + b && cpos + n - bpos <= cap;
}

void build_pos3_ptr(int32_t* out, int n, int64_t pos0) {
    for (int i = 0; i < n; ++i) {
        const int32_t p = (int32_t) (pos0 + i);
        out[i * 3 + 0] = p;
        out[i * 3 + 1] = p;
        out[i * 3 + 2] = p;
    }
}

}  // namespace

QfnDflash2::~QfnDflash2() { release(); }

void QfnDflash2::release() {
    if (commit_stream_) { cudaStreamSynchronize(commit_stream_); cudaStreamDestroy(commit_stream_); commit_stream_ = nullptr; }
    if (commit_start_ev_) { cudaEventDestroy(commit_start_ev_); commit_start_ev_ = nullptr; }
    if (commit_done_ev_) { cudaEventDestroy(commit_done_ev_); commit_done_ev_ = nullptr; }
    for (cudaEvent_t e : commit_ev_) {
        if (e) cudaEventDestroy(e);
    }
    commit_ev_.clear();
    for (cudaGraphExec_t g : draft_graphs_) {
        if (g) cudaGraphExecDestroy(g);
    }
    draft_graphs_.clear();
    graphs_on_ = true;
    draft_rounds_ = 0;
    commit_pending_ = false;
    commit_slot_ = -1;
    commit_n_ = 0;
    commit_pos0_ = 0;
    commit_next_l_ = 0;
    mask_x_set_ = false;
    d_mask_x_ = nullptr;
    d_pairs_ = nullptr;
    d_c_act_ = nullptr;
    d_c_xn_ = nullptr;
    d_c_k_ = nullptr;
    d_c_v_ = nullptr;
    d_c_pos_ = nullptr;
    c_wg_ws_ = basalt::kernels::wgemm::Workspace{};
    if (h_c_pos_) { cudaFreeHost(h_c_pos_); h_c_pos_ = nullptr; }
    for (SlotState& st : slots_) {
        if (st.ctx_ev) { cudaEventDestroy(st.ctx_ev); st.ctx_ev = nullptr; }
        if (st.ctx_stage) { cudaFreeHost(st.ctx_stage); st.ctx_stage = nullptr; }
    }
    slots_.clear();
    n_slots_ = 1;
    main_slot_ = 0;
    last_ctx_slot_ = -1;
    last_prefill_end_ = 0;
    if (h_tok_) { cudaFreeHost(h_tok_); h_tok_ = nullptr; }
    if (h_pos_) { cudaFreeHost(h_pos_); h_pos_ = nullptr; }
    if (h_out_ids_) { cudaFreeHost(h_out_ids_); h_out_ids_ = nullptr; }
    if (h_out_probs_) { cudaFreeHost(h_out_probs_); h_out_probs_ = nullptr; }
    d_row_ids_ = nullptr;
    head_mode_ = Dflash2Head::Whole;
    n_base_ = n_scored_ = 0;
    for (void* p : owned_dev_) {
        if (p) cudaFree(p);
    }
    owned_dev_.clear();
    if (pred_host_) { cudaFreeHost(pred_host_); pred_host_ = nullptr; }
    if (succ_host_) { cudaFreeHost(succ_host_); succ_host_ = nullptr; }
    d_pred_ = d_succ_ = nullptr;
    loaded_ = false;
}

void* QfnDflash2::dev_alloc(size_t bytes, std::string& err) {
    void* p = nullptr;
    const cudaError_t e = cudaMalloc(&p, bytes);
    if (e != cudaSuccess) {
        err = std::string("dflash2 cudaMalloc (") + std::to_string(bytes >> 20) + " MiB): " + cudaGetErrorString(e);
        return nullptr;
    }
    owned_dev_.push_back(p);
    vram_bytes_ += (uint64_t) bytes;
    return p;
}

bool QfnDflash2::present(const ModelFile& mf) {
    return mf.find("dflash2/data") != nullptr && mf.meta().get("dflash2") != nullptr;
}

bool QfnDflash2::plan_bytes(const ModelFile& mf, const ModelGeometry& g, int max_verify_S,
                            uint64_t& out_bytes, std::string& err, int n_slots) {
    out_bytes = 0;
    const Json* df = mf.meta().get("dflash2");
    if (!df || !df->is_object()) {
        err = "dflash2: missing meta[\"dflash2\"]";
        return false;
    }
    auto get_i = [&](const char* k, int def) -> int {
        const Json* j = df->get(k);
        return (j && j->is_number()) ? (int) j->i64() : def;
    };
    const int n_layers = get_i("n_layers", 5);
    const int H = get_i("hidden_size", (int) g.n_embd);
    const int FF = get_i("intermediate_size", 6144);
    const int n_head = get_i("n_head", 16);
    const int n_kv = get_i("n_head_kv", 2);
    const int head_dim = get_i("head_dim", 128);
    const int sw = get_i("sliding_window", 2048);
    const int B = get_i("block_size", 8);
    const int cg = get_i("conv_group_size", 16);
    const int sel_rank = get_i("selector_rank", 256);
    const Json* t_arr = df->get("target_layer_ids");
    const int n_targets = (t_arr && t_arr->is_array() && !t_arr->items.empty()) ? (int) t_arr->items.size() : 5;

    const int aq = n_head * head_dim;
    const int kv = n_kv * head_dim;
    const int dyn_rows = 4 * (H / cg);
    const int ring_cap = sw + kRingExtra;

    uint64_t b = 0;
    auto w_bytes = env_q4_mode() ? q4_bytes : q8_bytes;
    // Q4_0 (or Q8_0) projections on GPU (fc + 5 layers' attn/ffn/conv)
    b += (uint64_t) n_targets * w_bytes(H, H);
    b += (uint64_t) n_layers * (w_bytes(aq, H) + 2 * w_bytes(kv, H) + w_bytes(H, aq) +
                                2 * w_bytes(FF, H) + w_bytes(H, FF) + 2 * w_bytes(dyn_rows, H));
    // Norms + conv bases + selector.hidden (pred/succ live in mapped pinned host RAM)
    b += (uint64_t) (2 + n_layers * 10) * (uint64_t) H * sizeof(float);
    b += (uint64_t) sel_rank * (uint64_t) H * sizeof(uint16_t);
    // Fixed FP16 sliding-window KV ring per slot + taps + scratch/workspace margin
    b += (uint64_t) std::max(1, n_slots) * (uint64_t) n_layers * 2 * (uint64_t) ring_cap * (uint64_t) kv * sizeof(uint16_t);
    b += (uint64_t) n_targets * ((uint64_t) std::max(8, max_verify_S) * (uint64_t) H * sizeof(float) +
                                 (uint64_t) sw * (uint64_t) H * sizeof(uint16_t));
    b += (uint64_t) (B - 1) * 262144ull * sizeof(float);  // upper bound (listed mode uses ~1.2 MiB)
    b += (uint64_t) (B - 1) * (uint64_t) H * sizeof(float);  // d_mask_x_
    b += (uint64_t) basalt::kernels::candidate_path_pair_floats(std::max(1, B - 1), 16) * sizeof(float);  // d_pairs_
    b += 26ull << 20;  // scratch + commit/draft wgemm workspaces
    out_bytes = b;
    return true;
}

void QfnDflash2::note_prompt_slot(int slot, const int32_t* ids, int64_t n) {
    if (!loaded_ || head_mode_ != Dflash2Head::Listed || !ids || n <= 0) return;
    if (slot < 0 || slot >= n_slots_) return;
    slots_[(size_t) slot].ctx_rows.note_prompt(ids, n);
}

void QfnDflash2::note_prompt_slot(int slot, const int64_t* ids, int64_t n) {
    if (!loaded_ || head_mode_ != Dflash2Head::Listed || !ids || n <= 0) return;
    if (slot < 0 || slot >= n_slots_) return;
    slots_[(size_t) slot].ctx_rows.note_prompt(ids, n);
}

int QfnDflash2::tap_slot(int layer) const {
    for (size_t i = 0; i < tap_layers_.size(); ++i) {
        if (tap_layers_[i] == layer) return (int) i;
    }
    return -1;
}

float* QfnDflash2::verify_tap_ptr(int slot) {
    if (slot < 0 || slot >= (int) verify_tap_.size()) return nullptr;
    return verify_tap_[(size_t) slot];
}

void QfnDflash2::reset_slot(int slot, int64_t resume_pos) {
    if (slot < 0 || slot >= (int) slots_.size()) return;
    if (commit_pending_ && commit_stream_) {
        std::string ignored;
        (void) flush_commit_tail(n_layers_, commit_stream_, false, ignored);
        cudaStreamSynchronize(commit_stream_);
        commit_pending_ = false;
        commit_slot_ = -1;
        commit_next_l_ = 0;
    }
    SlotState& st = slots_[(size_t) slot];
    const int64_t r = std::max<int64_t>(0, resume_pos);
    if (r == 0) {
        st.kv_pos = 0;
        st.kv_start = 0;
    } else if (r > st.kv_pos || r < st.kv_start) {
        // Ring does not cover [..., r) (e.g. evicted checkpoint or restored snapshot without DFlash2 KV)
        st.kv_pos = r;
        st.kv_start = r;
    } else {
        st.kv_pos = r;
        st.kv_start = std::max(st.kv_start, r - sliding_window_);
    }
}

void QfnDflash2::invalidate_slot(int slot, int64_t pos) {
    if (slot < 0 || slot >= (int) slots_.size()) return;
    if (commit_pending_ && commit_slot_ == slot && commit_stream_) {
        std::string ignored;
        (void) flush_commit_tail(n_layers_, commit_stream_, false, ignored);
        cudaStreamSynchronize(commit_stream_);
        commit_pending_ = false;
        commit_slot_ = -1;
        commit_next_l_ = 0;
    }
    SlotState& st = slots_[(size_t) slot];
    const int64_t r = std::max<int64_t>(0, pos);
    st.kv_pos = r;
    st.kv_start = r;
}

bool QfnDflash2::copy_slot(int src, int dst, int64_t upto, cudaStream_t stream, std::string& err) {
    if (!loaded_) return true;
    if (src < 0 || src >= n_slots_ || dst < 0 || dst >= n_slots_) {
        err = "dflash2 copy_slot: slot index out of range";
        return false;
    }
    if (!join_commit(stream, err)) return false;
    const int64_t r = std::max<int64_t>(0, upto);
    SlotState& s = slots_[(size_t) src];
    SlotState& d = slots_[(size_t) dst];
    if (src == dst) {
        if (r == 0) {
            d.kv_pos = 0;
            d.kv_start = 0;
        } else if (r > d.kv_pos || r < d.kv_start) {
            d.kv_pos = r;
            d.kv_start = r;
        } else {
            d.kv_pos = r;
            d.kv_start = std::max(d.kv_start, r - sliding_window_);
        }
        return true;
    }
    const int kv = n_kv_ * head_dim_;
    const size_t kv_bytes = (size_t) ring_cap_ * (size_t) kv * sizeof(uint16_t);
    if (r > 0 && r >= s.kv_start && r <= s.kv_pos) {
        for (int l = 0; l < n_layers_; ++l) {
            if (cudaMemcpyAsync(d.dk[(size_t) l], s.dk[(size_t) l], kv_bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess ||
                cudaMemcpyAsync(d.dv[(size_t) l], s.dv[(size_t) l], kv_bytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                err = std::string("dflash2 copy_slot: ") + cudaGetErrorString(cudaGetLastError());
                return false;
            }
        }
        d.kv_pos = r;
        d.kv_start = std::max(s.kv_start, r - sliding_window_);
    } else {
        d.kv_pos = r;
        d.kv_start = r;
    }
    if (head_mode_ == Dflash2Head::Listed) {
        if (d.ctx_rows.busy() && d.ctx_ev) cudaEventSynchronize(d.ctx_ev);
        d.ctx_rows.copy_from(s.ctx_rows);
        if (last_ctx_slot_ == dst) last_ctx_slot_ = -1;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        err = std::string("dflash2 copy_slot sync: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    return true;
}

bool QfnDflash2::load(const ModelFile& mf, const ModelGeometry& g, const NativeHead* head,
                      int max_verify_S, LoadPlan& reads, std::string& err, int n_slots) {
    release();
    vram_bytes_ = 0;
    host_bytes_ = 0;
    n_slots_ = std::max(1, n_slots);
    main_slot_ = n_slots_ - 1;

    const Json* df = mf.meta().get("dflash2");
    if (!df || !df->is_object() || mf.find("dflash2/data") == nullptr) {
        err = "dflash2: missing dflash2/data section or meta[\"dflash2\"]";
        return false;
    }
    if (!head || !head->loaded()) {
        err = "dflash2: native_head must be loaded first";
        return false;
    }
    head_ = head;
    n_vocab_ = head_->n_out();
    max_verify_S_ = std::max(8, max_verify_S);

    auto get_i = [&](const char* k, int def) -> int {
        const Json* j = df->get(k);
        return (j && j->is_number()) ? (int) j->i64() : def;
    };
    auto get_f = [&](const char* k, float def) -> float {
        const Json* j = df->get(k);
        return (j && j->is_number()) ? (float) j->num() : def;
    };

    n_layers_ = get_i("n_layers", 5);
    hidden_size_ = get_i("hidden_size", (int) g.n_embd);
    intermediate_size_ = get_i("intermediate_size", 6144);
    n_head_ = get_i("n_head", 16);
    n_kv_ = get_i("n_head_kv", 2);
    head_dim_ = get_i("head_dim", 128);
    sliding_window_ = get_i("sliding_window", 2048);
    ring_cap_ = sliding_window_ + kRingExtra;
    block_size_ = get_i("block_size", 8);
    const Json* causal_j = df->get("is_causal");
    is_causal_ = causal_j ? causal_j->b : true;
    tap_hc_mean_ = !is_causal_;
    if (const char* e = std::getenv("BASALT_DFLASH2_TAP_MEAN")) tap_hc_mean_ = e[0] != '0';
    q4_mode_ = env_q4_mode();
    wfmt_ = q4_mode_ ? basalt::kernels::wgemm::Format::Q4 : basalt::kernels::wgemm::Format::Q8;
    rope_theta_ = get_f("rope_theta", 10000000.0f);
    eps_ = get_f("rms_norm_eps", 1e-6f);
    mask_token_id_ = get_i("mask_token_id", 248077);
    conv_group_ = get_i("conv_group_size", 16);
    selector_rank_ = get_i("selector_rank", 256);
    selector_top_k_ = get_i("selector_top_k", 16);

    if (hidden_size_ != g.n_embd || hidden_size_ % conv_group_ != 0 || head_->n_in() != hidden_size_) {
        err = "dflash2: incompatible hidden_size or conv_group_size";
        return false;
    }

    const Json* t_arr = df->get("target_layer_ids");
    if (!t_arr || !t_arr->is_array() || t_arr->items.empty() || (int) t_arr->items.size() > kMaxTargets) {
        err = "dflash2: invalid target_layer_ids";
        return false;
    }
    const int shift = env_shift();
    target_layers_.clear();
    tap_layers_.clear();
    for (const Json& it : t_arr->items) {
        const int tid = (int) it.i64();
        target_layers_.push_back(tid);
        tap_layers_.push_back(tid + shift);
    }

    const Json* tensors = df->get("tensors");
    if (!tensors || !tensors->is_object()) {
        err = "dflash2: missing tensors table in meta[\"dflash2\"]";
        return false;
    }

    const FileRange sec = mf.range("dflash2/data");
    const int fidx = reads.file(sec.path);
    int dev = 0;
    cudaGetDevice(&dev);

    auto queue_dev = [&](const std::string& name, void* dst, uint64_t expect_bytes) -> bool {
        const Json* tj = tensors->get(name);
        if (!tj || !tj->is_object()) {
            err = "dflash2: missing tensor " + name;
            return false;
        }
        const uint64_t off = (uint64_t) tj->get("offset")->u64();
        const uint64_t nb = (uint64_t) tj->get("bytes")->u64();
        if (expect_bytes != 0 && nb != expect_bytes) {
            err = "dflash2: tensor " + name + " size mismatch (" + std::to_string(nb) + " vs " + std::to_string(expect_bytes) + ")";
            return false;
        }
        LoadItem it;
        it.file = fidx;
        it.off = sec.offset + off;
        it.bytes = nb;
        it.dev = dst;
        it.device = dev;
        reads.add(it);
        return true;
    };

    auto queue_host = [&](const std::string& name, uint8_t* dst, uint64_t expect_bytes) -> bool {
        const Json* tj = tensors->get(name);
        if (!tj || !tj->is_object()) {
            err = "dflash2: missing tensor " + name;
            return false;
        }
        const uint64_t off = (uint64_t) tj->get("offset")->u64();
        const uint64_t nb = (uint64_t) tj->get("bytes")->u64();
        if (expect_bytes != 0 && nb != expect_bytes) {
            err = "dflash2: tensor " + name + " size mismatch (" + std::to_string(nb) + " vs " + std::to_string(expect_bytes) + ")";
            return false;
        }
        LoadItem it;
        it.file = fidx;
        it.off = sec.offset + off;
        it.bytes = nb;
        it.host = dst;
        reads.add(it);
        return true;
    };

    pending_q8_.reserve((size_t) (target_layers_.size() + (size_t) n_layers_ * 9));
    auto alloc_q8 = [&](const std::string& name, int64_t rows, int64_t cols, uint8_t*& out_ptr) -> bool {
        const uint64_t nb_q8 = q8_bytes(rows, cols);
        if (q4_mode_) {
            const uint64_t nb_q4 = q4_bytes(rows, cols);
            out_ptr = (uint8_t*) dev_alloc((size_t) nb_q4, err);
            if (!out_ptr) return false;
            auto hbuf = std::make_unique<uint8_t[]>((size_t) nb_q8);
            uint8_t* hptr = hbuf.get();
            pending_q8_.push_back({out_ptr, rows, cols, std::move(hbuf)});
            return queue_host(name, hptr, nb_q8);
        }
        out_ptr = (uint8_t*) dev_alloc((size_t) nb_q8, err);
        if (!out_ptr) return false;
        pending_q8_.push_back({out_ptr, rows, cols, nullptr});
        return queue_dev(name, out_ptr, nb_q8);
    };

    auto alloc_f32 = [&](const std::string& name, int64_t count, float*& out_ptr) -> bool {
        const uint64_t nb = (uint64_t) count * sizeof(float);
        out_ptr = (float*) dev_alloc((size_t) nb, err);
        if (!out_ptr) return false;
        return queue_dev(name, out_ptr, nb);
    };

    const int n_targets = (int) target_layers_.size();
    fc_.assign((size_t) n_targets, nullptr);
    for (int j = 0; j < n_targets; ++j) {
        if (!alloc_q8("fc." + std::to_string(j) + ".weight", hidden_size_, hidden_size_, fc_[(size_t) j])) return false;
    }
    if (!alloc_f32("hidden_norm.weight", hidden_size_, hidden_norm_)) return false;
    if (!alloc_f32("norm.weight", hidden_size_, norm_)) return false;

    const int groups = hidden_size_ / conv_group_;
    const int dyn_rows = 2 * 2 * groups;
    const int aq = n_head_ * head_dim_;
    const int kv = n_kv_ * head_dim_;

    layers_.resize((size_t) n_layers_);
    for (int l = 0; l < n_layers_; ++l) {
        LayerWeights& L = layers_[(size_t) l];
        const std::string p = "blk." + std::to_string(l) + ".";
        if (!alloc_q8(p + "attn_q.weight", aq, hidden_size_, L.attn_q)) return false;
        if (!alloc_q8(p + "attn_k.weight", kv, hidden_size_, L.attn_k)) return false;
        if (!alloc_q8(p + "attn_v.weight", kv, hidden_size_, L.attn_v)) return false;
        if (!alloc_q8(p + "attn_output.weight", hidden_size_, aq, L.attn_output)) return false;
        if (!alloc_q8(p + "ffn_gate.weight", intermediate_size_, hidden_size_, L.ffn_gate)) return false;
        if (!alloc_q8(p + "ffn_up.weight", intermediate_size_, hidden_size_, L.ffn_up)) return false;
        if (!alloc_q8(p + "ffn_down.weight", hidden_size_, intermediate_size_, L.ffn_down)) return false;
        if (!alloc_q8(p + "attn_conv.weight", dyn_rows, hidden_size_, L.attn_conv)) return false;
        if (!alloc_q8(p + "ffn_conv.weight", dyn_rows, hidden_size_, L.ffn_conv)) return false;
        if (!alloc_f32(p + "attn_norm.weight", hidden_size_, L.attn_norm)) return false;
        if (!alloc_f32(p + "ffn_norm.weight", hidden_size_, L.ffn_norm)) return false;
        if (!alloc_f32(p + "attn_q_norm.weight", head_dim_, L.q_norm)) return false;
        if (!alloc_f32(p + "attn_k_norm.weight", head_dim_, L.k_norm)) return false;
        if (!alloc_f32(p + "attn_conv.base", 4ll * hidden_size_, L.attn_conv_base)) return false;
        if (!alloc_f32(p + "ffn_conv.base", 4ll * hidden_size_, L.ffn_conv_base)) return false;
    }

    {
        const uint64_t nb = (uint64_t) selector_rank_ * (uint64_t) hidden_size_ * sizeof(uint16_t);
        sel_hidden_ = (uint16_t*) dev_alloc((size_t) nb, err);
        if (!sel_hidden_ || !queue_dev("selector.hidden.weight", sel_hidden_, nb)) return false;
    }

    auto alloc_mapped_cb = [&](const std::string& name, uint16_t*& host_ptr, const uint16_t*& dev_ptr) -> bool {
        const Json* tj = tensors->get(name);
        if (!tj || !tj->is_object()) {
            err = "dflash2: missing tensor " + name;
            return false;
        }
        const uint64_t off = (uint64_t) tj->get("offset")->u64();
        const uint64_t nb = (uint64_t) tj->get("bytes")->u64();
        const uint64_t expect = (uint64_t) n_vocab_ * (uint64_t) selector_rank_ * sizeof(uint16_t);
        if (nb != expect) {
            err = "dflash2: codebook " + name + " size mismatch";
            return false;
        }
        if (cudaHostAlloc((void**) &host_ptr, (size_t) nb, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
            err = "dflash2: cudaHostAllocMapped failed for " + name;
            return false;
        }
        void* dp = nullptr;
        if (cudaHostGetDevicePointer(&dp, host_ptr, 0) != cudaSuccess) {
            err = "dflash2: cudaHostGetDevicePointer failed for " + name;
            return false;
        }
        dev_ptr = (const uint16_t*) dp;
        host_bytes_ += nb;
        LoadItem it;
        it.file = fidx;
        it.off = sec.offset + off;
        it.bytes = nb;
        it.host = (uint8_t*) host_ptr;
        reads.add(it);
        return true;
    };
    if (!alloc_mapped_cb("selector.pred", pred_host_, d_pred_)) return false;
    if (!alloc_mapped_cb("selector.succ", succ_host_, d_succ_)) return false;

    // Fixed sliding-window FP16 KV ring per slot: [ring_cap][n_kv][head_dim] per layer.
    const size_t kv_bytes = (size_t) ring_cap_ * (size_t) kv * sizeof(uint16_t);
    slots_.resize((size_t) n_slots_);
    for (int s = 0; s < n_slots_; ++s) {
        SlotState& st = slots_[(size_t) s];
        st.dk.resize((size_t) n_layers_, nullptr);
        st.dv.resize((size_t) n_layers_, nullptr);
        for (int l = 0; l < n_layers_; ++l) {
            st.dk[(size_t) l] = (uint16_t*) dev_alloc(kv_bytes, err);
            st.dv[(size_t) l] = (uint16_t*) dev_alloc(kv_bytes, err);
            if (!st.dk[(size_t) l] || !st.dv[(size_t) l]) return false;
        }
    }

    // Tap buffers (verify F32 + prefill tail BF16).
    verify_tap_.resize((size_t) n_targets, nullptr);
    prefill_tap_.resize((size_t) n_targets, nullptr);
    for (int j = 0; j < n_targets; ++j) {
        verify_tap_[(size_t) j] = (float*) dev_alloc((size_t) max_verify_S_ * (size_t) hidden_size_ * sizeof(float), err);
        prefill_tap_[(size_t) j] = (uint16_t*) dev_alloc((size_t) sliding_window_ * (size_t) hidden_size_ * sizeof(uint16_t), err);
        if (!verify_tap_[(size_t) j] || !prefill_tap_[(size_t) j]) return false;
    }

    // Scratch buffers (sized for kRows=64 commit_prefill chunks and block_size=8 drafting).
    const int max_c = basalt::kernels::wgemm::kRows;  // 64
    const size_t act_b = std::max(basalt::kernels::wgemm::act_bytes(hidden_size_),
                                  basalt::kernels::wgemm::act_bytes(intermediate_size_)) * 1;
    // wgemm::act_bytes(K) is [16][K] bf16; for up to 64 rows we allocate 4 * act_bytes.
    d_act_ = dev_alloc(act_b * 4, err);
    d_acc_ = (float*) dev_alloc((size_t) max_c * (size_t) hidden_size_ * sizeof(float), err);
    d_x_ = (float*) dev_alloc((size_t) block_size_ * (size_t) hidden_size_ * sizeof(float), err);
    d_xn_ = (float*) dev_alloc((size_t) max_c * (size_t) hidden_size_ * sizeof(float), err);
    d_bh_ = (float*) dev_alloc((size_t) block_size_ * (size_t) hidden_size_ * sizeof(float), err);
    d_tmp_ = (float*) dev_alloc((size_t) max_c * (size_t) hidden_size_ * sizeof(float), err);
    d_dyn_ = (float*) dev_alloc((size_t) block_size_ * (size_t) dyn_rows * sizeof(float), err);
    d_q_ = (float*) dev_alloc((size_t) block_size_ * (size_t) aq * sizeof(float), err);
    d_qo_ = (float*) dev_alloc((size_t) block_size_ * (size_t) aq * sizeof(float), err);
    d_k_ = (float*) dev_alloc((size_t) max_c * (size_t) kv * sizeof(float), err);
    d_v_ = (float*) dev_alloc((size_t) max_c * (size_t) kv * sizeof(float), err);
    d_ao_ = (float*) dev_alloc((size_t) block_size_ * (size_t) aq * sizeof(float), err);
    d_gate_ = (float*) dev_alloc((size_t) block_size_ * (size_t) intermediate_size_ * sizeof(float), err);
    d_up_ = (float*) dev_alloc((size_t) block_size_ * (size_t) intermediate_size_ * sizeof(float), err);
    d_h_ = (float*) dev_alloc((size_t) block_size_ * (size_t) intermediate_size_ * sizeof(float), err);
    // Decide head scoring mode (#1423): Listed (~6x faster, saves ~5.8 MiB logits) when Q8_0 (raw or planar) or Q6_K
    // head is available. Uses pack's `mtp/draft_vocab` if present, else default BPE base (40,960) + special tail (320) + 1,024 ctx.
    head_mode_ = Dflash2Head::Whole;
    n_base_ = 0;
    n_scored_ = n_vocab_;
    int cc_major = 0;
    cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev);
    const bool q80_raw_ok = head_->type() == 8 && !head_->planes() && cc_major >= 8 &&
                            hidden_size_ >= 1024 && (hidden_size_ % 32) == 0;
    const bool q80_pln_ok = head_->type() == 8 && head_->planes() && cc_major >= 8 && (hidden_size_ % 256) == 0;
    const bool q6k_ok = head_->type() == 14 && (hidden_size_ % 256) == 0;
    const bool listed_ok = !env_head_whole() && (q80_raw_ok || q80_pln_ok || q6k_ok);
    if (listed_ok) {
        std::vector<int32_t> base_ids;
        if (mf.find("mtp/draft_vocab") != nullptr) {
            if (!dflash2_read_list(mf.range("mtp/draft_vocab"), n_vocab_, selector_top_k_, base_ids, err)) {
                return false;
            }
        } else {
            base_ids = dflash2_default_bpe_list(n_vocab_);
        }
        if ((int) base_ids.size() >= selector_top_k_ && (int64_t) base_ids.size() + Dflash2CtxRows::kRows <= n_vocab_) {
            head_mode_ = Dflash2Head::Listed;
            n_base_ = (int) base_ids.size();
            n_scored_ = n_base_ + (int) Dflash2CtxRows::kRows;
            d_row_ids_ = (int32_t*) dev_alloc((size_t) n_scored_ * sizeof(int32_t), err);
            if (!d_row_ids_) return false;
            std::vector<int32_t> init_ids((size_t) n_scored_, -1);
            std::copy(base_ids.begin(), base_ids.end(), init_ids.begin());
            if (cudaMemcpy(d_row_ids_, init_ids.data(), (size_t) n_scored_ * sizeof(int32_t),
                           cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "dflash2: failed to initialize listed draft-vocab device ids";
                return false;
            }
            for (int s = 0; s < n_slots_; ++s) {
                SlotState& st = slots_[(size_t) s];
                st.ctx_rows.reset(n_vocab_, base_ids.data(), n_base_);
                if (cudaHostAlloc((void**) &st.ctx_stage, (size_t) Dflash2CtxRows::kRows * sizeof(int32_t),
                                  cudaHostAllocDefault) != cudaSuccess ||
                    cudaEventCreateWithFlags(&st.ctx_ev, cudaEventDisableTiming) != cudaSuccess) {
                    err = "dflash2: failed to initialize per-slot listed draft-vocab buffers";
                    return false;
                }
            }
            last_ctx_slot_ = main_slot_;
            basalt::log::info("basalt dflash2", "draft head: listed (%d base + %lld ctx = %d of %d rows, %d slot%s, %s)",
                              n_base_, (long long) Dflash2CtxRows::kRows, n_scored_, n_vocab_,
                              n_slots_, n_slots_ == 1 ? "" : "s",
                              mf.find("mtp/draft_vocab") != nullptr ? "pack mtp/draft_vocab" : "default BPE+special");
        }
    }

    const size_t attn_sc = basalt::kernels::gqa_decode_scratch_floats(ring_cap_, block_size_, n_head_, head_dim_);
    d_attn_scratch_ = (float*) dev_alloc(attn_sc * sizeof(float), err);
    d_head_xq_ = dev_alloc(basalt::kernels::native_q8_1_bytes(hidden_size_, block_size_), err);
    d_logits_ = (float*) dev_alloc((size_t) (block_size_ - 1) * (size_t) n_scored_ * sizeof(float), err);
    d_sel_h_ = (float*) dev_alloc((size_t) (block_size_ - 1) * (size_t) selector_rank_ * sizeof(float), err);
    d_lp_ = (float*) dev_alloc((size_t) (block_size_ - 1) * (size_t) basalt::kernels::kLogprobStride * sizeof(float), err);
    d_lp_scratch_ = (float*) dev_alloc(basalt::kernels::row_logprobs_scratch_floats(block_size_ - 1, n_scored_) * sizeof(float), err);
    d_tok_ = (int32_t*) dev_alloc((size_t) block_size_ * sizeof(int32_t), err);
    d_pos_ = (int32_t*) dev_alloc((size_t) max_c * 3 * sizeof(int32_t), err);
    d_out_ids_ = (int32_t*) dev_alloc((size_t) (block_size_ - 1) * sizeof(int32_t), err);
    d_out_probs_ = (float*) dev_alloc((size_t) (block_size_ - 1) * sizeof(float), err);
    d_mask_x_ = (float*) dev_alloc((size_t) std::max(1, block_size_ - 1) * (size_t) hidden_size_ * sizeof(float), err);
    d_pairs_ = (float*) dev_alloc(
        basalt::kernels::candidate_path_pair_floats(std::max(1, block_size_ - 1), selector_top_k_) * sizeof(float), err);

    // Disjoint commit scratch + stream/events for overlapped commit_verify (#1490).
    d_c_act_ = dev_alloc(act_b * 4, err);
    d_c_xn_ = (float*) dev_alloc((size_t) max_c * (size_t) hidden_size_ * sizeof(float), err);
    d_c_k_ = (float*) dev_alloc((size_t) max_c * (size_t) kv * sizeof(float), err);
    d_c_v_ = (float*) dev_alloc((size_t) max_c * (size_t) kv * sizeof(float), err);
    d_c_pos_ = (int32_t*) dev_alloc((size_t) max_c * 3 * sizeof(int32_t), err);

    if (cudaHostAlloc((void**) &h_tok_, (size_t) block_size_ * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &h_pos_, (size_t) block_size_ * 3 * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &h_out_ids_, (size_t) (block_size_ - 1) * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &h_out_probs_, (size_t) (block_size_ - 1) * sizeof(float), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc((void**) &h_c_pos_, (size_t) n_slots_ * (size_t) max_c * 3 * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) {
        err = "dflash2: cudaHostAlloc staging failed";
        return false;
    }

    int least = 0, greatest = 0;
    cudaDeviceGetStreamPriorityRange(&least, &greatest);
    if (cudaStreamCreateWithPriority(&commit_stream_, cudaStreamNonBlocking, greatest) != cudaSuccess ||
        cudaEventCreateWithFlags(&commit_start_ev_, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&commit_done_ev_, cudaEventDisableTiming) != cudaSuccess) {
        err = "dflash2: failed to create commit stream/events";
        return false;
    }
    commit_ev_.assign((size_t) n_layers_, nullptr);
    for (cudaEvent_t& ev : commit_ev_) {
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
            err = "dflash2: failed to create commit layer event";
            return false;
        }
    }

    if (!d_act_ || !d_acc_ || !d_x_ || !d_xn_ || !d_bh_ || !d_tmp_ || !d_dyn_ || !d_q_ || !d_qo_ ||
        !d_k_ || !d_v_ || !d_ao_ || !d_gate_ || !d_up_ || !d_h_ || !d_attn_scratch_ || !d_head_xq_ ||
        !d_logits_ || !d_sel_h_ || !d_lp_ || !d_lp_scratch_ || !d_tok_ || !d_pos_ || !d_out_ids_ || !d_out_probs_ ||
        !d_mask_x_ || !d_pairs_ || !d_c_act_ || !d_c_xn_ || !d_c_k_ || !d_c_v_ || !d_c_pos_) {
        return false;
    }

    // Size wgemm workspace across all calls QfnDflash2 makes.
    namespace wg = basalt::kernels::wgemm;
    size_t max_p = 0, max_t = 0;
    auto need = [&](wg::Format fmt, int64_t K, std::initializer_list<int64_t> rows,
                    wg::Epilogue epi = wg::Epilogue::Store) {
        wg::Call c;
        c.fmt = fmt;
        c.K = K;
        c.epi = epi;
        c.n = 0;
        for (int64_t r : rows) c.m[c.n++].rows = r;
        size_t p = 0, t = 0;
        wg::workspace_need(c, p, t);
        max_p = std::max(max_p, p);
        max_t = std::max(max_t, t);
    };
    need(wfmt_, hidden_size_, {hidden_size_});
    need(wfmt_, hidden_size_, {kv, kv});
    need(wfmt_, hidden_size_, {dyn_rows});
    need(wfmt_, hidden_size_, {aq, kv, kv});
    need(wfmt_, hidden_size_, {intermediate_size_, intermediate_size_},
         q4_mode_ ? wg::Epilogue::SwiGLU : wg::Epilogue::Store);
    need(wfmt_, intermediate_size_, {hidden_size_});
    need(wg::Format::Bf16, hidden_size_, {selector_rank_});
    wg_ws_.partial_floats = max_p;
    wg_ws_.tickets_n = max_t;
    wg_ws_.partial = (float*) dev_alloc(max_p * sizeof(float), err);
    wg_ws_.tickets = (int32_t*) dev_alloc(max_t * sizeof(int32_t), err);
    c_wg_ws_.partial_floats = max_p;
    c_wg_ws_.tickets_n = max_t;
    c_wg_ws_.partial = (float*) dev_alloc(max_p * sizeof(float), err);
    c_wg_ws_.tickets = (int32_t*) dev_alloc(max_t * sizeof(int32_t), err);
    if (!wg_ws_.partial || !wg_ws_.tickets || !c_wg_ws_.partial || !c_wg_ws_.tickets) return false;
    cudaMemset(wg_ws_.tickets, 0, max_t * sizeof(int32_t));
    cudaMemset(c_wg_ws_.tickets, 0, max_t * sizeof(int32_t));

    rope_ = basalt::kernels::RopeSpec{};
    rope_.rot = head_dim_;
    rope_.theta = rope_theta_;

    for (int s = 0; s < n_slots_; ++s) reset_slot(s, 0);
    return true;
}

bool QfnDflash2::finish(std::string& err) {
    if (pending_q8_.empty()) {
        loaded_ = true;
        return true;
    }
    uint64_t max_bytes = 0;
    for (const auto& q : pending_q8_) max_bytes = std::max(max_bytes, q8_bytes(q.rows, q.cols));
    void* tmp = nullptr;
    if (cudaMalloc(&tmp, (size_t) max_bytes) != cudaSuccess) {
        err = "dflash2: out of VRAM converting Q8_0 weights to planes";
        return false;
    }
    for (const auto& q : pending_q8_) {
        const uint64_t nb = q8_bytes(q.rows, q.cols);
        if (q4_mode_) {
            if (cudaMemcpy(tmp, q.host.get(), (size_t) nb, cudaMemcpyHostToDevice) != cudaSuccess) {
                cudaFree(tmp);
                err = "dflash2: cudaMemcpy H2D failed during q8_to_q4_planes";
                return false;
            }
            basalt::kernels::wgemm::q8_to_q4_planes(tmp, q.rows, q.cols, q.ptr, nullptr);
        } else {
            if (cudaMemcpy(tmp, q.ptr, (size_t) nb, cudaMemcpyDeviceToDevice) != cudaSuccess) {
                cudaFree(tmp);
                err = "dflash2: cudaMemcpy failed during q8_planes";
                return false;
            }
            basalt::kernels::wgemm::q8_planes(tmp, q.rows, q.cols, q.ptr, nullptr);
        }
    }
    const cudaError_t e = cudaDeviceSynchronize();
    cudaFree(tmp);
    pending_q8_.clear();
    if (e != cudaSuccess) {
        err = std::string("dflash2 finish: ") + cudaGetErrorString(e);
        return false;
    }
    loaded_ = true;
    basalt::log::info("basalt", "dflash2: %d layers, %s weights, block=%d, window=%d, causal=%d, slots=%d, taps=[%d,%d,%d,%d,%d], "
                      "%.1f MiB VRAM + %.1f MiB mapped host codebooks",
                      n_layers_, q4_mode_ ? "Q4_0" : "Q8_0", block_size_, sliding_window_, is_causal_ ? 1 : 0, n_slots_,
                      tap_layers_.size() > 0 ? tap_layers_[0] : -1,
                      tap_layers_.size() > 1 ? tap_layers_[1] : -1,
                      tap_layers_.size() > 2 ? tap_layers_[2] : -1,
                      tap_layers_.size() > 3 ? tap_layers_[3] : -1,
                      tap_layers_.size() > 4 ? tap_layers_[4] : -1,
                      (double) vram_bytes_ / 1048576.0, (double) host_bytes_ / 1048576.0);
    return true;
}

bool QfnDflash2::commit_kv_from_acc(int slot, int n, int64_t pos0, cudaStream_t stream, std::string& err) {
    namespace wg = basalt::kernels::wgemm;
    SlotState& st = slots_[(size_t) slot];
    int32_t* hpos = h_c_pos_ + (size_t) slot * (size_t) wg::kRows * 3;
    build_pos3_ptr(hpos, n, pos0);
    cudaMemcpyAsync(d_c_pos_, hpos, (size_t) n * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, stream);

    wg::norm_pack(d_acc_, hidden_norm_, eps_, hidden_size_, n, d_c_act_, d_c_xn_, stream);
    const int kv = n_kv_ * head_dim_;
    for (int l = 0; l < n_layers_; ++l) {
        const LayerWeights& L = layers_[(size_t) l];
        wg::Call c;
        c.fmt = wfmt_;
        c.K = hidden_size_;
        c.n = 2;
        c.m[0] = {L.attn_k, kv, nullptr, d_c_k_, kv};
        c.m[1] = {L.attn_v, kv, nullptr, d_c_v_, kv};
        wg::gemm(c, d_c_act_, n, c_wg_ws_, stream);
        basalt::kernels::attn_qk_prepare(nullptr, d_c_k_, d_c_v_, nullptr, L.k_norm, eps_, rope_, d_c_pos_, n, 0, n_kv_,
                                         nullptr, st.dk[(size_t) l], st.dv[(size_t) l], pos0, stream, head_dim_, false,
                                         ring_cap_);
    }
    st.kv_pos = pos0 + n;
    st.kv_start = std::max(st.kv_start, st.kv_pos - sliding_window_);
    const cudaError_t e = cudaPeekAtLastError();
    if (e != cudaSuccess) {
        err = std::string("dflash2 commit_kv: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool QfnDflash2::flush_commit_tail(int upto, cudaStream_t cstream, bool record_ev, std::string& err) {
    namespace wg = basalt::kernels::wgemm;
    if (commit_slot_ < 0 || commit_slot_ >= n_slots_) return true;
    SlotState& st = slots_[(size_t) commit_slot_];
    const int n = commit_n_;
    const int64_t pos0 = commit_pos0_;
    const int kv = n_kv_ * head_dim_;
    if (commit_next_l_ == 0 && upto > 0) {
        wg::norm_pack(d_acc_, hidden_norm_, eps_, hidden_size_, n, d_c_act_, d_c_xn_, cstream);
    }
    while (commit_next_l_ < upto && commit_next_l_ < n_layers_) {
        const int l = commit_next_l_;
        const LayerWeights& L = layers_[(size_t) l];
        wg::Call c;
        c.fmt = wfmt_;
        c.K = hidden_size_;
        c.n = 2;
        c.m[0] = {L.attn_k, kv, nullptr, d_c_k_, kv};
        c.m[1] = {L.attn_v, kv, nullptr, d_c_v_, kv};
        wg::gemm(c, d_c_act_, n, c_wg_ws_, cstream);
        basalt::kernels::attn_qk_prepare(nullptr, d_c_k_, d_c_v_, nullptr, L.k_norm, eps_, rope_, d_c_pos_, n, 0, n_kv_,
                                         nullptr, st.dk[(size_t) l], st.dv[(size_t) l], pos0, cstream, head_dim_, false,
                                         ring_cap_);
        if (record_ev && cudaEventRecord(commit_ev_[(size_t) l], cstream) != cudaSuccess) {
            err = "dflash2: failed to record commit layer event";
            return false;
        }
        ++commit_next_l_;
    }
    if (commit_next_l_ >= n_layers_) {
        if (cudaEventRecord(commit_done_ev_, cstream) != cudaSuccess) {
            err = "dflash2: failed to record commit done event";
            return false;
        }
    }
    return true;
}

bool QfnDflash2::join_commit(cudaStream_t stream, std::string& err) {
    if (!commit_pending_) return true;
    if (commit_next_l_ < n_layers_) {
        if (!flush_commit_tail(n_layers_, commit_stream_, false, err)) return false;
    }
    if (cudaStreamWaitEvent(stream, commit_done_ev_, 0) != cudaSuccess) {
        err = "dflash2: stream wait for commit_done_ev failed";
        return false;
    }
    commit_pending_ = false;
    commit_slot_ = -1;
    commit_next_l_ = 0;
    return true;
}

bool QfnDflash2::commit_verify_slot(int slot, int row0, int n_accepted, int64_t pos0, cudaStream_t stream, std::string& err) {
    if (!loaded_ || n_accepted <= 0) return true;
    if (slot < 0 || slot >= n_slots_) {
        err = "dflash2 commit_verify_slot: slot out of range";
        return false;
    }
    if (row0 < 0 || row0 + n_accepted > max_verify_S_) {
        err = "dflash2 commit_verify_slot: [row0, row0 + n_accepted) exceeds max_verify_S";
        return false;
    }
    if (commit_pending_) {
        if (commit_next_l_ < n_layers_) {
            if (!flush_commit_tail(n_layers_, commit_stream_, false, err)) return false;
        }
        if (commit_slot_ == slot && cudaStreamSynchronize(commit_stream_) != cudaSuccess) {
            err = "dflash2: failed to sync commit_stream for same-slot commit";
            return false;
        }
        commit_pending_ = false;
        commit_slot_ = -1;
        commit_next_l_ = 0;
    }
    if (cudaEventRecord(commit_start_ev_, stream) != cudaSuccess ||
        cudaStreamWaitEvent(commit_stream_, commit_start_ev_, 0) != cudaSuccess) {
        err = "dflash2: failed to fork commit_verify";
        return false;
    }

    namespace wg = basalt::kernels::wgemm;
    int32_t* hpos = h_c_pos_ + (size_t) slot * (size_t) wg::kRows * 3;
    build_pos3_ptr(hpos, n_accepted, pos0);
    cudaMemcpyAsync(d_c_pos_, hpos, (size_t) n_accepted * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, commit_stream_);
    const int n_targets = (int) fc_.size();
    for (int j = 0; j < n_targets; ++j) {
        const float* src = verify_tap_[(size_t) j] + (size_t) row0 * (size_t) hidden_size_;
        wg::pack(src, hidden_size_, hidden_size_, n_accepted, d_c_act_, commit_stream_);
        wg::Call c;
        c.fmt = wfmt_;
        c.K = hidden_size_;
        c.epi = (j == 0) ? wg::Epilogue::Store : wg::Epilogue::Add;
        c.n = 1;
        c.m[0] = {fc_[(size_t) j], hidden_size_, nullptr, d_acc_, hidden_size_};
        wg::gemm(c, d_c_act_, n_accepted, c_wg_ws_, commit_stream_);
    }
    commit_slot_ = slot;
    commit_n_ = n_accepted;
    commit_pos0_ = pos0;
    commit_next_l_ = 0;
    commit_pending_ = true;
    SlotState& st = slots_[(size_t) slot];
    st.kv_pos = pos0 + n_accepted;
    st.kv_start = std::max(st.kv_start, st.kv_pos - sliding_window_);
    const cudaError_t e = cudaPeekAtLastError();
    if (e != cudaSuccess) {
        err = std::string("dflash2 commit_verify: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool QfnDflash2::prefill_tap_bf16(int slot, const uint16_t* mixed_bf, int64_t T, int64_t p0, int64_t prompt_end,
                                  cudaStream_t stream, std::string& err) {
    if (!loaded_ || slot < 0 || slot >= (int) prefill_tap_.size()) return true;
    last_prefill_end_ = prompt_end;
    const int64_t keep_from = std::max<int64_t>(0, prompt_end - sliding_window_);
    const int64_t ov_a = std::max(p0, keep_from);
    const int64_t ov_b = std::min(p0 + T, prompt_end);
    if (ov_a >= ov_b) return true;
    const int64_t count = ov_b - ov_a;
    const int64_t src_off = ov_a - p0;
    const int64_t dst_off = ov_a - keep_from;
    if (dst_off < 0 || dst_off + count > sliding_window_) {
        err = "dflash2 prefill_tap_bf16: tail slice out of bounds";
        return false;
    }
    const cudaError_t e = cudaMemcpyAsync(
        prefill_tap_[(size_t) slot] + (size_t) dst_off * (size_t) hidden_size_,
        mixed_bf + (size_t) src_off * (size_t) hidden_size_,
        (size_t) count * (size_t) hidden_size_ * sizeof(uint16_t),
        cudaMemcpyDeviceToDevice, stream);
    if (e != cudaSuccess) {
        err = std::string("dflash2 prefill_tap_bf16: ") + cudaGetErrorString(e);
        return false;
    }
    return true;
}

bool QfnDflash2::prefill_tap_hc_mean(int slot, const float* R, int hc, int64_t T, int64_t p0, int64_t prompt_end,
                                     cudaStream_t stream, std::string& err) {
    if (!loaded_ || slot < 0 || slot >= (int) prefill_tap_.size()) return true;
    last_prefill_end_ = prompt_end;
    const int64_t keep_from = std::max<int64_t>(0, prompt_end - sliding_window_);
    const int64_t ov_a = std::max(p0, keep_from);
    const int64_t ov_b = std::min(p0 + T, prompt_end);
    if (ov_a >= ov_b) return true;
    const int64_t count = ov_b - ov_a;
    const int64_t src_off = ov_a - p0;
    const int64_t dst_off = ov_a - keep_from;
    if (dst_off < 0 || dst_off + count > sliding_window_) {
        err = "dflash2 prefill_tap_hc_mean: tail slice out of bounds";
        return false;
    }
    basalt::kernels::hc_mean_bf16(
        R + (size_t) src_off * (size_t) hc * (size_t) hidden_size_,
        prefill_tap_[(size_t) slot] + (size_t) dst_off * (size_t) hidden_size_,
        hidden_size_, hc, (int) count, stream);
    return true;
}

bool QfnDflash2::commit_prefill(int64_t p0, int64_t T, int64_t prompt_end, cudaStream_t stream, std::string& err) {
    if (!loaded_) return true;
    if (!join_commit(stream, err)) return false;
    const int64_t keep_from = std::max<int64_t>(0, prompt_end - sliding_window_);
    const int64_t ov_a = std::max(p0, keep_from);
    const int64_t ov_b = std::min(p0 + T, prompt_end);
    if (ov_a >= ov_b) return true;

    namespace wg = basalt::kernels::wgemm;
    const int64_t total = ov_b - ov_a;
    const int64_t base_dst = ov_a - keep_from;
    const int n_targets = (int) fc_.size();
    const int max_c = wg::kRows;  // 64

    for (int64_t off = 0; off < total; off += max_c) {
        const int c = (int) std::min<int64_t>(max_c, total - off);
        for (int j = 0; j < n_targets; ++j) {
            const uint16_t* src = prefill_tap_[(size_t) j] + (size_t) (base_dst + off) * (size_t) hidden_size_;
            basalt::kernels::to_f32(src, d_tmp_, (int64_t) c * (int64_t) hidden_size_, stream);
            wg::pack(d_tmp_, hidden_size_, hidden_size_, c, d_act_, stream);
            wg::Call call;
            call.fmt = wfmt_;
            call.K = hidden_size_;
            call.epi = (j == 0) ? wg::Epilogue::Store : wg::Epilogue::Add;
            call.n = 1;
            call.m[0] = {fc_[(size_t) j], hidden_size_, nullptr, d_acc_, hidden_size_};
            wg::gemm(call, d_act_, c, wg_ws_, stream);
        }
        if (!commit_kv_from_acc(main_slot_, c, ov_a + off, stream, err)) return false;
    }
    return true;
}

void QfnDflash2::draft_pre_attn(int l, cudaStream_t stream) {
    namespace wg = basalt::kernels::wgemm;
    const int B = block_size_;
    const int H = hidden_size_;
    const int AQ = n_head_ * head_dim_;
    const int KV = n_kv_ * head_dim_;
    const int groups = H / conv_group_;
    const int dyn_rows = 2 * 2 * groups;
    const LayerWeights& L = layers_[(size_t) l];

    wg::norm_pack(d_x_, L.attn_norm, eps_, H, B, d_act_, d_xn_, stream);
    {
        wg::Call c;
        c.fmt = wfmt_;
        c.K = H;
        c.n = 1;
        c.m[0] = {L.attn_conv, dyn_rows, nullptr, d_dyn_, dyn_rows};
        wg::gemm(c, d_act_, B, wg_ws_, stream);
    }
    basalt::kernels::dyn_conv2(d_xn_, d_dyn_, dyn_rows, L.attn_conv_base, d_bh_, B, H, conv_group_, stream);
    wg::pack(d_bh_, H, H, B, d_act_, stream);
    {
        wg::Call c;
        c.fmt = wfmt_;
        c.K = H;
        c.n = 3;
        c.m[0] = {L.attn_q, AQ, nullptr, d_q_, AQ};
        c.m[1] = {L.attn_k, KV, nullptr, d_k_, KV};
        c.m[2] = {L.attn_v, KV, nullptr, d_v_, KV};
        wg::gemm(c, d_act_, B, wg_ws_, stream);
    }
}

void QfnDflash2::draft_post_attn(int l, cudaStream_t stream) {
    namespace wg = basalt::kernels::wgemm;
    const int B = block_size_;
    const int H = hidden_size_;
    const int FF = intermediate_size_;
    const int AQ = n_head_ * head_dim_;
    const int groups = H / conv_group_;
    const int dyn_rows = 2 * 2 * groups;
    const LayerWeights& L = layers_[(size_t) l];

    wg::pack(d_ao_, AQ, AQ, B, d_act_, stream);
    {
        wg::Call c;
        c.fmt = wfmt_;
        c.K = AQ;
        c.n = 1;
        c.m[0] = {L.attn_output, H, nullptr, d_tmp_, H};
        wg::gemm(c, d_act_, B, wg_ws_, stream);
    }
    basalt::kernels::dyn_conv2(d_tmp_, d_dyn_ + 2 * groups, dyn_rows, L.attn_conv_base + 2 * H, d_bh_, B, H, conv_group_, stream);
    basalt::kernels::add_scaled(d_x_, d_bh_, nullptr, (int64_t) B * H, stream);

    wg::norm_pack(d_x_, L.ffn_norm, eps_, H, B, d_act_, d_xn_, stream);
    {
        wg::Call c;
        c.fmt = wfmt_;
        c.K = H;
        c.n = 1;
        c.m[0] = {L.ffn_conv, dyn_rows, nullptr, d_dyn_, dyn_rows};
        wg::gemm(c, d_act_, B, wg_ws_, stream);
    }
    basalt::kernels::dyn_conv2(d_xn_, d_dyn_, dyn_rows, L.ffn_conv_base, d_bh_, B, H, conv_group_, stream);
    wg::pack(d_bh_, H, H, B, d_act_, stream);
    if (q4_mode_) {
        wg::Call c;
        c.fmt = wfmt_;
        c.K = H;
        c.epi = wg::Epilogue::SwiGLU;
        c.n = 2;
        c.m[0] = {L.ffn_gate, FF, nullptr, nullptr, FF};
        c.m[1] = {L.ffn_up, FF, nullptr, nullptr, FF};
        c.act_out = d_h_;
        wg::gemm(c, d_act_, B, wg_ws_, stream);
        wg::Call cd;
        cd.fmt = wfmt_;
        cd.K = FF;
        cd.n = 1;
        cd.m[0] = {L.ffn_down, H, nullptr, d_tmp_, H};
        wg::gemm(cd, d_h_, B, wg_ws_, stream);
    } else {
        {
            wg::Call c;
            c.fmt = wfmt_;
            c.K = H;
            c.n = 2;
            c.m[0] = {L.ffn_gate, FF, nullptr, d_gate_, FF};
            c.m[1] = {L.ffn_up, FF, nullptr, d_up_, FF};
            wg::gemm(c, d_act_, B, wg_ws_, stream);
        }
        basalt::kernels::swiglu_scaled(d_gate_, d_up_, nullptr, nullptr, d_h_, B, FF, FF, stream);
        wg::pack(d_h_, FF, FF, B, d_act_, stream);
        {
            wg::Call c;
            c.fmt = wfmt_;
            c.K = FF;
            c.n = 1;
            c.m[0] = {L.ffn_down, H, nullptr, d_tmp_, H};
            wg::gemm(c, d_act_, B, wg_ws_, stream);
        }
    }
    basalt::kernels::dyn_conv2(d_tmp_, d_dyn_ + 2 * groups, dyn_rows, L.ffn_conv_base + 2 * H, d_bh_, B, H, conv_group_, stream);
    basalt::kernels::add_scaled(d_x_, d_bh_, nullptr, (int64_t) B * H, stream);
}

void QfnDflash2::draft_head(int n_draft, cudaStream_t stream, bool& head_ok) {
    namespace wg = basalt::kernels::wgemm;
    const int H = hidden_size_;
    wg::norm_pack(d_x_ + H, norm_, eps_, H, n_draft, d_act_, d_xn_, stream);
    if (head_mode_ == Dflash2Head::Listed) {
        basalt::kernels::native_quantize_q8_1(d_xn_, d_head_xq_, H, n_draft, stream);
        if (head_->type() == 14) {
            head_ok = basalt::kernels::native_q6_k_mmvq_rows_multi(head_->weights(), d_row_ids_, d_head_xq_,
                                                                   d_logits_, H, n_scored_, n_draft, stream);
        } else if (head_->planes()) {
            head_ok = basalt::kernels::native_q8_planes_mmvq_rows(head_->weights(), n_vocab_, d_row_ids_, d_head_xq_,
                                                                  d_logits_, H, n_scored_, n_draft, stream);
        } else {
            head_ok = basalt::kernels::native_q8_0_mmvq_rows(head_->weights(), d_row_ids_, d_head_xq_,
                                                             d_logits_, H, n_scored_, n_draft, stream);
        }
    } else {
        std::string ignored;
        head_ok = head_->run_rows(d_xn_, n_draft, d_head_xq_, d_logits_, stream, ignored);
    }
    {
        wg::Call c;
        c.fmt = wg::Format::Bf16;
        c.K = H;
        c.n = 1;
        c.m[0] = {(const uint8_t*) sel_hidden_, selector_rank_, nullptr, d_sel_h_, selector_rank_};
        wg::gemm(c, d_act_, n_draft, wg_ws_, stream);
    }
    basalt::kernels::row_logprobs(d_logits_, n_draft, head_mode_ == Dflash2Head::Listed ? n_scored_ : n_vocab_,
                                  d_tok_ + 1, selector_top_k_, d_lp_, d_lp_scratch_, stream,
                                  head_mode_ == Dflash2Head::Listed ? d_row_ids_ : nullptr);
}

void QfnDflash2::draft_part(int k, const NativeEmbed* emb, int n_draft, cudaStream_t stream, bool& head_ok) {
    if (k == 0) emb->gather_dev(d_tok_, 1, d_x_, stream);
    else draft_post_attn(k - 1, stream);
    if (k < n_layers_) draft_pre_attn(k, stream);
    else draft_head(n_draft, stream, head_ok);
}

void QfnDflash2::run_draft_part(int k, const NativeEmbed* emb, int n_draft, cudaStream_t stream, bool& head_ok) {
    if (graphs_on_ && n_draft == block_size_ - 1 && draft_graphs_.size() == (size_t) n_layers_ + 1) {
        cudaGraphExec_t& g = draft_graphs_[(size_t) k];
        if (!g) {
            cudaGraph_t graph = nullptr;
            bool ok = cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) == cudaSuccess;
            if (ok) {
                draft_part(k, emb, n_draft, stream, head_ok);
                ok = head_ok && cudaStreamEndCapture(stream, &graph) == cudaSuccess &&
                     cudaGraphInstantiateWithFlags(&g, graph, 0) == cudaSuccess;
            }
            if (graph) cudaGraphDestroy(graph);
            if (!ok) {
                (void) cudaGetLastError();
                if (g) cudaGraphExecDestroy(g);
                g = nullptr;
                graphs_on_ = false;
                basalt::log::warn("basalt dflash2", "drafter graphs failed to capture; falling back to direct launches");
            }
        }
        if (g && cudaGraphLaunch(g, stream) == cudaSuccess) return;
        (void) cudaGetLastError();
        graphs_on_ = false;
    }
    draft_part(k, emb, n_draft, stream, head_ok);
}

bool QfnDflash2::draft_launch_slot(int slot, int32_t anchor, int64_t pos, int max_drafts, cudaStream_t stream,
                                   std::string& err, float temp, uint64_t seed) {
    if (!loaded_) {
        err = "dflash2: not loaded";
        return false;
    }
    if (slot < 0 || slot >= n_slots_) {
        err = "dflash2: slot index out of range";
        return false;
    }
    const NativeEmbed* emb = native_embed();
    if (!emb) {
        err = "dflash2: native_embed is null";
        return false;
    }

    SlotState& st = slots_[(size_t) slot];
    const int B = block_size_;  // 8
    const int D1 = B - 1;
    const int H = hidden_size_;

    if (!mask_x_set_) {
        for (int i = 1; i < B; ++i) h_tok_[i] = mask_token_id_;
        cudaMemcpyAsync(d_tok_ + 1, h_tok_ + 1, (size_t) D1 * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
        emb->gather_dev(d_tok_ + 1, D1, d_mask_x_, stream);
        mask_x_set_ = true;
    }

    h_tok_[0] = anchor;
    for (int i = 0; i < B; ++i) {
        const int32_t p = (int32_t) (pos + i);
        h_pos_[i * 3 + 0] = p;
        h_pos_[i * 3 + 1] = p;
        h_pos_[i * 3 + 2] = p;
    }

    cudaMemcpyAsync(d_tok_, h_tok_, sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_pos_, h_pos_, (size_t) B * 3 * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(d_x_ + H, d_mask_x_, (size_t) D1 * (size_t) H * sizeof(float), cudaMemcpyDeviceToDevice, stream);

    // Overlap commit_verify's K/V ring writes layer-by-layer when committing into this same slot and ring cells are disjoint (#1490).
    bool forked = commit_pending_ && commit_slot_ == slot;
    if (commit_pending_ && (!forked || !cells_apart(commit_pos0_, commit_n_, pos, B, ring_cap_))) {
        if (!join_commit(stream, err)) return false;
        forked = false;
    }

    // Run round 0 ungraphed so every kernel initializes once before CUDA graph capture (#1488).
    if (draft_graphs_.empty() && draft_rounds_ > 0) draft_graphs_.assign((size_t) n_layers_ + 1, nullptr);
    ++draft_rounds_;

    bool head_ok = true;
    for (int l = 0; l < n_layers_; ++l) {
        run_draft_part(l, emb, D1, stream, head_ok);
        const LayerWeights& L = layers_[(size_t) l];
        basalt::kernels::attn_qk_prepare(d_q_, d_k_, d_v_, L.q_norm, L.k_norm, eps_, rope_, d_pos_, B,
                                         n_head_, n_kv_, d_qo_, st.dk[(size_t) l], st.dv[(size_t) l], pos, stream,
                                         head_dim_, false, ring_cap_);
        if (forked) {
            if (!flush_commit_tail(l + 1, commit_stream_, true, err) ||
                cudaStreamWaitEvent(stream, commit_ev_[(size_t) l], 0) != cudaSuccess) {
                if (err.empty()) err = "dflash2: stream wait for commit layer event failed";
                return false;
            }
        }
        int64_t win = sliding_window_;
        bool block_win = false;
        if (st.kv_start > 0 && pos - st.kv_start < (int64_t) sliding_window_ - 1) {
            win = std::max<int64_t>(1, pos - st.kv_start + 1);
            block_win = true;
        }
        basalt::kernels::gqa_window_attn(d_qo_, st.dk[(size_t) l], st.dv[(size_t) l], n_head_, n_kv_, head_dim_,
                                         pos, B, pos + B, win, ring_cap_, d_attn_scratch_, ring_cap_,
                                         d_ao_, stream, block_win, {}, is_causal_);
    }
    if (forked) {
        commit_pending_ = false;
        commit_slot_ = -1;
        commit_next_l_ = 0;
    }

    const int n_draft = std::min(D1, max_drafts);
    if (n_draft <= 0) return true;

    if (head_mode_ == Dflash2Head::Listed) {
        if (st.ctx_rows.busy() && cudaEventQuery(st.ctx_ev) == cudaSuccess) st.ctx_rows.released();
        st.ctx_rows.note(anchor);
        if (last_ctx_slot_ != slot) {
            if (st.ctx_rows.busy()) {
                cudaEventSynchronize(st.ctx_ev);
                st.ctx_rows.released();
            }
            st.ctx_rows.stage_all(st.ctx_stage);
            if (cudaMemcpyAsync(d_row_ids_ + n_base_, st.ctx_stage,
                                (size_t) Dflash2CtxRows::kRows * sizeof(int32_t),
                                cudaMemcpyHostToDevice, stream) == cudaSuccess &&
                cudaEventRecord(st.ctx_ev, stream) == cudaSuccess) {
                st.ctx_rows.mark_all_synced();
                last_ctx_slot_ = slot;
            } else {
                st.ctx_rows.released();
            }
        } else {
            const Dflash2CtxRows::Upload up = st.ctx_rows.stage(st.ctx_stage);
            if (up.spans > 0) {
                bool copy_ok = true;
                for (int s = 0; s < up.spans; ++s) {
                    if (cudaMemcpyAsync(d_row_ids_ + n_base_ + up.first[s], st.ctx_stage + up.first[s],
                                        (size_t) up.n[s] * sizeof(int32_t), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                        copy_ok = false;
                        break;
                    }
                }
                if (copy_ok && cudaEventRecord(st.ctx_ev, stream) == cudaSuccess) st.ctx_rows.sent(up);
                else st.ctx_rows.released();
            }
        }
    }

    run_draft_part(n_layers_, emb, n_draft, stream, head_ok);
    if (!head_ok) {
        err = head_mode_ == Dflash2Head::Listed
            ? "dflash2: native_q8_0_mmvq_rows unavailable for listed head"
            : "dflash2: head run_rows failed";
        return false;
    }

    basalt::kernels::CandidateDraw draw;
    draw.temperature = temp;
    draw.seed = seed;
    draw.pos0 = pos + 1;
    basalt::kernels::candidate_path(d_lp_, basalt::kernels::kLogprobStride, selector_top_k_, d_sel_h_,
                                    d_pred_, d_succ_, selector_rank_, d_tok_, n_draft,
                                    d_out_ids_, d_out_probs_, draw, stream, d_pairs_);

    cudaMemcpyAsync(h_out_ids_, d_out_ids_, (size_t) n_draft * sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
    cudaMemcpyAsync(h_out_probs_, d_out_probs_, (size_t) n_draft * sizeof(float), cudaMemcpyDeviceToHost, stream);
    return true;
}

bool QfnDflash2::draft_wait(int max_drafts, int32_t* out_ids, float* out_probs, cudaStream_t stream, std::string& err) {
    const int n_draft = std::min(block_size_ - 1, max_drafts);
    if (n_draft <= 0) return true;
    const cudaError_t e = cudaStreamSynchronize(stream);
    if (e != cudaSuccess) {
        err = std::string("dflash2 draft sync: ") + cudaGetErrorString(e);
        return false;
    }
    std::memcpy(out_ids, h_out_ids_, (size_t) n_draft * sizeof(int32_t));
    std::memcpy(out_probs, h_out_probs_, (size_t) n_draft * sizeof(float));
    return true;
}

bool QfnDflash2::draft_slot(int slot, int32_t anchor, int64_t pos, int max_drafts, int32_t* out_ids, float* out_probs,
                            cudaStream_t stream, std::string& err, float temp, uint64_t seed) {
    return draft_launch_slot(slot, anchor, pos, max_drafts, stream, err, temp, seed) &&
           draft_wait(max_drafts, out_ids, out_probs, stream, err);
}

}  // namespace basalt::core
