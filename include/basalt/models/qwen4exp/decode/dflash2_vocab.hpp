// include/basalt/models/qwen4exp/decode/dflash2_vocab.hpp - the DFlash 2 head's draft vocabulary (host only): which rows
// the head scores, the pack's list (or default BPE base + special tail), and the context rows a conversation adds.
#pragma once

#include "basalt/core/model_file.hpp"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::core {

/// What the drafter's head scores: every row, or the draft vocabulary's rows by id.
enum class Dflash2Head { Whole, Listed };

/// The base tier of a draft vocabulary of `n` int32 ids (its ids up to the first descent; an added tier may follow) the
/// head scores: its length, when the list holds 1 .. n_vocab ids and the tier's ids are strictly ascending (so distinct),
/// inside [0, n_vocab) and at least `top_k` of them; else 0 and `why`.
inline int64_t dflash2_list_base(const int32_t* ids, int64_t n, int64_t n_vocab, int top_k, std::string& why) {
    if (n < 1 || n > n_vocab) { why = "holds no ids or more ids than the vocabulary"; return 0; }
    int64_t n_base = n;
    for (int64_t i = 1; i < n; ++i)
        if (ids[i] <= ids[i - 1]) {
            if (ids[i] == ids[i - 1]) { why = "repeats a token id"; return 0; }
            n_base = i;
            break;
        }
    if (ids[0] < 0 || ids[n_base - 1] >= n_vocab) { why = "holds a token id outside the vocabulary"; return 0; }
    if (n_base < top_k) { why = "lists fewer tokens than the head's candidates"; return 0; }
    return n_base;
}

/// Bind's read of the draft vocabulary at `r`: its base tier (dflash2_list_base), or false with `err`.
inline bool dflash2_read_list(const FileRange& r, int64_t n_vocab, int top_k, std::vector<int32_t>& base, std::string& err) {
    const uint64_t bytes = r.size();
    if (bytes == 0 || bytes % 4 != 0 || bytes / 4 > (uint64_t) n_vocab) {
        err = "dflash2: the draft vocabulary is not 1 .. n_vocab int32 token ids";
        return false;
    }
    std::vector<int32_t> ids((size_t) (bytes / 4));
    if (!read_range_at(r, 0, ids.data(), bytes, err)) return false;
    std::string why;
    const int64_t n_base = dflash2_list_base(ids.data(), (int64_t) ids.size(), n_vocab, top_k, why);
    if (n_base == 0) { err = "dflash2: the draft vocabulary " + why; return false; }
    ids.resize((size_t) n_base);
    base = std::move(ids);
    return true;
}

/// Fallback BPE draft vocabulary for packs without `mtp/draft_vocab`: the lowest `bpe_base` BPE merge IDs (most frequent
/// tokens in byte-level BPE) plus the special-token tail `[n_vocab - special_tail, n_vocab)` (e.g., Qwen4's 276 special
/// tokens at 248044..248319), strictly ascending.
inline std::vector<int32_t> dflash2_default_bpe_list(int64_t n_vocab, int64_t bpe_base = 40960, int64_t special_tail = 320) {
    std::vector<int32_t> out;
    if (n_vocab <= 0) return out;
    const int64_t lo_end = std::min(bpe_base, n_vocab);
    const int64_t hi_beg = std::max(lo_end, n_vocab - special_tail);
    out.reserve((size_t) (lo_end + (n_vocab - hi_beg)));
    for (int64_t i = 0; i < lo_end; ++i) out.push_back((int32_t) i);
    for (int64_t i = hi_beg; i < n_vocab; ++i) out.push_back((int32_t) i);
    return out;
}

/// The context rows after the listed ones: tokens the list lacks that the conversations used, the oldest replaced
/// first. The ring is the host's; `stage` copies its rows into a staging buffer the device copies from, and the
/// staging is not rewritten until `released`, so a prompt noted while a copy is pending cannot change what it reads.
/// Not locked: the caller serializes.
class Dflash2CtxRows {
public:
    static constexpr int64_t kRows = 1024;
    static constexpr int64_t kPromptRows = 768;   ///< the most a prompt takes

    struct Upload {
        int64_t first[2] = {0, 0}, n[2] = {0, 0};
        int spans = 0;
        int64_t upto = 0;
    };

    void reset(int64_t n_vocab, const int32_t* base, int64_t n_base) {
        scored_.assign((size_t) n_vocab, 0);
        for (int64_t i = 0; i < n_base; ++i) scored_[(size_t) base[i]] = 1;
        ring_.assign((size_t) kRows, -1);
        at_ = sent_ = 0;
        busy_ = false;
    }

    void note(int32_t t) {
        if (t < 0 || (size_t) t >= scored_.size() || scored_[(size_t) t] != 0) return;
        int32_t& slot = ring_[(size_t) (at_ % kRows)];
        if (slot >= 0) scored_[(size_t) slot] = 0;
        slot = t;
        scored_[(size_t) t] = 2;
        ++at_;
    }

    template <typename Int>
    void note_prompt(const Int* ids, int64_t n) {
        const int64_t nv = (int64_t) scored_.size();
        int64_t from = 0, distinct = 0;
        for (int64_t i = n - 1; i >= 0; --i) {
            const int64_t t = (int64_t) ids[i];
            if (t < 0 || t >= nv || scored_[(size_t) t] != 0) continue;
            if (distinct == kPromptRows) { from = i + 1; break; }
            scored_[(size_t) t] = 3;
            ++distinct;
        }
        for (int64_t i = from; i < n; ++i) {
            const int64_t t = (int64_t) ids[i];
            if (t < 0 || t >= nv || scored_[(size_t) t] != 3) continue;
            scored_[(size_t) t] = 0;
            note((int32_t) t);
        }
    }

    Upload stage(int32_t* stage) {
        Upload u;
        const int64_t n = std::min(at_ - sent_, kRows);
        if (busy_ || n == 0) return u;
        const int64_t first = (at_ - n) % kRows, n1 = std::min(n, kRows - first);
        u.first[0] = first;
        u.n[0] = n1;
        u.spans = 1;
        if (n > n1) {
            u.n[1] = n - n1;
            u.spans = 2;
        }
        for (int k = 0; k < u.spans; ++k)
            std::copy(ring_.begin() + u.first[k], ring_.begin() + u.first[k] + u.n[k], stage + u.first[k]);
        u.upto = at_;
        busy_ = true;
        return u;
    }

    void sent(const Upload& u) { sent_ = std::max(sent_, u.upto); }
    void released() { busy_ = false; }
    bool busy() const { return busy_; }

    /// Copy the full context ring into `stage` (used on multi-slot switch) and mark it busy.
    void stage_all(int32_t* stage) {
        std::copy(ring_.begin(), ring_.end(), stage);
        busy_ = true;
    }
    void mark_all_synced() { sent_ = at_; }
    void copy_from(const Dflash2CtxRows& src) {
        scored_ = src.scored_;
        ring_ = src.ring_;
        at_ = src.at_;
        sent_ = 0;
        busy_ = false;
    }

    int32_t row(int64_t i) const { return ring_[(size_t) i]; }
    int scored(int32_t t) const { return scored_[(size_t) t]; }
    int64_t noted() const { return at_; }

private:
    std::vector<uint8_t> scored_;
    std::vector<int32_t> ring_;
    int64_t at_ = 0, sent_ = 0;
    bool busy_ = false;
};

}  // namespace basalt::core
