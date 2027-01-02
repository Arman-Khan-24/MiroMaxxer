// MicroMaxxer v0.4 memory budget accountant (MicroMaxxer-owned).
#include "mmx_engine.hpp"

#include <chrono>
#include <limits>

namespace mmx {

uint64_t now_ns() {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

MemoryBudget::MemoryBudget(const mmx_budget_config& cfg) {
    total_limit_ = cfg.total_limit;
    for (int i = 0; i < kBudgetCategoryCount; ++i) {
        category_limit_[i] = (i < MMX_BUDGET_CATEGORIES)
                                 ? cfg.category_limit[i]
                                 : cfg.total_limit;
    }
}

MemoryBudget::MemoryBudget(const mmx_budget_config_v04& cfg) {
    total_limit_ = cfg.total_limit;
    for (int i = 0; i < kBudgetCategoryCount; ++i) {
        category_limit_[i] = cfg.category_limit[i];
    }
}

int MemoryBudget::reserve(Category category, uint64_t bytes) {
    const int c = static_cast<int>(category);
    if (c < 0 || c >= kBudgetCategoryCount) return MMX_E_INVALID;
    std::lock_guard<std::mutex> lock(mutex_);
    if (bytes == 0) return MMX_OK;
    const bool overflow_category = current_[c] > std::numeric_limits<uint64_t>::max() - bytes;
    const bool overflow_total = total_current_ > std::numeric_limits<uint64_t>::max() - bytes;
    const bool over_category = overflow_category || current_[c] + bytes > category_limit_[c];
    const bool over_total = overflow_total || total_current_ + bytes > total_limit_;
    if (over_category || over_total) {
        ++rejected_;
        return MMX_E_BUDGET;
    }
    current_[c] += bytes;
    total_current_ += bytes;
    if (current_[c] > peak_[c]) peak_[c] = current_[c];
    if (total_current_ > total_peak_) total_peak_ = total_current_;
    return MMX_OK;
}

void MemoryBudget::note_rejected() {
    std::lock_guard<std::mutex> lock(mutex_);
    ++rejected_;
}

int MemoryBudget::release(Category category, uint64_t bytes) {
    const int c = static_cast<int>(category);
    if (c < 0 || c >= kBudgetCategoryCount) return MMX_E_INVALID;
    std::lock_guard<std::mutex> lock(mutex_);
    if (bytes > current_[c] || bytes > total_current_) return MMX_E_INVALID;
    current_[c] -= bytes;
    total_current_ -= bytes;
    return MMX_OK;
}

mmx_budget_stats MemoryBudget::stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    mmx_budget_stats out{};
    for (int i = 0; i < MMX_BUDGET_CATEGORIES; ++i) {
        out.current[i] = current_[i];
        out.peak[i] = peak_[i];
    }
    out.total_current = total_current_;
    out.total_peak = total_peak_;
    out.total_limit = total_limit_;
    out.rejected_reservations = rejected_;
    return out;
}

mmx_budget_stats_v04 MemoryBudget::stats_v04() const {
    std::lock_guard<std::mutex> lock(mutex_);
    mmx_budget_stats_v04 out{};
    for (int i = 0; i < kBudgetCategoryCount; ++i) {
        out.current[i] = current_[i];
        out.peak[i] = peak_[i];
    }
    out.total_current = total_current_;
    out.total_peak = total_peak_;
    out.total_limit = total_limit_;
    out.rejected_reservations = rejected_;
    return out;
}

BudgetLimitsSnapshot MemoryBudget::snapshot() const {
    std::lock_guard<std::mutex> lock(mutex_);
    BudgetLimitsSnapshot out{};
    out.total_limit = total_limit_;
    for (int i = 0; i < kBudgetCategoryCount; ++i) {
        out.category_limit[i] = category_limit_[i];
        out.current[i] = current_[i];
        out.peak[i] = peak_[i];
    }
    out.total_current = total_current_;
    out.total_peak = total_peak_;
    out.rejected = rejected_;
    return out;
}

int reserve_category(MemoryBudget& budget, int category, uint64_t bytes) {
    if (category < 0 || category >= kBudgetCategoryCount) return MMX_E_INVALID;
    return budget.reserve(static_cast<Category>(category), bytes);
}

int release_category(MemoryBudget& budget, int category, uint64_t bytes) {
    if (category < 0 || category >= kBudgetCategoryCount) return MMX_E_INVALID;
    return budget.release(static_cast<Category>(category), bytes);
}

int BudgetHold::acquire(MemoryBudget* budget, Category category, uint64_t bytes) {
    if (!budget) return MMX_E_INVALID;
    reset();
    const int rc = budget->reserve(category, bytes);
    if (rc != MMX_OK) return rc;
    budget_ = budget;
    category_ = category;
    bytes_ = bytes;
    return MMX_OK;
}

void BudgetHold::reset() {
    if (budget_ && bytes_ > 0) {
        (void)budget_->release(category_, bytes_);
    }
    budget_ = nullptr;
    bytes_ = 0;
}

} // namespace mmx

extern "C" {

void* mmx_budget_create(const mmx_budget_config* config) {
    if (!config || config->total_limit == 0) return nullptr;
    try {
        return new mmx::MemoryBudget(*config);
    } catch (...) {
        return nullptr;
    }
}

void* mmx_budget_v04_create(const mmx_budget_config_v04* config) {
    if (!config || config->total_limit == 0) return nullptr;
    try {
        return new mmx::MemoryBudget(*config);
    } catch (...) {
        return nullptr;
    }
}

void mmx_budget_destroy(void* budget) {
    delete static_cast<mmx::MemoryBudget*>(budget);
}

int mmx_budget_reserve(void* budget, int category, uint64_t bytes) {
    if (!budget || category < 0 || category >= MMX_BUDGET_CATEGORIES) return MMX_E_INVALID;
    try {
        return static_cast<mmx::MemoryBudget*>(budget)->reserve(static_cast<mmx::Category>(category), bytes);
    } catch (...) {
        return MMX_E_INVALID;
    }
}

int mmx_budget_release(void* budget, int category, uint64_t bytes) {
    if (!budget || category < 0 || category >= MMX_BUDGET_CATEGORIES) return MMX_E_INVALID;
    try {
        return static_cast<mmx::MemoryBudget*>(budget)->release(static_cast<mmx::Category>(category), bytes);
    } catch (...) {
        return MMX_E_INVALID;
    }
}

int mmx_budget_get_stats(const void* budget, mmx_budget_stats* out) {
    if (!budget || !out) return MMX_E_INVALID;
    try {
        *out = static_cast<const mmx::MemoryBudget*>(budget)->stats();
        return MMX_OK;
    } catch (...) {
        return MMX_E_INVALID;
    }
}

int mmx_budget_v04_reserve(void* budget, int category, uint64_t bytes) {
    if (!budget || category < 0 || category >= MMX_BUDGET_V04_CATEGORIES) return MMX_E_INVALID;
    try {
        return mmx::reserve_category(*static_cast<mmx::MemoryBudget*>(budget), category, bytes);
    } catch (...) {
        return MMX_E_INVALID;
    }
}

int mmx_budget_v04_release(void* budget, int category, uint64_t bytes) {
    if (!budget || category < 0 || category >= MMX_BUDGET_V04_CATEGORIES) return MMX_E_INVALID;
    try {
        return mmx::release_category(*static_cast<mmx::MemoryBudget*>(budget), category, bytes);
    } catch (...) {
        return MMX_E_INVALID;
    }
}

int mmx_budget_v04_get_stats(const void* budget, mmx_budget_stats_v04* out) {
    if (!budget || !out) return MMX_E_INVALID;
    try {
        *out = static_cast<const mmx::MemoryBudget*>(budget)->stats_v04();
        return MMX_OK;
    } catch (...) {
        return MMX_E_INVALID;
    }
}

int mmx_budget_get_stats_v04(const void* budget, mmx_budget_stats_v04* out) {
    return mmx_budget_v04_get_stats(budget, out);
}

} // extern "C"
