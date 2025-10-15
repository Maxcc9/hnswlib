#pragma once

// https://github.com/nmslib/hnswlib/pull/508
// This allows others to provide their own error stream (e.g. RcppHNSW)
#ifndef HNSWLIB_ERR_OVERRIDE
  #define HNSWERR std::cerr
#else
  #define HNSWERR HNSWLIB_ERR_OVERRIDE
#endif

// 偵測並啟用 SIMD (SSE, AVX, AVX512) 指令集以加速計算
#ifndef NO_MANUAL_VECTORIZATION
#if (defined(__SSE__) || _M_IX86_FP > 0 || defined(_M_AMD64) || defined(_M_X64))
#define USE_SSE
#ifdef __AVX__
#define USE_AVX
#ifdef __AVX512F__
#define USE_AVX512
#endif
#endif
#endif
#endif

#if defined(USE_AVX) || defined(USE_SSE)
#ifdef _MSC_VER
#include <intrin.h>
#include <stdexcept>
static void cpuid(int32_t out[4], int32_t eax, int32_t ecx) {
    __cpuidex(out, eax, ecx);
}
static __int64 xgetbv(unsigned int x) {
    return _xgetbv(x);
}
#else
#include <x86intrin.h>
#include <cpuid.h>
#include <stdint.h>
static void cpuid(int32_t cpuInfo[4], int32_t eax, int32_t ecx) {
    __cpuid_count(eax, ecx, cpuInfo[0], cpuInfo[1], cpuInfo[2], cpuInfo[3]);
}
static uint64_t xgetbv(unsigned int index) {
    uint32_t eax, edx;
    __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(index));
    return ((uint64_t)edx << 32) | eax;
}
#endif

#if defined(USE_AVX512)
#include <immintrin.h>
#endif

#if defined(__GNUC__)
#define PORTABLE_ALIGN32 __attribute__((aligned(32)))
#define PORTABLE_ALIGN64 __attribute__((aligned(64)))
#else
#define PORTABLE_ALIGN32 __declspec(align(32))
#define PORTABLE_ALIGN64 __declspec(align(64))
#endif

// Adapted from https://github.com/Mysticial/FeatureDetector
#define _XCR_XFEATURE_ENABLED_MASK  0

static bool AVXCapable() {
    int cpuInfo[4];

    // CPU support
    cpuid(cpuInfo, 0, 0);
    int nIds = cpuInfo[0];

    bool HW_AVX = false;
    if (nIds >= 0x00000001) {
        cpuid(cpuInfo, 0x00000001, 0);
        HW_AVX = (cpuInfo[2] & ((int)1 << 28)) != 0;
    }

    // OS support
    cpuid(cpuInfo, 1, 0);

    bool osUsesXSAVE_XRSTORE = (cpuInfo[2] & (1 << 27)) != 0;
    bool cpuAVXSuport = (cpuInfo[2] & (1 << 28)) != 0;

    bool avxSupported = false;
    if (osUsesXSAVE_XRSTORE && cpuAVXSuport) {
        uint64_t xcrFeatureMask = xgetbv(_XCR_XFEATURE_ENABLED_MASK);
        avxSupported = (xcrFeatureMask & 0x6) == 0x6;
    }
    return HW_AVX && avxSupported;
}

static bool AVX512Capable() {
    if (!AVXCapable()) return false;

    int cpuInfo[4];

    // CPU support
    cpuid(cpuInfo, 0, 0);
    int nIds = cpuInfo[0];

    bool HW_AVX512F = false;
    if (nIds >= 0x00000007) {  //  AVX512 Foundation
        cpuid(cpuInfo, 0x00000007, 0);
        HW_AVX512F = (cpuInfo[1] & ((int)1 << 16)) != 0;
    }

    // OS support
    cpuid(cpuInfo, 1, 0);

    bool osUsesXSAVE_XRSTORE = (cpuInfo[2] & (1 << 27)) != 0;
    bool cpuAVXSuport = (cpuInfo[2] & (1 << 28)) != 0;

    bool avx512Supported = false;
    if (osUsesXSAVE_XRSTORE && cpuAVXSuport) {
        uint64_t xcrFeatureMask = xgetbv(_XCR_XFEATURE_ENABLED_MASK);
        avx512Supported = (xcrFeatureMask & 0xe6) == 0xe6;
    }
    return HW_AVX512F && avx512Supported;
}
#endif

#include <queue>
#include <vector>
#include <iostream>
#include <string.h>

namespace hnswlib {
// 定義用於標識資料點的標籤類型
typedef size_t labeltype;

/**
 * @class BaseFilterFunctor
 * @brief 過濾器的基礎類別，用於在搜尋過程中決定是否應考慮某個資料點。
 *
 * 使用者可以繼承這個類別並覆寫 operator() 來實現自訂的過濾邏輯。
 * 例如，可以根據標籤或其他元資料來過濾。
 */
class BaseFilterFunctor {
 public:
    // 虛擬的 operator()，預設不過濾任何東西 (返回 true)。
    virtual bool operator()(hnswlib::labeltype id) { return true; }
    virtual ~BaseFilterFunctor() {};
};

/**
 * @class BaseSearchStopCondition
 * @brief 搜尋停止條件的抽象基礎類別。
 *
 * 這個類別允許使用者定義複雜的搜尋停止邏輯，而不僅僅是找到 k 個最近鄰。
 * 例如，可以用於半徑搜尋 (epsilon search) 或分組搜尋。
 *
 * @tparam dist_t 距離的資料類型。
 */
template<typename dist_t>
class BaseSearchStopCondition {
 public:
    // 將一個點加入到臨時結果中
    virtual void add_point_to_result(labeltype label, const void *datapoint, dist_t dist) = 0;

    // 從臨時結果中移除一個點
    virtual void remove_point_from_result(labeltype label, const void *datapoint, dist_t dist) = 0;

    // 判斷是否應該停止整個搜尋過程
    virtual bool should_stop_search(dist_t candidate_dist, dist_t lowerBound) = 0;

    // 判斷是否應該考慮一個候選點 (將其加入候選佇列)
    virtual bool should_consider_candidate(dist_t candidate_dist, dist_t lowerBound) = 0;

    // 判斷是否需要從結果中移除多餘的點
    virtual bool should_remove_extra() = 0;

    // 在搜尋結束後，對最終結果進行過濾
    virtual void filter_results(std::vector<std::pair<dist_t, labeltype >> &candidates) = 0;

    virtual ~BaseSearchStopCondition() {}
};

// 用於優先佇列的比較器，按距離從小到大排序
template <typename T>
class pairGreater {
 public:
    bool operator()(const T& p1, const T& p2) {
        return p1.first > p2.first;
    }
};

// 將 POD (Plain Old Data) 類型以二進位形式寫入輸出流
template<typename T>
static void writeBinaryPOD(std::ostream &out, const T &podRef) {
    out.write((char *) &podRef, sizeof(T));
}

// 從輸入流中讀取 POD 類型
template<typename T>
static void readBinaryPOD(std::istream &in, T &podRef) {
    in.read((char *) &podRef, sizeof(T));
}

// 定義距離計算函式的函式指標類型
template<typename MTYPE>
using DISTFUNC = MTYPE(*)(const void *, const void *, const void *);

/**
 * @class SpaceInterface
 * @brief 定義距離空間的介面。
 *
 * 這個介面封裝了與特定距離度量相關的所有資訊，
 * 包括資料大小、距離計算函式以及傳遞給該函式的參數。
 *
 * @tparam MTYPE 距離的資料類型。
 */
template<typename MTYPE>
class SpaceInterface {
 public:
    // 獲取單個資料點（特徵向量）的大小（以位元組為單位）。
    virtual size_t get_data_size() = 0;

    // 獲取距離計算函式的指標。
    virtual DISTFUNC<MTYPE> get_dist_func() = 0;

    // 獲取傳遞給距離計算函式的參數（通常是向量維度）。
    virtual void *get_dist_func_param() = 0;

    virtual ~SpaceInterface() {}
};

/**
 * @class AlgorithmInterface
 * @brief 定義最近鄰搜尋演算法的通用介面。
 *
 * 所有 ANN 演算法（如 HNSW 和 BruteForceSearch）都應實現此介面。
 *
 * @tparam dist_t 距離的資料類型。
 */
template<typename dist_t>
class AlgorithmInterface {
 public:
    /**
     * @brief 向索引中添加一個資料點。
     * @param datapoint 指向資料點特徵向量的指標。
     * @param label 資料點的唯一標籤。
     * @param replace_deleted 是否允許替換已標記為刪除的元素。
     */
    virtual void addPoint(const void *datapoint, labeltype label, bool replace_deleted = false) = 0;

    /**
     * @brief 搜尋 k 個最近的鄰居。
     * @param query_data 指向查詢向量的指標。
     * @param k 要尋找的鄰居數量。
     * @param isIdAllowed 可選的過濾器，用於排除某些結果。
     * @return 一個優先佇列，其中包含 (距離, 標籤) 對，按距離從大到小排序（最遠的在頂部）。
     */
    virtual std::priority_queue<std::pair<dist_t, labeltype>>
        searchKnn(const void*, size_t, BaseFilterFunctor* isIdAllowed = nullptr) const = 0;

    /**
     * @brief 搜尋 k 個最近的鄰居，並按距離從近到遠的順序返回。
     * @return 一個向量，其中包含 (距離, 標籤) 對，按距離從小到大排序。
     */
    virtual std::vector<std::pair<dist_t, labeltype>>
        searchKnnCloserFirst(const void* query_data, size_t k, BaseFilterFunctor* isIdAllowed = nullptr) const;

    // 將索引保存到檔案。
    virtual void saveIndex(const std::string &location) = 0;
    virtual ~AlgorithmInterface(){
    }
};

// searchKnnCloserFirst 的預設實現
template<typename dist_t>
std::vector<std::pair<dist_t, labeltype>>
AlgorithmInterface<dist_t>::searchKnnCloserFirst(const void* query_data, size_t k,
                                                 BaseFilterFunctor* isIdAllowed) const {
    std::vector<std::pair<dist_t, labeltype>> result;

    // searchKnn 返回的優先佇列是最大堆（最遠的在頂部）
    auto ret = searchKnn(query_data, k, isIdAllowed);
    {
        // 將最大堆轉換為按距離遞增排序的向量
        size_t sz = ret.size();
        result.resize(sz);
        while (!ret.empty()) {
            result[--sz] = ret.top();
            ret.pop();
        }
    }

    return result;
}
}  // namespace hnswlib

// 包含所有具體的實現
#include "space_l2.h"
#include "space_ip.h"
#include "stop_condition.h"
#include "bruteforce.h"
#include "hnswalg.h"