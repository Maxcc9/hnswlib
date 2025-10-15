#pragma once
#include <unordered_map>
#include <fstream>
#include <mutex>
#include <algorithm>
#include <assert.h>

namespace hnswlib {
/**
 * @class BruteforceSearch
 * @brief 一個實現暴力搜尋的類別，用於精確但較慢的最近鄰搜尋。
 *
 * 這個類別會線性掃描所有資料點，以找出最接近查詢點的鄰居。
 * 它主要用於測試、比較或在資料集很小的情況下使用。
 *
 * @tparam dist_t 距離計算的資料類型 (例如 float 或 int)。
 */
template<typename dist_t>
class BruteforceSearch : public AlgorithmInterface<dist_t> {
 public:
    // 指向儲存資料的記憶體區塊的指標。
    // 資料格式為：[特徵向量][標籤][特徵向量][標籤]...
    char *data_;
    // 索引能容納的最大元素數量。
    size_t maxelements_;
    // 目前索引中的元素數量。
    size_t cur_element_count;
    // 每個元素（包括特徵向量和標籤）所佔的位元組大小。
    size_t size_per_element_;

    // 特徵向量的位元組大小。
    size_t data_size_;
    // 用於計算距離的函式指標。
    DISTFUNC <dist_t> fstdistfunc_;
    // 傳遞給距離計算函式的額外參數。
    void *dist_func_param_;
    // 用於保護索引修改操作的互斥鎖，確保執行緒安全。
    std::mutex index_lock;

    // 將外部標籤映射到內部索引 ID 的字典。
    std::unordered_map<labeltype, size_t > dict_external_to_internal;


    /**
     * @brief 預設建構函式。
     * @param s 一個指向 SpaceInterface 物件的指標，用於定義距離空間。
     */
    BruteforceSearch(SpaceInterface <dist_t> *s)
        : data_(nullptr),
            maxelements_(0),
            cur_element_count(0),
            size_per_element_(0),
            data_size_(0),
            dist_func_param_(nullptr) {
    }


    /**
     * @brief 從檔案載入索引的建構函式。
     * @param s 一個指向 SpaceInterface 物件的指標。
     * @param location 索引檔案的路徑。
     */
    BruteforceSearch(SpaceInterface<dist_t> *s, const std::string &location)
        : data_(nullptr),
            maxelements_(0),
            cur_element_count(0),
            size_per_element_(0),
            data_size_(0),
            dist_func_param_(nullptr) {
        loadIndex(location, s);
    }


    /**
     * @brief 初始化一個新的暴力搜尋索引的建構函式。
     * @param s 一個指向 SpaceInterface 物件的指標。
     * @param maxElements 索引能容納的最大元素數量。
     */
    BruteforceSearch(SpaceInterface <dist_t> *s, size_t maxElements) {
        maxelements_ = maxElements;
        data_size_ = s->get_data_size();
        fstdistfunc_ = s->get_dist_func();
        dist_func_param_ = s->get_dist_func_param();
        size_per_element_ = data_size_ + sizeof(labeltype);
        data_ = (char *) malloc(maxElements * size_per_element_);
        if (data_ == nullptr)
            throw std::runtime_error("Not enough memory: BruteforceSearch failed to allocate data");
        cur_element_count = 0;
    }


    /**
     * @brief 解構函式，釋放分配的記憶體。
     */
    ~BruteforceSearch() {
        free(data_);
    }


    /**
     * @brief 將一個新的資料點加入索引。
     *
     * 如果具有相同標籤的點已存在，它將被更新。
     *
     * @param datapoint 指向新資料點特徵向量的指標。
     * @param label 新資料點的外部標籤。
     * @param replace_deleted 這個參數在暴力搜尋中未使用。
     */
    void addPoint(const void *datapoint, labeltype label, bool replace_deleted = false) {
        int idx;
        {
            std::unique_lock<std::mutex> lock(index_lock);

            auto search = dict_external_to_internal.find(label);
            if (search != dict_external_to_internal.end()) {
                // 如果標籤已存在，取得其內部 ID
                idx = search->second;
            } else {
                // 如果是新標籤，分配一個新的內部 ID
                if (cur_element_count >= maxelements_) {
                    throw std::runtime_error("The number of elements exceeds the specified limit\n");
                }
                idx = cur_element_count;
                dict_external_to_internal[label] = idx;
                cur_element_count++;
            }
        }
        // 將標籤和特徵向量複製到記憶體中
        memcpy(data_ + size_per_element_ * idx + data_size_, &label, sizeof(labeltype));
        memcpy(data_ + size_per_element_ * idx, datapoint, data_size_);
    }


    /**
     * @brief 從索引中移除一個資料點。
     *
     * 為了保持資料的連續性，這個函式會將最後一個元素移動到被移除元素的位置。
     *
     * @param cur_external 要移除的資料點的外部標籤。
     */
    void removePoint(labeltype cur_external) {
        std::unique_lock<std::mutex> lock(index_lock);

        auto found = dict_external_to_internal.find(cur_external);
        if (found == dict_external_to_internal.end()) {
            // 如果標籤不存在，則不執行任何操作
            return;
        }

        // 從標籤映射中移除
        dict_external_to_internal.erase(found);

        size_t cur_c = found->second; // 被移除元素的內部 ID
        
        // 如果被移除的不是最後一個元素，將最後一個元素移到當前位置
        if (cur_c != cur_element_count - 1) {
            labeltype label = *((labeltype*)(data_ + size_per_element_ * (cur_element_count-1) + data_size_));
            dict_external_to_internal[label] = cur_c;
            memcpy(data_ + size_per_element_ * cur_c,
                   data_ + size_per_element_ * (cur_element_count-1),
                   data_size_+sizeof(labeltype));
        }
        cur_element_count--;
    }


    /**
     * @brief 搜尋 k 個最近鄰。
     *
     * @param query_data 指向查詢向量的指標。
     * @param k 要尋找的鄰居數量。
     * @param isIdAllowed 一個可選的過濾器函式，用於排除某些資料點。
     * @return 一個優先佇列，包含 k 個最近鄰的 (距離, 標籤) 對。
     */
    std::priority_queue<std::pair<dist_t, labeltype >>
    searchKnn(const void *query_data, size_t k, BaseFilterFunctor* isIdAllowed = nullptr) const {
        assert(k <= cur_element_count);
        std::priority_queue<std::pair<dist_t, labeltype >> topResults;
        if (cur_element_count == 0) return topResults;

        // 初始化 topResults，包含前 k 個元素
        for (size_t i = 0; i < k; i++) {
            dist_t dist = fstdistfunc_(query_data, data_ + size_per_element_ * i, dist_func_param_);
            labeltype label = *((labeltype*) (data_ + size_per_element_ * i + data_size_));
            if ((!isIdAllowed) || (*isIdAllowed)(label)) {
                topResults.emplace(dist, label);
            }
        }

        // 取得目前找到的第 k 遠的距離
        dist_t lastdist = topResults.empty() ? std::numeric_limits<dist_t>::max() : topResults.top().first;

        // 遍歷剩餘的元素
        for (size_t i = k; i < cur_element_count; i++) {
            dist_t dist = fstdistfunc_(query_data, data_ + size_per_element_ * i, dist_func_param_);
            if (dist <= lastdist) {
                labeltype label = *((labeltype *) (data_ + size_per_element_ * i + data_size_));
                if ((!isIdAllowed) || (*isIdAllowed)(label)) {
                    topResults.emplace(dist, label);
                }
                // 維護優先佇列的大小為 k
                if (topResults.size() > k)
                    topResults.pop();

                if (!topResults.empty()) {
                    lastdist = topResults.top().first;
                }
            }
        }
        return topResults;
    }


    /**
     * @brief 將索引儲存到檔案。
     * @param location 儲存索引的檔案路徑。
     */
    void saveIndex(const std::string &location) {
        std::ofstream output(location, std::ios::binary);
        std::streampos position;

        writeBinaryPOD(output, maxelements_);
        writeBinaryPOD(output, size_per_element_);
        writeBinaryPOD(output, cur_element_count);

        output.write(data_, cur_element_count * size_per_element_);

        output.close();
    }


    /**
     * @brief 從檔案載入索引。
     * @param location 索引檔案的路徑。
     * @param s 一個指向 SpaceInterface 物件的指標。
     */
    void loadIndex(const std::string &location, SpaceInterface<dist_t> *s) {
        std::ifstream input(location, std::ios::binary);
        std::streampos position;

        readBinaryPOD(input, maxelements_);
        readBinaryPOD(input, size_per_element_);
        readBinaryPOD(input, cur_element_count);

        data_size_ = s->get_data_size();
        fstdistfunc_ = s->get_dist_func();
        dist_func_param_ = s->get_dist_func_param();
        size_per_element_ = data_size_ + sizeof(labeltype);
        
        // 重新分配記憶體並載入資料
        data_ = (char *) malloc(maxelements_ * size_per_element_);
        if (data_ == nullptr)
            throw std::runtime_error("Not enough memory: loadIndex failed to allocate data");

        input.read(data_, cur_element_count * size_per_element_);
        
        // 重新建立標籤到內部 ID 的映射
        for(size_t i = 0; i < cur_element_count; i++){
            labeltype label = *((labeltype*)(data_ + size_per_element_ * i + data_size_));
            dict_external_to_internal[label] = i;
        }

        input.close();
    }
};
}  // namespace hnswlib