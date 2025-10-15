#pragma once

#include <mutex>
#include <string.h>
#include <deque>

namespace hnswlib {
// 定義訪問列表中的標記類型
typedef unsigned short int vl_type;

/**
 * @class VisitedList
 * @brief 用於在圖形搜尋期間追蹤已訪問節點的輔助類別。
 *
 * 為了避免在每次搜尋時都重新初始化一個大的布林陣列，這個類別使用一個計數器 `curV`。
 * 每次搜尋開始時，`curV` 會遞增。如果 `mass[node_id]` 的值等於 `curV`，
 * 則表示該節點在當前搜尋中已被訪問。
 * 當 `curV` 溢位時，會重置整個 `mass` 陣列。
 */
class VisitedList {
 public:
    // 當前搜尋的標記。
    vl_type curV;
    // 儲存每個元素訪問狀態的陣列。
    vl_type *mass;
    // 陣列中的元素總數。
    unsigned int numelements;

    /**
     * @brief 建構函式。
     * @param numelements1 要追蹤的元素總數。
     */
    VisitedList(int numelements1) {
        curV = -1;
        numelements = numelements1;
        mass = new vl_type[numelements];
    }

    /**
     * @brief 為一次新的搜尋重置訪問列表。
     *
     * 這個函式會遞增 `curV`。如果 `curV` 變為 0（表示發生了溢位），
     * 則會將整個 `mass` 陣列清零。
     */
    void reset() {
        curV++;
        if (curV == 0) {
            memset(mass, 0, sizeof(vl_type) * numelements);
            curV++;
        }
    }

    /**
     * @brief 解構函式，釋放 `mass` 陣列。
     */
    ~VisitedList() { delete[] mass; }
};
///////////////////////////////////////////////////////////
//
// Class for multi-threaded pool-management of VisitedLists
//
/////////////////////////////////////////////////////////

/**
 * @class VisitedListPool
 * @brief 一個執行緒安全的池，用於管理 VisitedList 物件。
 *
 * 在多執行緒環境中，每個搜尋執行緒都需要自己的 VisitedList。
 * 這個池允許執行緒重複使用 VisitedList 物件，從而避免了頻繁的記憶體分配和釋放，
 * 提高了效能。
 */
class VisitedListPool {
    // 儲存可用的 VisitedList 物件的雙端佇列。
    std::deque<VisitedList *> pool;
    // 用於保護池操作的互斥鎖。
    std::mutex poolguard;
    // 池中每個 VisitedList 的元素數量。
    int numelements;

 public:
    /**
     * @brief 建構函式。
     * @param initmaxpools 初始時在池中建立的 VisitedList 數量。
     * @param numelements1 每個 VisitedList 應管理的最大元素數量。
     */
    VisitedListPool(int initmaxpools, int numelements1) {
        numelements = numelements1;
        for (int i = 0; i < initmaxpools; i++)
            pool.push_front(new VisitedList(numelements));
    }

    /**
     * @brief 從池中取得一個可用的 VisitedList。
     *
     * 如果池是空的，則會建立一個新的 VisitedList。
     * @return 一個指向 VisitedList 物件的指標。
     */
    VisitedList *getFreeVisitedList() {
        VisitedList *rez;
        {
            std::unique_lock <std::mutex> lock(poolguard);
            if (pool.size() > 0) {
                rez = pool.front();
                pool.pop_front();
            } else {
                rez = new VisitedList(numelements);
            }
        }
        rez->reset(); // 重置列表以供新的搜尋使用
        return rez;
    }

    /**
     * @brief 將一個使用完畢的 VisitedList 歸還到池中。
     * @param vl 指向要歸還的 VisitedList 物件的指標。
     */
    void releaseVisitedList(VisitedList *vl) {
        std::unique_lock <std::mutex> lock(poolguard);
        pool.push_front(vl);
    }

    /**
     * @brief 解構函式，釋放池中所有的 VisitedList 物件。
     */
    ~VisitedListPool() {
        while (pool.size()) {
            VisitedList *rez = pool.front();
            pool.pop_front();
            delete rez;
        }
    }
};
}  // namespace hnswlib