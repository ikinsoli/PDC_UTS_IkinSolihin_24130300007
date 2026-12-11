// Q4a - Parallel odd-even transposition sort with std::thread
// Compile (MSVC): cl /EHsc /O2 /std:c++20 q4a_oddeven.cpp
// Compile (g++):  g++ -O2 -std=c++20 -pthread q4a_oddeven.cpp -o q4a
// Run:     ./q4a [T]      (T = number of threads, default = hardware cores)
#include <algorithm>
#include <barrier>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <thread>
#include <vector>

// Work division:
//  - Within ONE phase, the compare-and-swap pairs are disjoint
//    (even phase: (0,1),(2,3)...  odd phase: (1,2),(3,4)...),
//    so they can be processed by different threads with no data race.
//  - The pairs of every phase are split into T contiguous blocks, one per thread.
//    Thread t handles pair indices [pLo, pHi); pair p means elements (start+2p, start+2p+1).
//  - Phase k+1 depends on the result of phase k, so all threads must wait at a
//    barrier after every phase. Threads are created ONCE and reused for all n phases
//    (creating new threads every phase would cost n*T thread creations).
void oddEvenSort(int* a, int n, int T) {
    std::barrier sync(T);                       // C++20 reusable barrier

    auto worker = [&](int t) {
        for (int phase = 0; phase < n; phase++) {
            int start  = phase % 2;             // 0 = even phase, 1 = odd phase
            int pairs  = (n - start) / 2;       // number of pairs in this phase
            int pLo    = (long long)pairs * t / T;
            int pHi    = (long long)pairs * (t + 1) / T;
            for (int p = pLo; p < pHi; p++) {
                int i = start + 2 * p;
                if (a[i] > a[i + 1]) std::swap(a[i], a[i + 1]);
            }
            sync.arrive_and_wait();             // nobody starts phase+1 until all finish phase
        }
    };

    std::vector<std::thread> pool;
    for (int t = 0; t < T; t++) pool.emplace_back(worker, t);
    for (auto& th : pool) th.join();
}

// sequential version from the exam, kept for timing comparison
void oddEvenSortSeq(int* a, int n) {
    for (int phase = 0; phase < n; phase++) {
        int start = phase % 2;
        for (int i = start; i + 1 < n; i += 2)
            if (a[i] > a[i + 1]) std::swap(a[i], a[i + 1]);
    }
}

int main(int argc, char** argv) {
    int T = (argc > 1) ? std::atoi(argv[1]) : std::max(1u, std::thread::hardware_concurrency());
    int n = 100000;

    std::vector<int> a(n), b(n);
    for (int i = 0; i < n; i++) a[i] = b[i] = n - i;   // worst case: reverse order

    auto t0 = std::chrono::steady_clock::now();
    oddEvenSortSeq(b.data(), n);
    auto t1 = std::chrono::steady_clock::now();
    oddEvenSort(a.data(), n, T);
    auto t2 = std::chrono::steady_clock::now();

    double ts = std::chrono::duration<double>(t1 - t0).count();
    double tp = std::chrono::duration<double>(t2 - t1).count();
    std::cout << (std::is_sorted(a.begin(), a.end()) ? "sorted" : "NOT sorted") << "\n";
    std::cout << "T = " << T << "  sequential = " << ts << " s  parallel = " << tp
              << " s  speedup = " << ts / tp << "\n";
}
