// Q4b - Parallel k-nearest neighbours with std::thread
// Compile: g++ -O2 -std=c++17 -pthread q4b_knn.cpp -o q4b
// Run:     ./q4b [T]
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <thread>
#include <utility>
#include <vector>

struct Point { float x, y; int label; };   // label: class 0 or 1
using DL = std::pair<float, int>;           // (squared distance, label)

// Work division (data parallelism + reduction):
//  1. Split the n training points into T contiguous chunks, one per thread.
//  2. Each thread computes the distances for ITS chunk only and keeps just
//     its local k nearest (std::partial_sort) -> the full 1M-element sort is avoided.
//  3. Each thread writes to its own slot local[t] -> no shared writes, no mutex needed.
//  4. After join(), the main thread merges the T*k candidates, takes the global
//     k nearest and does the majority vote (the "reduce" step).
// Correctness: the global k nearest are always among the union of every chunk's
// k nearest, so the answer is identical to the sequential version.
int knnClassify(const std::vector<Point>& train, Point q, int k, int T) {
    int n = train.size();
    std::vector<std::vector<DL>> local(T);          // one result slot per thread

    auto worker = [&](int t) {
        int lo = (long long)n * t / T;
        int hi = (long long)n * (t + 1) / T;
        std::vector<DL> d(hi - lo);
        for (int i = lo; i < hi; i++) {
            float dx = train[i].x - q.x;
            float dy = train[i].y - q.y;
            d[i - lo] = {dx * dx + dy * dy, train[i].label};
        }
        int m = std::min<int>(k, d.size());
        std::partial_sort(d.begin(), d.begin() + m, d.end());   // local k nearest
        d.resize(m);
        local[t] = std::move(d);
    };

    std::vector<std::thread> pool;
    for (int t = 0; t < T; t++) pool.emplace_back(worker, t);
    for (auto& th : pool) th.join();

    // reduce: merge T*k candidates and pick the global k nearest
    std::vector<DL> cand;
    for (auto& v : local) cand.insert(cand.end(), v.begin(), v.end());
    int m = std::min<int>(k, cand.size());
    std::partial_sort(cand.begin(), cand.begin() + m, cand.end());

    int votes[2] = {0, 0};
    for (int i = 0; i < m; i++) votes[cand[i].second]++;
    return votes[1] > votes[0] ? 1 : 0;
}

// sequential version from the exam, kept for timing comparison
int knnClassifySeq(const std::vector<Point>& train, Point q, int k) {
    int n = train.size();
    std::vector<DL> dist(n);
    for (int i = 0; i < n; i++) {
        float dx = train[i].x - q.x, dy = train[i].y - q.y;
        dist[i] = {dx * dx + dy * dy, train[i].label};
    }
    std::sort(dist.begin(), dist.end());
    int votes[2] = {0, 0};
    for (int i = 0; i < k; i++) votes[dist[i].second]++;
    return votes[1] > votes[0] ? 1 : 0;
}

int main(int argc, char** argv) {
    int T = (argc > 1) ? std::atoi(argv[1]) : std::max(1u, std::thread::hardware_concurrency());
    int n = 1000000;
    std::vector<Point> train(n);
    for (auto& p : train) {
        p.x = rand() / (float)RAND_MAX;
        p.y = rand() / (float)RAND_MAX;
        p.label = (p.x + p.y > 1.0f) ? 1 : 0;
    }
    Point q = {0.8f, 0.7f, -1};

    auto t0 = std::chrono::steady_clock::now();
    int cs = knnClassifySeq(train, q, 5);
    auto t1 = std::chrono::steady_clock::now();
    int cp = knnClassify(train, q, 5, T);
    auto t2 = std::chrono::steady_clock::now();

    double ts = std::chrono::duration<double>(t1 - t0).count();
    double tp = std::chrono::duration<double>(t2 - t1).count();
    std::cout << "class = " << cp << "  (sequential = " << cs << ", expected 1)\n";
    std::cout << "T = " << T << "  sequential = " << ts << " s  parallel = " << tp
              << " s  speedup = " << ts / tp << "\n";
}
