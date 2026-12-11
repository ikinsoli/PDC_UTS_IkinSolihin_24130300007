// Q3 - fixed version: mutex in buy(), std::scoped_lock in transfer()
#include <chrono>
#include <iostream>
#include <mutex>
#include <thread>
#include <vector>
using namespace std::chrono;

struct Account {
    int balance;
    std::mutex m;
};

int stock = 5;            // tickets left   (shared data)
int sold  = 0;            // tickets sold   (shared data)
std::mutex stockMutex;    // protects BOTH stock and sold
Account customer{1000};
Account venue{0};

// (ii) check and act now happen inside ONE critical section
void buy(int id) {
    std::lock_guard<std::mutex> lock(stockMutex);   // lock on entry
    if (stock > 0) {                                // check
        std::this_thread::sleep_for(500ms);         // payment
        stock = stock - 1;                          // act
        sold++;
    }
}                                                   // unlock automatically (RAII)

// (iv) Fix 1: std::scoped_lock locks both mutexes with a deadlock-avoidance algorithm
void transfer(Account& from, Account& to, int amount) {
    if (&from == &to) return;                       // same account: nothing to do
    std::scoped_lock lock(from.m, to.m);            // all-or-nothing acquisition
    std::this_thread::sleep_for(1000ms);
    from.balance -= amount;
    to.balance   += amount;
}

// (iv) Fix 2: global lock ordering - always lock the lower address first
void transferOrdered(Account& from, Account& to, int amount) {
    if (&from == &to) return;
    Account* first  = (&from < &to) ? &from : &to;
    Account* second = (&from < &to) ? &to   : &from;
    std::lock_guard<std::mutex> g1(first->m);
    std::this_thread::sleep_for(1000ms);
    std::lock_guard<std::mutex> g2(second->m);
    from.balance -= amount;
    to.balance   += amount;
}

int main() {
    auto t0 = steady_clock::now();
    std::vector<std::thread> buyers;
    for (int i = 0; i < 8; i++) buyers.emplace_back(buy, i);
    for (auto& t : buyers) t.join();
    std::cout << "stock = " << stock << ", sold = " << sold << "\n";

    std::thread t1(transfer, std::ref(customer), std::ref(venue), 100);
    std::thread t2(transfer, std::ref(venue), std::ref(customer), 50);
    t1.join(); t2.join();
    std::cout << "customer = " << customer.balance << ", venue = " << venue.balance << "\n";

    std::thread t3(transferOrdered, std::ref(customer), std::ref(venue), 100);
    std::thread t4(transferOrdered, std::ref(venue), std::ref(customer), 50);
    t3.join(); t4.join();
    std::cout << "after ordered fix: customer = " << customer.balance
              << ", venue = " << venue.balance << "\n";
    std::cout << "elapsed = " << duration_cast<milliseconds>(steady_clock::now() - t0).count() << " ms\n";
}
