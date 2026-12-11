// Q3 - ORIGINAL program from the exam (has two bugs on purpose)
// Part 1: race condition  -> prints stock = -3, sold = 8
// Part 2: deadlock        -> program freezes; press Ctrl+C to stop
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

int stock = 5;  // tickets left
int sold = 0;   // tickets sold
Account customer{1000};
Account venue{0};

void buy(int id) {
    if (stock > 0) {                          // check
        std::this_thread::sleep_for(500ms);   // payment
        stock = stock - 1;                    // act
        sold++;
    }
}

void transfer(Account& from, Account& to, int amount) {
    std::lock_guard<std::mutex> g1(from.m);
    std::this_thread::sleep_for(1000ms);
    std::lock_guard<std::mutex> g2(to.m);
    from.balance -= amount;
    to.balance += amount;
}

int main() {
    // Part 1: eight customers buy at the same time
    std::vector<std::thread> buyers;
    for (int i = 0; i < 8; i++)
        buyers.emplace_back(buy, i);
    for (auto& t : buyers) t.join();
    std::cout << "stock = " << stock << ", sold = " << sold << std::endl;

    // Part 2: a payment and a refund at the same time
    std::cout << "Part 2: transfer berjalan... (jika membeku = deadlock, tekan Ctrl+C)" << std::endl;
    std::thread t1(transfer, std::ref(customer), std::ref(venue), 100);
    std::thread t2(transfer, std::ref(venue), std::ref(customer), 50);
    t1.join();
    t2.join();
    std::cout << "customer = " << customer.balance
              << ", venue = " << venue.balance << std::endl;
}
