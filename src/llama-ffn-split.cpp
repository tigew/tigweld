#include "llama-ffn-split.h"

#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-model.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <set>
#include <stdexcept>
#include <thread>

// neurons are moved in steps of this size, the device keeps at least MIN_DEV: its fast kernels need some rows
static constexpr int64_t STEP    = 512;
static constexpr int64_t MIN_DEV = 2048;
static constexpr int64_t MIN_EXT = 4096; // also of the device part in a layer with an extra part, if the weights are not in tiles

static constexpr int64_t MIN_DEV_TILES = 1024;

static constexpr int N_EXTRA     = 2; // regions per layer
static constexpr int RING_SLOTS  = 2;
static constexpr int RING_LEVELS = 17; // rings for 0, 6.25, .. 100% of the cells
static constexpr int RING_CELLS  = 32768; // more rings for more cells than this times the levels

namespace {

template <typename F>
void parallel_for(int n, F f) {
    std::atomic<int> next{0};
    const auto run = [&] {
        for (int i; (i = next.fetch_add(1)) < n;) {
            f(i);
        }
    };
    std::vector<std::thread> threads;
    for (int i = 1; i < std::min(n, (int) std::thread::hardware_concurrency()/2); ++i) {
        threads.emplace_back(run);
    }
    run();
    for (auto & t : threads) {
        t.join();
    }
}

// "5" or "4:2,5:3,8:1": numbers with their weights. The sum of the weights is 1 after this
std::vector<std::pair<double, double>> get_weighted(const char * name) {
    std::vector<std::pair<double, double>> res;
    double sum = 0.0;
    for (const char * s = getenv(name); s != nullptr && *s != 0;) {
        const char * end = strchr(s, ',');
        const char * w   = strchr(s, ':');
        res.push_back({ atof(s), w != nullptr && (end == nullptr || w < end) ? atof(w + 1) : 1.0 });
        if (!(res.back().first >= 0.0) || !(res.back().second >= 0.0)) {
            throw std::runtime_error(format("%s is not valid", name));
        }
        sum += res.back().second;
        s = end != nullptr ? end + 1 : nullptr;
    }
    if (!res.empty() && sum <= 0.0) {
        throw std::runtime_error(format("%s is not valid", name));
    }
    for (auto & x : res) {
        x.second /= sum;
    }
    return res;
}

// finds the layout with the shortest step for a few tokens, the times are from an RTX 2070 (PCIe 3.0) and a Ryzen 3900X
struct planner {
    static constexpr int MAX_ROWS = 8;
    static constexpr int VERSION  = 3; // of the search, for the plans in a file

    // the times for a number of tokens
    struct times {
        std::vector<double> dev; // of n steps on the device, ns
        double cpu = 0.0;        // of a step on the CPU, ns
    };
    struct layer {
        times  t[MAX_ROWS];
        double size;     // bytes of a step on the device
        double size_cpu; // bytes of a step on the CPU
        bool   swa;
    };
    // in steps
    struct layout {
        std::vector<int> dev;
        std::vector<int> ring;
        std::vector<int> extra [N_EXTRA];
        std::vector<int> region[N_EXTRA]; // -1: none
    };
    // memory for the extra parts, a slice of the cells shrinks when the chat reaches it
    struct space {
        double size;
        bool   shrinks;
        double first = 0.0; // of the cells, 0..1
        double last  = 1.0;
    };

    // GB/s
    static constexpr double SPEED_PCIE = 13.05;
    static constexpr double SPEED_RAM  = 47.0; // the CPU and the copies to the device together
    static constexpr double SPEED_READ = 45.0; // the CPU alone
    // ns
    static constexpr double T_FULL  = 0.045e6; // the attention without SWA takes longer, also with an empty context
    static constexpr double T_START = 0.012e6; // until the CPU has the input
    static constexpr double T_LAST  = 0.020e6; // from the last weights to the end of an op
    static constexpr double T_BACK  = 0.025e6;

    int n_steps = 0;
    int n_slots = 0;
    bool ring   = false;
    double budget  = 0.0;
    double n_cells = 0.0;
    double min_slot = 0.0;
    int    min_dev  = MIN_EXT/STEP; // in a layer with an extra part
    double ahead    = 0.0;    // bytes that the CPU can read before an op starts
    double t_attn   = 0.25e6; // ns, of a layer with SWA, with the copy to the host
    double t_rest   = 9.6e6;  // of a step, after the last layer
    double t_cell   = 2.0;    // per cell of a layer without SWA
    std::vector<layer>  layers;
    std::vector<space>  spaces;
    std::vector<double> pool; // bytes for the device parts at each level. Without it these always have the same size, and the budget is for all of the memory
    double weights[MAX_ROWS] = {}; // how often a step has this number of tokens
    std::vector<std::pair<double, double>> fills = {{ 0.0, 0.5 }, { 0.5, 0.5 }}; // the part of the cells in use, and how often

    // the times of 1..8 tokens relative to 5
    static double scale_wave(int rows) {
        static const double v[MAX_ROWS] = { 0.60, 0.657, 0.775, 0.851, 1.0, 1.052, 1.128, 1.190 };
        return v[rows - 1];
    }
    static double scale_cols(int rows) {
        static const double v[MAX_ROWS] = { 0.59, 0.646, 0.762, 0.821, 1.0, 1.053, 1.120, 1.172 };
        return v[rows - 1];
    }
    static double scale_cpu(int rows) {
        static const double v[MAX_ROWS] = { 0.82, 0.840, 0.870, 0.910, 1.0, 1.140, 1.260, 1.400 };
        return v[rows - 1];
    }
    static double scale_attn(int rows) {
        static const double v[MAX_ROWS] = { 0.93, 0.95, 0.97, 1.0, 1.05, 1.09, 1.13, 1.18 };
        return v[rows - 1];
    }
    // the time per cell relative to 4 tokens, for the two attention kernels
    static double scale_cells(int rows) {
        static const bool is_long = getenv("TIGWELD_FATTN_LONG") != nullptr && atoll(getenv("TIGWELD_FATTN_LONG")) > 0;
        static const double v[2][MAX_ROWS] = {
            { 0.52, 0.66, 1.0, 1.0, 1.49, 1.98, 1.98, 1.98 },
            { 0.66, 0.66, 1.0, 1.0, 1.62, 1.62, 1.93, 1.93 },
        };
        return v[is_long][rows - 1];
    }

    // gate and up: the device has 36 units, each one takes 64 rows at a time, so the time grows in steps of 36*64 rows
    static double time_wave(ggml_type type) {
        switch (type) {
            case GGML_TYPE_Q2_0:    return 17.1e3;
            case GGML_TYPE_IQ1_S:   return 19.7e3;
            case GGML_TYPE_IQ1_M:   return 21.3e3;
            case GGML_TYPE_IQ2_XXS: return 22.7e3;
            case GGML_TYPE_IQ2_XS:  return 23.5e3;
            case GGML_TYPE_IQ2_S:   return 24.2e3;
            case GGML_TYPE_IQ3_XXS: return 24.7e3;
            case GGML_TYPE_IQ3_S:   return 25.5e3;
            case GGML_TYPE_Q2_K:    return 27.0e3;
            default:                return 27.9e3;
        }
    }

    // down: for 64 columns
    static double time_cols(ggml_type type) {
        switch (type) {
            case GGML_TYPE_Q2_0:    return 0.40e3;
            case GGML_TYPE_IQ1_S:   return 0.49e3;
            case GGML_TYPE_IQ1_M:   return 0.53e3;
            case GGML_TYPE_IQ2_XXS: return 0.62e3;
            case GGML_TYPE_IQ2_XS:  return 0.67e3;
            case GGML_TYPE_IQ2_S:   return 0.70e3;
            case GGML_TYPE_IQ3_XXS: return 0.74e3;
            case GGML_TYPE_IQ3_S:   return 0.76e3;
            case GGML_TYPE_Q2_K:    return 0.70e3;
            default:                return 0.90e3;
        }
    }

    // weights in tiles: GB/s
    static double speed_tiles(ggml_type type, int rows) {
        const auto get = [&](std::array<double, MAX_ROWS> v) { return v[rows - 1]; };
        switch (type) {
            case GGML_TYPE_Q2_0:    return get({ 330, 330, 330, 330, 300, 285, 270, 255 });
            case GGML_TYPE_IQ1_S:   return get({ 270, 270, 270, 270, 250, 230, 210, 190 });
            case GGML_TYPE_IQ1_M:   return get({ 290, 290, 290, 290, 270, 250, 230, 210 });
            case GGML_TYPE_IQ2_XXS: return get({ 368, 368, 368, 368, 331, 300, 268, 236 });
            case GGML_TYPE_IQ2_XS:  return get({ 360, 360, 360, 360, 297, 276, 254, 233 });
            case GGML_TYPE_IQ2_S:   return get({ 372, 372, 372, 372, 321, 295, 270, 244 });
            case GGML_TYPE_IQ3_XXS: return get({ 374, 374, 374, 374, 361, 343, 325, 307 });
            case GGML_TYPE_IQ3_S:   return get({ 369, 369, 369, 369, 367, 353, 340, 326 });
            case GGML_TYPE_Q2_K:    return get({ 370, 370, 370, 370, 360, 345, 330, 315 });
            default:                return get({ 386, 386, 386, 386, 381, 367, 353, 339 });
        }
    }

    static double time_parts(ggml_type gate, ggml_type up, ggml_type down, int n, int rows, int64_t n_embd, bool tiles) {
        if (tiles && n > 0) {
            double res = 18e3;
            for (ggml_type type : { gate, up, down }) {
                res += 1.12*n*ggml_row_size(type, STEP*n_embd)/speed_tiles(type, rows);
            }
            return res;
        }
        const int blocks = (int) (n*STEP/64);
        return n == 0 ? 0.0 : 43e3 + (blocks + 35)/36*(time_wave(gate) + time_wave(up))*scale_wave(rows) + blocks*time_cols(down)*scale_cols(rows);
    }

    // of the packed weights, GB/s
    static double speed_cpu(ggml_type type) {
        switch (type) {
            case GGML_TYPE_Q2_K: return 34.0;
            case GGML_TYPE_Q3_K: return 42.0;
            default:             return 53.0;
        }
    }

    double slot(const layout & p) const {
        double res = min_slot;
        for (size_t i = 0; i < layers.size(); ++i) {
            res = std::max(res, p.ring[i]*layers[i].size);
        }
        return res;
    }

    double memory(const layout & p) const {
        double res = n_slots*slot(p);
        for (size_t i = 0; i < layers.size(); ++i) {
            res += p.dev[i]*layers[i].size;
        }
        return res;
    }

    // what is left of an extra part
    int extra(const layout & p, int k, int i, double fill) const {
        if (p.extra[k][i] == 0) {
            return 0;
        }
        const space & r = spaces[p.region[k][i]];
        const double left = r.shrinks ? std::min(1.0, std::max(0.0, (r.last - fill)/(r.last - r.first))) : 1.0;
        const int n = std::min(p.extra[k][i], (int) (r.size*left/layers[i].size));
        return n*STEP < MIN_EXT ? 0 : n;
    }

    int extra(const layout & p, int i, double fill) const {
        int res = 0;
        for (int k = 0; k < N_EXTRA; ++k) {
            res += extra(p, k, i, fill);
        }
        return res;
    }

    // The time of a step, fill: the part of the regions that is in use.
    // The CPU needs time to compute, and its weights have to come from the memory, which the copies to the device use too. It can read some of them before an op starts
    double time(const layout & p, double fill, int rows) const {
        const double t_front = t_attn*scale_attn(rows);
        const int n_layer = (int) layers.size();
        thread_local std::vector<int>    users;
        thread_local std::vector<double> loaded;
        thread_local std::vector<std::pair<double, double>> copies;
        users.clear();
        for (int i = 0; i < n_layer; ++i) {
            if (p.ring[i] > 0) {
                users.push_back(i);
            }
        }
        const int n_users = (int) users.size();
        loaded.assign(n_users, 0.0);
        copies.clear();
        size_t first_copy = 0;
        // the CPU reads n bytes from time a on, at most until time b. Returns when it ends, n is what is left
        const auto read = [&](double a, double b, double & n) {
            while (first_copy < copies.size() && copies[first_copy].second <= a) {
                first_copy++;
            }
            for (size_t c = first_copy; n > 0.0 && a < b;) {
                const bool   shared = c < copies.size() && copies[c].first <= a;
                const double speed  = shared ? SPEED_RAM - SPEED_PCIE : SPEED_READ;
                const double end    = std::min(b, c == copies.size() ? INFINITY : shared ? copies[c].second : copies[c].first);
                c += shared;
                if (n <= (end - a)*speed) {
                    a += n/speed;
                    n = 0.0;
                } else if (end > a) {
                    n -= (end - a)*speed;
                    a = end;
                }
            }
            return a;
        };
        double t = 0.0;
        double res = 0.0;
        double t_free = 0.0; // the end of the last op of the CPU
        // the second step starts with the slots that the first one filled
        for (int pass = 0; pass < 2; ++pass) {
            const double t_begin = t;
            int k = 0;
            for (int i = 0; i < n_layer; ++i) {
                const layer & l = layers[i];
                const times & lt = l.t[rows - 1];
                const double start = t + t_front + (l.swa ? 0.0 : T_FULL*scale_attn(rows) + fill*n_cells*t_cell*scale_cells(rows));
                double t_dev = start + lt.dev[p.dev[i]];
                int n_extra = 0;
                for (int e = 0; e < N_EXTRA; ++e) {
                    const int n = extra(p, e, i, fill);
                    t_dev   += lt.dev[n];
                    n_extra += n;
                }
                if (p.ring[i] > 0) {
                    t_dev = std::max(t_dev, loaded[k]) + lt.dev[p.ring[i]];
                    const int next = (k + n_slots) % n_users;
                    const double begin = std::max(t_dev, copies.empty() ? 0.0 : copies.back().second);
                    loaded[next] = begin + p.ring[users[next]]*layers[users[next]].size/SPEED_PCIE;
                    copies.push_back({ begin, loaded[next] });
                    k++;
                }
                const int n_cpu = n_steps - p.dev[i] - p.ring[i] - n_extra;
                double t_cpu = start;
                if (n_cpu > 0) {
                    const double begin = start + T_START;
                    double head = std::min(n_cpu*l.size_cpu, ahead);
                    double rest = n_cpu*l.size_cpu - head;
                    read(t_free, begin, head);
                    rest += head;
                    t_free = std::max(begin + n_cpu*lt.cpu, read(begin, INFINITY, rest) + T_LAST);
                    t_cpu  = t_free + T_BACK;
                }
                t = std::max(t_dev, t_cpu);
            }
            t += t_rest;
            res = t - t_begin;
        }
        return res;
    }

    // the mean over the numbers of tokens
    double time(const layout & p, double fill) const {
        double res = 0.0;
        for (int i = 0; i < MAX_ROWS; ++i) {
            if (weights[i] > 0.0) {
                res += weights[i]*time(p, fill, i + 1);
            }
        }
        return res;
    }

    bool valid(const layout & p, int i) const {
        const int dev = p.dev[i], ring_ = p.ring[i];
        int n_extra = 0;
        for (int k = 0; k < N_EXTRA; ++k) {
            const int n = p.extra[k][i];
            if (n != 0 && (p.region[k][i] < 0 || n*STEP < MIN_EXT || dev < min_dev || n*layers[i].size > spaces[p.region[k][i]].size)) {
                return false;
            }
            n_extra += n;
        }
        if (dev == n_steps) {
            return ring_ == 0 && n_extra == 0 && pool.empty();
        }
        if (!pool.empty() && ring_*layers[i].size > min_slot) {
            return false;
        }
        return dev >= std::min<int>(min_dev, MIN_DEV/STEP) && dev + ring_ + n_extra < n_steps && (ring_ == 0 || (ring && ring_*STEP >= MIN_EXT));
    }

    bool valid_ring(const layout & p, int i, double fill, double max_slot) const {
        const int n = p.ring[i];
        return n == 0 || (ring && n*STEP >= MIN_EXT && n*layers[i].size <= max_slot && p.dev[i] + n + extra(p, i, fill) < n_steps);
    }

    double cost(const layout & p) const {
        if (spaces.empty() && pool.empty()) {
            return time(p, 0.0);
        }
        double res = 0.0;
        for (const auto & x : fills) {
            res += x.second*time(p, x.first);
        }
        return res;
    }

    // the best of some searches, always with the same result
    layout find() const {
        constexpr int N = 12;
        std::vector<layout> res(N);
        parallel_for(N, [&](int i) { res[i] = find(2*i + 1); });
        return *std::min_element(res.begin(), res.end(), [&](const layout & a, const layout & b) { return cost(a) < cost(b); });
    }

    // for one level of the pool
    planner at(size_t level) const {
        planner res = *this;
        res.budget = n_slots*min_slot + pool[level];
        res.fills  = {{ (level + 1.0)/pool.size(), 1.0 }};
        return res;
    }

    // the extra parts are in the same layers at all levels, they are the best ones for a short chat
    std::vector<layout> find_pool() const {
        const layout first = at(std::min<size_t>(1, pool.size() - 1)).find();
        std::vector<layout> res(pool.size());
        parallel_for((int) pool.size(), [&](int i) { res[i] = at(i).find(1, &first); });
        return res;
    }

    // simulated annealing. same: only the device parts and the ring differ from this layout
    layout find(uint64_t seed, const layout * same = nullptr) const {
        const int n_layer = (int) layers.size();
        layout p;
        const int n_space = (int) spaces.size();
        const int n_place = this->n_place();
        p.ring.assign(n_layer, 0);
        for (int k = 0; k < N_EXTRA; ++k) {
            p.extra [k].assign(n_layer, 0);
            p.region[k].assign(n_layer, -1);
            const int n = std::min(n_space - k*n_layer, n_layer);
            for (int i = 0; i < n; ++i) {
                p.region[k][i*n_layer/n] = k*n_layer + i;
            }
        }
        p.dev.assign(n_layer, std::min<int>(min_dev, MIN_DEV/STEP));
        for (int i = 0; i < n_layer; ++i) {
            layout q = p;
            q.dev[i] = min_dev;
            if (memory(q) <= budget) {
                p = q;
            }
        }
        for (int k = 0; k < N_EXTRA; ++k) {
            for (int i = 0; i < n_layer; ++i) {
                if (p.region[k][i] >= 0) {
                    layout q = p;
                    q.extra[k][i] = std::min(n_steps - q.dev[i] - extra(q, i, 0.0) - 1, (int) (spaces[p.region[k][i]].size/layers[i].size));
                    if (valid(q, i)) {
                        p = q;
                    }
                }
            }
        }
        if (same != nullptr) {
            p = *same;
            for (bool less = true; less && memory(p) > budget;) {
                less = false;
                for (int i = 0; i < n_layer && memory(p) > budget; ++i) {
                    layout q = p;
                    q.dev[i]--;
                    if (valid(q, i)) {
                        p = q;
                        less = true;
                    }
                }
            }
        }
        for (bool more = true; more;) {
            more = false;
            for (int i = 0; i < n_layer; ++i) {
                layout q = p;
                q.dev[i]++;
                if (valid(q, i) && memory(q) <= budget) {
                    p = q;
                    more = true;
                }
            }
        }

        uint64_t state = seed;
        const auto rnd = [&](int n) {
            state = state*6364136223846793005ull + 1442695040888963407ull;
            return (int) ((state >> 33) % n);
        };
        layout best = p;
        double cost_p    = cost(p);
        double cost_best = cost_p;
        constexpr int N = 200000;
        layout q = p;
        for (int it = 0; it < N; ++it) {
            const double temp = 0.6e6*std::pow(0.004, (double) it/N);
            const int i = rnd(n_layer);
            const int j = rnd(n_layer);
            const auto fit = [&](int k, int x) {
                if (q.region[k][x] >= 0) {
                    q.extra[k][x] = std::min(q.extra[k][x], (int) (spaces[q.region[k][x]].size/layers[x].size));
                }
            };
            switch (rnd(n_place > 1 && same == nullptr ? 6 : 5)) {
                case 0: {
                    const int n = 1 + rnd(3);
                    q.dev[i] += n;
                    q.dev[j] -= n;
                } break;
                case 1: {
                    std::swap(q.dev[i], q.dev[j]);
                    for (int k = 0; k < n_place && same == nullptr; ++k) {
                        std::swap(q.extra [k][i], q.extra [k][j]);
                        std::swap(q.region[k][i], q.region[k][j]);
                        fit(k, i);
                        fit(k, j);
                    }
                } break;
                case 2: {
                    const int n = 1 + rnd(2);
                    q.ring[i] += rnd(2) ? n : -n;
                    if (q.ring[i]*STEP < MIN_EXT) {
                        q.ring[i] = p.ring[i] > 0 ? 0 : (int) (MIN_EXT/STEP);
                    }
                } break;
                case 3: {
                    q.dev[i] += rnd(2) ? 1 : -1;
                } break;
                case 4: {
                    const int k = n_place > 1 ? rnd(n_place) : 0;
                    if (q.region[k][i] >= 0 && same == nullptr) {
                        q.extra[k][i] += rnd(5) - 2;
                        if (q.extra[k][i]*STEP < MIN_EXT) {
                            q.extra[k][i] = p.extra[k][i] > 0 ? 0 : (int) (MIN_EXT/STEP);
                        }
                    } else {
                        std::swap(q.ring[i], q.ring[j]);
                    }
                } break;
                case 5: {
                    // one region for another one or for none, half of the time with the same number of neurons on the device
                    const int k = rnd(n_place);
                    const int l = rnd(n_place);
                    std::swap(q.extra [k][i], q.extra [l][j]);
                    std::swap(q.region[k][i], q.region[l][j]);
                    fit(k, i);
                    fit(l, j);
                    if (i != j && rnd(2)) {
                        q.dev[i] -= q.extra[k][i] - p.extra[k][i];
                        q.dev[j] -= q.extra[l][j] - p.extra[l][j];
                    }
                } break;
            }
            bool ok = valid(q, i) && valid(q, j) && memory(q) <= budget;
            if (ok) {
                const double c = cost(q);
                ok = c < cost_p || std::exp((cost_p - c)/temp)*1e6 > rnd(1000000);
                if (ok) {
                    cost_p = c;
                }
            }
            for (int x : { i, j }) {
                layout & from = ok ? q : p;
                layout & to   = ok ? p : q;
                to.dev[x]  = from.dev[x];
                to.ring[x] = from.ring[x];
                for (int k = 0; k < N_EXTRA; ++k) {
                    to.extra [k][x] = from.extra [k][x];
                    to.region[k][x] = from.region[k][x];
                }
            }
            if (ok && cost_p < cost_best) {
                cost_best = cost_p;
                best      = p;
            }
        }
        return best;
    }

    // the part of the cells in use for ring i of n
    static double get_fill(size_t i, size_t n) {
        return n > 1 ? (double) i/(n - 1) : 0.0;
    }

    // of all that a search depends on
    uint64_t hash() const {
        uint64_t res = 14695981039346656037ull;
        const auto add = [&](std::initializer_list<double> values) {
            for (double x : values) {
                uint8_t bytes[sizeof(x)];
                memcpy(bytes, &x, sizeof(x));
                for (uint8_t b : bytes) {
                    res = (res ^ b)*1099511628211ull;
                }
            }
        };
        add({ (double) VERSION, (double) RING_LEVELS, (double) STEP, (double) MIN_DEV, (double) MIN_EXT, SPEED_PCIE, SPEED_RAM, SPEED_READ, T_FULL, T_START, T_LAST, T_BACK, t_attn, t_cell, t_rest });
        add({ (double) n_steps, (double) n_slots, (double) ring, budget, n_cells, min_slot, ahead });
        for (const layer & l : layers) {
            add({ l.size, l.size_cpu, (double) l.swa });
            for (const times & t : l.t) {
                add({ t.cpu });
                for (double x : t.dev) {
                    add({ x });
                }
            }
        }
        for (int i = 0; i < MAX_ROWS; ++i) {
            add({ weights[i], scale_attn(i + 1), scale_cells(i + 1) });
        }
        for (const space & r : spaces) {
            add({ r.size, (double) r.shrinks });
            if (r.shrinks && (r.first > 0.0 || r.last < 1.0)) {
                add({ r.first, r.last });
            }
        }
        for (const auto & x : fills) {
            add({ x.first, x.second });
        }
        for (double x : pool) {
            add({ x });
        }
        return res;
    }

    // regions per layer
    int n_place() const {
        return spaces.size() > layers.size() ? N_EXTRA : 1;
    }

    // a file has the plans of some inputs: "plan <hash> <layers> <rings>", then a line for each layer: dev extra region ring..
    // plan2: with more regions than layers, dev extra region extra region ring..
    // plan3: with a pool, extra region dev ring dev ring..
    // plan4: with a pool and more regions than layers, extra region extra region dev ring dev ring..
    std::string head(size_t n_rings) const {
        const char * kind = !pool.empty() ? (n_place() > 1 ? "plan4" : "plan3") : n_place() > 1 ? "plan2" : "plan";
        return format("%s %016llx %zu %zu", kind, (unsigned long long) hash(), layers.size(), n_rings);
    }

    std::vector<layout> read_pool(std::ifstream & file) const {
        std::vector<layout> res(pool.size());
        layout & p = res[0];
        for (int k = 0; k < N_EXTRA; ++k) {
            p.extra [k].assign(layers.size(), 0);
            p.region[k].assign(layers.size(), -1);
        }
        std::vector<std::vector<int>> devs (pool.size());
        std::vector<std::vector<int>> rings(pool.size());
        for (size_t i = 0; i < layers.size(); ++i) {
            for (int k = 0; k < n_place(); ++k) {
                file >> p.extra[k][i] >> p.region[k][i];
            }
            for (size_t k = 0; k < pool.size(); ++k) {
                file >> devs[k].emplace_back() >> rings[k].emplace_back();
            }
        }
        bool ok = !file.fail();
        std::set<int> used;
        for (const auto & v : p.region) {
            for (int x : v) {
                ok = ok && x < (int) spaces.size() && (x < 0 || used.insert(x).second);
            }
        }
        std::fill(res.begin() + 1, res.end(), p);
        for (size_t k = 0; ok && k < pool.size(); ++k) {
            res[k].dev  = devs[k];
            res[k].ring = rings[k];
            ok = memory(res[k]) <= at(k).budget;
            for (int i = 0; ok && i < (int) layers.size(); ++i) {
                ok = valid(res[k], i);
            }
        }
        return ok ? res : std::vector<layout>();
    }

    std::vector<layout> read(const std::string & path, size_t n_rings) const {
        std::ifstream file(path);
        const std::string head = this->head(n_rings);
        const int n_place = this->n_place();
        // a plan that ends too early is followed by the next one
        for (std::string line; std::getline(file, line); file.clear()) {
            if (line != head) {
                continue;
            }
            if (!pool.empty()) {
                if (auto res = read_pool(file); !res.empty()) {
                    return res;
                }
                LLAMA_LOG_WARN("%s: a plan in %s is not valid\n", __func__, path.c_str());
                continue;
            }
            layout p;
            std::vector<std::vector<int>> rings(n_rings);
            for (int k = n_place; k < N_EXTRA; ++k) {
                p.extra [k].assign(layers.size(), 0);
                p.region[k].assign(layers.size(), -1);
            }
            for (size_t i = 0; i < layers.size(); ++i) {
                file >> p.dev.emplace_back();
                for (int k = 0; k < n_place; ++k) {
                    file >> p.extra [k].emplace_back();
                    file >> p.region[k].emplace_back();
                }
                for (auto & v : rings) {
                    file >> v.emplace_back();
                }
            }
            p.ring.assign(layers.size(), 0);
            bool ok = !file.fail();
            std::set<int> used;
            for (int i = 0; ok && i < (int) layers.size(); ++i) {
                for (const auto & v : p.region) {
                    ok = ok && v[i] < (int) spaces.size() && (v[i] < 0 || used.insert(v[i]).second);
                }
                ok = ok && valid(p, i);
            }
            std::vector<layout> res(n_rings, p);
            for (size_t k = 0; ok && k < n_rings; ++k) {
                res[k].ring = rings[k];
                ok = memory(res[k]) <= budget;
                for (int i = 0; ok && i < (int) layers.size(); ++i) {
                    ok = valid_ring(res[k], i, get_fill(k, n_rings), budget);
                }
            }
            if (ok) {
                return res;
            }
            LLAMA_LOG_WARN("%s: a plan in %s is not valid\n", __func__, path.c_str());
        }
        return {};
    }

    void write(const std::string & path, const std::vector<layout> & plan) const {
        std::ofstream file(path, std::ios::app);
        file << "\n" << head(plan.size()) << "\n";
        for (size_t i = 0; i < layers.size(); ++i) {
            if (pool.empty()) {
                file << plan[0].dev[i] << " ";
            }
            for (int k = 0; k < n_place(); ++k) {
                file << plan[0].extra[k][i] << " " << plan[0].region[k][i] << " ";
            }
            for (const layout & q : plan) {
                if (!pool.empty()) {
                    file << q.dev[i] << " ";
                }
                file << q.ring[i] << " ";
            }
            file << "\n";
        }
        file.flush();
        if (!file) {
            LLAMA_LOG_WARN("%s: cannot write %s\n", __func__, path.c_str());
        }
    }

    // the best layout with n rings, for no cells in use to all of them
    std::vector<layout> find_all(size_t n_rings) const {
        if (!pool.empty()) {
            return find_pool();
        }
        const layout p = find();
        std::vector<layout> res(n_rings, p);
        if (ring) {
            parallel_for((int) n_rings, [&](int i) { res[i].ring = find_ring(p, get_fill(i, n_rings)); });
        }
        return res;
    }

    // the best ring for a fill, the rest stays
    std::vector<int> find_ring(layout p, double fill) const {
        const int    n_layer  = (int) layers.size();
        const double max_slot = slot(p);
        std::vector<int> best = p.ring;
        double cost_p    = time(p, fill);
        double cost_best = cost_p;
        uint64_t state = 1;
        const auto rnd = [&](int n) {
            state = state*6364136223846793005ull + 1442695040888963407ull;
            return (int) ((state >> 33) % n);
        };
        constexpr int N = 300000;
        for (int it = 0; it < N; ++it) {
            const double temp = 0.6e6*std::pow(0.004, (double) it/N);
            const int i = rnd(n_layer);
            const int j = rnd(n_layer);
            const int old_i = p.ring[i];
            const int old_j = p.ring[j];
            if (rnd(2)) {
                p.ring[i] += (1 + rnd(2))*(rnd(2) ? 1 : -1);
                if (p.ring[i]*STEP < MIN_EXT) {
                    p.ring[i] = old_i > 0 ? 0 : (int) (MIN_EXT/STEP);
                }
            } else {
                std::swap(p.ring[i], p.ring[j]);
            }
            if (valid_ring(p, i, fill, max_slot) && valid_ring(p, j, fill, max_slot)) {
                const double c = time(p, fill);
                if (c < cost_p || std::exp((cost_p - c)/temp)*1e6 > rnd(1000000)) {
                    cost_p = c;
                    if (c < cost_best) {
                        cost_best = c;
                        best      = p.ring;
                    }
                    continue;
                }
            }
            p.ring[i] = old_i;
            p.ring[j] = old_j;
        }
        return best;
    }
};

} // namespace

std::unique_ptr<llama_ffn_split> llama_ffn_split::create(const llama_model & model) {
    const char * env = getenv("TIGWELD_FFN_CPU_MIB");
    if (env == nullptr || atof(env) <= 0) {
        return nullptr;
    }
    std::unique_ptr<llama_ffn_split> res(new llama_ffn_split(model, atof(env)*1024*1024, false));
    const char * env_lend = getenv("TIGWELD_FFN_LEND");
    if (env_lend == nullptr || atoi(env_lend) <= 0) {
        res->load({});
    }
    return res;
}

std::unique_ptr<llama_ffn_split> llama_ffn_split::create_draft(const llama_model & model) {
    const char * env = getenv("TIGWELD_DRAFT_FFN_CPU");
    if (env == nullptr || atoi(env) <= 0) {
        return nullptr;
    }
    if (model.hparams.llm_ffn_op != LLM_FFN_SILU) {
        throw std::runtime_error("TIGWELD_DRAFT_FFN_CPU needs a SwiGLU FFN");
    }
    std::unique_ptr<llama_ffn_split> res(new llama_ffn_split(model, 0.0, true));
    res->load_draft(atoi(env));
    return res;
}

llama_ffn_split::llama_ffn_split(const llama_model & model, double target, bool draft) : model(model), target(target), draft(draft) {
    const int n_layer = (int) model.hparams.n_layer();
    n_ff = model.layers[0].ffn_gate != nullptr ? model.layers[0].ffn_gate->ne[1] : 0;
    work.reset(ggml_cpu_ffn_work_new());
    layers.resize(n_layer);
    for (int il = 0; il < n_layer; ++il) {
        const auto & l = model.layers[il];
        for (const ggml_tensor * t : { l.ffn_gate, l.ffn_up, l.ffn_down }) {
            if (t == nullptr || t->data == nullptr || t->buffer == nullptr || !ggml_backend_buffer_is_host(t->buffer)) {
                throw std::runtime_error(format("%s: the FFN weights of layer %d are not in host memory", __func__, il));
            }
            if (!ggml_cpu_ffn_supported(t->type)) {
                throw std::runtime_error(format("%s: type %s is not supported", __func__, ggml_type_name(t->type)));
            }
            layers[il].step_bytes += ggml_row_size(t->type, t->ne[0]*t->ne[1]/n_ff*STEP);
        }
        if (l.ffn_gate->ne[1] != n_ff || l.ffn_down->ne[0] != n_ff || n_ff % STEP != 0) {
            throw std::runtime_error(format("%s: the FFN of layer %d has another size", __func__, il));
        }
        // the kernels can read past the last row, and the parts in the pool and in the ring have no room there
        if (!draft && l.ffn_gate->ne[0] % STEP != 0) {
            throw std::runtime_error(format("%s: the rows of layer %d are not multiples of %d", __func__, il, (int) STEP));
        }
    }
}

void llama_ffn_split::make(part & p, ggml_context * ctx, int il, int64_t n, const char * suffix) const {
    const auto & l = model.layers[il];
    p.gate = ggml_new_tensor_2d(ctx, l.ffn_gate->type, l.ffn_gate->ne[0], n);
    p.up   = ggml_new_tensor_2d(ctx, l.ffn_up  ->type, l.ffn_up  ->ne[0], n);
    p.down = ggml_new_tensor_2d(ctx, l.ffn_down->type, n, l.ffn_down->ne[1]);
    ggml_format_name(p.gate, "%s.%s", l.ffn_gate->name, suffix);
    ggml_format_name(p.up,   "%s.%s", l.ffn_up  ->name, suffix);
    ggml_format_name(p.down, "%s.%s", l.ffn_down->name, suffix);
    if (tiles != nullptr) {
        for (ggml_tensor * t : { p.gate, p.up, p.down }) {
            t->flags |= GGML_TENSOR_FLAG_TILES;
        }
    }
}

// from the model file
void llama_ffn_split::copy_rows(void * dst, const ggml_tensor * t, const char * data, size_t stride) const {
    if (tiles != nullptr) {
        tiles->pack(t->type, t->ne[0], t->ne[1], data, stride, dst);
        return;
    }
    if (stride == t->nb[1]) {
        memcpy(dst, data, ggml_nbytes(t));
        return;
    }
    for (int64_t i = 0; i < t->ne[1]; ++i) {
        memcpy((char *) dst + i*t->nb[1], data + i*stride, t->nb[1]);
    }
}

// the neurons from first on
void llama_ffn_split::pack(const part & p, int il, int64_t first, const std::function<void(ggml_tensor * t, const char * data, size_t stride)> & set) const {
    const auto & l = model.layers[il];
    const auto & r = layers[il];
    // the pages of the file may be gone, use the pinned memory if it has the neurons
    const bool pinned = r.pinned[2] != nullptr;
    GGML_ASSERT(!pinned || first >= r.first_pinned);
    const int64_t row = pinned ? first - r.first_pinned : first;
    const char * gate = pinned ? r.pinned[0] : (const char *) l.ffn_gate->data;
    const char * up   = pinned ? r.pinned[1] : (const char *) l.ffn_up  ->data;
    const char * down = pinned ? r.pinned[2] : (const char *) l.ffn_down->data;
    set(p.gate, gate + row*l.ffn_gate->nb[1], l.ffn_gate->nb[1]);
    set(p.up,   up   + row*l.ffn_up  ->nb[1], l.ffn_up  ->nb[1]);
    set(p.down, down + (pinned ? unit : 1)*ggml_row_size(l.ffn_down->type, row), pinned ? ggml_row_size(l.ffn_down->type, n_ff - r.first_pinned) : l.ffn_down->nb[1]);
}

void llama_ffn_split::upload(const part & p, int il, int64_t first, int64_t n_here) const {
    const bool pinned = layers[il].pinned[2] != nullptr;
    pack(p, il, first + n_here, [&](ggml_tensor * t, const char * data, size_t stride) {
        ggml_tensor bytes = *t; // they are in the right order
        bytes.flags &= ~GGML_TENSOR_FLAG_TILES;
        if (t == p.down && pinned) {
            const size_t offs = unit*ggml_row_size(t->type, n_here);
            ggml_backend_tensor_set_2d(&bytes, data, offs, unit*t->nb[1] - offs, t->ne[1]/unit, unit*t->nb[1], unit*stride);
        } else if (pinned || (tiles == nullptr && stride == t->nb[1])) {
            const size_t offs = n_here*t->nb[1];
            ggml_backend_tensor_set(&bytes, data, offs, ggml_nbytes(t) - offs);
        } else {
            GGML_ASSERT(n_here == 0);
            std::vector<char> tmp(ggml_nbytes(t));
            copy_rows(tmp.data(), t, data, stride);
            ggml_backend_tensor_set(&bytes, tmp.data(), 0, tmp.size());
        }
    });
}

void llama_ffn_split::load_ring() {
    if (iface == nullptr) {
        return;
    }
    size_t total = 0;
    std::vector<ggml_context_ptr> ctxs_host;
    std::vector<part> parts(layers.size());
    for (int il = 0; il < (int) layers.size(); ++il) {
        const auto & l = layers[il];
        if (!l.cpu) {
            continue;
        }
        for (const level & x : levels) {
            slot = std::max(slot, (size_t) (x.ring[il]/STEP)*l.step_bytes + 3*128);
            for (const ggml_tensor * t : { l.dev.gate, l.dev.up, l.dev.down }) {
                if (buf_pool != nullptr) {
                    // place_dev moves a matrix with the help of all slots
                    slot = std::max(slot, ggml_nbytes(t)/(size_t) l.n_dev*(size_t) x.dev[il]/RING_SLOTS + 1);
                }
            }
        }
        ggml_init_params params = { 3*ggml_tensor_overhead(), nullptr, true };
        ctxs_host.emplace_back(ggml_init(params));
        make(parts[il], ctxs_host.back().get(), il, n_ff - l.first_pinned, "pinned");
        for (const ggml_tensor * t : { parts[il].gate, parts[il].up, parts[il].down }) {
            slot   = std::max(slot, ggml_nbytes(t));
            total += GGML_PAD(ggml_nbytes(t), 128);
        }
    }
    slot = GGML_PAD(slot, 4096);

    ggml_backend_dev_t dev = model.dev_layer(0);
    buf_ring = ggml_backend_buft_alloc_buffer(ggml_backend_dev_buffer_type(dev), slot*RING_SLOTS);
    bufs.emplace_back(buf_ring);
    buf_host = ggml_backend_buft_alloc_buffer(ggml_backend_dev_host_buffer_type(dev), total);
    bufs.emplace_back(buf_host);
    if (buf_ring == nullptr || buf_host == nullptr) {
        throw std::runtime_error(format("%s: no memory for the ring", __func__));
    }
    ggml_backend_buffer_set_usage(buf_ring, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    char * host = (char *) ggml_backend_buffer_get_base(buf_host);
    for (int il = 0; il < (int) layers.size(); ++il) {
        auto & l = layers[il];
        if (!l.cpu) {
            continue;
        }
        std::vector<const char *> pinned;
        pack(parts[il], il, l.first_pinned, [&](ggml_tensor * t, const char * data, size_t stride) {
            copy_rows(host, t, data, stride);
            pinned.push_back(host);
            host += GGML_PAD(ggml_nbytes(t), 128);
        });
        std::copy(pinned.begin(), pinned.end(), l.pinned);
    }
    LLAMA_LOG_INFO("%s: %.0f MiB of pinned memory, slots of %.1f MiB\n", __func__, total/1024.0/1024.0, slot/1024.0/1024.0);

    // the compute buffer gets its size with this level: take the one with the largest results of an FFN, see build
    int64_t most = 0;
    int     id   = 0;
    for (int i = 0; i < (int) levels.size(); ++i) {
        for (int64_t n_dev : levels[i].dev) {
            const int64_t n = std::max(2*(n_ff - n_dev), n_ff + n_dev);
            if (n > most) {
                most = n;
                id   = i;
            }
        }
    }
    set_level(id);
}

// set_extra must follow for all layers
void llama_ffn_split::set_level(int id) {
    const int64_t t_start = ggml_time_us();
    ring.reset(); // waits for its copies
    if (buf_pool != nullptr) {
        place_dev(id);
    }
    level_id = id;
    ring = { iface->init(model.dev_layer(0), RING_SLOTS), iface->free };

    size_t total = 0;
    int n_small = 0;
    int n_large = 0;
    char * base = (char *) ggml_backend_buffer_get_base(buf_ring);
    // the pieces of a matrix in the pinned memory
    const auto get_src = [&](const part & p, int il, int64_t first) {
        std::vector<ggml_backend_cuda_ring_src> res;
        pack(p, il, first, [&](ggml_tensor * t, const char * data, size_t stride) {
            res.push_back({ data, unit*stride, t == p.down ? t->ne[1]/unit : 1 });
        });
        return res;
    };
    for (int il = 0; il < (int) layers.size(); ++il) {
        auto & l = layers[il];
        l.n_ring = levels[id].ring[il];
        l.ring   = {};
        l.large  = {};
        l.ctx_ring.reset();
        l.ctx_large.reset();
        if (!l.cpu) {
            continue;
        }
        ggml_init_params params = { 3*ggml_tensor_overhead(), nullptr, true };
        l.ctx_large.reset(ggml_init(params));
        make(l.large, l.ctx_large.get(), il, n_ff - l.n_dev, "large");
        const auto src_large = get_src(l.large, il, l.n_dev);
        ggml_tensor * large[] = { l.large.gate, l.large.up, l.large.down };
        for (int i = 0; i < 3; ++i) {
            const int i_slot = n_large++ % RING_SLOTS;
            ggml_backend_tensor_alloc(buf_ring, large[i], base + i_slot*slot);
            // only the batches with outputs have the last layer, so the first one is loaded before it
            iface->add(ring.get(), il + 1 < (int) layers.size() ? 1 : 2, i_slot, &large[i], &src_large[i], 1);
        }
        if (l.n_ring == 0) {
            continue;
        }
        l.ctx_ring.reset(ggml_init(params));
        make(l.ring, l.ctx_ring.get(), il, l.n_ring, "ring");
        const int i_slot = n_small++ % RING_SLOTS;
        size_t offs = i_slot*slot;
        ggml_tensor * ts[] = { l.ring.gate, l.ring.up, l.ring.down };
        for (ggml_tensor * t : ts) {
            ggml_backend_tensor_alloc(buf_ring, t, base + offs);
            offs  += GGML_PAD(ggml_nbytes(t), 128);
            total += ggml_nbytes(t);
        }
        iface->add(ring.get(), 0, i_slot, ts, get_src(l.ring, il, l.n_dev).data(), 3);
    }
    LLAMA_LOG_INFO("%s: level %d: %d layers in the ring, %.0f MiB per step (%.0f ms)\n", __func__, id, n_small, total/1024.0/1024.0, (ggml_time_us() - t_start)/1e3);
}

// for the device parts of a level
size_t llama_ffn_split::pool_size(int id) const {
    return pool_own + (levels.size() - 1 - id)*pool_group;
}

// moves the device parts to their places for this level, other neurons come from the host
void llama_ffn_split::place_dev(int id) {
    ggml_init_params params = { 3*layers.size()*ggml_tensor_overhead(), nullptr, true };
    ggml_context_ptr ctx(ggml_init(params));
    std::vector<part> parts(layers.size());
    struct move {
        const ggml_tensor * from;
        ggml_tensor *       to;
        bool                cols;
    };
    std::vector<move> moves;
    size_t offs = 0;
    for (int il = 0; il < (int) layers.size(); ++il) {
        part & p = parts[il];
        const part & old = layers[il].dev;
        make(p, ctx.get(), il, levels[id].dev[il], "dev");
        for (ggml_tensor * t : { p.gate, p.up, p.down }) {
            ggml_backend_tensor_alloc(buf_pool, t, (char *) pool->data + offs);
            offs += GGML_PAD(ggml_nbytes(t), 128);
        }
        if (old.gate != nullptr) {
            moves.push_back({ old.gate, p.gate, false });
            moves.push_back({ old.up,   p.up,   false });
            moves.push_back({ old.down, p.down, true  });
        }
    }
    GGML_ASSERT(offs <= pool_size(id));

    const auto run = [&](const move & m) {
        const int64_t n = std::min(m.from->ne[m.cols ? 0 : 1], m.to->ne[m.cols ? 0 : 1]);
        const size_t  width = m.cols ? unit*ggml_row_size(m.to->type, n) : n*m.to->nb[1];
        pages->copy(buf_pool, m.to->data, unit*m.to->nb[1], m.from->data, unit*m.from->nb[1], width, m.cols ? m.to->ne[1]/unit : 1, ggml_backend_buffer_get_base(buf_ring));
    };
    // the order is always the same, so nothing is overwritten before it moves: first what goes up, the last one first, then the rest
    for (auto it = moves.rbegin(); it != moves.rend(); ++it) {
        if (it->to->data > it->from->data) {
            run(*it);
        }
    }
    for (const move & m : moves) {
        if (m.to->data <= m.from->data) {
            run(m);
        }
    }
    for (int il = 0; il < (int) layers.size(); ++il) {
        layer & l = layers[il];
        if (l.n_dev < levels[id].dev[il]) {
            upload(parts[il], il, 0, l.n_dev);
        }
        l.dev   = parts[il];
        l.n_dev = levels[id].dev[il];
    }
    ctx_pool = std::move(ctx);

    // cells must not hold NaN values, also if the mask hides them
    if (level_id >= 0 && pool_size(id) < pool_size(level_id)) {
        ggml_backend_tensor_memset(pool, 0, pool_size(id), pool_size(level_id) - pool_size(id));
    }
}

// other order of the bits for the kernels, unit stays 1 if the device does not have it for all types
void llama_ffn_split::init_tiles() {
    ggml_backend_dev_t dev = model.dev_layer(0);
    tiles = (const ggml_backend_cuda_tiles_i *) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_tiles_i");
    for (const auto & l : model.layers) {
        if (tiles != nullptr && (!tiles->init(dev, l.ffn_gate->type, l.ffn_gate->ne[0], STEP) || !tiles->init(dev, l.ffn_up->type, l.ffn_up->ne[0], STEP) ||
                !tiles->init(dev, l.ffn_down->type, STEP, l.ffn_down->ne[1]))) {
            tiles = nullptr;
        }
    }
    unit = tiles != nullptr ? tiles->n_rows : 1;
    if (tiles == nullptr) {
        LLAMA_LOG_WARN("%s: the FFN weights cannot be in tiles\n", __func__);
    }
}

void llama_ffn_split::load_draft(int64_t n_cpu) {
    if (n_cpu % STEP != 0 || n_cpu > n_ff - MIN_DEV) {
        throw std::runtime_error(format("TIGWELD_DRAFT_FFN_CPU must be a multiple of %d and at most %d", (int) STEP, (int) (n_ff - MIN_DEV)));
    }
    if (const char * env = getenv("TIGWELD_TILES"); env != nullptr && atoi(env) > 0) {
        init_tiles();
    }
    for (auto & l : layers) {
        l.n_dev     = n_ff - n_cpu;
        l.first_cpu = l.n_dev;
    }
    load_parts();
    set_order({ this });
    ready = true;
}

void llama_ffn_split::load_parts() {
    if (buf_pool != nullptr) {
        // the last level is in the memory that the cells never need
        for (layer & l : layers) {
            l.n_dev = 0;
        }
        place_dev((int) levels.size() - 1);
        level_id = (int) levels.size() - 1;
    } else {
        // one buffer per device: each buffer can waste some memory at its end
        std::map<ggml_backend_dev_t, ggml_context *> dev_ctxs;
        for (int il = 0; il < (int) layers.size(); ++il) {
            ggml_context *& ctx = dev_ctxs[model.dev_layer(il)];
            if (ctx == nullptr) {
                ggml_init_params params = { 3*layers.size()*ggml_tensor_overhead(), nullptr, true };
                ctxs.emplace_back(ggml_init(params));
                ctx = ctxs.back().get();
            }
            make(layers[il].dev, ctx, il, layers[il].n_dev, "dev");
        }
        for (const auto & [dev, ctx] : dev_ctxs) {
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_dev_buffer_type(dev));
            if (buf == nullptr) {
                throw std::runtime_error(format("%s: no memory for the FFN weights on %s", __func__, ggml_backend_dev_name(dev)));
            }
            ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            bufs.emplace_back(buf);
        }
        for (int il = 0; il < (int) layers.size(); ++il) {
            upload(layers[il].dev, il, 0);
        }
    }

    size_t size_file   = 0;
    size_t size_packed = 0;
    for (int il = 0; il < (int) layers.size(); ++il) {
        const auto & l = model.layers[il];
        auto & r = layers[il];
        const int64_t n_cpu = n_ff - r.first_cpu;

        if (n_cpu > 0) {
            r.cpu.reset(ggml_cpu_ffn_new(l.ffn_gate, l.ffn_up, l.ffn_down, r.first_cpu, n_cpu, work.get()));
            if (!r.cpu) {
                throw std::runtime_error(format("%s: no memory for the packed FFN of layer %d", __func__, il));
            }
            size_file   += n_cpu/STEP*r.step_bytes;
            size_packed += ggml_cpu_ffn_size(r.cpu.get());
        }
        LLAMA_LOG_DEBUG("%s: layer %2d: %5d of %5d neurons for the CPU, up to %5d of them in other memory of the device\n", __func__, il, (int) n_cpu, (int) n_ff, (int) r.max_extra());
    }
    LLAMA_LOG_INFO("%s: %.0f MiB of FFN weights for the CPU, %.0f MiB packed\n", __func__, size_file/1024.0/1024.0, size_packed/1024.0/1024.0);
}

// the order in which the CPU runs them, for TIGWELD_FFN_AHEAD
void llama_ffn_split::set_order(const std::vector<llama_ffn_split *> & splits) {
    ggml_cpu_ffn * last = nullptr;
    for (int pass = 0; pass < 2; ++pass) {
        for (llama_ffn_split * split : splits) {
            for (auto & l : split->layers) {
                if (l.cpu) {
                    if (last != nullptr) {
                        ggml_cpu_ffn_set_next(last, l.cpu.get());
                    }
                    last = l.cpu.get();
                }
            }
        }
    }
}

void llama_ffn_split::follow(llama_ffn_split * target) {
    if (before != nullptr) {
        set_order({ before });
    }
    before = target;
    for (auto & l : layers) {
        ggml_cpu_ffn_set_work(l.cpu.get(), before != nullptr ? before->work.get() : work.get());
    }
    if (before != nullptr) {
        set_order({ before, this });
    } else {
        set_order({ this });
    }
}

std::vector<llama_ffn_split::region> llama_ffn_split::make_loan(size_t size) {
    ggml_backend_dev_t dev = model.dev_layer(0);
    loan = (const ggml_backend_cuda_loan_i *) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_loan_i");
    ggml_backend_buffer_type_t buft = loan != nullptr ? loan->buffer_type(dev) : nullptr;
    if (buft == nullptr) {
        LLAMA_LOG_WARN("%s: the device has no memory that the driver can take back\n", __func__);
        return {};
    }
    // a buffer for each part: there can be room for some of them
    const size_t page = 2*1024*1024;
    const int    n    = std::max<int>(1, (int) std::lround(size/(28.0*1024*1024)));
    ggml_init_params params = { n*ggml_tensor_overhead(), nullptr, true };
    ctxs.emplace_back(ggml_init(params));
    std::vector<region> res;
    for (int i = 0; i < n; ++i) {
        ggml_tensor * t = ggml_new_tensor_1d(ctxs.back().get(), GGML_TYPE_I8, std::max(page, size/n/page*page));
        ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, ggml_nbytes(t));
        if (buf == nullptr) {
            LLAMA_LOG_WARN("%s: no memory for part %d of the loan\n", __func__, i);
            break;
        }
        bufs.emplace_back(buf);
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_alloc(buf, t, ggml_backend_buffer_get_base(buf));
        res.push_back({ t, 0, true });
    }
    return res;
}

static const ggml_backend_cuda_pages_i * get_pages(ggml_backend_dev_t dev) {
    const char * env = getenv("TIGWELD_FFN_POOL");
    if (env == nullptr || atoi(env) <= 0 || ggml_backend_dev_backend_reg(dev) == nullptr) {
        return nullptr;
    }
    return (const ggml_backend_cuda_pages_i *) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_pages_i");
}

ggml_backend_buffer_type_t llama_ffn_split::cells_buffer_type(ggml_backend_dev_t dev) const {
    const auto * res = wants_regions() && !draft ? get_pages(dev) : nullptr;
    return res != nullptr ? res->buffer_type(dev) : nullptr;
}

void llama_ffn_split::load_pool(const std::vector<region> & cells) {
    // a chat needs the first cells first, so their pages are the last ones
    std::vector<void *> list;
    for (int64_t i = (int64_t) levels.size(); i-- > 0;) {
        for (const region & r : cells) {
            list.push_back((char *) r.tensor->data + i*pages->size);
        }
    }
    buf_pool = pages->join(model.dev_layer(0), pool_own/pages->size, list.data(), (int64_t) list.size());
    if (buf_pool == nullptr) {
        throw std::runtime_error(format("%s: no memory for the FFN weights", __func__));
    }
    bufs.emplace_back(buf_pool);
    ggml_backend_buffer_set_usage(buf_pool, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    ggml_init_params params = { ggml_tensor_overhead(), nullptr, true };
    ctxs.emplace_back(ggml_init(params));
    pool = ggml_new_tensor_1d(ctxs.back().get(), GGML_TYPE_I8, ggml_backend_buffer_get_size(buf_pool));
    ggml_backend_tensor_alloc(buf_pool, pool, ggml_backend_buffer_get_base(buf_pool));
    LLAMA_LOG_INFO("%s: %.0f MiB of the device for FFN weights and %.0f MiB of the cells, %.1f MiB for each %d cells\n", __func__,
            pool_own/1024.0/1024.0, list.size()*pages->size/1024.0/1024.0, pool_group/1024.0/1024.0, (int) (pages->size/pool_row));
}

void llama_ffn_split::load(const std::vector<region> & regions_all) {
    // TIGWELD_FFN_RING=1
    const char * env_ring = getenv("TIGWELD_FFN_RING");
    if (env_ring != nullptr && atoi(env_ring) > 0) {
        ggml_backend_dev_t dev = model.dev_layer(0);
        iface = (const ggml_backend_cuda_ring_i *) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_ring_i");
        for (int il = 1; il < (int) layers.size(); ++il) {
            if (model.dev_layer(il) != dev) {
                iface = nullptr;
            }
        }
        if (iface == nullptr) {
            LLAMA_LOG_WARN("%s: no ring of weights on this device\n", __func__);
        }
    }
    if (const char * env_tiles = getenv("TIGWELD_TILES"); env_tiles != nullptr && atoi(env_tiles) > 1) {
        if (iface != nullptr) {
            init_tiles();
        } else {
            LLAMA_LOG_WARN("%s: no tiles for the FFN weights without the ring\n", __func__);
        }
    }

    // without the ring the large batches read the extra parts, so these cannot be in memory that a large batch writes to
    std::vector<region> regions;
    std::copy_if(regions_all.begin(), regions_all.end(), std::back_inserter(regions), [&](const region & r) { return r.row > 0 || iface != nullptr; });

    std::vector<region> cells; // their pages are in the pool
    if (iface != nullptr) {
        ggml_backend_dev_t dev = model.dev_layer(0);
        pages = get_pages(dev);
        const auto in_pool = [&](const region & r) {
            return r.row > 0 && r.offs == 0 && pages != nullptr && ggml_backend_buffer_get_type(r.tensor->buffer) == pages->buffer_type(dev);
        };
        std::copy_if(regions.begin(), regions.end(), std::back_inserter(cells), in_pool);
        for (const region & r : cells) {
            if (r.row != cells[0].row || ggml_nbytes(r.tensor) != ggml_nbytes(cells[0].tensor)) {
                LLAMA_LOG_WARN("%s: no pool, the cells of the layers do not have the same size\n", __func__);
                cells.clear();
                break;
            }
        }
        if (!cells.empty()) {
            regions.erase(std::remove_if(regions.begin(), regions.end(), in_pool), regions.end());
            pool_row   = cells[0].row;
            pool_group = cells.size()*pages->size;
        }
    }
    const char * env_tail = getenv("TIGWELD_FFN_TAIL_MIB");
    if (env_tail != nullptr && atoi(env_tail) > 0 && !regions_all.empty() && iface != nullptr) {
        const size_t size = (size_t) atoi(env_tail)*1024*1024;
        const int    n    = std::max<int>(1, (int) std::lround(size/(40.0*1024*1024)));
        ggml_init_params params = { n*ggml_tensor_overhead(), nullptr, true };
        ctx_tail.reset(ggml_init(params));
        for (int i = 0; i < n; ++i) {
            tail.push_back({ ggml_new_tensor_1d(ctx_tail.get(), GGML_TYPE_I8, size/n/4096*4096), 0 });
            tail_size += ggml_nbytes(tail.back().tensor);
        }
        regions.insert(regions.end(), tail.begin(), tail.end());
    }
    // a layer cannot fill a very large region: slices of at most 2/3 of its weights
    size_t max_size = 0;
    for (const auto & l : layers) {
        max_size = std::max<size_t>(max_size, n_ff/STEP*l.step_bytes*2/3);
    }
    std::vector<region> slices;
    for (const region & r : regions) {
        const size_t size = r.nbytes();
        const size_t n    = r.row > 0 ? (size + max_size - 1)/max_size : 1;
        for (size_t i = 0; n > 1 && i < n; ++i) {
            const size_t first = size*i/n/4096*4096;
            const size_t last  = i + 1 < n ? size*(i + 1)/n/4096*4096 : size;
            slices.push_back({ r.tensor, r.row, r.loan, first, last - first });
        }
        if (n == 1) {
            slices.push_back(r);
        }
    }
    regions = std::move(slices);
    for (const region & r : regions) {
        any_tail = any_tail || r.is_tail();
    }

    // use() fills it, and nobody calls that without regions
    if (const char * env_loan = getenv("TIGWELD_FFN_LOAN_MIB"); env_loan != nullptr && atoi(env_loan) > 0 && !regions_all.empty()) {
        for (const region & r : make_loan((size_t) atoi(env_loan)*1024*1024)) {
            regions.push_back(r);
        }
    }

    planner pl;
    pl.n_steps = (int) (n_ff/STEP);
    pl.n_slots = RING_SLOTS;
    double size_all = 0.0;
    // TIGWELD_FFN_ROWS: the numbers of tokens per step to plan for, with their weights
    auto rows = get_weighted("TIGWELD_FFN_ROWS");
    if (rows.empty()) {
        rows = {{ 5, 1.0 }};
    }
    for (const auto & x : rows) {
        if (x.first < 1 || x.first > planner::MAX_ROWS) {
            throw std::runtime_error("TIGWELD_FFN_ROWS is not valid");
        }
        pl.weights[(int) x.first - 1] += x.second;
    }
    // TIGWELD_FFN_CPU_SPEED: in percent of the CPU that the times are from
    const char * env_speed = getenv("TIGWELD_FFN_CPU_SPEED");
    const double speed = env_speed != nullptr && atof(env_speed) > 0 ? atof(env_speed)/100.0 : 1.0;
    if (const char * env_tiles = getenv("TIGWELD_TILES"); env_tiles != nullptr && atoi(env_tiles) > 0) {
        pl.t_attn = 0.20e6;
        pl.t_cell = 1.2;
        pl.t_rest = 8.0e6;
    }
    // TIGWELD_FFN_TIMES: ns of the attention of a layer, per K/V cell in use and of a step after the last layer
    if (const char * env_times = getenv("TIGWELD_FFN_TIMES"); env_times != nullptr &&
            sscanf(env_times, "%lf,%lf,%lf", &pl.t_attn, &pl.t_cell, &pl.t_rest) != 3) {
        throw std::runtime_error("TIGWELD_FFN_TIMES needs three numbers");
    }
    for (int il = 0; il < (int) layers.size(); ++il) {
        const auto & l = model.layers[il];
        planner::layer pl_l = {};
        for (const ggml_tensor * t : { l.ffn_gate, l.ffn_up, l.ffn_down }) {
            const double size = ggml_cpu_ffn_bytes(t->type, t->ne[0]*t->ne[1]/n_ff*STEP);
            pl_l.size_cpu += size;
            for (int k = 0; k < planner::MAX_ROWS; ++k) {
                pl_l.t[k].cpu += size/planner::speed_cpu(t->type)*planner::scale_cpu(k + 1)/speed;
            }
        }
        for (int k = 0; k < planner::MAX_ROWS; ++k) {
            for (int n = 0; n <= pl.n_steps; ++n) {
                pl_l.t[k].dev.push_back(planner::time_parts(l.ffn_gate->type, l.ffn_up->type, l.ffn_down->type, n, k + 1, l.ffn_gate->ne[0], tiles != nullptr));
            }
        }
        pl_l.size = layers[il].step_bytes;
        pl_l.swa  = model.hparams.is_swa(il);
        pl.layers.push_back(pl_l);
        size_all += pl_l.size*pl.n_steps;
    }
    pl.budget = size_all - target;
    for (const region & r : regions) {
        const double all = (double) ggml_nbytes(r.tensor);
        pl.spaces.push_back({ (double) r.nbytes(), r.row > 0, r.offs/all, (r.offs + r.nbytes())/all });
        if (r.row > 0) {
            n_cells = ggml_nbytes(r.tensor)/r.row;
        }
    }
    if (!cells.empty()) {
        n_cells = ggml_nbytes(cells[0].tensor)/pool_row;
    }
    pl.n_cells = n_cells;
    if (tiles != nullptr) {
        pl.min_dev = MIN_DEV_TILES/STEP;
    }
    pl.ring    = iface != nullptr;
    pl.ahead   = ggml_cpu_ffn_ahead(work.get());
    // TIGWELD_FFN_CELLS: the numbers of K/V cells in use to plan for, with their weights. The pool has a layout for each number
    if (auto fills = get_weighted("TIGWELD_FFN_CELLS"); !fills.empty() && n_cells > 0 && cells.empty()) {
        for (auto & x : fills) {
            x.first = std::min(1.0, x.first/n_cells);
        }
        pl.fills = std::move(fills);
    }

    if (pl.ring) {
        for (const auto & l : model.layers) {
            for (const ggml_tensor * t : { l.ffn_gate, l.ffn_up, l.ffn_down }) {
                pl.min_slot = std::max(pl.min_slot, (double) ggml_nbytes(t));
            }
        }
    }

    if (pl.n_slots*pl.min_slot + size_all/pl.n_steps*std::min<int>(pl.min_dev, MIN_DEV/STEP) > pl.budget) {
        throw std::runtime_error("TIGWELD_FFN_CPU_MIB is too large");
    }

    size_t n_levels = n_cells == 0 ? 1 : std::max<size_t>(RING_LEVELS, n_cells/RING_CELLS + 1);
    if (!cells.empty()) {
        // level i: i + 1 pages of each tensor are in use
        n_levels = (ggml_nbytes(cells[0].tensor) + pages->size - 1)/pages->size;
        pool_own = (size_t) ((pl.budget - pl.n_slots*pl.min_slot)/pages->size)*pages->size;
        for (size_t i = 0; i < n_levels; ++i) {
            pl.pool.push_back((double) (pool_own + (n_levels - 1 - i)*pool_group - layers.size()*3*128));
        }
    }

    const int64_t t_start = ggml_time_us();
    // TIGWELD_FFN_PLAN=<file>: keeps the plans, a search takes some seconds
    const char * env_plan = getenv("TIGWELD_FFN_PLAN");
    std::vector<planner::layout> plan;
    if (env_plan != nullptr) {
        plan = pl.read(env_plan, n_levels);
    }
    const bool known = !plan.empty();
    if (!known) {
        plan = pl.find_all(n_levels);
        if (!cells.empty() && pl.memory(plan.back()) > pl.at(n_levels - 1).budget) {
            throw std::runtime_error("TIGWELD_FFN_CPU_MIB is too large"); // the extra parts leave too little for the last level
        }
        if (env_plan != nullptr) {
            pl.write(env_plan, plan);
        }
    }
    const planner::layout & p = plan[0]; // the extra parts are the same in all of them
    for (const auto & q : plan) {
        level l;
        for (size_t il = 0; il < layers.size(); ++il) {
            l.dev .push_back(q.dev [il]*STEP);
            l.ring.push_back(q.ring[il]*STEP);
        }
        levels.push_back(std::move(l));
    }
    std::string info;
    for (size_t i = 0; i < plan.size(); ++i) {
        info += format(" %.1f", pl.time(plan[i], cells.empty() ? planner::get_fill(i, n_levels) : (i + 1.0)/n_levels)/1e6);
    }
    LLAMA_LOG_INFO("%s: planned%s ms per step, from an empty to a full context (%s, %.1f s)\n", __func__, info.c_str(), known ? env_plan : "new", (ggml_time_us() - t_start)/1e6);
    LLAMA_LOG_INFO("%s: for the plan the attention of a layer takes %.3f ms and %.1f ns per cell, the rest of a step %.1f ms\n", __func__, pl.t_attn/1e6, pl.t_cell, pl.t_rest/1e6);
    info.clear();
    for (int k = 1; k <= planner::MAX_ROWS; ++k) {
        info += format(" %.1f", pl.time(plan[0], 0.0, k)/1e6);
    }
    LLAMA_LOG_INFO("%s: 1 to %d tokens:%s ms\n", __func__, planner::MAX_ROWS, info.c_str());

    for (int il = 0; il < (int) layers.size(); ++il) {
        auto & r = layers[il];
        r.n_dev        = p.dev[il]*STEP;
        r.first_pinned = n_ff;
        r.first_cpu    = n_ff;
        for (const level & l : levels) {
            r.first_pinned = std::min(r.first_pinned, l.dev[il]);
            r.first_cpu    = std::min(r.first_cpu,    l.dev[il] + l.ring[il]);
        }
        int n = 0;
        for (const bool cells : { false, true }) {
            for (int k = 0; k < N_EXTRA; ++k) {
                if (p.extra[k][il] > 0 && (regions[p.region[k][il]].row > 0) == cells) {
                    r.extra[n].reg = regions[p.region[k][il]];
                    r.extra[n].max = p.extra[k][il]*STEP;
                    n++;
                }
            }
        }
    }
    if (!cells.empty()) {
        load_pool(cells);
    }
    load_parts();
    load_ring();
    for (int il = 0; il < (int) layers.size(); ++il) {
        if (layers[il].cpu) {
            set_extra(il, {});
        }
    }
    set_order({ this });
    ready = true;
}

void llama_ffn_split::lend(const std::vector<region> & regions, std::function<void()> sync) {
    GGML_ASSERT(!ready);
    this->sync = std::move(sync);

    load(regions);
}

void llama_ffn_split::set_extra(int il, const std::array<int64_t, 2> & n) {
    const auto & l = model.layers[il];
    layer & r = layers[il];
    int64_t first = r.n_dev + r.n_ring;
    for (size_t k = 0; k < n.size(); ++k) {
        place & x = r.extra[k];
        if (n[k] > 0 && n[k] == x.n && first == x.first) {
            first += x.n; // the same neurons at the same place
            continue;
        }
        x.n     = n[k];
        x.first = first;
        x.weights = {};
        x.ctx.reset();
        if (x.n == 0) {
            continue;
        }
        ggml_init_params params = { 3*ggml_tensor_overhead(), nullptr, true };
        x.ctx.reset(ggml_init(params));
        make(x.weights, x.ctx.get(), il, x.n, k == 0 ? "extra" : "extra2");
        size_t offs = x.reg.offs + x.start;
        for (ggml_tensor * t : { x.weights.gate, x.weights.up, x.weights.down }) {
            if (x.reg.is_tail()) {
                // the memory can change until the next graph, see use_tail
                t->buffer = x.reg.tensor->buffer;
                t->data   = (char *) x.reg.tensor->data + offs;
            } else {
                ggml_backend_tensor_alloc(x.reg.tensor->buffer, t, (char *) x.reg.tensor->data + offs);
            }
            offs += GGML_PAD(ggml_nbytes(t), 128);
        }
        if (x.reg.is_tail()) {
            tail_dirty = true;
        } else {
            upload(x.weights, il, first);
        }
        first += x.n;
    }
    GGML_ASSERT(first < n_ff); // the rest is for the CPU

    ggml_cpu_ffn_skip(r.cpu.get(), first - r.first_cpu);
    if (r.large.gate != nullptr) {
        return;
    }
    // no copies: the pages of a mapped file stay free for others
    ggml_init_params params = { 2*ggml_tensor_overhead(), nullptr, true };
    r.ctx_host.reset(ggml_init(params));
    const auto rows = [&](ggml_tensor * t) {
        ggml_tensor * v = ggml_view_2d(r.ctx_host.get(), t, t->ne[0], n_ff - first, t->nb[1], first*t->nb[1]);
        ggml_format_name(v, "%s.host", t->name);
        ggml_backend_view_init(v);
        return v;
    };
    r.host.gate = rows(l.ffn_gate);
    r.host.up   = rows(l.ffn_up);
    r.host.down = l.ffn_down;
}

int llama_ffn_split::find_level(uint32_t n_used) const {
    const int n = (int) levels.size() - 1;
    if (buf_pool != nullptr) {
        const int64_t n_pages = ((int64_t) n_used*pool_row + (int64_t) pages->size - 1)/(int64_t) pages->size;
        return (int) std::min<int64_t>(n, std::max<int64_t>(n_pages, 1) - 1);
    }
    return std::min(n, (int) std::lround((double) n_used/n_cells*n));
}

void * llama_ffn_split::lend_memory(ggml_backend_dev_t dev, size_t & size) {
    if (buf_pool == nullptr || level_id < 0 || dev != model.dev_layer(0)) {
        return nullptr;
    }
    const size_t end = pool_size(level_id) + pool_lent;
    int id = level_id;
    while (id + 1 < (int) levels.size() && end - pool_size(id) < size) {
        ++id;
    }
    if (end == pool_size(id)) {
        return nullptr; // the cells need all of it
    }
    if (id > level_id) {
        sync();
        set_level(id);
        for (int il = 0; il < (int) layers.size(); ++il) {
            if (layers[il].cpu) {
                set_extra(il, {});
            }
        }
    }
    pool_lent = end - pool_size(id);
    size = pool_lent;
    return (char *) pool->data + pool_size(id);
}

// other programs take memory and give it back. The device reads the pages that are gone over PCIe
void llama_ffn_split::look_at_loan() {
    const int64_t t_now = ggml_time_us();
    ++n_loan_steps;
    if (t_loan_look != 0 && t_now - t_loan_look <= 500*1000) {
        return;
    }
    bool lost = false;
    bool back = false;
    // first the parts that are here: another part must not take the memory for their missing pages
    for (layer & r : layers) {
        for (place & x : r.extra) {
            if (x.loan_here) {
                // half of the pages is enough: this costs less than the same weights on the CPU
                x.loan_here = loan->fetch(x.reg.tensor->buffer, true) >= x.reg.nbytes()/2;
                lost = lost || !x.loan_here;
            }
        }
    }
    if (!lost && (t_loan_back == 0 || t_now - t_loan_back > t_loan_wait)) {
        for (layer & r : layers) {
            for (place & x : r.extra) {
                if (x.max > 0 && x.reg.loan && !x.loan_here) {
                    x.loan_here = loan->fetch(x.reg.tensor->buffer, true) >= x.reg.nbytes();
                    back = back || x.loan_here;
                }
            }
        }
    }
    t_loan_look = ggml_time_us();
    // a part that comes back must stay for about 50 steps, else the new graphs take more time than it saves
    if (loan_judge && (lost || n_loan_steps > 50)) {
        t_loan_wait = n_loan_steps > 50 ? 1000*1000 : std::min<int64_t>(2*t_loan_wait, 16*1000*1000);
        loan_judge  = false;
    }
    if (back) {
        t_loan_back  = t_loan_look;
        n_loan_steps = 0;
        loan_judge   = true;
    }
}

void llama_ffn_split::use(uint32_t n_used, bool shrink) {
    bool synced = false;
    bool moved  = false;
    if (pool_lent > 0) {
        // this is memory of the free cells, which must not hold NaN values
        ggml_backend_tensor_memset(pool, 0, pool_size(level_id), pool_lent);
        pool_lent = 0;
    }
    // the largest number is for all of the memory, not for a chat
    if (iface != nullptr && levels.size() > 1 && (n_used != UINT32_MAX || buf_pool != nullptr)) {
        const int id = find_level(n_used);
        if (id > level_id || (shrink && id < level_id)) {
            sync();
            synced = true;
            moved  = true;
            set_level(id);
            for (int il = 0; il < (int) layers.size(); ++il) {
                if (layers[il].cpu && layers[il].max_extra() == 0) {
                    set_extra(il, {});
                }
            }
        }
    }
    if (loan != nullptr && n_used != UINT32_MAX) {
        look_at_loan();
    }
    size_t total = 0;
    size_t total_loan = 0;
    for (int il = 0; il < (int) layers.size(); ++il) {
        layer & r = layers[il];
        std::array<int64_t, 2> n = {};
        int64_t left = n_ff - r.n_dev - r.n_ring - STEP; // the CPU keeps some, so there is one kind of graph
        bool change = moved && r.max_extra() > 0;
        for (size_t k = 0; k < n.size(); ++k) {
            place & x = r.extra[k];
            if (x.max == 0) {
                continue;
            }
            const size_t size = x.reg.nbytes();
            const size_t cells = GGML_PAD((uint64_t) n_used*x.reg.row, 128); // of the tensor
            const size_t used  = std::min(size, cells - std::min(cells, x.reg.offs)) + 3*128;
            n[k] = std::min({ x.max, left, used < size ? (int64_t) ((size - used)/r.step_bytes)*STEP : 0 });
            if (!shrink || x.reg.tensor->buffer == nullptr) {
                n[k] = std::min(n[k], x.n);
            }
            if (n[k] < MIN_EXT || (x.reg.loan && !x.loan_here)) {
                n[k] = 0;
            }
            left  -= n[k];
            change = change || n[k] != x.n;
        }
        if (change) {
            if (!synced) {
                sync();
                synced = true;
            }
            for (size_t k = 0; k < n.size(); ++k) {
                place & x = r.extra[k];
                if (x.max == 0) {
                    continue;
                }
                const size_t size      = x.reg.nbytes();
                const size_t old_start = x.n > 0 ? x.start : size;
                x.start = n[k] > 0 ? (size - n[k]/STEP*r.step_bytes - 3*128)/128*128 : size;
                if (x.start > old_start && x.reg.row > 0) {
                    // cells must not hold NaN values, also if the mask hides them
                    ggml_backend_tensor_memset(x.reg.tensor, 0, x.reg.offs + old_start, x.start - old_start);
                }
            }
            set_extra(il, n);
        }
        for (const place & x : r.extra) {
            (x.reg.loan ? total_loan : total) += x.n/STEP*r.step_bytes;
        }
    }
    if (synced) {
        for (const layer & r : layers) {
            total += r.n_dev/STEP*r.step_bytes;
        }
        LLAMA_LOG_INFO("%s: %u cells in use, %.0f MiB of FFN weights on the device, %.0f MiB more in the loan\n", __func__, n_used, total/1024.0/1024.0, total_loan/1024.0/1024.0);
    }
}

bool llama_ffn_split::has(const ggml_tensor * t) const {
    return std::any_of(model.layers.begin(), model.layers.end(), [&](const llama_layer & l) { return t == l.ffn_gate || t == l.ffn_up || t == l.ffn_down; });
}

int64_t llama_ffn_split::max_cpu_tokens() {
    // with the ring the device has all weights for a large batch, and the memory that only such a batch needs has other weights. Without it see GGML_OP_OFFLOAD_MIN_BATCH
    static const bool has_ring = [] {
        const char * env = getenv("TIGWELD_FFN_RING");
        return env != nullptr && atoi(env) > 0;
    }();
    return has_ring ? 8 : 31;
}

bool llama_ffn_split::use_tail(const ggml_gallocr_graph_range * range, int64_t n_tokens, bool all_outputs, bool dirty, const std::function<void()> & sync) {
    if (range == nullptr) {
        tail_dirty = true;
        return true;
    }
    const bool small = n_tokens > 0 && n_tokens <= max_cpu_tokens();
    tail_dirty = tail_dirty || dirty;
    if (tail_base != nullptr) {
        place_tail(*range);
    } else if (tail_size > 0 && small && all_outputs && (range->size >= range->used + tail_size + 128 || ++n_tail_wait > 64)) {
        // the first graphs can have a smaller buffer
        limit_tail(*range, n_tokens);
        place_tail(*range);
    }
    if (n_tokens > 0 && (!small || !tail_dirty)) {
        n_tail_hit = 0;
    }
    if (tail_base != nullptr && (char *) range->base + range->used > tail_base) {
        if (small) {
            LLAMA_LOG_ERROR("%s: a batch of %d tokens needs %.1f of the %.1f MiB of the compute buffer, the FFN weights need %.1f MiB\n", __func__,
                    (int) n_tokens, range->used/1024.0/1024.0, range->size/1024.0/1024.0, tail_size/1024.0/1024.0);
            limit_tail(*range, n_tokens);
            drop_tail();
            return false;
        }
        // the graph of a draft model in each step: to load the weights again each time takes longer than to have fewer of them
        if (n_tokens == 0 && !tail_dirty && ++n_tail_hit == 8) {
            limit_tail(*range, 0);
            drop_tail();
        }
        tail_dirty = true;
    }
    if (!small || !tail_dirty) {
        return true;
    }
    const int64_t t_start = ggml_time_us();
    sync();
    for (int il = 0; il < (int) layers.size(); ++il) {
        const layer & l = layers[il];
        int64_t first = l.n_dev + l.n_ring;
        for (const place & x : l.extra) {
            if (x.n > 0 && x.reg.is_tail()) {
                upload(x.weights, il, first);
            }
            first += x.n;
        }
    }
    tail_dirty = false;
    LLAMA_LOG_DEBUG("%s: load %d of the weights in the memory of the large batches: %.1f ms\n", __func__, (int) ++n_tail_load, (ggml_time_us() - t_start)/1e3);
    return true;
}

void llama_ffn_split::drop_tail() {
    if (tail_base == nullptr) {
        return;
    }
    sync();
    for (int il = 0; il < (int) layers.size(); ++il) {
        std::array<int64_t, 2> n;
        bool change = false;
        for (size_t k = 0; k < n.size(); ++k) {
            const place & x = layers[il].extra[k];
            const bool gone = x.n > 0 && in_tail(x);
            n[k]   = gone ? 0 : x.n;
            change = change || gone;
        }
        if (change) {
            set_extra(il, n);
        }
    }
    for (const region & t : tail) {
        t.tensor->buffer = nullptr;
    }
    tail_base = nullptr;
}

bool llama_ffn_split::in_tail(const place & x) const {
    return x.max > 0 && std::any_of(tail.begin(), tail.end(), [&](const region & t) { return t.tensor == x.reg.tensor; });
}

// the results of a small graph are in front of the weights: keep room for the largest one, this one can have fewer tokens
// n_tokens: 0 for the graph of another context, this one is the largest
void llama_ffn_split::limit_tail(const ggml_gallocr_graph_range & range, int64_t n_tokens) {
    size_t need = range.used;
    if (n_tokens > 0) {
        int64_t n_extra = 0;
        for (const layer & l : layers) {
            int64_t n = 0;
            for (const place & x : l.extra) {
                n += in_tail(x) || x.reg.loan ? x.max : 0;
            }
            n_extra = std::max(n_extra, n);
        }
        // this graph does not have the neurons in the tail yet: gate, up and their product
        need = (range.used/n_tokens + 3*sizeof(float)*n_extra)*max_cpu_tokens() + 1024*1024;
    }
    const size_t left = range.size - std::min(range.size, need);
    if (tail_size <= left) {
        return;
    }
    LLAMA_LOG_WARN("%s: small graphs need %.1f of the %.1f MiB of the compute buffer, so only %.1f of %.1f MiB are for FFN weights\n", __func__,
            need/1024.0/1024.0, range.size/1024.0/1024.0, left/1024.0/1024.0, tail_size/1024.0/1024.0);
    for (const region & t : tail) {
        const size_t size = ggml_nbytes(t.tensor);
        const size_t cut  = tail_size > left ? std::min(size, GGML_PAD(tail_size - left, 4096)) : 0;
        t.tensor->ne[0] = size - cut;
        t.tensor->nb[1] = t.tensor->nb[2] = t.tensor->nb[3] = size - cut;
        tail_size -= cut;
    }
}

void llama_ffn_split::place_tail(const ggml_gallocr_graph_range & range) {
    char * base = (char *) range.base + (range.size - std::min(range.size, tail_size))/128*128;
    if (base == tail_base && range.gen == tail_gen) {
        return;
    }
    size_t offs = 0;
    for (const region & t : tail) {
        t.tensor->buffer = range.buffer;
        t.tensor->data   = base + offs;
        offs += ggml_nbytes(t.tensor);
    }
    for (layer & l : layers) {
        for (place & x : l.extra) {
            if (x.n == 0 || !in_tail(x)) {
                continue;
            }
            size_t pos = x.start;
            for (ggml_tensor * t : { x.weights.gate, x.weights.up, x.weights.down }) {
                t->buffer = range.buffer;
                t->data   = (char *) x.reg.tensor->data + pos;
                pos += GGML_PAD(ggml_nbytes(t), 128);
            }
        }
    }
    LLAMA_LOG_INFO("%s: %.0f of the %.0f MiB of the compute buffer are for FFN weights\n", __func__, tail_size/1024.0/1024.0, range.size/1024.0/1024.0);
    tail_base  = base;
    tail_gen   = range.gen;
    tail_dirty = true;
}

void llama_ffn_split::detach() {
    for (int il = 0; il < (int) layers.size(); ++il) {
        if (layers[il].max_extra() > 0) {
            set_extra(il, {});
            layers[il].extra = {};
        }
    }
    // the context of these goes away
    any_tail  = false;
    tail_base = nullptr;
    sync      = nullptr;
}

ggml_tensor * llama_ffn_split::build(const llm_graph_context & g, ggml_tensor * cur, int il) const {
    const layer & l = layers[il];

    // the inputs of the device and of the CPU
    ggml_tensor * x_dev = cur;
    ggml_tensor * x_cpu = cur;

    const auto act = [&](const part & p) {
        ggml_tensor * up = ggml_mul_mat(g.ctx0, p.up, x_dev);
        g.cb(up, "ffn_up", il);
        ggml_tensor * gate = ggml_mul_mat(g.ctx0, p.gate, x_dev);
        g.cb(gate, "ffn_gate", il);
        ggml_tensor * res = ggml_swiglu_split(g.ctx0, gate, up);
        g.cb(res, "ffn_swiglu", il);
        // the order of the graph: gate, up
        ggml_build_forward_expand(g.gf, gate);
        ggml_build_forward_expand(g.gf, res);
        return std::make_pair(gate, res);
    };
    const auto down = [&](ggml_tensor * w, ggml_tensor * x) {
        ggml_tensor * res = ggml_mul_mat(g.ctx0, w, x);
        g.cb(res, "ffn_down", il);
        ggml_build_forward_expand(g.gf, res);
        return res;
    };

    ggml_build_forward_expand(g.gf, cur);
    // not cur->ne[1]: the last layer has only the rows of the outputs, but a large batch can write to the memory of the extra part
    // a draft model has no large batches with an FFN
    if (g.n_tokens > max_cpu_tokens() && l.cpu && !draft) {
        if (l.large.gate != nullptr) {
            // the part of the device comes second, so large.down has time to load
            ggml_tensor * x   = act(l.large).second;
            ggml_tensor * res = down(l.dev.down, act(l.dev).second);
            return ggml_add(g.ctx0, res, down(l.large.down, x));
        }
        // the columns of a part of ffn_down are not contiguous in the file, so upload all of it
        ggml_tensor * x = act(l.dev).second;
        for (const place & e : l.extra) {
            if (e.n > 0) {
                x = ggml_concat(g.ctx0, x, act(e.weights).second, 0);
            }
        }
        return down(l.host.down, ggml_concat(g.ctx0, x, act(l.host).second, 0));
    }

    // the device makes the int8 rows for both sides, the rows of the CPU come back as BF16, see ggml-cuda/ffn-ends.cuh
    static const bool int8_rows = [] {
        const char * env = getenv("TIGWELD_FFN_ENDS");
        return env != nullptr && atoi(env) != 0;
    }();
    const bool small = int8_rows && l.cpu && cur->ne[1] <= 8 && cur->ne[0] % 512 == 0;
    if (small) {
        x_dev = ggml_cast(g.ctx0, cur, GGML_TYPE_Q8_1);
        x_cpu = ggml_cast(g.ctx0, cur, GGML_TYPE_Q8_K);
        ggml_build_forward_expand(g.gf, x_dev);
        ggml_build_forward_expand(g.gf, x_cpu);
    }

    auto [first, x] = act(l.dev);
    ggml_tensor * res = down(l.dev.down, x);
    if (!l.cpu) {
        return res;
    }
    for (const place & e : l.extra) {
        if (e.n > 0) {
            res = ggml_add(g.ctx0, res, down(e.weights.down, act(e.weights).second));
            ggml_build_forward_expand(g.gf, res);
        }
    }
    if (l.n_ring > 0) {
        res = ggml_add(g.ctx0, res, down(l.ring.down, act(l.ring).second));
        ggml_build_forward_expand(g.gf, res);
    }

    // the CPU split reads only the results of the split before this one, so it does not wait for the FFN of the device
    first->flags |= GGML_TENSOR_FLAG_SPLIT;
    ggml_tensor * args[] = { x_cpu };
    ggml_tensor * other = ggml_custom_4d(g.ctx0, small ? GGML_TYPE_BF16 : GGML_TYPE_F32, cur->ne[0], cur->ne[1], 1, 1, args, 1, ggml_cpu_ffn_compute, GGML_N_TASKS_MAX, l.cpu.get());
    g.cb(other, "ffn_cpu", il);
    ggml_backend_sched_set_tensor_backend(g.sched, other, g.backend_cpu);
    ggml_build_forward_expand(g.gf, other);
    return ggml_add(g.ctx0, res, other);
}
