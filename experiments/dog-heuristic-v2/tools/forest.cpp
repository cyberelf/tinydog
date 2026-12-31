// Offline symbolic regression for bounded expressions over PCM statistics.
// Postfix leaves 0..255 address a feature, 256..511 a byte constant.
// Operators 512..520 always consume two subtrees and return one byte.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
using Byte = uint8_t;
using Tree = std::vector<int16_t>;
struct Random {
    uint32_t x;
    uint32_t next() {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        return x;
    }
    int pick(int n) { return int((uint64_t(next()) * n) >> 32); }
};
struct Grammar {
    Random r;
    int fields, nodes, nops;
    int leaf() {
        if (r.pick(7) == 0)
            return 256 + r.pick(256);
        return r.pick(fields);
    }
    void fill(Tree &t, int n) {
        if (!n) {
            t.push_back(leaf());
            return;
        }
        int l = r.pick(n);
        fill(t, l);
        fill(t, n - 1 - l);
        t.push_back(512 + r.pick(nops));
    }
    Tree draw() {
        Tree t;
        fill(t, 1 + r.pick(nodes));
        return t;
    }
    // Find the beginning of the complete subtree ending at index k.
    static int begin(const Tree &t, int k) {
        for (int left = 1; left; --k) {
            left += t[k] >= 512 ? 1 : -1;
        }
        return k + 1;
    }
    Tree breed(Tree t, const Tree &u) {
        int k = r.pick(int(t.size())), b = begin(t, k);
        int mode = r.pick(12);
        Tree sub;
        if (mode <= 2) {
            int q = r.pick(int(u.size()));
            sub.assign(u.begin() + begin(u, q), u.begin() + q + 1);
        } else if (mode == 3) {
            fill(sub, r.pick(4));
        } else if (mode <= 5) {
            if (r.pick(2))
                sub.push_back(leaf());
            sub.insert(sub.end(), t.begin() + b, t.begin() + k + 1);
            if (int(sub.size()) == k + 1 - b)
                sub.push_back(leaf());
            sub.push_back(512 + r.pick(nops));
        } else if (mode == 6 && t[k] >= 512) {
            int left = begin(t, k - 1);
            if (r.pick(2))
                sub.assign(t.begin() + b, t.begin() + left);
            else
                sub.assign(t.begin() + left, t.begin() + k);
        } else {
            int v = t[k];
            if (v >= 512)
                t[k] = 512 + r.pick(nops);
            else if (mode >= 9 && v >= 256)
                t[k] = std::clamp(v + r.pick(41) - 20, 256, 511);
            else if (mode >= 9)
                t[k] = std::clamp(v + r.pick(13) - 6, 0, fields - 1);
            else
                t[k] = leaf();
            return t;
        }
        t.erase(t.begin() + b, t.begin() + k + 1);
        t.insert(t.begin() + b, sub.begin(), sub.end());
        return (int(t.size()) <= 2 * nodes + 1 && t.size() > 1) ? t : draw();
    }
};
static void combine(int op, Byte *__restrict z, const Byte *x, const Byte *y, int n) {
#define APPLY(expr)                                                                                \
    for (int i = 0; i < n; i++) {                                                                  \
        int a = x[i], b = y[i];                                                                    \
        z[i] = Byte(expr);                                                                         \
    }                                                                                              \
    break
    switch (op - 512) {
    case 0:
        APPLY((a + b) >> 1);
    case 1:
        APPLY(std::abs(a - b));
    case 2:
        APPLY(std::min(a, b));
    case 3:
        APPLY(std::max(a, b));
    case 4:
        APPLY(std::max(a - b, 0));
    case 5:
        APPLY((a * b) >> 8);
    case 6:
        APPLY((256 + a - b) >> 1);
    case 7:
        APPLY(std::min(255, a + b));
    case 8:
        APPLY((255 * a) / (1 + a + b));
    default:
        std::abort();
    }
#undef APPLY
}
struct Panel {
    int n, nf, span;
    std::vector<Byte> x, buf;
    Panel(int m, int k, int frames) : n(m * frames), nf(k), span(frames), x(n * k), buf(48 * n) {}
    void sample(const std::vector<Byte> &rows, int pairs, Random &r) {
        for (int i = 0; i < n; i += span) {
            int idx = (i < n / 2 ? 0 : pairs) + r.pick(pairs);
            for (int j = 0; j < span; j++)
                for (int k = 0; k < nf; k++)
                    x[k * n + i + j] = rows[(idx * span + j) * nf + k];
        }
    }
    double score(const Tree &t, double parsimony, double noise) {
        const Byte *stack[48];
        int p = 0, u = 0;
        for (int token : t) {
            if (token < 256)
                stack[p++] = &x[token * n];
            else if (token < 512) {
                Byte *b = buf.data() + n * (u++);
                std::memset(b, token - 256, n);
                stack[p++] = b;
            } else {
                Byte *b = buf.data() + n * (u++);
                p--;
                combine(token, b, stack[p - 1], stack[p], n);
                stack[p - 1] = b;
            }
        }
        assert(p == 1);
        const Byte *a = stack[0];
        int m = n / (2 * span), sa = 0, sb = 0, qa = 0, qb = 0, wins = 0;
        for (int i = 0; i < m; i++) {
            int s = a[i * span], b = a[(i + m) * span];
            if (span == 50) {
                const Byte *lo = a + i * 50, *hi = a + (i + m) * 50;
                s = *std::max_element(lo, lo + 50);
                b = *std::max_element(hi, hi + 50);
            }
            sa += s;
            sb += b;
            qa += s * s;
            qb += b * b;
            wins += (s > b) - (s < b);
        }
        double ma = double(sa) / m, mb = double(sb) / m;
        double d = ma - mb, va = double(qa) / m - ma * ma, vb = double(qb) / m - mb * mb;
        // Paired ranking plus a standardized margin with extra weight for variable negatives.
        return .74 * d / std::sqrt(va + noise * vb + d * d + 1.5) + .26 * double(wins) / m -
               parsimony * (t.size() - 1) * .5;
    }
};
struct Trial {
    double score;
    Tree t;
};
void keep(std::vector<Trial> &v, Trial a, int max) {
    if (int(v.size()) >= max && v.back().score >= a.score)
        return;
    auto p = std::lower_bound(v.begin(), v.end(), a.score,
                              [](const Trial &p, double s) { return p.score > s; });
    if (p != v.end() && p->score == a.score)
        return;
    v.insert(p, std::move(a));
    if (int(v.size()) > max)
        v.pop_back();
}
void logtree(std::ofstream &f, int gen, const Trial &a, const Trial &b) {
    f << gen << ' ' << a.score << ' ' << b.score;
    for (int t : a.t)
        f << ' ' << t;
    f << '\n';
}
int main(int argc, char **argv) {
    if (argc != 9 && argc != 10)
        return 1;
    int span = argc == 10 ? 50 : 1;
    std::ifstream stream(argv[1], std::ios::binary);
    int h[2];
    if (!stream.read(reinterpret_cast<char *>(h), sizeof(h)))
        return 2;
    int pairs = h[0], nf = h[1];
    if (nf < 1 || nf > 256 || pairs <= 0 || pairs > 1000000)
        return 3;
    std::vector<Byte> data(size_t(2) * pairs * nf * span);
    if (!stream.read(reinterpret_cast<char *>(data.data()), data.size()))
        return 4;
    unsigned seed = std::stoul(argv[3]);
    int fields = std::atoi(argv[4]), limit = std::atoi(argv[5]), nops = std::atoi(argv[6]),
        gens = std::atoi(argv[7]);
    if (fields < 1 || fields > nf || limit > 20 || limit < 1 || nops < 1 || nops > 9)
        return 5;
    double noise = std::atof(argv[8]), penalty = 0.007 / limit;
    Grammar g{{seed}, fields, limit, nops};
    Random panels{seed ^ 0x71d94f7a};
    Panel mini(span == 1 ? 512 : 96, nf, span), audit(span == 1 ? 8192 : 1024, nf, span);
    audit.sample(data, pairs, panels);
    std::vector<Trial> live, hall;
    std::ofstream trace(argv[2]);
    trace.precision(12);
    for (int gen = 0; gen <= gens; gen++) {
        if (gen % 20 == 0) {
            mini.sample(data, pairs, panels);
            std::vector<Trial> group;
            for (const auto &v : live)
                keep(group, {mini.score(v.t, penalty, noise), v.t}, 24);
            if (!hall.empty())
                keep(group, {mini.score(hall.front().t, penalty, noise), hall.front().t}, 24);
            live.swap(group);
        }
        const auto parents = live;
        auto choose = [&]() -> const Tree & {
            int k = int(parents.size());
            return parents[std::min(g.r.pick(k), g.r.pick(k))].t;
        };
        for (int j = 0; j < (gen == 0 ? 10000 : 128); j++) {
            Tree t;
            if (!gen || j < 8)
                t = g.draw();
            else {
                const auto &p = choose();
                const auto &other = choose();
                t = g.breed(p, other);
            }
            double s = mini.score(t, penalty, noise);
            if (live.size() < 24 || s > live.back().score)
                keep(live, {s, std::move(t)}, 24);
        }
        if (gen % 20 == 0 || gen == gens) {
            Trial top{-99, {}};
            for (int i = 0; i < std::min(6, int(live.size())); i++) {
                Trial a{audit.score(live[i].t, penalty, noise), live[i].t};
                if (a.score > top.score)
                    top = a;
                keep(hall, a, 24);
            }
            logtree(trace, gen, top, hall.front());
            if (gen % 500 == 0)
                trace.flush();
        }
    }
    for (const auto &row : hall)
        logtree(trace, -1, row, hall.front());
    return 0;
}
