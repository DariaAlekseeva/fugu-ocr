#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {

struct Line {
    double a, b, h, x0, x1, sc;
};

struct Box {
    double x0, y0, x1, y1, h, cy;
};

inline double median_vec(std::vector<double> v) {
    if (v.empty()) return 0.0;
    size_t m = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + m, v.end());
    double hi = v[m];
    if (v.size() % 2 == 1) return hi;
    double lo = *std::max_element(v.begin(), v.begin() + m);
    return 0.5 * (lo + hi);
}

struct Gap {
    double width;
    double mid;
};

inline std::vector<Gap> find_gaps(const std::vector<Box>& B, const std::vector<int>& ids, bool vertical_axis) {
    std::vector<std::pair<double, double>> iv;
    iv.reserve(ids.size());
    for (int i : ids) {
        if (vertical_axis) iv.push_back({B[i].y0, B[i].y1});
        else iv.push_back({B[i].x0, B[i].x1});
    }
    std::sort(iv.begin(), iv.end());
    std::vector<Gap> g;
    double end = iv[0].second;
    for (size_t k = 1; k < iv.size(); ++k) {
        if (iv[k].first > end) g.push_back({iv[k].first - end, 0.5 * (end + iv[k].first)});
        if (iv[k].second > end) end = iv[k].second;
    }
    return g;
}

inline bool eval_gate(
    const std::vector<Box>& B, double W, double H,
    const std::vector<int>& l, const std::vector<int>& r,
    double gap_w, const std::vector<Gap>& gy, double hmed,
    const float* W1, const float* b1, const float* W2, const float* b2, float thr
) {
    double hm = std::max(hmed, 1.0);
    double Wm = std::max(W, 1.0);
    std::vector<double> wl, wr, cyl, cyr, x0l, x0r;
    wl.reserve(l.size()); cyl.reserve(l.size()); x0l.reserve(l.size());
    wr.reserve(r.size()); cyr.reserve(r.size()); x0r.reserve(r.size());
    double y0l = 1e18, y1l = -1e18, y0r = 1e18, y1r = -1e18;
    for (int i : l) {
        wl.push_back(std::max(B[i].x1 - B[i].x0, 1.0));
        cyl.push_back(B[i].cy);
        x0l.push_back(B[i].x0);
        if (B[i].y0 < y0l) y0l = B[i].y0;
        if (B[i].y1 > y1l) y1l = B[i].y1;
    }
    for (int i : r) {
        wr.push_back(std::max(B[i].x1 - B[i].x0, 1.0));
        cyr.push_back(B[i].cy);
        x0r.push_back(B[i].x0);
        if (B[i].y0 < y0r) y0r = B[i].y0;
        if (B[i].y1 > y1r) y1r = B[i].y1;
    }
    std::sort(cyl.begin(), cyl.end());
    std::sort(cyr.begin(), cyr.end());

    auto align_frac = [&](const std::vector<double>& a, const std::vector<double>& b) {
        int hit = 0;
        size_t j = 0;
        for (double y : a) {
            while (j + 1 < b.size() && std::abs(b[j + 1] - y) <= std::abs(b[j] - y)) ++j;
            if (!b.empty() && std::abs(b[j] - y) < 0.45 * hm) ++hit;
        }
        return a.empty() ? 0.0 : double(hit) / double(a.size());
    };
    double al_l = align_frac(cyl, cyr);
    double al_r = align_frac(cyr, cyl);
    double y_ov = std::max(0.0, std::min(y1l, y1r) - std::max(y0l, y0r)) / std::max(std::min(y1l - y0l, y1r - y0r), 1.0);
    double mwl = median_vec(wl), mwr = median_vec(wr);
    double max_gy = 0.0;
    for (const auto& g : gy) if (g.width > max_gy) max_gy = g.width;
    max_gy /= hm;

    auto std_vec = [](const std::vector<double>& v) {
        if (v.size() < 2) return 0.0;
        double m = 0.0; for (double x : v) m += x; m /= v.size();
        double s = 0.0; for (double x : v) { double d = x - m; s += d * d; }
        return std::sqrt(s / v.size());
    };
    auto med_diff = [&](const std::vector<double>& sorted_y) {
        if (sorted_y.size() < 2) return 1.5;
        std::vector<double> df; df.reserve(sorted_y.size() - 1);
        for (size_t k = 1; k < sorted_y.size(); ++k) df.push_back((sorted_y[k] - sorted_y[k - 1]) / hm);
        return median_vec(df);
    };

    float f[16] = {
        float(std::min(gap_w / hm, 20.0) / 20.0),
        float(std::log1p(double(std::min(l.size(), r.size()))) / 4.0),
        float(std::log1p(double(std::max(l.size(), r.size()))) / 4.0),
        float(double(std::min(l.size(), r.size())) / std::max(double(l.size() + r.size()), 1.0)),
        float(std::min(mwl / hm, 30.0) / 30.0),
        float(std::min(mwr / hm, 30.0) / 30.0),
        float(std::min(mwl, mwr) / Wm),
        float(std::max(mwl, mwr) / Wm),
        float(al_l),
        float(al_r),
        float(y_ov),
        float(std::min(max_gy, 10.0) / 10.0),
        float(gy.empty() ? 0.0 : 1.0),
        float(std::min(std_vec(x0l) / hm, 10.0) / 10.0),
        float(std::min(std_vec(x0r) / hm, 10.0) / 10.0),
        float(std::min(0.5 * (med_diff(cyl) + med_diff(cyr)), 5.0) / 5.0),
    };

    float lg = b2[0];
    for (int j = 0; j < 32; ++j) {
        float s = b1[j];
        for (int k = 0; k < 16; ++k) s += f[k] * W1[k * 32 + j];
        float act = s / (1.0f + std::exp(-std::max(-20.0f, std::min(20.0f, s))));
        lg += act * W2[j];
    }
    return lg > thr;
}

}

extern "C" {

int split_aligned_gutters_cpp(
    const double* in_lines, int N,
    const uint8_t* img, int H, int W,
    double min_gap_h, int min_lines,
    double* out_lines, int max_out
) {
    if (N <= 0) return 0;
    std::vector<Line> ls(N);
    std::vector<double> hs(N);
    for (int i = 0; i < N; ++i) {
        ls[i] = {in_lines[6*i+0], in_lines[6*i+1], in_lines[6*i+2], in_lines[6*i+3], in_lines[6*i+4], in_lines[6*i+5]};
        hs[i] = ls[i].h;
    }
    double hmed = std::max(median_vec(hs), 4.0);
    int bin_w = std::max(2, int(std::round(0.25 * hmed)));
    int n_bins = (W + bin_w - 1) / bin_w;

    struct Run { int x0, x1; };
    std::vector<std::vector<Run>> line_runs(N);
    std::vector<int> bin_votes(n_bins, 0);

    for (int i = 0; i < N; ++i) {
        double h = ls[i].h;
        if (ls[i].x1 - ls[i].x0 < 5.0 * h) continue;
        int xa = std::max(0, int(ls[i].x0));
        int xb = std::min(W, int(std::ceil(ls[i].x1)));
        if (xb - xa < 16) continue;

        int hist[256] = {0};
        int tot_px = 0;
        int step_x = 2, step_y = 2;
        for (int x = xa; x < xb; x += step_x) {
            double yc = ls[i].a + ls[i].b * x;
            int y0 = std::max(0, int(yc - 0.45 * h));
            int y1 = std::min(H, int(yc + 0.45 * h) + 1);
            for (int y = y0; y < y1; y += step_y) {
                ++hist[img[y * W + x]];
                ++tot_px;
            }
        }
        if (tot_px < 16) continue;
        auto pct = [&](double q) {
            int tgt = int(tot_px * q);
            int acc = 0;
            for (int v = 0; v < 256; ++v) { acc += hist[v]; if (acc >= tgt) return v; }
            return 255;
        };
        int dark = pct(0.02), paper = pct(0.90);
        if (paper - dark < 24) continue;
        int thr = (paper + dark) / 2;

        int ncols = (xb - xa + 1) / 2;
        std::vector<uint8_t> has_ink(ncols, 0);
        for (int c = 0; c < ncols; ++c) {
            int x = xa + 2 * c;
            double yc = ls[i].a + ls[i].b * x;
            int y0 = std::max(0, int(yc - 0.45 * h));
            int y1 = std::min(H, int(yc + 0.45 * h) + 1);
            for (int y = y0; y < y1; y += 2) {
                if (img[y * W + x] < thr) { has_ink[c] = 1; break; }
            }
        }
        int first_ink = -1, last_ink = -1;
        for (int c = 0; c < ncols; ++c) if (has_ink[c]) { if (first_ink < 0) first_ink = c; last_ink = c; }
        if (first_ink < 0 || (last_ink - first_ink) * 2 < 4.0 * h) continue;

        int min_gap_cols = std::max(2, int(std::ceil(min_gap_h * h / 2.0)));
        int margin_cols = std::max(2, int(std::ceil(1.5 * h / 2.0)));
        int c = first_ink;
        while (c <= last_ink) {
            if (has_ink[c]) { ++c; continue; }
            int c0 = c;
            while (c <= last_ink && !has_ink[c]) ++c;
            int len = c - c0;
            if (len >= min_gap_cols && (c0 - first_ink) >= margin_cols && (last_ink - c + 1) >= margin_cols) {
                int rx0 = xa + 2 * c0, rx1 = xa + 2 * c;
                line_runs[i].push_back({rx0, rx1});
                int b0 = std::max(0, rx0 / bin_w);
                int b1 = std::min(n_bins - 1, rx1 / bin_w);
                for (int b = b0; b <= b1; ++b) ++bin_votes[b];
            }
        }
    }

    std::vector<int> river_xs;
    for (int b = 0; b < n_bins; ) {
        if (bin_votes[b] < min_lines) { ++b; continue; }
        int b0 = b, best_b = b;
        while (b < n_bins && bin_votes[b] >= min_lines) {
            if (bin_votes[b] > bin_votes[best_b]) best_b = b;
            ++b;
        }
        river_xs.push_back(best_b * bin_w + bin_w / 2);
    }

    int out_n = 0;
    auto push_line = [&](const Line& L) {
        if (out_n < max_out) {
            out_lines[6*out_n+0] = L.a; out_lines[6*out_n+1] = L.b; out_lines[6*out_n+2] = L.h;
            out_lines[6*out_n+3] = L.x0; out_lines[6*out_n+4] = L.x1; out_lines[6*out_n+5] = L.sc;
            ++out_n;
        }
    };

    for (int i = 0; i < N; ++i) {
        if (line_runs[i].empty() || river_xs.empty()) { push_line(ls[i]); continue; }
        std::vector<std::pair<double, double>> cuts;
        for (const auto& run : line_runs[i]) {
            for (int rx : river_xs) {
                if (run.x0 <= rx && rx <= run.x1) {
                    cuts.push_back({double(run.x0), double(run.x1)});
                    break;
                }
            }
        }
        if (cuts.empty()) { push_line(ls[i]); continue; }
        double cur_x0 = ls[i].x0;
        for (const auto& ct : cuts) {
            if (ct.first - cur_x0 >= 0.5 * ls[i].h) {
                Line sub = ls[i]; sub.x0 = cur_x0; sub.x1 = ct.first;
                push_line(sub);
            }
            cur_x0 = ct.second;
        }
        if (ls[i].x1 - cur_x0 >= 0.5 * ls[i].h) {
            Line sub = ls[i]; sub.x0 = cur_x0; sub.x1 = ls[i].x1;
            push_line(sub);
        }
    }
    return out_n;
}

void reading_order_n3_cpp(
    const double* boxes, int N, double W, double H,
    int use_gate, const float* W1, const float* b1, const float* W2, const float* b2, float thr,
    int* out_order
) {
    if (N <= 0) return;
    std::vector<Box> B(N);
    for (int i = 0; i < N; ++i) {
        double x0 = boxes[4*i+0], y0 = boxes[4*i+1], x1 = boxes[4*i+2], y1 = boxes[4*i+3];
        B[i] = {x0, y0, x1, y1, std::max(y1 - y0, 1.0), 0.5 * (y0 + y1)};
    }
    std::vector<int> result;
    result.reserve(N);

    auto cut = [&](auto&& self, const std::vector<int>& ids) -> void {
        if (ids.size() <= 1) {
            for (int i : ids) result.push_back(i);
            return;
        }
        std::vector<double> hs; hs.reserve(ids.size());
        for (int i : ids) hs.push_back(B[i].h);
        double hmed = median_vec(hs);
        auto gy = find_gaps(B, ids, true);
        auto gx = find_gaps(B, ids, false);

        if (!gx.empty()) {
            const Gap* best_gx = &gx[0];
            for (const auto& g : gx) if (g.width > best_gx->width) best_gx = &g;
            if (best_gx->width > hmed) {
                std::vector<int> l, r;
                l.reserve(ids.size()); r.reserve(ids.size());
                for (int i : ids) {
                    if (B[i].x1 <= best_gx->mid) l.push_back(i);
                    else if (B[i].x0 >= best_gx->mid) r.push_back(i);
                }
                if (!l.empty() && !r.empty() && l.size() + r.size() == ids.size()) {
                    bool do_split = !use_gate || eval_gate(B, W, H, l, r, best_gx->width, gy, hmed, W1, b1, W2, b2, thr);
                    if (do_split) {
                        self(self, l);
                        self(self, r);
                        return;
                    }
                }
            }
        }
        if (!gy.empty()) {
            const Gap* best_gy = &gy[0];
            for (const auto& g : gy) if (g.width > best_gy->width) best_gy = &g;
            std::vector<int> t, b_;
            t.reserve(ids.size()); b_.reserve(ids.size());
            for (int i : ids) {
                if (B[i].y1 <= best_gy->mid) t.push_back(i);
                else if (B[i].y0 >= best_gy->mid) b_.push_back(i);
            }
            if (!t.empty() && !b_.empty() && t.size() + b_.size() == ids.size()) {
                self(self, t);
                self(self, b_);
                return;
            }
        }
        std::vector<int> leaf = ids;
        std::sort(leaf.begin(), leaf.end(), [&](int i, int j) {
            if (B[i].y0 != B[j].y0) return B[i].y0 < B[j].y0;
            return B[i].x0 < B[j].x0;
        });
        for (int i : leaf) result.push_back(i);
    };

    std::vector<int> all(N);
    for (int i = 0; i < N; ++i) all[i] = i;
    cut(cut, all);
    for (int i = 0; i < N; ++i) out_order[i] = result[i];
}

}
