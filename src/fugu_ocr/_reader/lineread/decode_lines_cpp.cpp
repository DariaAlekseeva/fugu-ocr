#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

inline double exact_median(std::vector<double>& v) {
    size_t n = v.size();
    size_t mid = n / 2;
    std::nth_element(v.begin(), v.begin() + mid, v.end());
    double hi = v[mid];
    if (n & 1) return hi;
    double lo = *std::max_element(v.begin(), v.begin() + mid);
    return 0.5 * (lo + hi);
}

inline double pct_from_hist(const int32_t hist[256], int32_t n, double q) {
    int32_t cum[256];
    int32_t s = 0;
    for (int i = 0; i < 256; ++i) {
        s += hist[i];
        cum[i] = s;
    }
    double vi = (n - 1) * (q / 100.0);
    int32_t lo = std::min<int32_t>(static_cast<int32_t>(std::floor(vi)), n - 1);
    int32_t hi = std::min<int32_t>(lo + 1, n - 1);
    double t = vi - lo;

    int a = 0;
    while (a < 255 && cum[a] <= lo) ++a;
    int b = a;
    while (b < 255 && cum[b] <= hi) ++b;
    double d = static_cast<double>(b - a);
    return (t >= 0.5) ? (b - d * (1.0 - t)) : (a + d * t);
}

struct Comp {
    double a, b, hh, x0, x1, sc;
    int n;
};

}

extern "C" {

int decode_lines_cpp(
    const float* P,
    const float* Rg,
    int h4,
    int w4,
    const uint8_t* img,
    int H,
    int W,
    float thr,
    double gap,
    int do_merge,
    int ink_mode,
    double* out_buf,
    int max_out
) {
    const int hw4 = h4 * w4;
    if (hw4 <= 0) return 0;

    std::vector<uint8_t> vis(hw4, 0);
    std::vector<int> q;
    q.reserve(1024);
    std::vector<int> ys, xs;
    ys.reserve(512);
    xs.reserve(512);

    std::vector<double> heights, ycs, pxs, res, x0s, x1s;
    std::vector<Comp> comps;
    comps.reserve(128);

    const float* Rg0 = Rg;
    const float* Rg1 = Rg + hw4;
    const float* Rg2 = Rg + 2 * hw4;
    const float* Rg3 = Rg + 3 * hw4;

    for (int i0 = 0; i0 < h4; ++i0) {
        const int row_off = i0 * w4;
        for (int j0 = 0; j0 < w4; ++j0) {
            const int idx0 = row_off + j0;
            if (vis[idx0] || !(P[idx0] > thr)) continue;
            vis[idx0] = 1;
            q.clear();
            ys.clear();
            xs.clear();
            q.push_back(idx0);
            size_t head = 0;
            int xmin = j0, xmax = j0;
            double p_sum = 0.0;
            while (head < q.size()) {
                int cur = q[head++];
                int cy = cur / w4;
                int cx = cur - cy * w4;
                ys.push_back(cy);
                xs.push_back(cx);
                if (cx < xmin) xmin = cx;
                if (cx > xmax) xmax = cx;
                p_sum += static_cast<double>(P[cur]);

                if (cy > 0) {
                    int nb = cur - w4;
                    if (!vis[nb] && P[nb] > thr) { vis[nb] = 1; q.push_back(nb); }
                }
                if (cy + 1 < h4) {
                    int nb = cur + w4;
                    if (!vis[nb] && P[nb] > thr) { vis[nb] = 1; q.push_back(nb); }
                }
                if (cx > 0) {
                    int nb = cur - 1;
                    if (!vis[nb] && P[nb] > thr) { vis[nb] = 1; q.push_back(nb); }
                }
                if (cx + 1 < w4) {
                    int nb = cur + 1;
                    if (!vis[nb] && P[nb] > thr) { vis[nb] = 1; q.push_back(nb); }
                }
            }

            const int cnt = static_cast<int>(ys.size());
            if (cnt < 2) continue;

            heights.resize(cnt);
            ycs.resize(cnt);
            pxs.resize(cnt);
            double px_min = 1e18, px_max = -1e18;
            double sx = 0.0, sy = 0.0;
            for (int t = 0; t < cnt; ++t) {
                int cy = ys[t], cx = xs[t];
                int cidx = cy * w4 + cx;
                double px = 4.0 * cx + 2.0;
                double py = 4.0 * cy + 2.0;
                double top = py - 16.0 * std::exp(static_cast<double>(Rg0[cidx]));
                double bot = py + 16.0 * std::exp(static_cast<double>(Rg1[cidx]));
                pxs[t] = px;
                ycs[t] = 0.5 * (top + bot);
                heights[t] = bot - top;
                if (px < px_min) px_min = px;
                if (px > px_max) px_max = px;
                sx += px;
                sy += ycs[t];
            }

            double hh = exact_median(heights);
            if (hh < 3.0) continue;

            double b = 0.0;
            if ((px_max - px_min) > 2.0 * hh && cnt >= 3) {
                double mx = sx / cnt;
                double my = sy / cnt;
                double num = 0.0, den = 0.0;
                for (int t = 0; t < cnt; ++t) {
                    double dx = pxs[t] - mx;
                    num += dx * (ycs[t] - my);
                    den += dx * dx;
                }
                if (den > 1e-12) {
                    b = std::max(-0.12, std::min(0.12, num / den));
                }
            }

            res.resize(cnt);
            for (int t = 0; t < cnt; ++t) res[t] = ycs[t] - b * pxs[t];
            double a = exact_median(res);

            x0s.clear();
            x1s.clear();
            for (int t = 0; t < cnt; ++t) {
                int cx = xs[t];
                int cidx = ys[t] * w4 + cx;
                if (cx <= xmin + 1) {
                    x0s.push_back(pxs[t] - 16.0 * std::exp(static_cast<double>(Rg2[cidx])) + 4.0);
                }
                if (cx >= xmax - 1) {
                    x1s.push_back(pxs[t] + 16.0 * std::exp(static_cast<double>(Rg3[cidx])) - 4.0);
                }
            }
            double x0 = std::min(exact_median(x0s), px_min);
            double x1 = std::max(exact_median(x1s), px_max);
            comps.push_back({a, b, hh, x0, x1, p_sum / cnt, cnt});
        }
    }

    if (do_merge && comps.size() > 1) {
        std::sort(comps.begin(), comps.end(), [](const Comp& p, const Comp& q) { return p.x0 < q.x0; });
        int nc = static_cast<int>(comps.size());
        std::vector<int> par(nc);
        for (int i = 0; i < nc; ++i) par[i] = i;
        auto root = [&](int i) {
            while (par[i] != i) { par[i] = par[par[i]]; i = par[i]; }
            return i;
        };
        for (int i = 0; i < nc; ++i) {
            const Comp& p = comps[i];
            for (int j = i + 1; j < nc; ++j) {
                const Comp& q = comps[j];
                if (q.x0 > p.x1 + p.hh) break;
                double h = std::min(p.hh, q.hh);
                if (std::max(p.hh, q.hh) > 1.6 * h || q.x0 > p.x1 + h) continue;
                double xm = 0.5 * (std::max(p.x0, q.x0) + std::min(p.x1, q.x1));
                if (std::abs((p.a + p.b * xm) - (q.a + q.b * xm)) <= 0.5 * h) {
                    par[root(j)] = root(i);
                }
            }
        }
        std::vector<std::vector<int>> groups(nc);
        for (int i = 0; i < nc; ++i) groups[root(i)].push_back(i);
        std::vector<Comp> merged;
        merged.reserve(nc);
        for (int i = 0; i < nc; ++i) {
            const auto& g = groups[i];
            if (g.empty()) continue;
            if (g.size() == 1) {
                merged.push_back(comps[g[0]]);
                continue;
            }
            int best_idx = g[0];
            double best_len = comps[g[0]].x1 - comps[g[0]].x0;
            double wsum = 0.0, hsum = 0.0, scsum = 0.0;
            double gx0 = 1e18, gx1 = -1e18;
            int ntot = 0;
            for (int k : g) {
                const Comp& c = comps[k];
                double len = c.x1 - c.x0;
                if (len > best_len) { best_len = len; best_idx = k; }
                double w = len + 1e-3;
                wsum += w;
                hsum += w * c.hh;
                if (c.x0 < gx0) gx0 = c.x0;
                if (c.x1 > gx1) gx1 = c.x1;
                scsum += c.sc * c.n;
                ntot += c.n;
            }
            merged.push_back({comps[best_idx].a, comps[best_idx].b, hsum / wsum, gx0, gx1, scsum / ntot, ntot});
        }
        comps.swap(merged);
    }

    int out_n = 0;
    auto emit = [&](double a, double b, double hh, double p0, double p1, double sc) {
        if (out_n < max_out) {
            double* dst = out_buf + out_n * 6;
            dst[0] = a; dst[1] = b; dst[2] = hh; dst[3] = p0; dst[4] = p1; dst[5] = sc;
        }
        ++out_n;
    };

    std::vector<uint8_t> cmin;
    std::vector<int> on_cols;
    for (const Comp& c : comps) {
        bool did_cut = false;
        if (img != nullptr && (c.x1 - c.x0) > gap * c.hh) {
            int xa = std::max(0, static_cast<int>(c.x0));
            int xb = std::min(W, static_cast<int>(std::ceil(c.x1)));
            int wc = xb - xa;
            if (wc > 2) {
                cmin.assign(wc, 255);
                int32_t hist[256];
                if (ink_mode < 0) std::memset(hist, 0, sizeof(hist));
                const int rows = static_cast<int>(c.hh) + 2;
                int32_t nv = 0;
                if (c.b == 0.0) {

                    int y0 = static_cast<int>(c.a - 0.5 * c.hh);
                    if (y0 < 0) y0 = 0; else if (y0 > H - 1) y0 = H - 1;
                    int y1 = static_cast<int>(c.a + 0.5 * c.hh) + 1;
                    if (y1 < 1) y1 = 1; else if (y1 > H) y1 = H;
                    uint8_t* cm = cmin.data();
                    for (int r = 0; r < rows; ++r) {
                        int yy = y0 + r;
                        if (yy >= H) yy = H - 1;
                        if (yy < y1) {
                            const uint8_t* row = img + static_cast<size_t>(yy) * W + xa;
                            if (ink_mode < 0) {
                                for (int dx = 0; dx < wc; ++dx) {
                                    uint8_t pxv = row[dx];
                                    if (pxv < cm[dx]) cm[dx] = pxv;
                                    hist[pxv]++;
                                }
                                nv += wc;
                            } else {
                                for (int dx = 0; dx < wc; ++dx) {
                                    uint8_t pxv = row[dx];
                                    if (pxv < cm[dx]) cm[dx] = pxv;
                                }
                            }
                        }
                    }
                } else {

                    std::vector<int> y0v(wc), y1v(wc);
                    for (int dx = 0; dx < wc; ++dx) {
                        double yc = c.a + c.b * (xa + dx);
                        int y0 = static_cast<int>(yc - 0.5 * c.hh);
                        if (y0 < 0) y0 = 0; else if (y0 > H - 1) y0 = H - 1;
                        int y1 = static_cast<int>(yc + 0.5 * c.hh) + 1;
                        if (y1 < 1) y1 = 1; else if (y1 > H) y1 = H;
                        y0v[dx] = y0;
                        y1v[dx] = y1;
                    }
                    uint8_t* cm = cmin.data();
                    for (int r = 0; r < rows; ++r) {
                        for (int dx = 0; dx < wc; ++dx) {
                            int yy = y0v[dx] + r;
                            if (yy >= H) yy = H - 1;
                            if (yy < y1v[dx]) {
                                uint8_t pxv = img[static_cast<size_t>(yy) * W + (xa + dx)];
                                if (pxv < cm[dx]) cm[dx] = pxv;
                                if (ink_mode < 0) {
                                    hist[pxv]++;
                                    nv++;
                                }
                            }
                        }
                    }
                }
                double thr_val = static_cast<double>(ink_mode);
                if (ink_mode < 0) {
                    if (nv > 0) {
                        double paper = pct_from_hist(hist, nv, 90.0);
                        double dark = pct_from_hist(hist, nv, 2.0);
                        thr_val = (paper - dark >= 24.0) ? (0.5 * (paper + dark)) : -1.0;
                    } else {
                        thr_val = -1.0;
                    }
                }
                on_cols.clear();
                for (int dx = 0; dx < wc; ++dx) {
                    if (static_cast<double>(cmin[dx]) < thr_val) on_cols.push_back(dx);
                }
                if (!on_cols.empty()) {
                    double min_gap = gap * c.hh;
                    int start = on_cols[0];
                    bool has_cut = false;
                    for (size_t k = 0; k + 1 < on_cols.size(); ++k) {
                        if (static_cast<double>(on_cols[k + 1] - on_cols[k]) > min_gap) {
                            emit(c.a, c.b, c.hh, static_cast<double>(xa + start), static_cast<double>(xa + on_cols[k] + 1), c.sc);
                            start = on_cols[k + 1];
                            has_cut = true;
                        }
                    }
                    if (has_cut) {
                        emit(c.a, c.b, c.hh, static_cast<double>(xa + start), static_cast<double>(xa + on_cols.back() + 1), c.sc);
                        did_cut = true;
                    }
                }
            }
        }
        if (!did_cut) {
            emit(c.a, c.b, c.hh, c.x0, c.x1, c.sc);
        }
    }
    return out_n;
}

int split_column_rivers_cpp(
    const double* in_lines,
    int N,
    const uint8_t* img,
    int H,
    int W,
    double min_gap_h,
    int min_rows,
    double min_col_w_h,
    double min_piece_h,
    double max_band_gap_h,
    double min_both_frac,
    double* out_buf,
    int max_out
) {
    if (N <= 0) return 0;
    auto copy_all = [&]() {
        int m = std::min(N, max_out);
        if (m > 0) std::memcpy(out_buf, in_lines, static_cast<size_t>(m) * 6 * sizeof(double));
        return N;
    };
    if (N < min_rows || img == nullptr || H < 16 || W < 16) return copy_all();

    struct Line6 { double a, b, h, x0, x1, sc; };
    std::vector<Line6> ls(N);
    std::vector<double> hs(N), ycs(N), y0s(N), y1s(N);
    for (int i = 0; i < N; ++i) {
        const double* p = in_lines + i * 6;
        ls[i] = {p[0], p[1], p[2], p[3], p[4], p[5]};
        hs[i] = p[2];
        double yc = p[0] + p[1] * 0.5 * (p[3] + p[4]);
        ycs[i] = yc;
        y0s[i] = yc - 0.5 * p[2];
        y1s[i] = yc + 0.5 * p[2];
    }
    double hmed = std::max(exact_median(hs), 4.0);

    std::vector<int> order_y(N);
    for (int i = 0; i < N; ++i) order_y[i] = i;
    std::stable_sort(order_y.begin(), order_y.end(), [&](int i, int j) { return ycs[i] < ycs[j]; });

    std::vector<std::vector<int>> bands;
    bands.push_back({order_y[0]});
    double band_y1 = y1s[order_y[0]];
    for (int k = 1; k < N; ++k) {
        int idx = order_y[k];
        if (y0s[idx] > band_y1 + max_band_gap_h * hmed) {
            bands.push_back({idx});
            band_y1 = y1s[idx];
        } else {
            bands.back().push_back(idx);
            if (y1s[idx] > band_y1) band_y1 = y1s[idx];
        }
    }

    struct Run { double rx0, rx1; };
    struct ScanInfo {
        bool scanned = false;
        bool is_periodic = false;
        double fx = 0.0, lx = 0.0, thr = -1.0;
        std::vector<Run> runs;
        std::vector<double> ink_xs;
    };
    std::vector<ScanInfo> scan_info(N);
    std::vector<std::vector<Line6>> replacements(N);
    bool any_replaced = false;

    auto scan_line_gaps = [&](int idx) -> ScanInfo& {
        ScanInfo& info = scan_info[idx];
        info.scanned = true;
        const Line6& ln = ls[idx];
        info.fx = ln.x0; info.lx = ln.x1;
        int xa = std::max(0, static_cast<int>(ln.x0));
        int xb = std::min(W, static_cast<int>(std::ceil(ln.x1)));
        if (xb - xa < std::max(16, static_cast<int>(5.0 * ln.h))) return info;
        int n_xs = (xb - xa + 1) / 2;
        if (n_xs < 8) return info;

        std::vector<double> yc_cols(n_xs);
        double min_yc = 1e18, max_yc = -1e18;
        for (int c = 0; c < n_xs; ++c) {
            double yc = ln.a + ln.b * (xa + 2 * c);
            yc_cols[c] = yc;
            if (yc < min_yc) min_yc = yc;
            if (yc > max_yc) max_yc = yc;
        }
        int y_lo = std::max(0, static_cast<int>(std::floor(min_yc - 0.45 * ln.h)));
        int y_hi = std::min(H, static_cast<int>(std::ceil(max_yc + 0.45 * ln.h)) + 1);
        if (y_hi - y_lo < 2) return info;

        int32_t hist[256] = {0};
        int32_t nv = 0;
        std::vector<uint8_t> col_min(n_xs, 255);
        std::vector<uint8_t> has_in(n_xs, 0);
        const double half_h = 0.45 * ln.h;

        for (int y = y_lo; y < y_hi; y += 2) {
            const uint8_t* row = img + static_cast<size_t>(y) * W;
            for (int c = 0; c < n_xs; ++c) {
                if (std::abs(static_cast<double>(y) - yc_cols[c]) <= half_h) {
                    uint8_t v = row[xa + 2 * c];
                    hist[v]++;
                    nv++;
                    has_in[c] = 1;
                    if (v < col_min[c]) col_min[c] = v;
                }
            }
        }
        if (nv < 16) return info;
        double dark = pct_from_hist(hist, nv, 2.0);
        double paper = pct_from_hist(hist, nv, 90.0);
        if (paper - dark < 24.0) return info;
        double thr = 0.5 * (paper + dark);
        info.thr = thr;

        std::vector<int> on;
        on.reserve(n_xs);
        for (int c = 0; c < n_xs; ++c) {
            if (has_in[c] && static_cast<double>(col_min[c]) < thr) on.push_back(c);
        }
        if (on.size() < 2) return info;
        int first_c = on.front(), last_c = on.back();
        double first_x = static_cast<double>(xa + 2 * first_c);
        double last_x = static_cast<double>(xa + 2 * last_c + 1);
        info.fx = first_x; info.lx = last_x;
        if (last_x - first_x < 4.5 * ln.h) return info;

        std::vector<int> large_idx;
        for (size_t k = 0; k + 1 < on.size(); ++k) {
            double gpx = static_cast<double>((on[k + 1] - on[k]) - 1) * 2.0;
            if (gpx >= 0.9 * ln.h) large_idx.push_back(static_cast<int>(k));
        }
        if (large_idx.size() >= 5) {
            std::vector<double> chunk_ws;
            chunk_ws.reserve(large_idx.size() + 1);
            int cs = first_c;
            for (int ci : large_idx) {
                int ce = on[ci];
                chunk_ws.push_back(static_cast<double>(ce - cs) * 2.0 + 1.0);
                cs = on[ci + 1];
            }
            chunk_ws.push_back(static_cast<double>(last_c - cs) * 2.0 + 1.0);
            if (exact_median(chunk_ws) <= 3.5 * ln.h) {
                info.is_periodic = true;
                return info;
            }
        }

        const double mgap = min_gap_h * ln.h;
        const double mpiece = min_piece_h * ln.h;
        for (size_t k = 0; k + 1 < on.size(); ++k) {
            double gpx = static_cast<double>((on[k + 1] - on[k]) - 1) * 2.0;
            if (gpx >= mgap) {
                double rx0 = static_cast<double>(xa + 2 * on[k] + 1);
                double rx1 = static_cast<double>(xa + 2 * on[k + 1]);
                if ((rx0 - first_x) >= mpiece && (last_x - rx1) >= mpiece) {
                    info.runs.push_back({rx0, rx1});
                }
            }
        }
        if (!info.runs.empty()) {
            info.ink_xs.resize(on.size());
            for (size_t k = 0; k < on.size(); ++k) info.ink_xs[k] = static_cast<double>(xa + 2 * on[k]);
        }
        return info;
    };

    for (const auto& band : bands) {
        if (static_cast<int>(band.size()) < min_rows) continue;

        std::vector<double> band_hs;
        band_hs.reserve(band.size());
        for (int idx : band) band_hs.push_back(ls[idx].h);
        double hmed_b = std::max(exact_median(band_hs), 4.0);
        int bw = std::max(2, static_cast<int>(std::floor(0.25 * hmed_b + 0.5)));
        int n_bins = (W + bw - 1) / bw;

        std::vector<std::vector<int>> rows;
        rows.push_back({band[0]});
        double row_sum = ycs[band[0]];
        double row_yc = row_sum;
        for (size_t k = 1; k < band.size(); ++k) {
            int idx = band[k];
            if (ycs[idx] - row_yc <= 0.6 * hmed_b) {
                rows.back().push_back(idx);
                row_sum += ycs[idx];
                row_yc = row_sum / static_cast<double>(rows.back().size());
            } else {
                rows.push_back({idx});
                row_sum = ycs[idx];
                row_yc = row_sum;
            }
        }
        if (static_cast<int>(rows.size()) < min_rows) continue;

        bool has_any_glued_cand = false;
        for (int idx : band) {
            if ((ls[idx].x1 - ls[idx].x0) >= 10.0 * ls[idx].h) {
                ScanInfo& info = scan_line_gaps(idx);
                if (!info.is_periodic && !info.runs.empty()) has_any_glued_cand = true;
            }
        }
        if (!has_any_glued_cand) continue;

        std::vector<int> gutter_rows(n_bins, 0), ink_rows(n_bins, 0);
        std::vector<std::vector<double>> bin_lw(n_bins), bin_rw(n_bins);
        std::vector<int> ink_mark(n_bins, 0), gut_mark(n_bins, 0);
        int row_stamp = 0;
        std::vector<std::pair<double, double>> row_spans;
        row_spans.reserve(rows.size());

        std::vector<std::pair<double, double>> segs, merged;
        for (const auto& r_idxs : rows) {
            segs.clear();
            for (int idx : r_idxs) {
                const Line6& ln = ls[idx];
                if (scan_info[idx].scanned) {
                    const ScanInfo& info = scan_info[idx];
                    if (info.is_periodic) continue;
                    if (!info.runs.empty()) {
                        double cur_x = info.fx;
                        for (size_t ri = 0; ri < info.runs.size(); ++ri) {
                            const Run& r = info.runs[ri];
                            segs.push_back({cur_x, r.rx0});
                            cur_x = r.rx1;
                        }
                        segs.push_back({cur_x, info.lx});
                    } else {
                        segs.push_back({ln.x0, ln.x1});
                    }
                } else {
                    segs.push_back({ln.x0, ln.x1});
                }
            }
            if (segs.empty()) continue;
            std::sort(segs.begin(), segs.end());
            merged.clear();
            merged.push_back(segs[0]);
            for (size_t k = 1; k < segs.size(); ++k) {
                if (segs[k].first <= merged.back().second + 0.5 * hmed_b) {
                    if (segs[k].second > merged.back().second) merged.back().second = segs[k].second;
                } else {
                    merged.push_back(segs[k]);
                }
            }
            row_spans.push_back({merged.front().first, merged.back().second});

            ++row_stamp;
            for (const auto& sg : merged) {
                double ix0 = sg.first + 0.5 * hmed_b;
                double ix1 = sg.second - 0.5 * hmed_b;
                if (ix1 > ix0) {
                    int b0 = std::max(0, static_cast<int>(std::floor(ix0 / bw)));
                    int b1 = std::min(n_bins - 1, static_cast<int>(std::floor(ix1 / bw)));
                    for (int b = b0; b <= b1; ++b) {
                        if (ink_mark[b] != row_stamp) {
                            ink_mark[b] = row_stamp;
                            ink_rows[b]++;
                        }
                    }
                }
            }
            for (size_t k = 0; k + 1 < merged.size(); ++k) {
                double g0 = merged[k].second, g1 = merged[k + 1].first;
                if (g1 - g0 >= min_gap_h * hmed_b) {
                    double lw = merged[k].second - merged[k].first;
                    double rw = merged[k + 1].second - merged[k + 1].first;
                    if (lw >= 1.5 * hmed_b && rw >= 1.5 * hmed_b) {
                        int b0 = std::max(0, static_cast<int>(std::floor(g0 / bw)));
                        int b1 = std::min(n_bins - 1, static_cast<int>(std::floor(g1 / bw)));
                        for (int b = b0; b <= b1; ++b) {
                            if (gut_mark[b] != row_stamp) {
                                gut_mark[b] = row_stamp;
                                gutter_rows[b]++;
                                bin_lw[b].push_back(lw);
                                bin_rw[b].push_back(rw);
                            }
                        }
                    }
                }
            }
        }

        std::vector<double> rivers;
        for (int b = 0; b < n_bins; ) {
            if (gutter_rows[b] < min_rows) { ++b; continue; }
            int best_b = b;
            while (b < n_bins && gutter_rows[b] >= min_rows) {
                if (gutter_rows[b] > gutter_rows[best_b]) best_b = b;
                ++b;
            }
            int gr = gutter_rows[best_b];
            int ir = ink_rows[best_b];
            double xr = (static_cast<double>(best_b) + 0.5) * bw;
            int n_left = 0, n_right = 0;
            for (const auto& sp : row_spans) {
                if (sp.first < xr - 0.5 * hmed_b) ++n_left;
                if (sp.second > xr + 0.5 * hmed_b) ++n_right;
            }
            int n_either = std::max({n_left, n_right, 1});
            if (gr >= 0.55 * (gr + ir) && (static_cast<double>(gr) / n_either) >= min_both_frac) {
                double med_lw = exact_median(bin_lw[best_b]);
                double med_rw = exact_median(bin_rw[best_b]);
                if (med_lw >= min_col_w_h * hmed_b && med_rw >= min_col_w_h * hmed_b) {
                    rivers.push_back(xr);
                }
            }
        }
        if (rivers.empty()) continue;

        for (int idx : band) {
            if (!scan_info[idx].scanned) continue;
            const ScanInfo& info = scan_info[idx];
            if (info.is_periodic || info.runs.empty()) continue;
            const Line6& ln = ls[idx];
            if (ln.h > 1.20 * hmed_b) continue;
            std::vector<Run> chosen;
            for (const Run& r : info.runs) {
                bool hit = false;
                for (double xr : rivers) {
                    if (r.rx0 - 0.5 * ln.h <= xr && xr <= r.rx1 + 0.5 * ln.h) { hit = true; break; }
                }
                if (hit) chosen.push_back(r);
            }
            if (chosen.empty()) continue;

            std::vector<std::pair<double, double>> refined_cuts;
            refined_cuts.reserve(chosen.size());
            bool ok = true;
            for (const Run& r : chosen) {
                double c0 = r.rx0, c1 = r.rx1;
                if (info.thr > 0.0) {
                    int gx0 = std::max(0, static_cast<int>(std::floor(r.rx0)) - 2);
                    int gx1 = std::min(W, static_cast<int>(std::ceil(r.rx1)) + 2);
                    if (gx1 > gx0) {
                        double mid = 0.5 * (r.rx0 + r.rx1);
                        double left_ink_end = c0;
                        double right_ink_start = c1;
                        for (int gx = gx0; gx < gx1; ++gx) {
                            double yc_g = ln.a + ln.b * gx;
                            int yy0 = std::max(0, static_cast<int>(std::floor(yc_g - 0.45 * ln.h)));
                            int yy1 = std::min(H, static_cast<int>(std::ceil(yc_g + 0.45 * ln.h)) + 1);
                            if (yy1 > yy0) {
                                uint8_t mval = 255;
                                for (int yy = yy0; yy < yy1; ++yy) {
                                    uint8_t v = img[static_cast<size_t>(yy) * W + gx];
                                    if (v < mval) mval = v;
                                }
                                if (static_cast<double>(mval) < info.thr) {
                                    if (static_cast<double>(gx) + 0.5 <= mid) {
                                        if (static_cast<double>(gx + 1) > left_ink_end) left_ink_end = static_cast<double>(gx + 1);
                                    } else {
                                        if (static_cast<double>(gx) < right_ink_start) right_ink_start = static_cast<double>(gx);
                                    }
                                }
                            }
                        }
                        c0 = left_ink_end;
                        c1 = right_ink_start;
                        if (c1 <= c0) { ok = false; break; }
                    }
                }
                refined_cuts.push_back({c0, c1});
            }
            if (!ok) continue;

            std::vector<std::pair<double, double>> pieces;
            double cur_x = ln.x0;
            for (const auto& rc : refined_cuts) {
                pieces.push_back({cur_x, rc.first});
                cur_x = rc.second;
            }
            pieces.push_back({cur_x, ln.x1});

            std::vector<Line6> snapped;
            for (const auto& pc : pieces) {
                double px0 = pc.first, px1 = pc.second;
                if (px1 - px0 < min_piece_h * ln.h) { ok = false; break; }
                snapped.push_back({ln.a, ln.b, ln.h, px0, px1, ln.sc});
            }
            if (ok && snapped.size() >= 2) {
                replacements[idx] = std::move(snapped);
                any_replaced = true;
            }
        }
    }

    if (!any_replaced) return copy_all();

    int out_n = 0;
    auto emit = [&](const Line6& L) {
        if (out_n < max_out) {
            double* dst = out_buf + out_n * 6;
            dst[0] = L.a; dst[1] = L.b; dst[2] = L.h; dst[3] = L.x0; dst[4] = L.x1; dst[5] = L.sc;
        }
        ++out_n;
    };
    for (int i = 0; i < N; ++i) {
        if (!replacements[i].empty()) {
            for (const Line6& s : replacements[i]) emit(s);
        } else {
            emit(ls[i]);
        }
    }
    return out_n;
}

}

namespace {
struct LineEndInk {
    const uint8_t *img;
    int H, W;
    int64_t sy, sx;
    const double *line;
    int anchor, dir, rad, limit;

    int cy(int x) const { return static_cast<int>(std::floor(line[0] + line[1] * x + 0.5)); }
    bool calibrate(const double *input, int side) {
        line = input;
        dir = side == 3 ? -1 : 1;
        double h = line[2];
        if (!(h >= 6 && h <= 128 && line[4] > line[3])) return false;

        double pos = dir < 0 ? std::ceil(line[3]) - 1 : std::floor(line[4]);
        if (!(pos >= 0 && pos < W)) return false;
        anchor = static_cast<int>(pos);
        rad = static_cast<int>(std::ceil(.50 * h));

        int far = std::clamp(anchor + dir * int(std::floor(.45 * h)), 0, W - 1);
        int xa = std::min(far, anchor), xb = std::max(far, anchor);
        int ca = cy(xa), cb = cy(xb);
        int ya = std::max(0, std::min(ca, cb) - rad), yb = std::min(H - 1, std::max(ca, cb) + rad);
        bool any = false;
        for (int y = ya; y <= yb && !any; ++y) {
            const uint8_t *row = img + y * sy;
            for (int x = xa; x <= xb; ++x)
                if (row[x * sx] < 243) {
                    any = true;
                    break;
                }
        }
        if (!any) return false;

        uint8_t sample[40];
        int nb = 0, nw = 0;
        for (int i = 0; i < 8; ++i) {
            double depth = std::min((2 * i + 1) * h / 12., line[4] - line[3]);
            int x = std::clamp(int(std::nearbyint(anchor - dir * depth)), 0, W - 1);
            double y = line[0] + line[1] * x;
            for (int j = -2; j <= 2; ++j) {
                int yy = std::clamp(int(std::nearbyint(y + j * h / 6.)), 0, H - 1);
                uint8_t v = img[yy * sy + x * sx];
                sample[5 * i + j + 2] = v;
                nb += v == 0;
                nw += v == 255;
            }
            if (nb >= 2 && nw >= 5) {
                limit = 128;
                return true;
            }
        }
        int dark = 0, paper = 255;
        if (nb < 2) {
            std::nth_element(sample, sample + 1, sample + 40);
            dark = sample[1];
        }
        if (nw < 5) {
            std::nth_element(sample, sample + 35, sample + 40);
            paper = sample[35];
        }
        limit = (dark + paper + 1) / 2;
        return paper - dark >= 24;
    }

    bool occupied(int x) const {
        const int c = cy(x);
        for (int y = std::max(0, c - rad); y <= std::min(H - 1, c + rad); ++y)
            if (img[y * sy + x * sx] < limit) return true;
        return false;
    }

    template <int N> void block(int x, uint8_t *on) const {
        const int c0 = cy(x), c1 = cy(x + N - 1);
        const int ya = std::max(0, std::max(c0, c1) - rad), yb = std::min(H - 1, std::min(c0, c1) + rad);
        uint8_t mins[N];
        std::memset(mins, 255, N);
        for (int y = ya; y <= yb; ++y) {
            const uint8_t *row = img + y * sy + x;
            for (int k = 0; k < N; ++k)
                mins[k] = std::min(mins[k], row[k]);
        }
        for (int k = 0; k < N; ++k)
            on[k] = mins[k] < limit;
        if (c0 != c1) {
            for (int k = 0; k < N; ++k) {
                if (on[k]) continue;
                int c = cy(x + k);
                for (int y = std::max(0, c - rad); !on[k] && y < ya && y < H; ++y)
                    on[k] = img[y * sy + x + k] < limit;
                for (int y = std::max(0, yb + 1); !on[k] && y <= std::min(H - 1, c + rad); ++y)
                    on[k] = img[y * sy + x + k] < limit;
            }
        }
    }
    void occupancy(int x0, int x1, uint8_t *on) const {
        if (sx == 1 && x1 - x0 + 1 >= 8) {
            int x = x0;
            for (; x + 15 <= x1; x += 16)
                block<16>(x, on + x - x0);
            if (x + 7 <= x1) {
                block<8>(x, on + x - x0);
                x += 8;
            }
            if (x <= x1) block<8>(x1 - 7, on + x1 - 7 - x0);
        } else
            for (int x = x0; x <= x1; ++x)
                on[x - x0] = occupied(x);
    }

    bool shape(int first, int last) const {
        const double h = line[2];
        const int width = last - first + 1;
        struct Column {
            int low, high, count;
        };
        Column cols[77];
        int top, bottom;
        auto measure = [&](int radius) {
            top = 10000;
            bottom = -10000;
            int ink = 0;
            for (int j = 0; j < width; ++j) {
                int x = anchor + dir * (first + j), c = cy(x);
                Column col{10000, -10000, 0};
                for (int y = std::max(0, c - radius); y <= std::min(H - 1, c + radius); ++y) {
                    if (img[y * sy + x * sx] < limit) {
                        col.low = std::min(col.low, y - c);
                        col.high = y - c;
                        ++col.count;
                    }
                }
                ink += col.count;
                top = std::min(top, col.low);
                bottom = std::max(bottom, col.high);
                cols[j] = col;
            }
            return ink;
        };
        int ink = measure(rad);
        int height = bottom - top + 1;
        if (dir < 0 && std::abs((top + bottom) * .5) <= .25 * h && height <= .24 * h &&
            width >= std::max(2., .14 * h) && width >= 1.5 * height && ink >= .55 * width * height)
            return true;
        if (width < 2 || width > .42 * h || height < .55 * h) return false;
        measure(int(std::ceil(.90 * h)));
        height = bottom - top + 1;
        double mid = (top + bottom) * .5;
        const Column &tip = cols[width - 1];

        if (height < .55 * h || height > 1.60 * h || width > .48 * height || std::abs(mid) > .25 * h ||
            tip.low > mid || tip.high < mid ||
            tip.count < .80 * (tip.high - tip.low + 1))
            return false;
        for (int i = 0; i < int(std::ceil(.45 * width)); ++i) {
            const Column &c = cols[i];
            if (c.low <= top + .18 * height && c.high >= bottom - .18 * height &&
                c.count <= .60 * (c.high - c.low + 1))
                return true;
        }
        return false;
    }

    int search(const double *bounds, int m) const {
        const double h = line[2];

        int lo = -int(std::ceil(1.10 * h)) - 3;
        int hi = int(std::ceil(1.35 * h)) + 2;
        lo = std::max(lo, dir == 1 ? -anchor : anchor - (W - 1));
        hi = std::min(hi, dir == 1 ? W - 1 - anchor : anchor);
        int xa = anchor + dir * lo, xb = anchor + dir * hi;
        int xmin = std::min(xa, xb), xmax = std::max(xa, xb);
        uint8_t occ[328];
        occupancy(xmin, xmax, occ);
        auto on = [&](int j) { return occ[anchor + dir * j - xmin] != 0; };
        int prev = -1000000, first = lo, dest = -1;
        while (first <= hi) {
            while (first <= hi && !on(first))
                ++first;
            if (first > hi || first > .45 * h) break;
            int last = first;
            while (last < hi && on(last + 1))
                ++last;
            int next = last + 1;
            while (next <= hi && !on(next))
                ++next;
            int end = anchor + dir * (last + int(std::ceil(.30 * h)));
            if (last >= 0 && last - first + 1 <= .60 * h && first - prev - 1 <= .50 * h &&
                (next > hi || next - last - 1 >= .30 * h) && end >= 0 && end < W && shape(first, last)) {
                const int x = anchor + dir * last + (dir > 0);
                const double old = line[dir < 0 ? 3 : 4], y = line[0] + line[1] * x;
                bool owned = false;
                for (int t = 0; t < m && !owned; ++t) {
                    const double *other = bounds + 6 * t;
                    owned = other[3] < std::max(old, double(x)) && other[4] > std::min(old, double(x)) &&
                            std::abs(other[0] + other[1] * x - y) < .5 * std::min(h, other[2]);
                }
                if (!owned) dest = x;
            }
            prev = last;
            first = next;
        }
        return dest;
    }
};
}

extern "C" int extend_end_marks_cpp(const uint8_t *img, int H, int W, int64_t sy, int64_t sx,
                                    const double *lines, int n, const double *bounds, int m, double *ends) {
    int changed = 0;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < 2; ++j) {
            ends[2 * i + j] = lines[6 * i + 3 + j];
            LineEndInk e{img, H, W, sy, sx};
            if (!e.calibrate(lines + 6 * i, 3 + j)) continue;
            int x = e.search(bounds, m);
            if (x >= 0) {
                ends[2 * i + j] = x;
                ++changed;
            }
        }
    }
    return changed;
}
