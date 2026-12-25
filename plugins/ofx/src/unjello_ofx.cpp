/*
 * UnJello OpenFX (OFX) Plugin v2.0 for DaVinci Resolve / Nuke / Vegas
 *
 * Operates natively in 32-bit float RGBA timeline space (BRAW / R3D / ProRes RAW / S-Log3 / ACES / Linear)
 * with zero intermediate file export, zero LUT baking, and zero clipping of HDR highlights (> 1.0).
 *
 * Three real-time C++17 rolling-shutter solver modes:
 *   Mode 0 — Auto Multi-Frame Optical Motion (requests t-1, t, t+1 via GetFramesNeeded;
 *            multi-band coarse-to-fine block motion + subpixel parabolic refinement + scene-cut guard
 *            + 2nd-order velocity & acceleration scaled by Readout Time ms & timeline FPS)
 *   Mode 1 — Gyro / Motion Track File (loads .gyro.csv / Gyroflow .gcsv for exact 3D SO(3)
 *            quaternion SLERP unwarping with FOV, axis order/signs, time offset & radial lens k1;
 *            OR loads UnJello .unjello_track.csv exported from 2-Pass visual solver)
 *   Mode 2 — Manual Precision (direct scanline skew + quadratic curvature sliders)
 *
 * Rendering engine:
 *   - Multi-threaded via OfxMultiThreadSuiteV1 when provided by host
 *   - Structure-Adaptive Mitchell-Netravali / Anti-Ringing Catmull-Rom 16-tap 2D & 4-tap 1D resampler
 *   - Exact near-integer passthrough (0.0 dB extra noise on zero-shift scanlines)
 *   - Optional Auto Safe-Zoom (eliminates out-of-bounds edge clamp smears automatically)
 */

#include "ofx_minimal.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static OfxHost *gHost = nullptr;
static const OfxPropertySuiteV1 *gPropSuite = nullptr;
static const OfxImageEffectSuiteV1 *gEffectSuite = nullptr;
static const OfxParameterSuiteV1 *gParamSuite = nullptr;
static const OfxMultiThreadSuiteV1 *gThreadSuite = nullptr;

static constexpr double kPi = 3.14159265358979323846;

/* ============================================================================
 * Quaternion & SO(3) SLERP Math (matches UnJello Python GyroRollingShutterSolver)
 * ============================================================================ */

struct Quat {
    double x, y, z, w;
};

struct Mat3 {
    double m[9]; // row-major 3x3
};

static inline Quat quat_normalize(const Quat &q) {
    double n = std::sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w);
    if (n < 1e-12) return {0.0, 0.0, 0.0, 1.0};
    double inv = 1.0 / n;
    return {q.x * inv, q.y * inv, q.z * inv, q.w * inv};
}

static inline Quat quat_mul(const Quat &a, const Quat &b) {
    return {
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
    };
}

static inline Quat rotvec_to_quat(double rx, double ry, double rz) {
    double ang = std::sqrt(rx * rx + ry * ry + rz * rz);
    if (ang < 1e-8) {
        return quat_normalize({0.5 * rx, 0.5 * ry, 0.5 * rz, 1.0});
    }
    double s = std::sin(0.5 * ang) / ang;
    return {rx * s, ry * s, rz * s, std::cos(0.5 * ang)};
}

static inline Quat quat_slerp(const Quat &q0, Quat q1, double t) {
    double dot = q0.x * q1.x + q0.y * q1.y + q0.z * q1.z + q0.w * q1.w;
    if (dot < 0.0) {
        dot = -dot;
        q1 = {-q1.x, -q1.y, -q1.z, -q1.w};
    }
    if (dot > 0.9999) {
        return quat_normalize({
            q0.x + t * (q1.x - q0.x),
            q0.y + t * (q1.y - q0.y),
            q0.z + t * (q1.z - q0.z),
            q0.w + t * (q1.w - q0.w),
        });
    }
    double theta = std::acos(std::max(-1.0, std::min(1.0, dot)));
    double inv_sin = 1.0 / std::sin(theta);
    double w0 = std::sin((1.0 - t) * theta) * inv_sin;
    double w1 = std::sin(t * theta) * inv_sin;
    return {w0 * q0.x + w1 * q1.x, w0 * q0.y + w1 * q1.y, w0 * q0.z + w1 * q1.z, w0 * q0.w + w1 * q1.w};
}

static inline Mat3 quat_to_mat3(const Quat &q_in) {
    Quat q = quat_normalize(q_in);
    double xx = q.x * q.x, yy = q.y * q.y, zz = q.z * q.z;
    double xy = q.x * q.y, xz = q.x * q.z, yz = q.y * q.z;
    double wx = q.w * q.x, wy = q.w * q.y, wz = q.w * q.z;
    return {{
        1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz),       2.0 * (xz + wy),
        2.0 * (xy + wz),       1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx),
        2.0 * (xz - wy),       2.0 * (yz + wx),       1.0 - 2.0 * (xx + yy),
    }};
}

static inline Mat3 mat3_mul_T_left(const Mat3 &A, const Mat3 &B) {
    // Compute A^T * B
    Mat3 C{};
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            C.m[r * 3 + c] = A.m[0 * 3 + r] * B.m[0 * 3 + c] +
                             A.m[1 * 3 + r] * B.m[1 * 3 + c] +
                             A.m[2 * 3 + r] * B.m[2 * 3 + c];
        }
    }
    return C;
}

/* ============================================================================
 * Per-Instance Cached Track / Gyro Loader (supports .gyro.csv, .gcsv, & UnJello track CSV)
 * ============================================================================ */

enum class LoadedTrackKind { None, Gyro3D, UnJello2D };

struct UnJelloTrackRow {
    double time_sec;
    double skew_px;
    double quad_px;
};

struct InstanceCache {
    std::string cached_path;
    int cached_order = -1;
    int cached_inv_x = 0, cached_inv_y = 0, cached_inv_z = 0;
    LoadedTrackKind kind = LoadedTrackKind::None;
    std::vector<double> gyro_t;
    std::vector<Quat> gyro_q;
    std::vector<UnJelloTrackRow> track_2d;
};

static const int kAxisPermTable[6][3] = {
    {0, 1, 2}, // 0: XYZ
    {1, 0, 2}, // 1: YXZ
    {2, 0, 1}, // 2: ZXY
    {0, 2, 1}, // 3: XZY
    {1, 2, 0}, // 4: YZX
    {2, 1, 0}, // 5: ZYX
};

static bool parse_csv_doubles(const std::string &line, std::vector<double> &out) {
    out.clear();
    std::stringstream ss(line);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        // Trim whitespace
        size_t s = tok.find_first_not_of(" \t\r\n");
        if (s == std::string::npos) continue;
        size_t e = tok.find_last_not_of(" \t\r\n");
        try {
            out.push_back(std::stod(tok.substr(s, e - s + 1)));
        } catch (...) {
            return false;
        }
    }
    return !out.empty();
}

static void reload_track_if_needed(
    InstanceCache &cache,
    const std::string &path,
    int axis_order_idx,
    int inv_x,
    int inv_y,
    int inv_z
) {
    if (path == cache.cached_path && axis_order_idx == cache.cached_order &&
        inv_x == cache.cached_inv_x && inv_y == cache.cached_inv_y && inv_z == cache.cached_inv_z) {
        return;
    }
    cache.cached_path = path;
    cache.cached_order = axis_order_idx;
    cache.cached_inv_x = inv_x;
    cache.cached_inv_y = inv_y;
    cache.cached_inv_z = inv_z;
    cache.kind = LoadedTrackKind::None;
    cache.gyro_t.clear();
    cache.gyro_q.clear();
    cache.track_2d.clear();

    if (path.empty()) return;
    std::ifstream ifs(path);
    if (!ifs.is_open()) return;

    double tscale = 1.0;
    double gscale = 1.0;
    bool is_2d_track = false;
    std::vector<double> raw_t;
    std::vector<std::array<double, 3>> raw_w;

    std::string line;
    std::vector<double> vals;
    while (std::getline(ifs, line)) {
        if (line.empty()) continue;
        if (line.find("skew_px") != std::string::npos) {
            is_2d_track = true;
            continue;
        }
        if (line[0] == '#') continue;
        if (line.rfind("tscale,", 0) == 0 || line.rfind("TSCALE,", 0) == 0) {
            try { tscale = std::stod(line.substr(7)); } catch (...) {}
            continue;
        }
        if (line.rfind("gscale,", 0) == 0 || line.rfind("GSCALE,", 0) == 0) {
            try { gscale = std::stod(line.substr(7)); } catch (...) {}
            continue;
        }
        if (!parse_csv_doubles(line, vals)) continue;

        if (is_2d_track && vals.size() >= 4) {
            cache.track_2d.push_back({vals[1], vals[2], vals[3]});
        } else if (!is_2d_track && vals.size() >= 4) {
            double t_sec = vals[0] * tscale;
            if (!raw_t.empty() && t_sec <= raw_t.back() + 1e-9) continue;
            raw_t.push_back(t_sec);
            raw_w.push_back({vals[1] * gscale, vals[2] * gscale, vals[3] * gscale});
        }
    }

    if (is_2d_track && !cache.track_2d.empty()) {
        cache.kind = LoadedTrackKind::UnJello2D;
        return;
    }

    if (raw_t.size() >= 2) {
        const int ord = std::max(0, std::min(5, axis_order_idx));
        const int px = kAxisPermTable[ord][0];
        const int py = kAxisPermTable[ord][1];
        const int pz = kAxisPermTable[ord][2];
        const double sx = inv_x ? -1.0 : 1.0;
        const double sy = inv_y ? -1.0 : 1.0;
        const double sz = inv_z ? -1.0 : 1.0;

        cache.gyro_t = std::move(raw_t);
        cache.gyro_q.resize(cache.gyro_t.size());
        cache.gyro_q[0] = {0.0, 0.0, 0.0, 1.0};
        for (size_t k = 1; k < cache.gyro_t.size(); ++k) {
            double dt = cache.gyro_t[k] - cache.gyro_t[k - 1];
            double wx = 0.5 * (raw_w[k - 1][px] + raw_w[k][px]) * sx;
            double wy = 0.5 * (raw_w[k - 1][py] + raw_w[k][py]) * sy;
            double wz = 0.5 * (raw_w[k - 1][pz] + raw_w[k][pz]) * sz;
            Quat dq = rotvec_to_quat(wx * dt, wy * dt, wz * dt);
            cache.gyro_q[k] = quat_normalize(quat_mul(cache.gyro_q[k - 1], dq));
        }
        cache.kind = LoadedTrackKind::Gyro3D;
    }
}

static Quat sample_gyro_quat(const InstanceCache &cache, double t) {
    if (cache.gyro_t.empty()) return {0.0, 0.0, 0.0, 1.0};
    if (t <= cache.gyro_t.front()) return cache.gyro_q.front();
    if (t >= cache.gyro_t.back()) return cache.gyro_q.back();
    auto it = std::upper_bound(cache.gyro_t.begin(), cache.gyro_t.end(), t);
    size_t hi = static_cast<size_t>(it - cache.gyro_t.begin());
    size_t lo = hi - 1;
    double span = std::max(1e-9, cache.gyro_t[hi] - cache.gyro_t[lo]);
    double alpha = std::max(0.0, std::min(1.0, (t - cache.gyro_t[lo]) / span));
    return quat_slerp(cache.gyro_q[lo], cache.gyro_q[hi], alpha);
}

static void sample_2d_track(const InstanceCache &cache, double t, double &skew_out, double &quad_out) {
    skew_out = 0.0;
    quad_out = 0.0;
    if (cache.track_2d.empty()) return;
    if (t <= cache.track_2d.front().time_sec) {
        skew_out = cache.track_2d.front().skew_px;
        quad_out = cache.track_2d.front().quad_px;
        return;
    }
    if (t >= cache.track_2d.back().time_sec) {
        skew_out = cache.track_2d.back().skew_px;
        quad_out = cache.track_2d.back().quad_px;
        return;
    }
    for (size_t i = 1; i < cache.track_2d.size(); ++i) {
        if (cache.track_2d[i].time_sec >= t) {
            const auto &a = cache.track_2d[i - 1];
            const auto &b = cache.track_2d[i];
            double f = (t - a.time_sec) / std::max(1e-9, b.time_sec - a.time_sec);
            skew_out = a.skew_px + f * (b.skew_px - a.skew_px);
            quad_out = a.quad_px + f * (b.quad_px - a.quad_px);
            return;
        }
    }
}

/* ============================================================================
 * Real-Time C++17 Multi-Frame Temporal Optical Motion Solver (Mode 0)
 * ============================================================================ */

struct LumaProxy {
    int w = 0, h = 0;
    std::vector<float> data;
};

static inline const float *fetch_pixel_clamped(
    const unsigned char *base,
    int row_bytes,
    int x,
    int y,
    const OfxRectI &bounds
) {
    int cx = std::max(bounds.x1, std::min(bounds.x2 - 1, x));
    int cy = std::max(bounds.y1, std::min(bounds.y2 - 1, y));
    const unsigned char *row_ptr = base + static_cast<ptrdiff_t>(cy - bounds.y1) * row_bytes;
    return reinterpret_cast<const float *>(row_ptr) + static_cast<ptrdiff_t>(cx - bounds.x1) * 4;
}

static LumaProxy build_luma_proxy(const unsigned char *base, int row_bytes, const OfxRectI &b, int target_w = 160) {
    int full_w = std::max(1, b.x2 - b.x1);
    int full_h = std::max(1, b.y2 - b.y1);
    int pw = std::min(full_w, target_w);
    int ph = std::max(32, static_cast<int>(std::round(static_cast<double>(pw) * full_h / full_w)));
    LumaProxy out{pw, ph, std::vector<float>(static_cast<size_t>(pw) * ph, 0.0f)};
    for (int py = 0; py < ph; ++py) {
        int sy = b.y1 + static_cast<int>((static_cast<double>(py) + 0.5) * full_h / ph);
        for (int px = 0; px < pw; ++px) {
            int sx = b.x1 + static_cast<int>((static_cast<double>(px) + 0.5) * full_w / pw);
            const float *p = fetch_pixel_clamped(base, row_bytes, sx, sy, b);
            // Soft tone-compress HDR highlights (>1.0) strictly for proxy correlation stability
            float luma = 0.299f * p[0] + 0.587f * p[1] + 0.114f * p[2];
            out.data[static_cast<size_t>(py) * pw + px] = luma / (1.0f + std::max(0.0f, luma));
        }
    }
    return out;
}

struct MotionVec {
    float dx = 0.0f;
    float dy = 0.0f;
    bool valid = false;
};

static MotionVec estimate_translation_proxy(const LumaProxy &ref_img, const LumaProxy &tgt_img, int y0, int y1) {
    const int pw = ref_img.w;
    const int ph = ref_img.h;
    const int max_dx = std::min(28, pw / 5);
    const int max_dy = std::min(12, ph / 8);
    const int rx0 = max_dx + 2;
    const int rx1 = pw - max_dx - 2;
    const int ry0 = std::max(max_dy + 2, y0);
    const int ry1 = std::min(ph - max_dy - 2, y1);
    if (rx1 <= rx0 + 8 || ry1 <= ry0 + 6) return {};

    auto eval_sad = [&](int ddx, int ddy, int step) -> double {
        double sum = 0.0;
        int cnt = 0;
        for (int y = ry0; y < ry1; y += step) {
            const float *rrow = &ref_img.data[static_cast<size_t>(y) * pw];
            const float *trow = &tgt_img.data[static_cast<size_t>(y + ddy) * pw];
            for (int x = rx0; x < rx1; x += step) {
                sum += std::fabs(rrow[x] - trow[x + ddx]);
                ++cnt;
            }
        }
        return cnt > 0 ? (sum / cnt) : 1e9;
    };

    // Coarse search (step 2)
    double best_cost = 1e9;
    int best_dx = 0, best_dy = 0;
    for (int ddy = -max_dy; ddy <= max_dy; ddy += 2) {
        for (int ddx = -max_dx; ddx <= max_dx; ddx += 2) {
            double c = eval_sad(ddx, ddy, 2);
            if (c < best_cost) {
                best_cost = c;
                best_dx = ddx;
                best_dy = ddy;
            }
        }
    }

    // Fine integer refinement around coarse winner (step 1)
    int cx = best_dx, cy = best_dy;
    best_cost = 1e9;
    for (int ddy = std::max(-max_dy, cy - 2); ddy <= std::min(max_dy, cy + 2); ++ddy) {
        for (int ddx = std::max(-max_dx, cx - 2); ddx <= std::min(max_dx, cx + 2); ++ddx) {
            double c = eval_sad(ddx, ddy, 1);
            if (c < best_cost) {
                best_cost = c;
                best_dx = ddx;
                best_dy = ddy;
            }
        }
    }

    // Scene-cut guard: if even the best matched residual is huge, treat as hard cut!
    if (best_cost > 0.14) {
        return {0.0f, 0.0f, false};
    }

    // Subpixel parabolic refinement along X and Y
    double fx = static_cast<double>(best_dx);
    double fy = static_cast<double>(best_dy);
    if (best_dx > -max_dx && best_dx < max_dx) {
        double cl = eval_sad(best_dx - 1, best_dy, 1);
        double cr = eval_sad(best_dx + 1, best_dy, 1);
        double denom = cl - 2.0 * best_cost + cr;
        if (denom > 1e-6) fx += std::max(-0.5, std::min(0.5, 0.5 * (cl - cr) / denom));
    }
    if (best_dy > -max_dy && best_dy < max_dy) {
        double cu = eval_sad(best_dx, best_dy - 1, 1);
        double cd = eval_sad(best_dx, best_dy + 1, 1);
        double denom = cu - 2.0 * best_cost + cd;
        if (denom > 1e-6) fy += std::max(-0.5, std::min(0.5, 0.5 * (cu - cd) / denom));
    }
    return {static_cast<float>(fx), static_cast<float>(fy), true};
}

static MotionVec estimate_robust_global_motion(const LumaProxy &ref_img, const LumaProxy &tgt_img) {
    // Evaluate 3 horizontal bands (top, middle, bottom) and take median to reject local moving subjects
    int ph = ref_img.h;
    MotionVec b0 = estimate_translation_proxy(ref_img, tgt_img, 0, ph / 3);
    MotionVec b1 = estimate_translation_proxy(ref_img, tgt_img, ph / 3, (2 * ph) / 3);
    MotionVec b2 = estimate_translation_proxy(ref_img, tgt_img, (2 * ph) / 3, ph);
    std::vector<float> dxs, dys;
    for (const auto &b : {b0, b1, b2}) {
        if (b.valid) {
            dxs.push_back(b.dx);
            dys.push_back(b.dy);
        }
    }
    if (dxs.empty()) return {0.0f, 0.0f, false};
    std::sort(dxs.begin(), dxs.end());
    std::sort(dys.begin(), dys.end());
    return {dxs[dxs.size() / 2], dys[dys.size() / 2], true};
}

/* ============================================================================
 * Noise-Adaptive Anti-Ringing Resampling Kernels
 * ============================================================================ */

static inline void catmull_rom_4(float f, float w[4]) {
    float f2 = f * f;
    float f3 = f2 * f;
    w[0] = -0.5f * f + f2 - 0.5f * f3;
    w[1] = 1.0f - 2.5f * f2 + 1.5f * f3;
    w[2] = 0.5f * f + 2.0f * f2 - 1.5f * f3;
    w[3] = -0.5f * f2 + 0.5f * f3;
}

static inline void mitchell_4(float f, float w[4]) {
    float f2 = f * f;
    float f3 = f2 * f;
    w[0] = (-7.0f * f3 + 15.0f * f2 - 9.0f * f + 1.0f) / 18.0f;
    w[1] = (21.0f * f3 - 36.0f * f2 + 16.0f) / 18.0f;
    w[2] = (-21.0f * f3 + 27.0f * f2 + 9.0f * f + 1.0f) / 18.0f;
    w[3] = (7.0f * f3 - 6.0f * f2) / 18.0f;
}

static inline float smoothstep_f(float e0, float e1, float x) {
    float t = std::max(0.0f, std::min(1.0f, (x - e0) / std::max(1e-6f, e1 - e0)));
    return t * t * (3.0f - 2.0f * t);
}

static inline void sample_2d_adaptive(
    const unsigned char *srcBase,
    int srcRowBytes,
    const OfxRectI &srcBounds,
    float sx,
    float sy,
    float ar_f,
    float dstPx[4]
) {
    float near_x = std::floor(sx + 0.5f);
    float near_y = std::floor(sy + 0.5f);
    if (std::fabs(sx - near_x) < 0.008f && std::fabs(sy - near_y) < 0.008f) {
        const float *p = fetch_pixel_clamped(srcBase, srcRowBytes, static_cast<int>(near_x), static_cast<int>(near_y), srcBounds);
        std::memcpy(dstPx, p, sizeof(float) * 4);
        return;
    }

    int ix = static_cast<int>(std::floor(sx));
    int iy = static_cast<int>(std::floor(sy));
    float fx = sx - static_cast<float>(ix);
    float fy = sy - static_cast<float>(iy);

    const float *c00 = fetch_pixel_clamped(srcBase, srcRowBytes, ix, iy, srcBounds);
    const float *c10 = fetch_pixel_clamped(srcBase, srcRowBytes, ix + 1, iy, srcBounds);
    const float *c01 = fetch_pixel_clamped(srcBase, srcRowBytes, ix, iy + 1, srcBounds);
    const float *c11 = fetch_pixel_clamped(srcBase, srcRowBytes, ix + 1, iy + 1, srcBounds);

    float lo[4], hi[4];
    float span = 0.0f;
    for (int c = 0; c < 4; ++c) {
        lo[c] = std::min(std::min(c00[c], c10[c]), std::min(c01[c], c11[c]));
        hi[c] = std::max(std::max(c00[c], c10[c]), std::max(c01[c], c11[c]));
        if (c < 3) span = std::max(span, hi[c] - lo[c]);
    }
    float ew = smoothstep_f(0.015f, 0.055f, span);

    float wx_cr[4], wy_cr[4], wx_mn[4], wy_mn[4], wx[4], wy[4];
    catmull_rom_4(fx, wx_cr);
    catmull_rom_4(fy, wy_cr);
    mitchell_4(fx, wx_mn);
    mitchell_4(fy, wy_mn);
    for (int k = 0; k < 4; ++k) {
        wx[k] = wx_mn[k] + ew * (wx_cr[k] - wx_mn[k]);
        wy[k] = wy_mn[k] + ew * (wy_cr[k] - wy_mn[k]);
    }

    float out_rgba[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int j = 0; j < 4; ++j) {
        for (int i = 0; i < 4; ++i) {
            const float w = wx[i] * wy[j];
            const float *p = fetch_pixel_clamped(srcBase, srcRowBytes, ix + i - 1, iy + j - 1, srcBounds);
            out_rgba[0] += w * p[0];
            out_rgba[1] += w * p[1];
            out_rgba[2] += w * p[2];
            out_rgba[3] += w * p[3];
        }
    }
    for (int c = 0; c < 4; ++c) {
        float val = out_rgba[c];
        if (ar_f > 0.0f) {
            float clamped = std::max(lo[c], std::min(hi[c], val));
            float ar_eff = 1.0f + ew * (ar_f - 1.0f);
            val = val + ar_eff * (clamped - val);
        }
        dstPx[c] = val;
    }
}

/* ============================================================================
 * Multi-Threaded Render Payload
 * ============================================================================ */

struct RenderJob {
    OfxImageEffectHandle effect;
    const unsigned char *srcBase;
    unsigned char *dstBase;
    int srcRowBytes;
    int dstRowBytes;
    OfxRectI srcBounds;
    OfxRectI dstBounds;
    OfxRectI win;
    float cx, cy, inv_w, inv_h, inv_zoom, ar_f;
    bool portrait_axis;
    bool use_gyro_3d;
    float skew_x_px, quad_x_px;
    float skew_y_px, quad_y_px;
    float fx_px;
    float lens_k1;
    std::vector<Mat3> row_R_rel; // size = srcBounds height when use_gyro_3d == true
};

static inline void project_gyro_pixel(
    const RenderJob &job,
    int row_idx,
    float x_in,
    float y_in,
    float &sx,
    float &sy
) {
    const Mat3 &R = job.row_R_rel[static_cast<size_t>(std::max(0, std::min(static_cast<int>(job.row_R_rel.size()) - 1, row_idx)))];
    double nx = (static_cast<double>(x_in) - job.cx) / job.fx_px;
    double ny = (static_cast<double>(y_in) - job.cy) / job.fx_px;
    if (std::fabs(job.lens_k1) > 1e-6) {
        double r2 = nx * nx + ny * ny;
        double undist = 1.0 / std::max(0.25, 1.0 + job.lens_k1 * r2);
        nx *= undist;
        ny *= undist;
    }
    double rx = R.m[0] * nx + R.m[1] * ny + R.m[2];
    double ry = R.m[3] * nx + R.m[4] * ny + R.m[5];
    double rz = std::max(1e-4, R.m[6] * nx + R.m[7] * ny + R.m[8]);
    double ux = rx / rz;
    double uy = ry / rz;
    if (std::fabs(job.lens_k1) > 1e-6) {
        double r2 = ux * ux + uy * uy;
        double dist = 1.0 + job.lens_k1 * r2;
        ux *= dist;
        uy *= dist;
    }
    sx = static_cast<float>(ux * job.fx_px + job.cx);
    sy = static_cast<float>(uy * job.fx_px + job.cy);
}

static void render_slice_worker(unsigned int threadIndex, unsigned int threadMax, void *customArg) {
    const auto &job = *static_cast<const RenderJob *>(customArg);
    const int total_rows = job.win.y2 - job.win.y1;
    if (total_rows <= 0) return;

    const int n_threads = std::max(1u, threadMax);
    const int y_start = job.win.y1 + static_cast<int>((static_cast<long long>(total_rows) * threadIndex) / n_threads);
    const int y_end = job.win.y1 + static_cast<int>((static_cast<long long>(total_rows) * (threadIndex + 1)) / n_threads);

    const bool fast_1d_horizontal = (
        !job.use_gyro_3d &&
        !job.portrait_axis &&
        std::fabs(job.inv_zoom - 1.0f) < 1e-5f &&
        std::fabs(job.skew_y_px) < 1e-4f &&
        std::fabs(job.quad_y_px) < 1e-4f
    );

    for (int y = y_start; y < y_end; ++y) {
        if (gEffectSuite->abort(job.effect)) break;
        float *dstRow = reinterpret_cast<float *>(job.dstBase + static_cast<ptrdiff_t>(y - job.dstBounds.y1) * job.dstRowBytes);

        if (fast_1d_horizontal) {
            float yn = (static_cast<float>(y) - job.cy) * job.inv_h;
            float row_shift = job.skew_x_px * yn + job.quad_x_px * (yn * yn - 0.083333f);
            float near_s = std::floor(row_shift + 0.5f);
            bool exact_int = (std::fabs(row_shift - near_s) < 0.012f);

            for (int x = job.win.x1; x < job.win.x2; ++x) {
                float *dstPx = dstRow + static_cast<ptrdiff_t>(x - job.dstBounds.x1) * 4;
                if (exact_int) {
                    const float *p = fetch_pixel_clamped(job.srcBase, job.srcRowBytes, x + static_cast<int>(near_s), y, job.srcBounds);
                    std::memcpy(dstPx, p, sizeof(float) * 4);
                    continue;
                }
                float sx = static_cast<float>(x) + row_shift;
                int ix = static_cast<int>(std::floor(sx));
                float fx = sx - static_cast<float>(ix);

                const float *p0 = fetch_pixel_clamped(job.srcBase, job.srcRowBytes, ix - 1, y, job.srcBounds);
                const float *p1 = fetch_pixel_clamped(job.srcBase, job.srcRowBytes, ix, y, job.srcBounds);
                const float *p2 = fetch_pixel_clamped(job.srcBase, job.srcRowBytes, ix + 1, y, job.srcBounds);
                const float *p3 = fetch_pixel_clamped(job.srcBase, job.srcRowBytes, ix + 2, y, job.srcBounds);

                float span = std::max(
                    std::fabs(p2[0] - p1[0]),
                    std::max(std::fabs(p2[1] - p1[1]), std::fabs(p2[2] - p1[2]))
                );
                float ew = smoothstep_f(0.015f, 0.055f, span);
                float w_cr[4], w_mn[4], wx[4];
                catmull_rom_4(fx, w_cr);
                mitchell_4(fx, w_mn);
                for (int k = 0; k < 4; ++k) wx[k] = w_mn[k] + ew * (w_cr[k] - w_mn[k]);

                for (int c = 0; c < 4; ++c) {
                    float val = wx[0] * p0[c] + wx[1] * p1[c] + wx[2] * p2[c] + wx[3] * p3[c];
                    if (job.ar_f > 0.0f) {
                        float lo = std::min(p1[c], p2[c]);
                        float hi = std::max(p1[c], p2[c]);
                        float clamped = std::max(lo, std::min(hi, val));
                        float ar_eff = 1.0f + ew * (job.ar_f - 1.0f);
                        val = val + ar_eff * (clamped - val);
                    }
                    dstPx[c] = val;
                }
            }
            continue;
        }

        float y_zoom = (static_cast<float>(y) - job.cy) * job.inv_zoom + job.cy;
        int row_idx = static_cast<int>(std::round(y_zoom)) - job.srcBounds.y1;
        float yn = (y_zoom - job.cy) * job.inv_h;
        float h_shift_x = job.portrait_axis ? 0.0f : (job.skew_x_px * yn + job.quad_x_px * (yn * yn - 0.083333f));
        float h_shift_y = job.portrait_axis ? 0.0f : (job.skew_y_px * yn + job.quad_y_px * (yn * yn - 0.083333f));

        for (int x = job.win.x1; x < job.win.x2; ++x) {
            float *dstPx = dstRow + static_cast<ptrdiff_t>(x - job.dstBounds.x1) * 4;
            float x_zoom = (static_cast<float>(x) - job.cx) * job.inv_zoom + job.cx;
            float sx, sy;
            if (job.use_gyro_3d) {
                project_gyro_pixel(job, row_idx, x_zoom, y_zoom, sx, sy);
            } else if (job.portrait_axis) {
                float xn = (x_zoom - job.cx) * job.inv_w;
                float v_shift_y = job.skew_x_px * xn + job.quad_x_px * (xn * xn - 0.083333f);
                float v_shift_x = job.skew_y_px * xn + job.quad_y_px * (xn * xn - 0.083333f);
                sx = x_zoom + v_shift_x;
                sy = y_zoom + v_shift_y;
            } else {
                sx = x_zoom + h_shift_x;
                sy = y_zoom + h_shift_y;
            }
            sample_2d_adaptive(job.srcBase, job.srcRowBytes, job.srcBounds, sx, sy, job.ar_f, dstPx);
        }
    }
}

/* ============================================================================
 * OpenFX Parameter & Action Definitions
 * ============================================================================ */

static OfxStatus action_load() {
    if (!gHost) return kOfxStatFailed;
    gPropSuite = static_cast<const OfxPropertySuiteV1 *>(gHost->fetchSuite(gHost->host, kOfxPropertySuite, 1));
    gEffectSuite = static_cast<const OfxImageEffectSuiteV1 *>(gHost->fetchSuite(gHost->host, kOfxImageEffectSuite, 1));
    gParamSuite = static_cast<const OfxParameterSuiteV1 *>(gHost->fetchSuite(gHost->host, kOfxParameterSuite, 1));
    gThreadSuite = static_cast<const OfxMultiThreadSuiteV1 *>(gHost->fetchSuite(gHost->host, kOfxMultiThreadSuite, 1));
    return (gPropSuite && gEffectSuite && gParamSuite) ? kOfxStatOK : kOfxStatFailed;
}

static OfxStatus action_describe(OfxImageEffectHandle effect) {
    OfxPropertySetHandle props = nullptr;
    gEffectSuite->getPropertySet(effect, &props);
    gPropSuite->propSetString(props, kOfxPropLabel, 0, "UnJello Rolling Shutter");
    gPropSuite->propSetString(props, kOfxPropShortLabel, 0, "UnJello");
    gPropSuite->propSetString(props, kOfxPropLongLabel, 0, "UnJello Rolling Shutter Repair v2.0 (Auto Temporal / 3D Gyro / Manual)");
    gPropSuite->propSetString(props, kOfxImageEffectPropGrouping, 0, "UnJello");
    gPropSuite->propSetString(props, kOfxImageEffectPropSupportedContexts, 0, kOfxImageEffectContextFilter);
    gPropSuite->propSetString(props, kOfxImageEffectPropSupportedPixelDepths, 0, kOfxBitDepthFloat);
    gPropSuite->propSetInt(props, kOfxImageEffectPropTemporalClipAccess, 0, 1);
    return kOfxStatOK;
}

static void define_double_param(
    OfxParamSetHandle paramSet,
    const char *name,
    const char *label,
    double def_val,
    double min_val,
    double max_val
) {
    OfxPropertySetHandle props = nullptr;
    gParamSuite->paramDefine(paramSet, kOfxParamTypeDouble, name, &props);
    if (props) {
        gPropSuite->propSetString(props, kOfxPropLabel, 0, label);
        gPropSuite->propSetDouble(props, kOfxParamPropDefault, 0, def_val);
        gPropSuite->propSetDouble(props, kOfxParamPropMin, 0, min_val);
        gPropSuite->propSetDouble(props, kOfxParamPropMax, 0, max_val);
        gPropSuite->propSetDouble(props, kOfxParamPropDisplayMin, 0, min_val);
        gPropSuite->propSetDouble(props, kOfxParamPropDisplayMax, 0, max_val);
    }
}

static void define_bool_param(OfxParamSetHandle paramSet, const char *name, const char *label, int def_val) {
    OfxPropertySetHandle props = nullptr;
    gParamSuite->paramDefine(paramSet, kOfxParamTypeBoolean, name, &props);
    if (props) {
        gPropSuite->propSetString(props, kOfxPropLabel, 0, label);
        gPropSuite->propSetInt(props, kOfxParamPropDefault, 0, def_val);
    }
}

static void define_choice_param(
    OfxParamSetHandle paramSet,
    const char *name,
    const char *label,
    int def_val,
    std::initializer_list<const char *> options
) {
    OfxPropertySetHandle props = nullptr;
    gParamSuite->paramDefine(paramSet, kOfxParamTypeChoice, name, &props);
    if (props) {
        gPropSuite->propSetString(props, kOfxPropLabel, 0, label);
        gPropSuite->propSetInt(props, kOfxParamPropDefault, 0, def_val);
        int idx = 0;
        for (const char *opt : options) {
            gPropSuite->propSetString(props, kOfxParamPropChoiceOption, idx++, opt);
        }
    }
}

static OfxStatus action_describe_in_context(OfxImageEffectHandle effect) {
    OfxPropertySetHandle srcProps = nullptr;
    OfxPropertySetHandle dstProps = nullptr;
    gEffectSuite->clipDefine(effect, "Source", &srcProps);
    gEffectSuite->clipDefine(effect, "Output", &dstProps);
    if (srcProps) gPropSuite->propSetString(srcProps, kOfxImageEffectPropSupportedComponents, 0, kOfxImageComponentRGBA);
    if (dstProps) gPropSuite->propSetString(dstProps, kOfxImageEffectPropSupportedComponents, 0, kOfxImageComponentRGBA);

    OfxParamSetHandle paramSet = nullptr;
    gEffectSuite->getParamSet(effect, &paramSet);
    if (paramSet) {
        define_choice_param(
            paramSet, "solver_mode", "Solver Mode", 0,
            {"Auto Optical Motion (t-1, t, t+1)", "Gyro / Track File (CSV / GCSV)", "Manual Precision"}
        );
        define_double_param(paramSet, "readout_ms", "Sensor Readout Time (ms)", 18.0, 0.0, 100.0);

        OfxPropertySetHandle strProps = nullptr;
        gParamSuite->paramDefine(paramSet, kOfxParamTypeString, "track_file", &strProps);
        if (strProps) {
            gPropSuite->propSetString(strProps, kOfxPropLabel, 0, "Gyro / Track File (.csv / .gcsv)");
            gPropSuite->propSetString(strProps, kOfxParamPropStringMode, 0, kOfxParamStringIsFilePath);
            gPropSuite->propSetString(strProps, kOfxParamPropDefault, 0, "");
        }

        define_double_param(paramSet, "fov_deg", "Horizontal FOV (deg, Gyro Mode)", 60.0, 10.0, 160.0);
        define_choice_param(paramSet, "gyro_axis_order", "Gyro Axis Order", 0, {"XYZ", "YXZ", "ZXY", "XZY", "YZX", "ZYX"});
        define_bool_param(paramSet, "invert_gx", "Invert Gyro X (Pitch)", 0);
        define_bool_param(paramSet, "invert_gy", "Invert Gyro Y (Yaw)", 0);
        define_bool_param(paramSet, "invert_gz", "Invert Gyro Z (Roll)", 0);
        define_double_param(paramSet, "gyro_offset_ms", "Gyro Time Offset (ms)", 0.0, -500.0, 500.0);
        define_double_param(paramSet, "lens_k1", "Radial Lens Distortion k1", 0.0, -0.6, 0.6);

        define_double_param(paramSet, "skew_strength", "Manual / Trim Skew (px/height)", 0.0, -400.0, 400.0);
        define_double_param(paramSet, "wobble_quad", "Manual / Trim Curvature (px)", 0.0, -200.0, 200.0);
        define_bool_param(paramSet, "auto_crop_zoom", "Auto Safe Edge Zoom (Zero Clamp)", 1);
        define_double_param(paramSet, "zoom_crop", "Extra Manual Zoom", 1.0, 1.0, 1.5);
        define_bool_param(paramSet, "vertical_mode", "Portrait 9:16 Readout Axis", 0);
        define_double_param(paramSet, "antiring_noise_guard", "Noise & Anti-Ringing Guard", 0.9, 0.0, 1.0);
    }
    return kOfxStatOK;
}

static OfxStatus action_create_instance(OfxImageEffectHandle effect) {
    OfxPropertySetHandle props = nullptr;
    if (gEffectSuite->getPropertySet(effect, &props) == kOfxStatOK && props) {
        auto *cache = new InstanceCache();
        gPropSuite->propSetPointer(props, kOfxPropInstanceData, 0, cache);
    }
    return kOfxStatOK;
}

static OfxStatus action_destroy_instance(OfxImageEffectHandle effect) {
    OfxPropertySetHandle props = nullptr;
    if (gEffectSuite->getPropertySet(effect, &props) == kOfxStatOK && props) {
        void *ptr = nullptr;
        if (gPropSuite->propGetPointer(props, kOfxPropInstanceData, 0, &ptr) == kOfxStatOK && ptr) {
            delete static_cast<InstanceCache *>(ptr);
            gPropSuite->propSetPointer(props, kOfxPropInstanceData, 0, nullptr);
        }
    }
    return kOfxStatOK;
}

static OfxStatus action_get_frames_needed(
    OfxImageEffectHandle effect,
    OfxPropertySetHandle inArgs,
    OfxPropertySetHandle outArgs
) {
    OfxTime time = 0.0;
    gPropSuite->propGetDouble(inArgs, kOfxPropTime, 0, &time);

    int solver_mode = 0;
    OfxParamSetHandle paramSet = nullptr;
    if (gEffectSuite->getParamSet(effect, &paramSet) == kOfxStatOK && paramSet) {
        OfxParamHandle p_mode = nullptr;
        if (gParamSuite->paramGetHandle(paramSet, "solver_mode", &p_mode, nullptr) == kOfxStatOK && p_mode) {
            gParamSuite->paramGetValueAtTime(p_mode, time, &solver_mode);
        }
    }

    double range[2] = {time, time};
    if (solver_mode == 0) {
        range[0] = std::max(0.0, time - 1.0);
        range[1] = time + 1.0;
    }
    if (outArgs) {
        gPropSuite->propSetDoubleN(outArgs, "OfxImageClipPropFrameRange_Source", 2, range);
    }
    return kOfxStatOK;
}

static double get_double_param(OfxParamSetHandle ps, const char *name, OfxTime t, double def_val) {
    OfxParamHandle h = nullptr;
    double v = def_val;
    if (ps && gParamSuite->paramGetHandle(ps, name, &h, nullptr) == kOfxStatOK && h) {
        gParamSuite->paramGetValueAtTime(h, t, &v);
    }
    return v;
}

static int get_int_param(OfxParamSetHandle ps, const char *name, OfxTime t, int def_val) {
    OfxParamHandle h = nullptr;
    int v = def_val;
    if (ps && gParamSuite->paramGetHandle(ps, name, &h, nullptr) == kOfxStatOK && h) {
        gParamSuite->paramGetValueAtTime(h, t, &v);
    }
    return v;
}

static std::string get_string_param(OfxParamSetHandle ps, const char *name, OfxTime t) {
    OfxParamHandle h = nullptr;
    char *s = nullptr;
    if (ps && gParamSuite->paramGetHandle(ps, name, &h, nullptr) == kOfxStatOK && h) {
        if (gParamSuite->paramGetValueAtTime(h, t, &s) == kOfxStatOK && s) {
            return std::string(s);
        }
    }
    return {};
}

static OfxStatus action_render(OfxImageEffectHandle effect, OfxPropertySetHandle inArgs) {
    OfxTime time = 0.0;
    OfxRectI win = {0, 0, 0, 0};
    gPropSuite->propGetDouble(inArgs, kOfxPropTime, 0, &time);
    gPropSuite->propGetIntN(inArgs, kOfxImageEffectPropRenderWindow, 4, &win.x1);

    OfxParamSetHandle paramSet = nullptr;
    gEffectSuite->getParamSet(effect, &paramSet);

    const int solver_mode = get_int_param(paramSet, "solver_mode", time, 0);
    const double readout_ms = get_double_param(paramSet, "readout_ms", time, 18.0);
    const std::string track_file = get_string_param(paramSet, "track_file", time);
    const double fov_deg = get_double_param(paramSet, "fov_deg", time, 60.0);
    const int gyro_order = get_int_param(paramSet, "gyro_axis_order", time, 0);
    const int inv_gx = get_int_param(paramSet, "invert_gx", time, 0);
    const int inv_gy = get_int_param(paramSet, "invert_gy", time, 0);
    const int inv_gz = get_int_param(paramSet, "invert_gz", time, 0);
    const double gyro_offset_ms = get_double_param(paramSet, "gyro_offset_ms", time, 0.0);
    const double lens_k1 = get_double_param(paramSet, "lens_k1", time, 0.0);
    const double manual_skew = get_double_param(paramSet, "skew_strength", time, 0.0);
    const double manual_quad = get_double_param(paramSet, "wobble_quad", time, 0.0);
    const int auto_zoom = get_int_param(paramSet, "auto_crop_zoom", time, 1);
    const double manual_zoom = get_double_param(paramSet, "zoom_crop", time, 1.0);
    const int portrait_flag = get_int_param(paramSet, "vertical_mode", time, 0);
    const double antiring = get_double_param(paramSet, "antiring_noise_guard", time, 0.9);

    OfxImageClipHandle srcClip = nullptr, dstClip = nullptr;
    OfxPropertySetHandle srcClipProps = nullptr;
    gEffectSuite->clipGetHandle(effect, "Source", &srcClip, &srcClipProps);
    gEffectSuite->clipGetHandle(effect, "Output", &dstClip, nullptr);

    double fps = 25.0;
    if (srcClipProps) {
        double f_tmp = 0.0;
        if (gPropSuite->propGetDouble(srcClipProps, kOfxImageEffectPropFrameRate, 0, &f_tmp) == kOfxStatOK && f_tmp > 1.0) {
            fps = f_tmp;
        }
    }

    OfxPropertySetHandle srcImg = nullptr, dstImg = nullptr;
    if (gEffectSuite->clipGetImage(srcClip, time, nullptr, &srcImg) != kOfxStatOK) return kOfxStatFailed;
    if (gEffectSuite->clipGetImage(dstClip, time, nullptr, &dstImg) != kOfxStatOK) {
        gEffectSuite->clipReleaseImage(srcImg);
        return kOfxStatFailed;
    }

    void *srcPtr = nullptr, *dstPtr = nullptr;
    int srcRowBytes = 0, dstRowBytes = 0;
    OfxRectI srcBounds = {0, 0, 0, 0}, dstBounds = {0, 0, 0, 0};

    gPropSuite->propGetPointer(srcImg, kOfxImagePropData, 0, &srcPtr);
    gPropSuite->propGetInt(srcImg, kOfxImagePropRowBytes, 0, &srcRowBytes);
    gPropSuite->propGetIntN(srcImg, kOfxImagePropBounds, 4, &srcBounds.x1);

    gPropSuite->propGetPointer(dstImg, kOfxImagePropData, 0, &dstPtr);
    gPropSuite->propGetInt(dstImg, kOfxImagePropRowBytes, 0, &dstRowBytes);
    gPropSuite->propGetIntN(dstImg, kOfxImagePropBounds, 4, &dstBounds.x1);

    const auto *srcBase = static_cast<const unsigned char *>(srcPtr);
    auto *dstBase = static_cast<unsigned char *>(dstPtr);
    const int full_w = std::max(1, srcBounds.x2 - srcBounds.x1);
    const int full_h = std::max(1, srcBounds.y2 - srcBounds.y1);

    RenderJob job{};
    job.effect = effect;
    job.srcBase = srcBase;
    job.dstBase = dstBase;
    job.srcRowBytes = srcRowBytes;
    job.dstRowBytes = dstRowBytes;
    job.srcBounds = srcBounds;
    job.dstBounds = dstBounds;
    job.win = win;
    job.cx = 0.5f * static_cast<float>(srcBounds.x1 + srcBounds.x2 - 1);
    job.cy = 0.5f * static_cast<float>(srcBounds.y1 + srcBounds.y2 - 1);
    job.inv_w = 1.0f / static_cast<float>(full_w);
    job.inv_h = 1.0f / static_cast<float>(full_h);
    job.ar_f = std::max(0.0f, std::min(1.0f, static_cast<float>(antiring)));
    job.portrait_axis = (portrait_flag != 0);
    job.use_gyro_3d = false;
    job.skew_x_px = static_cast<float>(manual_skew);
    job.quad_x_px = static_cast<float>(manual_quad);
    job.skew_y_px = 0.0f;
    job.quad_y_px = 0.0f;
    job.lens_k1 = static_cast<float>(lens_k1);

    // ---- Mode 0: Auto Multi-Frame Optical Motion (t-1, t, t+1) ----
    if (solver_mode == 0 && readout_ms > 0.01) {
        LumaProxy p_curr = build_luma_proxy(srcBase, srcRowBytes, srcBounds);
        const float sx_scale = static_cast<float>(full_w) / static_cast<float>(p_curr.w);
        const float sy_scale = static_cast<float>(full_h) / static_cast<float>(p_curr.h);

        MotionVec m_bwd{}, m_fwd{};
        OfxPropertySetHandle prevImg = nullptr, nextImg = nullptr;
        if (time >= 1.0 && gEffectSuite->clipGetImage(srcClip, time - 1.0, nullptr, &prevImg) == kOfxStatOK && prevImg) {
            void *pPtr = nullptr;
            int pRB = 0;
            OfxRectI pB = {0, 0, 0, 0};
            gPropSuite->propGetPointer(prevImg, kOfxImagePropData, 0, &pPtr);
            gPropSuite->propGetInt(prevImg, kOfxImagePropRowBytes, 0, &pRB);
            gPropSuite->propGetIntN(prevImg, kOfxImagePropBounds, 4, &pB.x1);
            if (pPtr) {
                LumaProxy p_prev = build_luma_proxy(static_cast<const unsigned char *>(pPtr), pRB, pB);
                m_bwd = estimate_robust_global_motion(p_curr, p_prev);
            }
            gEffectSuite->clipReleaseImage(prevImg);
        }
        if (gEffectSuite->clipGetImage(srcClip, time + 1.0, nullptr, &nextImg) == kOfxStatOK && nextImg) {
            void *nPtr = nullptr;
            int nRB = 0;
            OfxRectI nB = {0, 0, 0, 0};
            gPropSuite->propGetPointer(nextImg, kOfxImagePropData, 0, &nPtr);
            gPropSuite->propGetInt(nextImg, kOfxImagePropRowBytes, 0, &nRB);
            gPropSuite->propGetIntN(nextImg, kOfxImagePropBounds, 4, &nB.x1);
            if (nPtr) {
                LumaProxy p_next = build_luma_proxy(static_cast<const unsigned char *>(nPtr), nRB, nB);
                m_fwd = estimate_robust_global_motion(p_curr, p_next);
            }
            gEffectSuite->clipReleaseImage(nextImg);
        }

        float vx = 0.0f, vy = 0.0f, ax = 0.0f, ay = 0.0f;
        if (m_bwd.valid && m_fwd.valid) {
            vx = 0.5f * (m_fwd.dx - m_bwd.dx) * sx_scale;
            vy = 0.5f * (m_fwd.dy - m_bwd.dy) * sy_scale;
            ax = (m_fwd.dx + m_bwd.dx) * sx_scale;
            ay = (m_fwd.dy + m_bwd.dy) * sy_scale;
        } else if (m_fwd.valid) {
            vx = m_fwd.dx * sx_scale;
            vy = m_fwd.dy * sy_scale;
        } else if (m_bwd.valid) {
            vx = -m_bwd.dx * sx_scale;
            vy = -m_bwd.dy * sy_scale;
        }

        // OpenFX bottom-up image coordinates vs camera top-to-bottom sensor readout:
        // In OFX, y increases UPWARD (bottom=y1, top=y2-1), whereas CMOS scans TOP-to-BOTTOM.
        // We check row_bytes sign or treat standard top-to-bottom scan via negative yn when row_bytes > 0?
        // Note: Standard OFX image buffer has y=y1 at bottom of image, so top of image is y=y2-1 -> tau(top)=-duty/2!
        // Therefore tau(y) = -duty * ((y - cy) / H) when rowBytes > 0 (OFX bottom-up), and +duty * yn if rowBytes < 0!
        const float y_scan_sign = (srcRowBytes >= 0) ? -1.0f : 1.0f;
        const float duty = static_cast<float>((readout_ms / 1000.0) * fps);
        job.skew_x_px += y_scan_sign * vx * duty;
        job.quad_x_px += 0.5f * ax * duty * duty;
        job.skew_y_px += y_scan_sign * vy * duty;
        job.quad_y_px += 0.5f * ay * duty * duty;
    }

    // ---- Mode 1: Gyro 3D SO(3) SLERP or UnJello Motion Track CSV ----
    if (solver_mode == 1 && !track_file.empty()) {
        OfxPropertySetHandle instProps = nullptr;
        void *cachePtr = nullptr;
        if (gEffectSuite->getPropertySet(effect, &instProps) == kOfxStatOK && instProps) {
            gPropSuite->propGetPointer(instProps, kOfxPropInstanceData, 0, &cachePtr);
        }
        InstanceCache local_fallback;
        InstanceCache &cache = cachePtr ? *static_cast<InstanceCache *>(cachePtr) : local_fallback;
        reload_track_if_needed(cache, track_file, gyro_order, inv_gx, inv_gy, inv_gz);

        if (cache.kind == LoadedTrackKind::UnJello2D) {
            double sk = 0.0, qd = 0.0;
            sample_2d_track(cache, time / fps, sk, qd);
            const float y_scan_sign = (srcRowBytes >= 0) ? -1.0f : 1.0f;
            job.skew_x_px += y_scan_sign * static_cast<float>(sk);
            job.quad_x_px += static_cast<float>(qd);
        } else if (cache.kind == LoadedTrackKind::Gyro3D && readout_ms > 0.01) {
            double half_fov = std::max(5.0, std::min(80.0, fov_deg * 0.5)) * (kPi / 180.0);
            job.fx_px = static_cast<float>(0.5 * static_cast<double>(full_w) / std::tan(half_fov));
            double readout_sec = readout_ms / 1000.0;
            double t_center = (time + 0.5) / fps + (gyro_offset_ms / 1000.0);
            Mat3 R_c = quat_to_mat3(sample_gyro_quat(cache, t_center));
            const double y_scan_sign = (srcRowBytes >= 0) ? -1.0 : 1.0;

            job.row_R_rel.resize(static_cast<size_t>(full_h));
            for (int r = 0; r < full_h; ++r) {
                double yn = (static_cast<double>(r) / std::max(1, full_h - 1)) - 0.5;
                double t_row = t_center + y_scan_sign * yn * readout_sec;
                Mat3 R_y = quat_to_mat3(sample_gyro_quat(cache, t_row));
                job.row_R_rel[static_cast<size_t>(r)] = mat3_mul_T_left(R_y, R_c);
            }
            job.use_gyro_3d = true;
        }
    }

    // Compute Auto Safe-Zoom so zero out-of-bounds clamping smears appear on edges
    float required_zoom = 1.0f;
    if (auto_zoom) {
        if (job.use_gyro_3d) {
            float max_oob_x = 0.0f, max_oob_y = 0.0f;
            const int sample_rows[5] = {0, full_h / 4, full_h / 2, (3 * full_h) / 4, full_h - 1};
            const int sample_cols[3] = {srcBounds.x1, static_cast<int>(job.cx), srcBounds.x2 - 1};
            for (int r : sample_rows) {
                float yf = static_cast<float>(srcBounds.y1 + r);
                for (int x : sample_cols) {
                    float sx = 0.0f, sy = 0.0f;
                    project_gyro_pixel(job, r, static_cast<float>(x), yf, sx, sy);
                    if (sx < srcBounds.x1) max_oob_x = std::max(max_oob_x, srcBounds.x1 - sx);
                    if (sx > srcBounds.x2 - 1) max_oob_x = std::max(max_oob_x, sx - (srcBounds.x2 - 1));
                    if (sy < srcBounds.y1) max_oob_y = std::max(max_oob_y, srcBounds.y1 - sy);
                    if (sy > srcBounds.y2 - 1) max_oob_y = std::max(max_oob_y, sy - (srcBounds.y2 - 1));
                }
            }
            float zx = (full_w > 2.0f * max_oob_x + 4.0f) ? (full_w / (full_w - 2.0f * max_oob_x - 2.0f)) : 1.25f;
            float zy = (full_h > 2.0f * max_oob_y + 4.0f) ? (full_h / (full_h - 2.0f * max_oob_y - 2.0f)) : 1.25f;
            required_zoom = std::min(1.5f, std::max(zx, zy));
        } else {
            float max_dx = 0.5f * std::fabs(job.skew_x_px) + 0.17f * std::fabs(job.quad_x_px);
            float max_dy = 0.5f * std::fabs(job.skew_y_px) + 0.17f * std::fabs(job.quad_y_px);
            if (max_dx > 0.5f || max_dy > 0.5f) {
                float zx = (full_w > 2.0f * max_dx + 4.0f) ? (full_w / (full_w - 2.0f * max_dx - 1.0f)) : 1.25f;
                float zy = (full_h > 2.0f * max_dy + 4.0f) ? (full_h / (full_h - 2.0f * max_dy - 1.0f)) : 1.25f;
                required_zoom = std::min(1.5f, std::max(zx, zy));
            }
        }
    }

    const float total_zoom = std::max(1.0f, static_cast<float>(manual_zoom) * required_zoom);
    job.inv_zoom = 1.0f / total_zoom;

    unsigned int n_cpus = 1;
    if (gThreadSuite && gThreadSuite->multiThread && gThreadSuite->multiThreadNumCPUs) {
        gThreadSuite->multiThreadNumCPUs(&n_cpus);
        n_cpus = std::max(1u, std::min(n_cpus, static_cast<unsigned int>(std::max(1, win.y2 - win.y1))));
        gThreadSuite->multiThread(render_slice_worker, n_cpus, &job);
    } else {
        render_slice_worker(0, 1, &job);
    }

    gEffectSuite->clipReleaseImage(srcImg);
    gEffectSuite->clipReleaseImage(dstImg);
    return kOfxStatOK;
}

static OfxStatus plugin_main_entry(
    const char *action,
    const void *handle,
    OfxPropertySetHandle inArgs,
    OfxPropertySetHandle outArgs
) {
    auto effect = const_cast<OfxImageEffectHandle>(static_cast<const OfxImageEffectStruct *>(handle));
    if (std::strcmp(action, kOfxActionLoad) == 0) return action_load();
    if (std::strcmp(action, kOfxActionUnload) == 0) return kOfxStatOK;
    if (std::strcmp(action, kOfxActionDescribe) == 0) return action_describe(effect);
    if (std::strcmp(action, kOfxImageEffectActionDescribeInContext) == 0) return action_describe_in_context(effect);
    if (std::strcmp(action, kOfxActionCreateInstance) == 0) return action_create_instance(effect);
    if (std::strcmp(action, kOfxActionDestroyInstance) == 0) return action_destroy_instance(effect);
    if (std::strcmp(action, kOfxImageEffectActionGetFramesNeeded) == 0) return action_get_frames_needed(effect, inArgs, outArgs);
    if (std::strcmp(action, kOfxImageEffectActionRender) == 0) return action_render(effect, inArgs);
    return kOfxStatReplyDefault;
}

static void plugin_set_host(OfxHost *host) {
    gHost = host;
}

static OfxPlugin gPlugin = {
    kOfxImageEffectPluginApi,
    kOfxImageEffectPluginApiVersion,
    "org.unjello.rollingshutter",
    2,
    0,
    plugin_set_host,
    plugin_main_entry,
};

extern "C" {
OFX_EXPORT int OfxGetNumberOfPlugins(void) {
    return 1;
}

OFX_EXPORT OfxPlugin *OfxGetPlugin(int nth) {
    return (nth == 0) ? &gPlugin : nullptr;
}
}
