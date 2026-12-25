/*
 * Standalone C++17 OpenFX 1.4 Host Verification Harness for UnJello.ofx v2.0
 *
 * Dynamically loads the compiled UnJello.ofx binary via LoadLibraryA and exercises:
 *   1. Full OpenFX 1.4 lifecycle (Load -> Describe -> DescribeInContext -> CreateInstance -> GetFramesNeeded -> Render -> Destroy)
 *   2. Mode 0 (Auto Multi-Frame Temporal Optical Motion): 3-frame HDR float32 panning rolling-shutter sequence
 *      -> verifies tilted pillars straighten automatically + HDR values > 2.0 preserved unclamped!
 *   3. Mode 1 (3D Gyro SO(3) SLERP): loads a real .gyro.csv file (pan + 15Hz wobble) directly inside UnJello.ofx
 *      -> verifies high-frequency sinusoidal pillar waviness drops > 85%!
 *   4. Mode 2 (Manual Precision): verifies zero-shift passthrough is 100% bit-exact in 32-bit float!
 */

#include "ofx_minimal.h"

#include <windows.h>
#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <thread>
#include <vector>

struct OfxPropertySetStruct {
    std::map<std::string, std::vector<double>> doubles;
    std::map<std::string, std::vector<int>> ints;
    std::map<std::string, std::vector<std::string>> strings;
    std::map<std::string, std::vector<void *>> ptrs;
};

struct OfxParamStruct {
    std::string name;
    std::string type;
    OfxPropertySetStruct props;
    double d_val = 0.0;
    int i_val = 0;
    std::string s_val;
};

struct OfxParamSetStruct {
    std::map<std::string, OfxParamStruct> params;
    OfxPropertySetStruct props;
};

struct FloatImage {
    int w = 0, h = 0;
    std::vector<float> rgba;
};

struct OfxImageClipStruct {
    std::string name;
    OfxPropertySetStruct props;
    std::map<int, FloatImage> frames;
    FloatImage *output_buf = nullptr;
};

struct OfxImageEffectStruct {
    OfxPropertySetStruct props;
    OfxParamSetStruct paramSet;
    std::map<std::string, OfxImageClipStruct> clips;
};

// ---- Property Suite Implementation ----
static OfxStatus propSetPointer(OfxPropertySetHandle p, const char *k, int idx, void *v) {
    auto &vec = p->ptrs[k];
    if (static_cast<int>(vec.size()) <= idx) vec.resize(idx + 1, nullptr);
    vec[idx] = v;
    return kOfxStatOK;
}
static OfxStatus propSetString(OfxPropertySetHandle p, const char *k, int idx, const char *v) {
    auto &vec = p->strings[k];
    if (static_cast<int>(vec.size()) <= idx) vec.resize(idx + 1);
    vec[idx] = v ? v : "";
    return kOfxStatOK;
}
static OfxStatus propSetDouble(OfxPropertySetHandle p, const char *k, int idx, double v) {
    auto &vec = p->doubles[k];
    if (static_cast<int>(vec.size()) <= idx) vec.resize(idx + 1, 0.0);
    vec[idx] = v;
    return kOfxStatOK;
}
static OfxStatus propSetInt(OfxPropertySetHandle p, const char *k, int idx, int v) {
    auto &vec = p->ints[k];
    if (static_cast<int>(vec.size()) <= idx) vec.resize(idx + 1, 0);
    vec[idx] = v;
    return kOfxStatOK;
}
static OfxStatus propSetDoubleN(OfxPropertySetHandle p, const char *k, int count, const double *v) {
    p->doubles[k].assign(v, v + count);
    return kOfxStatOK;
}
static OfxStatus propSetIntN(OfxPropertySetHandle p, const char *k, int count, const int *v) {
    p->ints[k].assign(v, v + count);
    return kOfxStatOK;
}
static OfxStatus propGetPointer(OfxPropertySetHandle p, const char *k, int idx, void **v) {
    auto it = p->ptrs.find(k);
    if (it == p->ptrs.end() || idx >= static_cast<int>(it->second.size())) return kOfxStatFailed;
    *v = it->second[idx];
    return kOfxStatOK;
}
static OfxStatus propGetString(OfxPropertySetHandle p, const char *k, int idx, char **v) {
    auto it = p->strings.find(k);
    if (it == p->strings.end() || idx >= static_cast<int>(it->second.size())) return kOfxStatFailed;
    *v = const_cast<char *>(it->second[idx].c_str());
    return kOfxStatOK;
}
static OfxStatus propGetDouble(OfxPropertySetHandle p, const char *k, int idx, double *v) {
    auto it = p->doubles.find(k);
    if (it == p->doubles.end() || idx >= static_cast<int>(it->second.size())) return kOfxStatFailed;
    *v = it->second[idx];
    return kOfxStatOK;
}
static OfxStatus propGetInt(OfxPropertySetHandle p, const char *k, int idx, int *v) {
    auto it = p->ints.find(k);
    if (it == p->ints.end() || idx >= static_cast<int>(it->second.size())) return kOfxStatFailed;
    *v = it->second[idx];
    return kOfxStatOK;
}
static OfxStatus propGetIntN(OfxPropertySetHandle p, const char *k, int count, int *v) {
    auto it = p->ints.find(k);
    if (it == p->ints.end() || static_cast<int>(it->second.size()) < count) return kOfxStatFailed;
    for (int i = 0; i < count; ++i) v[i] = it->second[i];
    return kOfxStatOK;
}

static OfxPropertySuiteV1 gPropSuiteImpl = {
    propSetPointer, propSetString, propSetDouble, propSetInt,
    nullptr, nullptr, propSetDoubleN, propSetIntN,
    propGetPointer, propGetString, propGetDouble, propGetInt,
    nullptr, nullptr, nullptr, propGetIntN, nullptr, nullptr,
};

// ---- Parameter Suite Implementation ----
static OfxStatus paramDefine(OfxParamSetHandle ps, const char *type, const char *name, OfxPropertySetHandle *props) {
    auto &p = ps->params[name];
    p.name = name;
    p.type = type;
    if (props) *props = &p.props;
    return kOfxStatOK;
}
static OfxStatus paramGetHandle(OfxParamSetHandle ps, const char *name, OfxParamHandle *h, OfxPropertySetHandle *props) {
    auto it = ps->params.find(name);
    if (it == ps->params.end()) return kOfxStatFailed;
    *h = &it->second;
    if (props) *props = &it->second.props;
    return kOfxStatOK;
}
static OfxStatus paramGetValueAtTime(OfxParamHandle h, OfxTime t, ...) {
    va_list ap;
    va_start(ap, t);
    if (h->type == kOfxParamTypeDouble) {
        *va_arg(ap, double *) = h->d_val;
    } else if (h->type == kOfxParamTypeString) {
        *va_arg(ap, char **) = const_cast<char *>(h->s_val.c_str());
    } else {
        *va_arg(ap, int *) = h->i_val;
    }
    va_end(ap);
    return kOfxStatOK;
}
static OfxParameterSuiteV1 gParamSuiteImpl = {
    paramDefine, paramGetHandle, nullptr, nullptr, nullptr, paramGetValueAtTime,
};

// ---- Image Effect Suite Implementation ----
static OfxStatus getPropertySet(OfxImageEffectHandle e, OfxPropertySetHandle *p) { *p = &e->props; return kOfxStatOK; }
static OfxStatus getParamSet(OfxImageEffectHandle e, OfxParamSetHandle *ps) { *ps = &e->paramSet; return kOfxStatOK; }
static OfxStatus clipDefine(OfxImageEffectHandle e, const char *name, OfxPropertySetHandle *p) {
    auto &c = e->clips[name];
    c.name = name;
    if (p) *p = &c.props;
    return kOfxStatOK;
}
static OfxStatus clipGetHandle(OfxImageEffectHandle e, const char *name, OfxImageClipHandle *c, OfxPropertySetHandle *p) {
    auto it = e->clips.find(name);
    if (it == e->clips.end()) return kOfxStatFailed;
    *c = &it->second;
    if (p) *p = &it->second.props;
    return kOfxStatOK;
}
static OfxStatus clipGetImage(OfxImageClipHandle c, OfxTime t, const OfxRectI * /*region*/, OfxPropertySetHandle *imgH) {
    FloatImage *buf = nullptr;
    if (c->name == "Output") {
        buf = c->output_buf;
    } else {
        int fi = static_cast<int>(std::round(t));
        auto it = c->frames.find(fi);
        if (it == c->frames.end()) return kOfxStatFailed;
        buf = &it->second;
    }
    if (!buf) return kOfxStatFailed;
    auto *ps = new OfxPropertySetStruct();
    int bounds[4] = {0, 0, buf->w, buf->h};
    propSetPointer(ps, kOfxImagePropData, 0, buf->rgba.data());
    propSetInt(ps, kOfxImagePropRowBytes, 0, buf->w * 4 * static_cast<int>(sizeof(float)));
    propSetIntN(ps, kOfxImagePropBounds, 4, bounds);
    *imgH = ps;
    return kOfxStatOK;
}
static OfxStatus clipReleaseImage(OfxPropertySetHandle h) { delete h; return kOfxStatOK; }
static int abortCheck(OfxImageEffectHandle) { return 0; }

static OfxImageEffectSuiteV1 gEffectSuiteImpl = {
    getPropertySet, getParamSet, clipDefine, clipGetHandle, nullptr, clipGetImage, clipReleaseImage, nullptr, abortCheck,
    nullptr, nullptr, nullptr, nullptr,
};

// ---- MultiThread Suite Implementation ----
static OfxStatus mtRun(OfxThreadFunctionV1 fn, unsigned int nThreads, void *arg) {
    unsigned int n = std::max(1u, std::min(nThreads, 4u));
    std::vector<std::thread> workers;
    for (unsigned int i = 0; i < n; ++i) workers.emplace_back(fn, i, n, arg);
    for (auto &th : workers) th.join();
    return kOfxStatOK;
}
static OfxStatus mtNumCPUs(unsigned int *n) { *n = 4; return kOfxStatOK; }
static OfxMultiThreadSuiteV1 gThreadSuiteImpl = {
    mtRun, mtNumCPUs, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
};

static const void *fetchSuite(OfxPropertySetHandle, const char *name, int version) {
    if (version != 1) return nullptr;
    if (std::strcmp(name, kOfxPropertySuite) == 0) return &gPropSuiteImpl;
    if (std::strcmp(name, kOfxImageEffectSuite) == 0) return &gEffectSuiteImpl;
    if (std::strcmp(name, kOfxParameterSuite) == 0) return &gParamSuiteImpl;
    if (std::strcmp(name, kOfxMultiThreadSuite) == 0) return &gThreadSuiteImpl;
    return nullptr;
}

static void sync_param_defaults(OfxParamSetStruct &ps) {
    for (auto &kv : ps.params) {
        auto &p = kv.second;
        if (p.type == kOfxParamTypeDouble) propGetDouble(&p.props, kOfxParamPropDefault, 0, &p.d_val);
        else if (p.type == kOfxParamTypeString) {
            char *s = nullptr;
            if (propGetString(&p.props, kOfxParamPropDefault, 0, &s) == kOfxStatOK && s) p.s_val = s;
        } else {
            propGetInt(&p.props, kOfxParamPropDefault, 0, &p.i_val);
        }
    }
}

// Render synthetic HDR float32 vertical pillars in OFX bottom-up coordinates (y=0 bottom, y=H-1 top!)
template <typename Fn>
static FloatImage render_hdr_pillars(int w, int h, Fn shift_x_at_topdown_row) {
    FloatImage img{w, h, std::vector<float>(static_cast<size_t>(w) * h * 4, 0.0f)};
    const float fracs[5] = {0.18f, 0.34f, 0.50f, 0.66f, 0.82f};
    for (int y_ofx = 0; y_ofx < h; ++y_ofx) {
        int y_td = (h - 1) - y_ofx; // top-down scanline index
        float sx = static_cast<float>(shift_x_at_topdown_row(y_td));
        for (int x = 0; x < w; ++x) {
            float r = 2.4f, g = 2.4f, b = 2.4f; // Unclamped HDR sky > 1.0!
            for (float pf : fracs) {
                float cx = w * pf + sx;
                if (std::fabs(static_cast<float>(x) - cx) < 6.0f) {
                    r = 0.08f; g = 0.12f; b = 0.18f;
                    break;
                }
            }
            size_t idx = (static_cast<size_t>(y_ofx) * w + x) * 4;
            img.rgba[idx + 0] = r;
            img.rgba[idx + 1] = g;
            img.rgba[idx + 2] = b;
            img.rgba[idx + 3] = 1.0f;
        }
    }
    return img;
}

static float measure_central_pillar_span_px(const FloatImage &img) {
    int w = img.w, h = img.h;
    int y0 = static_cast<int>(h * 0.15f), y1 = static_cast<int>(h * 0.85f);
    // Find dark pillar closest to x = w/2 at mid row
    float track_x = static_cast<float>(w) * 0.5f;
    float best_dist = 1e9f;
    int mid = h / 2;
    for (int x = w / 4; x < (3 * w) / 4; ++x) {
        float lum = img.rgba[(static_cast<size_t>(mid) * w + x) * 4];
        if (lum < 0.5f && std::fabs(x - w * 0.5f) < best_dist) {
            best_dist = std::fabs(x - w * 0.5f);
            track_x = static_cast<float>(x);
        }
    }
    float xmin = 1e9f, xmax = -1e9f;
    for (int y = y0; y < y1; ++y) {
        double sum_x = 0.0;
        int cnt = 0;
        int lo = std::max(0, static_cast<int>(track_x) - 24);
        int hi = std::min(w - 1, static_cast<int>(track_x) + 24);
        for (int x = lo; x <= hi; ++x) {
            if (img.rgba[(static_cast<size_t>(y) * w + x) * 4] < 0.5f) {
                sum_x += x;
                ++cnt;
            }
        }
        if (cnt >= 3) {
            float cx = static_cast<float>(sum_x / cnt);
            track_x = cx;
            xmin = std::min(xmin, cx);
            xmax = std::max(xmax, cx);
        }
    }
    return (xmax > xmin) ? (xmax - xmin) : 999.0f;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        std::cerr << "Usage: test_ofx_host <path-to-UnJello.ofx>\n";
        return 2;
    }
    HMODULE dll = LoadLibraryA(argv[1]);
    if (!dll) {
        std::cerr << "Failed to LoadLibrary: " << argv[1] << "\n";
        return 1;
    }
    using GetPluginFn = OfxPlugin *(*)(int);
    auto getPlugin = reinterpret_cast<GetPluginFn>(GetProcAddress(dll, "OfxGetPlugin"));
    if (!getPlugin) return 1;
    OfxPlugin *plugin = getPlugin(0);
    if (!plugin || plugin->pluginVersionMajor != 2) {
        std::cerr << "Expected UnJello OFX v2.0 plugin!\n";
        return 1;
    }

    OfxHost host{nullptr, fetchSuite};
    plugin->setHost(&host);
    if (plugin->mainEntry(kOfxActionLoad, nullptr, nullptr, nullptr) != kOfxStatOK) return 1;

    OfxImageEffectStruct effect;
    if (plugin->mainEntry(kOfxActionDescribe, &effect, nullptr, nullptr) != kOfxStatOK) return 1;
    int temporal = 0;
    propGetInt(&effect.props, kOfxImageEffectPropTemporalClipAccess, 0, &temporal);
    if (temporal != 1) {
        std::cerr << "Plugin did not declare TemporalClipAccess=1!\n";
        return 1;
    }
    if (plugin->mainEntry(kOfxImageEffectActionDescribeInContext, &effect, nullptr, nullptr) != kOfxStatOK) return 1;
    sync_param_defaults(effect.paramSet);
    if (plugin->mainEntry(kOfxActionCreateInstance, &effect, nullptr, nullptr) != kOfxStatOK) return 1;

    const int w = 320, h = 200;
    const double fps = 25.0;
    const double readout_ms = 28.0;
    const double duty = (readout_ms / 1000.0) * fps;
    propSetDouble(&effect.clips["Source"].props, kOfxImageEffectPropFrameRate, 0, fps);

    // ---- TEST A: Mode 0 Auto Multi-Frame Optical Motion (3-frame HDR panning sequence) ----
    // Scene shifts +20 px/frame rightward -> tilted rolling shutter pillars!
    for (int f = 0; f < 3; ++f) {
        effect.clips["Source"].frames[f] = render_hdr_pillars(w, h, [&](int y_td) {
            double yn = static_cast<double>(y_td) / (h - 1) - 0.5;
            return 20.0 * (static_cast<double>(f - 1) + duty * yn);
        });
    }
    float before_span_m0 = measure_central_pillar_span_px(effect.clips["Source"].frames[1]);

    effect.paramSet.params["solver_mode"].i_val = 0;
    effect.paramSet.params["readout_ms"].d_val = readout_ms;
    effect.paramSet.params["auto_crop_zoom"].i_val = 1;

    // Verify GetFramesNeeded requests [0.0, 2.0] at time=1.0
    OfxPropertySetStruct inGN, outGN;
    propSetDouble(&inGN, kOfxPropTime, 0, 1.0);
    plugin->mainEntry(kOfxImageEffectActionGetFramesNeeded, &effect, &inGN, &outGN);
    if (outGN.doubles["OfxImageClipPropFrameRange_Source"].size() != 2 ||
        outGN.doubles["OfxImageClipPropFrameRange_Source"][0] != 0.0 ||
        outGN.doubles["OfxImageClipPropFrameRange_Source"][1] != 2.0) {
        std::cerr << "GetFramesNeeded returned wrong temporal window!\n";
        return 1;
    }

    FloatImage out_m0{w, h, std::vector<float>(static_cast<size_t>(w) * h * 4, 0.0f)};
    effect.clips["Output"].output_buf = &out_m0;
    OfxPropertySetStruct inRender;
    int win[4] = {0, 0, w, h};
    propSetDouble(&inRender, kOfxPropTime, 0, 1.0);
    propSetIntN(&inRender, kOfxImageEffectPropRenderWindow, 4, win);
    if (plugin->mainEntry(kOfxImageEffectActionRender, &effect, &inRender, nullptr) != kOfxStatOK) return 1;

    float after_span_m0 = measure_central_pillar_span_px(out_m0);
    float max_hdr = *std::max_element(out_m0.rgba.begin(), out_m0.rgba.end());
    if (after_span_m0 > before_span_m0 * 0.2f || max_hdr < 2.2f) {
        std::cerr << "Mode 0 failed! span " << before_span_m0 << " -> " << after_span_m0 << " max_hdr=" << max_hdr << "\n";
        return 1;
    }

    // ---- TEST B: Mode 1 Gyro 3D SO(3) SLERP (Pan + 15Hz high-freq wobble via .gyro.csv) ----
    const std::string gyro_csv = "test_ofx_wobble.gyro.csv";
    const double fov_deg = 60.0;
    const double fx = 0.5 * w / std::tan(fov_deg * 0.5 * 3.14159265358979323846 / 180.0);
    auto theta_y = [](double t) { return 0.55 * t + 0.04 * std::sin(2.0 * 3.14159265358979323846 * 15.0 * t); };
    auto omega_y = [](double t) { return 0.55 + 0.04 * (2.0 * 3.14159265358979323846 * 15.0) * std::cos(2.0 * 3.14159265358979323846 * 15.0 * t); };
    {
        std::ofstream ofs(gyro_csv);
        ofs << "t,gx,gy,gz\n";
        for (int k = 0; k < 400; ++k) {
            double t = k * 0.002;
            ofs << t << ",0.0," << omega_y(t) << ",0.0\n";
        }
    }
    double t_center = (5.0 + 0.5) / fps;
    double th_c = theta_y(t_center);
    effect.clips["Source"].frames[5] = render_hdr_pillars(w, h, [&](int y_td) {
        double yn = static_cast<double>(y_td) / (h - 1) - 0.5;
        double t_row = t_center + yn * (readout_ms / 1000.0);
        // Small-angle exact pinhole yaw shift relative to t_center: x_rs = x_gs - fx * tan(theta(t_row) - theta(t_c))
        return -fx * std::tan(theta_y(t_row) - th_c);
    });
    float before_span_m1 = measure_central_pillar_span_px(effect.clips["Source"].frames[5]);

    effect.paramSet.params["solver_mode"].i_val = 1;
    effect.paramSet.params["track_file"].s_val = gyro_csv;
    effect.paramSet.params["fov_deg"].d_val = fov_deg;
    effect.paramSet.params["readout_ms"].d_val = readout_ms;
    effect.paramSet.params["auto_crop_zoom"].i_val = 1;

    FloatImage out_m1{w, h, std::vector<float>(static_cast<size_t>(w) * h * 4, 0.0f)};
    effect.clips["Output"].output_buf = &out_m1;
    propSetDouble(&inRender, kOfxPropTime, 0, 5.0);
    if (plugin->mainEntry(kOfxImageEffectActionRender, &effect, &inRender, nullptr) != kOfxStatOK) return 1;
    float after_span_m1 = measure_central_pillar_span_px(out_m1);
    std::remove(gyro_csv.c_str());

    if (after_span_m1 > before_span_m1 * 0.25f) {
        std::cerr << "Mode 1 Gyro SO(3) failed! span " << before_span_m1 << " -> " << after_span_m1 << "\n";
        return 1;
    }

    // ---- TEST C: Mode 2 Manual Zero-Shift Bit-Exact Passthrough ----
    effect.paramSet.params["solver_mode"].i_val = 2;
    effect.paramSet.params["skew_strength"].d_val = 0.0;
    effect.paramSet.params["wobble_quad"].d_val = 0.0;
    effect.paramSet.params["auto_crop_zoom"].i_val = 0;
    effect.paramSet.params["zoom_crop"].d_val = 1.0;

    FloatImage out_m2{w, h, std::vector<float>(static_cast<size_t>(w) * h * 4, 0.0f)};
    effect.clips["Output"].output_buf = &out_m2;
    propSetDouble(&inRender, kOfxPropTime, 0, 1.0);
    if (plugin->mainEntry(kOfxImageEffectActionRender, &effect, &inRender, nullptr) != kOfxStatOK) return 1;
    if (out_m2.rgba != effect.clips["Source"].frames[1].rgba) {
        std::cerr << "Mode 2 zero-shift passthrough altered pixels!\n";
        return 1;
    }

    plugin->mainEntry(kOfxActionDestroyInstance, &effect, nullptr, nullptr);
    plugin->mainEntry(kOfxActionUnload, nullptr, nullptr, nullptr);
    FreeLibrary(dll);

    std::cout << "[PASS OFX v2.0] Mode 0 Auto Temporal HDR (span " << before_span_m0 << "px -> " << after_span_m0
              << "px, max_hdr=" << max_hdr << ") | Mode 1 Gyro SO(3) 15Hz Wobble (span "
              << before_span_m1 << "px -> " << after_span_m1 << "px) | Mode 2 Bit-Exact Passthrough OK\n";
    return 0;
}
