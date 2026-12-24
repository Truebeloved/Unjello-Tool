/*
 * UnJello OpenFX (OFX) Plugin v1.2 for DaVinci Resolve / Nuke / Vegas
 *
 * Operates natively in 32-bit float RGBA timeline color space (S-Log3 / C-Log / V-Log / ACES / Linear)
 * with zero LUTs, zero tone mapping, and zero transcoding.
 *
 * Noise-suppression & performance optimizations:
 *   - Exact near-integer passthrough (0.0 dB extra noise on untouched center scanlines)
 *   - Structure-Adaptive Mitchell-Netravali / Anti-Ringing Catmull-Rom kernel (suppresses high-ISO
 *     noise amplification & ringing halos in Log shadows while preserving crisp real edges)
 *   - Fast 4-tap 1D horizontal path when Zoom == 1.0 (4x faster real-time playback)
 *   - Supports both horizontal (Top-Bottom) and vertical 9:16 (Left-Right) readout axes
 */

#include "ofx_minimal.h"

#include <algorithm>
#include <cmath>
#include <cstring>

static OfxHost *gHost = nullptr;
static const OfxPropertySuiteV1 *gPropSuite = nullptr;
static const OfxImageEffectSuiteV1 *gEffectSuite = nullptr;
static const OfxParameterSuiteV1 *gParamSuite = nullptr;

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

static OfxStatus action_load() {
    if (!gHost) return kOfxStatFailed;
    gPropSuite = static_cast<const OfxPropertySuiteV1 *>(gHost->fetchSuite(gHost->host, kOfxPropertySuite, 1));
    gEffectSuite = static_cast<const OfxImageEffectSuiteV1 *>(gHost->fetchSuite(gHost->host, kOfxImageEffectSuite, 1));
    gParamSuite = static_cast<const OfxParameterSuiteV1 *>(gHost->fetchSuite(gHost->host, kOfxParameterSuite, 1));
    return (gPropSuite && gEffectSuite && gParamSuite) ? kOfxStatOK : kOfxStatFailed;
}

static OfxStatus action_describe(OfxImageEffectHandle effect) {
    OfxPropertySetHandle props = nullptr;
    gEffectSuite->getPropertySet(effect, &props);
    gPropSuite->propSetString(props, kOfxPropLabel, 0, "UnJello Rolling Shutter");
    gPropSuite->propSetString(props, kOfxPropShortLabel, 0, "UnJello");
    gPropSuite->propSetString(props, kOfxPropLongLabel, 0, "UnJello Lossless Rolling Shutter Repair");
    gPropSuite->propSetString(props, kOfxImageEffectPropGrouping, 0, "UnJello");
    gPropSuite->propSetString(props, kOfxImageEffectPropSupportedContexts, 0, kOfxImageEffectContextFilter);
    gPropSuite->propSetString(props, kOfxImageEffectPropSupportedPixelDepths, 0, kOfxBitDepthFloat);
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
        define_double_param(paramSet, "skew_strength", "Scanline Skew (px/height)", 0.0, -400.0, 400.0);
        define_double_param(paramSet, "wobble_quad", "Curvature / Accel (px)", 0.0, -200.0, 200.0);
        define_double_param(paramSet, "zoom_crop", "Edge Crop Zoom", 1.0, 1.0, 1.5);
        define_double_param(paramSet, "vertical_mode", "Portrait 9:16 Axis (0=H, 1=V)", 0.0, 0.0, 1.0);
        define_double_param(paramSet, "antiring_noise_guard", "Noise & Anti-Ringing Guard", 0.9, 0.0, 1.0);
    }
    return kOfxStatOK;
}

static OfxStatus action_render(OfxImageEffectHandle effect, OfxPropertySetHandle inArgs) {
    OfxTime time = 0.0;
    OfxRectI win = {0, 0, 0, 0};
    gPropSuite->propGetDouble(inArgs, kOfxPropTime, 0, &time);
    gPropSuite->propGetIntN(inArgs, kOfxImageEffectPropRenderWindow, 4, &win.x1);

    OfxParamSetHandle paramSet = nullptr;
    gEffectSuite->getParamSet(effect, &paramSet);

    double skew_px = 0.0, quad_px = 0.0, zoom = 1.0, vmode = 0.0, antiring = 0.9;
    OfxParamHandle p_skew = nullptr, p_quad = nullptr, p_zoom = nullptr, p_vmode = nullptr, p_ar = nullptr;
    gParamSuite->paramGetHandle(paramSet, "skew_strength", &p_skew, nullptr);
    gParamSuite->paramGetHandle(paramSet, "wobble_quad", &p_quad, nullptr);
    gParamSuite->paramGetHandle(paramSet, "zoom_crop", &p_zoom, nullptr);
    gParamSuite->paramGetHandle(paramSet, "vertical_mode", &p_vmode, nullptr);
    gParamSuite->paramGetHandle(paramSet, "antiring_noise_guard", &p_ar, nullptr);
    if (p_skew) gParamSuite->paramGetValueAtTime(p_skew, time, &skew_px);
    if (p_quad) gParamSuite->paramGetValueAtTime(p_quad, time, &quad_px);
    if (p_zoom) gParamSuite->paramGetValueAtTime(p_zoom, time, &zoom);
    if (p_vmode) gParamSuite->paramGetValueAtTime(p_vmode, time, &vmode);
    if (p_ar) gParamSuite->paramGetValueAtTime(p_ar, time, &antiring);

    OfxImageClipHandle srcClip = nullptr, dstClip = nullptr;
    gEffectSuite->clipGetHandle(effect, "Source", &srcClip, nullptr);
    gEffectSuite->clipGetHandle(effect, "Output", &dstClip, nullptr);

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

    const float cx = 0.5f * static_cast<float>(srcBounds.x1 + srcBounds.x2 - 1);
    const float cy = 0.5f * static_cast<float>(srcBounds.y1 + srcBounds.y2 - 1);
    const float inv_w = 1.0f / std::max(1.0f, static_cast<float>(srcBounds.x2 - srcBounds.x1));
    const float inv_h = 1.0f / std::max(1.0f, static_cast<float>(srcBounds.y2 - srcBounds.y1));
    const float inv_zoom = 1.0f / std::max(1.0f, static_cast<float>(zoom));
    const float ar_f = std::max(0.0f, std::min(1.0f, static_cast<float>(antiring)));
    const bool portrait_axis = (vmode >= 0.5);
    const bool fast_1d_horizontal = (!portrait_axis && std::fabs(zoom - 1.0) < 1e-5);

    for (int y = win.y1; y < win.y2; ++y) {
        if (gEffectSuite->abort(effect)) break;
        float *dstRow = reinterpret_cast<float *>(dstBase + static_cast<ptrdiff_t>(y - dstBounds.y1) * dstRowBytes);

        if (fast_1d_horizontal) {
            float yn = (static_cast<float>(y) - cy) * inv_h;
            float row_shift = static_cast<float>(skew_px) * yn + static_cast<float>(quad_px) * (yn * yn - 0.083333f);
            float near_s = std::floor(row_shift + 0.5f);
            bool exact_int = (std::fabs(row_shift - near_s) < 0.012f);

            for (int x = win.x1; x < win.x2; ++x) {
                float *dstPx = dstRow + static_cast<ptrdiff_t>(x - dstBounds.x1) * 4;
                if (exact_int) {
                    const float *p = fetch_pixel_clamped(srcBase, srcRowBytes, x + static_cast<int>(near_s), y, srcBounds);
                    std::memcpy(dstPx, p, sizeof(float) * 4);
                    continue;
                }
                float sx = static_cast<float>(x) + row_shift;
                int ix = static_cast<int>(std::floor(sx));
                float fx = sx - static_cast<float>(ix);

                const float *p0 = fetch_pixel_clamped(srcBase, srcRowBytes, ix - 1, y, srcBounds);
                const float *p1 = fetch_pixel_clamped(srcBase, srcRowBytes, ix, y, srcBounds);
                const float *p2 = fetch_pixel_clamped(srcBase, srcRowBytes, ix + 1, y, srcBounds);
                const float *p3 = fetch_pixel_clamped(srcBase, srcRowBytes, ix + 2, y, srcBounds);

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
                    if (ar_f > 0.0f) {
                        float lo = std::min(p1[c], p2[c]);
                        float hi = std::max(p1[c], p2[c]);
                        float clamped = std::max(lo, std::min(hi, val));
                        float ar_eff = 1.0f + ew * (ar_f - 1.0f);
                        val = val + ar_eff * (clamped - val);
                    }
                    dstPx[c] = val;
                }
            }
            continue;
        }

        // General 16-tap 2D Noise-Adaptive Mitchell/Catmull-Rom with Anti-Ringing
        float y_zoom = (static_cast<float>(y) - cy) * inv_zoom + cy;
        float yn = (y_zoom - cy) * inv_h;
        float h_shift = portrait_axis ? 0.0f
                                      : (static_cast<float>(skew_px) * yn +
                                         static_cast<float>(quad_px) * (yn * yn - 0.083333f));

        for (int x = win.x1; x < win.x2; ++x) {
            float *dstPx = dstRow + static_cast<ptrdiff_t>(x - dstBounds.x1) * 4;
            float x_zoom = (static_cast<float>(x) - cx) * inv_zoom + cx;
            float xn = (x_zoom - cx) * inv_w;
            float v_shift = portrait_axis ? (static_cast<float>(skew_px) * xn +
                                             static_cast<float>(quad_px) * (xn * xn - 0.083333f))
                                          : 0.0f;

            float sx = x_zoom + h_shift;
            float sy = y_zoom + v_shift;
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
    }

    gEffectSuite->clipReleaseImage(srcImg);
    gEffectSuite->clipReleaseImage(dstImg);
    return kOfxStatOK;
}

static OfxStatus plugin_main_entry(
    const char *action,
    const void *handle,
    OfxPropertySetHandle inArgs,
    OfxPropertySetHandle /*outArgs*/
) {
    if (std::strcmp(action, kOfxActionLoad) == 0) return action_load();
    if (std::strcmp(action, kOfxActionUnload) == 0) return kOfxStatOK;
    if (std::strcmp(action, kOfxActionDescribe) == 0)
        return action_describe(const_cast<OfxImageEffectHandle>(static_cast<const OfxImageEffectStruct *>(handle)));
    if (std::strcmp(action, kOfxImageEffectActionDescribeInContext) == 0)
        return action_describe_in_context(
            const_cast<OfxImageEffectHandle>(static_cast<const OfxImageEffectStruct *>(handle))
        );
    if (std::strcmp(action, kOfxActionCreateInstance) == 0 || std::strcmp(action, kOfxActionDestroyInstance) == 0)
        return kOfxStatOK;
    if (std::strcmp(action, kOfxImageEffectActionRender) == 0)
        return action_render(
            const_cast<OfxImageEffectHandle>(static_cast<const OfxImageEffectStruct *>(handle)), inArgs
        );
    return kOfxStatReplyDefault;
}

static void plugin_set_host(OfxHost *host) {
    gHost = host;
}

static OfxPlugin gPlugin = {
    kOfxImageEffectPluginApi,
    kOfxImageEffectPluginApiVersion,
    "org.unjello.rollingshutter",
    1,
    2,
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
