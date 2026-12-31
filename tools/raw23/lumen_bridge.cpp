// Private bridge. Only this file sees the snapshot's LibRaw ABI.
#include "libraw/libraw.h"
#include <cstring>
#include <memory>
#include <algorithm>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
using PathChar = wchar_t;
#else
#define API extern "C" __attribute__((visibility("default")))
using PathChar = char;
#endif

struct Frame {
    int width, height, left, top, flip, crop_left, crop_top, crop_width, crop_height;
    int cols, rows;
    float gains[4], xyz[4][3];
};

API LibRaw *lumen_open(const PathChar *path, int sony, int half, Frame *frame) noexcept {
    try {
#ifdef LIBRAW_USE_OPENMP
        omp_set_num_threads(std::min(8, omp_get_max_threads()));
#endif
        auto raw = std::make_unique<LibRaw>();
        if (raw->open_file(path) != LIBRAW_SUCCESS) return nullptr;
        const auto decoder = raw->unpack_function_name();
        const char *expected = sony ? "sony_arw6_load_raw()" : "nikon_he_load_raw()";
        if (!decoder || std::strcmp(decoder, expected)) return nullptr;
        auto &d = raw->imgdata;
        const auto &s = d.sizes;
        const auto &c = s.raw_inset_crops[0];
        if (!s.width || !s.height || d.idata.colors != 3 ||
            size_t(s.raw_width) * s.raw_height > 120000000) return nullptr;
        if (half >= 0 && (raw->unpack() || raw->error_count() || !d.rawdata.raw_image)) return nullptr;
        *frame = {s.width, s.height, s.left_margin, s.top_margin, s.flip,
                  c.cleft, c.ctop, c.cwidth, c.cheight};
        std::memcpy(frame->gains, d.color.cam_mul, sizeof(frame->gains));
        std::memcpy(frame->xyz, d.color.cam_xyz, sizeof(frame->xyz));
        if (half < 0) return raw.release(); // Metadata only, e.g. time-lapse dimensions
        // Keep camera-linear values, let LUMEN apply the float colour transform.
        auto &p = d.params;
        p.output_color = 0;
        p.output_bps = 16;
        p.no_auto_bright = 1;
        p.use_camera_wb = 1;
        p.gamm[0] = p.gamm[1] = 1;
        p.half_size = half;
        p.highlight = 2;
        if (raw->dcraw_process() || raw->error_count()) return nullptr;
        int colors, bits;
        raw->get_mem_image_format(&frame->cols, &frame->rows, &colors, &bits);
        if (colors != 3 || bits != 16 || frame->cols <= 0 || frame->rows <= 0) return nullptr;
        return raw.release();
    } catch (...) { return nullptr; }
}

API int lumen_pixels(LibRaw *raw, void *dest, size_t bytes) noexcept {
    try {
        int w, h, colors, bits;
        raw->get_mem_image_format(&w, &h, &colors, &bits);
        if (bytes != size_t(w) * h * 6 || colors != 3 || bits != 16) return -1;
        return raw->copy_mem_image(dest, w * 6, 0);
    } catch (...) { return -1; }
}

API int lumen_thumb(LibRaw *raw, const void **data) noexcept {
    try {
        if (raw->unpack_thumb()) return 0;
        const auto &t = raw->imgdata.thumbnail;
        if (t.tformat != LIBRAW_THUMBNAIL_JPEG || !t.thumb || t.tlength > 67108864) return 0;
        *data = t.thumb;
        return int(t.tlength);
    } catch (...) { return 0; }
}

API void lumen_close(LibRaw *raw) noexcept { delete raw; }
