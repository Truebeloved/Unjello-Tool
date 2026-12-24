"""Cross-vendor GPU Fragment Shader Resampler via ModernGL (OpenGL 3.3+).

Runs natively on Intel Arc B390, NVIDIA RTX 3060, and AMD GPUs with zero CUDA toolkit install.
Uses 32-bit float textures (`RGBA32F` + `RG32F`) and 16-tap Catmull-Rom bicubic interpolation
directly on GPU so 10-bit/12-bit Log video and 16-bit Linear RAW maintain full numeric precision
with ZERO tone-mapping or color conversion.
"""

from __future__ import annotations

import numpy as np

from ..solver.warp_field import WarpField

_VERTEX_SHADER = """
#version 330 core
in vec2 in_pos;
out vec2 v_uv;
void main() {
    v_uv = in_pos * 0.5 + 0.5;
    gl_Position = vec4(in_pos, 0.0, 1.0);
}
"""

# Exact 16-tap Catmull-Rom bicubic interpolation in float32 pixel coordinates
_FRAGMENT_SHADER = """
#version 330 core
uniform sampler2D u_src;
uniform sampler2D u_map;
uniform vec2 u_size;

in vec2 v_uv;
out vec4 frag_color;

vec4 catmull_rom_weights(float f) {
    float f2 = f * f;
    float f3 = f2 * f;
    return vec4(
        -0.5 * f + f2 - 0.5 * f3,
         1.0 - 2.5 * f2 + 1.5 * f3,
         0.5 * f + 2.0 * f2 - 1.5 * f3,
        -0.5 * f2 + 0.5 * f3
    );
}

vec4 fetch_clamped(ivec2 p, ivec2 max_p) {
    ivec2 c = clamp(p, ivec2(0), max_p);
    return texelFetch(u_src, c, 0);
}

void main() {
    ivec2 dst_xy = ivec2(gl_FragCoord.xy);
    vec2 src_xy = texelFetch(u_map, dst_xy, 0).rg;

    ivec2 max_p = ivec2(u_size) - ivec2(1);
    vec2 base = floor(src_xy);
    vec2 frac = src_xy - base;
    ivec2 i0 = ivec2(base);

    vec4 wx = catmull_rom_weights(frac.x);
    vec4 wy = catmull_rom_weights(frac.y);

    vec4 accum = vec4(0.0);
    for (int j = -1; j <= 2; ++j) {
        vec4 row_sum = vec4(0.0);
        row_sum += wx.x * fetch_clamped(i0 + ivec2(-1, j), max_p);
        row_sum += wx.y * fetch_clamped(i0 + ivec2( 0, j), max_p);
        row_sum += wx.z * fetch_clamped(i0 + ivec2( 1, j), max_p);
        row_sum += wx.w * fetch_clamped(i0 + ivec2( 2, j), max_p);
        float wj = (j == -1) ? wy.x : ((j == 0) ? wy.y : ((j == 1) ? wy.z : wy.w));
        accum += wj * row_sum;
    }

    frag_color = accum;
}
"""


class ModernGLResampler:
    """Persistent GPU shader resampler supporting arbitrary 32-bit float images."""

    def __init__(self) -> None:
        import moderngl

        self.ctx = moderngl.create_standalone_context()
        self.renderer_name = str(self.ctx.info.get("GL_RENDERER", "OpenGL GPU"))
        self.prog = self.ctx.program(vertex_shader=_VERTEX_SHADER, fragment_shader=_FRAGMENT_SHADER)

        quad = np.array([-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        self.vbo = self.ctx.buffer(quad.tobytes())
        self.vao = self.ctx.simple_vertex_array(self.prog, self.vbo, "in_pos")

        # Cached GPU textures to avoid per-frame allocations during video processing
        self._cached_size: tuple[int, int] = (0, 0)
        self._src_tex = None
        self._map_tex = None
        self._out_tex = None
        self._fbo = None

    def _ensure_buffers(self, width: int, height: int) -> None:
        if self._cached_size == (width, height):
            return
        for obj in (self._src_tex, self._map_tex, self._out_tex, self._fbo):
            if obj is not None:
                obj.release()

        self._src_tex = self.ctx.texture((width, height), 4, dtype="f4")
        self._src_tex.filter = (self.ctx.NEAREST, self.ctx.NEAREST)
        self._map_tex = self.ctx.texture((width, height), 2, dtype="f4")
        self._map_tex.filter = (self.ctx.NEAREST, self.ctx.NEAREST)
        self._out_tex = self.ctx.texture((width, height), 4, dtype="f4")
        self._fbo = self.ctx.framebuffer(color_attachments=[self._out_tex])
        self._cached_size = (width, height)

    def remap_float32(self, img_f32: np.ndarray, warp: WarpField) -> np.ndarray:
        """Remap float32 image (H, W, C) on GPU without altering dynamic range or color space."""
        import moderngl

        h, w = img_f32.shape[:2]
        channels = 1 if img_f32.ndim == 2 else img_f32.shape[2]
        self._ensure_buffers(w, h)

        # Pack into contiguous RGBA float32 buffer
        rgba = np.zeros((h, w, 4), dtype=np.float32)
        if channels == 1:
            rgba[:, :, 0] = img_f32
        elif channels == 3:
            rgba[:, :, :3] = img_f32
            rgba[:, :, 3] = 1.0
        else:
            rgba[:, :, :4] = img_f32[:, :, :4]

        map_rg = np.stack([warp.map_x, warp.map_y], axis=-1).astype(np.float32, copy=False)

        assert self._src_tex is not None and self._map_tex is not None and self._fbo is not None
        self._src_tex.write(np.ascontiguousarray(rgba).tobytes())
        self._map_tex.write(np.ascontiguousarray(map_rg).tobytes())

        self._src_tex.use(location=0)
        self._map_tex.use(location=1)
        self.prog["u_src"].value = 0
        self.prog["u_map"].value = 1
        self.prog["u_size"].value = (float(w), float(h))

        self._fbo.use()
        self.ctx.viewport = (0, 0, w, h)
        self.vao.render(moderngl.TRIANGLE_STRIP)

        raw_bytes = self._fbo.read(components=4, dtype="f4")
        out_rgba = np.frombuffer(raw_bytes, dtype=np.float32).reshape((h, w, 4)).copy()

        if channels == 1:
            return out_rgba[:, :, 0]
        if channels == 3:
            return out_rgba[:, :, :3]
        return out_rgba

    def close(self) -> None:
        for obj in (self._src_tex, self._map_tex, self._out_tex, self._fbo, self.vao, self.vbo, self.prog):
            if obj is not None:
                try:
                    obj.release()
                except Exception:
                    pass
        try:
            self.ctx.release()
        except Exception:
            pass
