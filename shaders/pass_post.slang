// SPDX-FileCopyrightText: Copyright 2026 CSCG-FIT
// SPDX-License-Identifier: Apache-2.0

// Pass 5: PostAndOutput
// Exact Spec 1 pixel order:
//   linear HDR -> WB 3x3 + exposure -> Tonemap + grade -> sRGB OETF -> 8-bit quantization
//   -> optional 256x3 GPU camera_response LUT (bit-exact with camera_response.py)
//   -> aligned 4-pixel-to-3xuint32 RGB8 output
import simoptica_common;

uint apply_lut_channel(uint val8, uint ch) {
  if (u_tonemap.has_response_lut == 0u) return val8;
  // LUT stored as 256 x 3 uints (entry = val8 * 3 + ch)
  return u_response_lut[val8 * 3u + ch] & 0xFFu;
}

uint quantize_srgb_u8(float lin, uint ch) {
  float s = linear_to_srgb(lin);
  // Match np.rint(srgb * 255) round-to-nearest-even semantics cleanly
  uint q = uint(clamp(round(s * 255.0f), 0.0f, 255.0f));
  return apply_lut_channel(q, ch);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void pass_post_pack_rgb8(uint3 tid : SV_DispatchThreadID) {
  uint total_pixels = u_tonemap.width * u_tonemap.height;
  uint group_idx = tid.x;
  uint base_px = group_idx * 4u;
  if (base_px >= total_pixels) return;

  uint bytes[12];
  [unroll]
  for (uint i = 0; i < 4u; ++i) {
    uint px = base_px + i;
    if (px < total_pixels) {
      uint2 xy = uint2(px % u_tonemap.width, px / u_tonemap.width);
      float2 uv = (float2(xy) + 0.5f) / float2(float(u_tonemap.width), float(u_tonemap.height));
      float3 hdr = u_denoised_hdr[xy].rgb;
      float3 graded = apply_tonemap_and_grade(hdr, uv);
      bytes[i * 3u + 0u] = quantize_srgb_u8(graded.r, 0u);
      bytes[i * 3u + 1u] = quantize_srgb_u8(graded.g, 1u);
      bytes[i * 3u + 2u] = quantize_srgb_u8(graded.b, 2u);
    } else {
      bytes[i * 3u + 0u] = 0u;
      bytes[i * 3u + 1u] = 0u;
      bytes[i * 3u + 2u] = 0u;
    }
  }

  uint w0 = bytes[0] | (bytes[1] << 8u) | (bytes[2] << 16u) | (bytes[3] << 24u);
  uint w1 = bytes[4] | (bytes[5] << 8u) | (bytes[6] << 16u) | (bytes[7] << 24u);
  uint w2 = bytes[8] | (bytes[9] << 8u) | (bytes[10] << 16u) | (bytes[11] << 24u);

  uint out_base = group_idx * 3u;
  u_output_rgb8[out_base + 0u] = w0;
  u_output_rgb8[out_base + 1u] = w1;
  u_output_rgb8[out_base + 2u] = w2;
}
