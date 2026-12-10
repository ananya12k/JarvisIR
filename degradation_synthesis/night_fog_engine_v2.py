"""
night_fog_engine_v2.py -- NightFogEngine with three physics corrections (Dec 2026).

Same API, same parameters and the same random streams as night_fog_engine.NightFogEngine;
only the image-formation steps below change.

  1. Ego headlights are attenuated twice. Their light crosses the fog from the car to the
     surface and back, so the headlight illuminance reaching a surface is scaled by t
     (the return path is the usual t of the camera ray): effective t^2. Street lamps and
     oncoming lights are not at the camera, so they keep the single t of the camera ray.
  2. Forward scatter takes energy from the directly transmitted scene light, not from the
     airlight:  I = (1 - f) D + f blur(D) + A (1 - t),   D = R t,   f = scatter_frac (1 - t).
     The blur preserves energy, so as t -> 1 the term vanishes.
  3. Halos use the fog density at each light (1 - t under the light's footprint) instead of
     the frame-mean density: blur(S (1 - t)). A lamp in clear air gets no halo, and the
     halo width follows the local optical density.

Unchanged on purpose: airlight (ambient sky glow + headlight backscatter), sensor noise,
gamma, bloom, horizon haze, deep-shadow loss and the Purkinje desaturation. The last two
are also applied by NightEngine to the night-only twin clips, and changing them here
would break the night / night+fog twin pairing that the low-light target relies on.

The engine also stores last_L_disp, the display-domain illumination map of the last
call (with the corrected headlight), so the degradation maps match the render.
"""
import cv2
import numpy as np

from night_fog_engine import NightFogEngine, LUMA_BGR
from night_synthesis import _discrete_lights_map, SENSOR_NOISE_GAIN


class NightFogEngineV2(NightFogEngine):
    version = 2

    def apply_night(self, frame_bgr, depth_m, rng=None):
        if rng is None:
            rng = np.random.default_rng()
        h, w = frame_bgr.shape[:2]
        img = frame_bgr.astype(np.float32) / 255.0

        t, psi = self.fog.apply_fog(frame_bgr, depth_m)
        t = t.astype(np.float32)
        m = 1.0 - t
        t3, m3 = t[..., None], m[..., None]

        # 1. night illumination; ego beam attenuated on its way out (correction 1)
        alpha_amb, head_all = self._alpha_components(depth_m, h, w)
        lamps = _discrete_lights_map(h, w, self.lights) if self.lights else np.zeros((h, w), np.float32)
        beam = np.clip(head_all - lamps, 0.0, None)
        headlight_term = self.headlight_str * (beam * t + lamps)
        alpha = np.clip(alpha_amb + headlight_term, 0.0, 1.0).astype(np.float32)
        img_lin = np.power(np.maximum(img, 1e-8), 2.2)
        color_mix = (headlight_term / (alpha_amb + headlight_term + 1e-6))[:, :, None]
        ambient_gain = self.ambient_gain[::-1]
        head_gain = self.illum_gains[::-1]
        pixel_gain = (1.0 - color_mix) * ambient_gain + color_mix * head_gain
        img_dark = img_lin * alpha[..., None] * pixel_gain
        g_amb = float(np.dot(ambient_gain, LUMA_BGR))
        g_head = float(np.dot(np.asarray(head_gain), LUMA_BGR))
        mix = color_mix[..., 0]
        self.last_L_disp = np.power(np.clip(alpha * ((1.0 - mix) * g_amb + mix * g_head), 1e-6, 1.0),
                                    1.0 / 2.2).astype(np.float32)

        # 2. fog: airlight as v1; forward scatter from the direct light (correction 2)
        A_amb = (alpha_amb * (1.0 + self.fog.road_glow * psi))[..., None] * ambient_gain * self.airlight_lin_bgr
        A_head = (self.backscatter_gain * self.headlight_str * self._beam(h, w))[..., None] * head_gain
        A = (A_amb + A_head).astype(np.float32)
        D = img_dark * t3
        G = (1.0 - m3) * cv2.GaussianBlur(D, (9, 9), 0) + m3 * cv2.GaussianBlur(D, (13, 13), 0)
        f = self.scatter_frac * m3
        img_fog = (1.0 - f) * D + f * G + A * m3

        # 3. halos from the local fog density at each light (correction 3)
        halo = None
        if self.lights:
            src = lamps * m
            m_loc = float((lamps * m).sum() / max(float(lamps.sum()), 1e-6))
            sigma = max(1.0, w * (0.02 + 0.06 * m_loc))
            halo = (self.halo_gain * cv2.GaussianBlur(src, (0, 0), sigma))[..., None] * head_gain
            img_fog = img_fog + halo
        img_fog = np.clip(img_fog, 0.0, 1.0).astype(np.float32)

        # effective illumination (unchanged definition)
        added = A * m3 + (halo if halo is not None else 0.0)
        refl = max(float(np.mean(img_lin @ LUMA_BGR)), 0.05)
        alpha_eff = np.clip(alpha * t + (added @ LUMA_BGR) / refl, 0.0, 1.0).astype(np.float32)
        alpha3 = alpha_eff[..., None]

        # 4. sensor noise (unchanged)
        scene_brightness = float(np.mean(alpha_eff))
        iso_factor = np.clip(1.0 / (scene_brightness + 0.04), 1.0, 24.0)
        luma_w = np.array([0.114, 0.587, 0.299], dtype=np.float32)[::-1]
        signal_luma = np.sum(img_fog * luma_w, axis=2, keepdims=True)
        gain = max(3.0, 14.0 / iso_factor)
        shot_sigma_luma = np.sqrt(np.maximum(signal_luma, 0.0) / gain).astype(np.float32)
        shot_noise = np.repeat(rng.normal(0.0, 1.0, shot_sigma_luma.shape).astype(np.float32) * shot_sigma_luma, 3, axis=2)
        read_sigma = 0.0025 * np.sqrt(iso_factor)
        read_noise = np.repeat(rng.normal(0.0, read_sigma, shot_sigma_luma.shape).astype(np.float32), 3, axis=2)
        chroma_noise = rng.normal(0.0, 1.0, img_fog.shape).astype(np.float32) * (0.15 * shot_sigma_luma)
        img_noisy = np.clip(img_fog + SENSOR_NOISE_GAIN * (shot_noise + read_noise + chroma_noise), 0.0, 1.0)

        # 5. display gamma
        img_out = np.power(np.clip(img_noisy, 1e-8, 1.0), 1.0 / 2.2)
        alpha_disp = np.power(np.clip(alpha3, 1e-6, 1.0), 1.0 / 2.2)

        # 6. bloom
        if self.bloom_strength > 0.0:
            bright_src = np.maximum(img_out - 0.75, 0.0).astype(np.float32)
            bloom_total = self.bloom_strength * (0.12 * cv2.GaussianBlur(bright_src * 3.0, (101, 101), 30)
                                                 + 0.10 * cv2.GaussianBlur(bright_src * 2.0, (21, 21), 6))
            bloom_luma = bloom_total.mean(axis=2, keepdims=True)
            img_out = img_out + bloom_total * (1.0 - alpha_disp)
            img_gray = np.sum(img_out * luma_w, axis=2, keepdims=True)
            desat_w = np.clip(bloom_luma * 4.0, 0.0, 0.6)
            img_out = img_out * (1.0 - desat_w) + img_gray * desat_w

        # 7. horizon haze band
        if self.haze_strength > 0.0:
            y_dist = (np.arange(h, dtype=np.float32) / h - 0.40) / 0.12
            haze_mask = np.exp(-0.5 * y_dist ** 2).reshape(h, 1, 1)
            img_out = img_out + self.haze_strength * haze_mask * np.array([0.18, 0.42, 0.78], np.float32)

        # 8. deep-shadow detail loss
        soft_w = np.clip((0.30 - alpha_disp) / 0.20, 0.0, 1.0) * 0.30
        deep_w = np.clip((0.10 - alpha_disp) / 0.10, 0.0, 1.0)
        blur_soft = cv2.GaussianBlur(img_out.astype(np.float32), (9, 9), 3)
        blur_deep = cv2.GaussianBlur(img_out.astype(np.float32), (21, 21), 8)
        grain = np.repeat(rng.normal(0.0, 0.010, img_out.shape[:2] + (1,)).astype(np.float32), 3, axis=2)
        img_out = img_out * (1.0 - soft_w) + blur_soft * soft_w
        img_out = img_out * (1.0 - deep_w * 0.85) + blur_deep * (deep_w * 0.85) + grain * (deep_w * 0.10)

        # 9. Purkinje shift (kept for twin consistency with the night-only set)
        d = self.desaturation * (1.0 - alpha_disp[..., 0])
        pk = img_out.copy()
        pk[..., 2] = img_out[..., 2] * (1.0 - 0.4 * d)
        pk[..., 0] = img_out[..., 0] * (1.0 + 0.20 * d)
        d3 = d[:, :, None]
        img_out = (1.0 - d3) * img_out + d3 * pk
        return np.clip(img_out * 255.0, 0.0, 255.0).astype(np.uint8)
