"""
night_fog_engine.py -- night + fog synthesis (night scene seen through fog).

Rebuilt Nov 2026: the original module was lost in the scratch purge. The public
API is the one the rest of the code still calls (see JarvisIR_2/.../gen_degradation_maps.py):

    eng = NightFogEngine(fog=fog_params, backscatter_gain=0.12, halo_gain=0.35, **night_params)
    out = eng.apply_night(clean_day_bgr, depth_m, rng=...)     # uint8 BGR, night + fog
    t, psi = eng.fog.apply_fog(clean_day_bgr, depth_m)         # fog field only (_FogField)

Physics, all in linear light (same order as the real image formation):
  1. night illumination  R = J_lin * alpha * pixel_gain                 (NightEngine steps 1-3)
  2. fog                 I = R t + G s_sc + A_night (1 - t - s_sc)       (PhysicalFogEngine composite)
       t        transmission exp(-beta d) from the SAME fog engine as the day-fog data
                (MOR ladder, fog layer height, uniform / patchy fBm, ego-motion anchored)
       A_night  airlight is lit by the night light sources, not by daylight:
                  ambient sky glow   alpha_amb * airlight_colour * (1 + road_glow psi)
                  ego backscatter    backscatter_gain * headlight_str * beam lobe   (veil in the beam)
       G        forward-scatter blur of the night scene (two Gaussian scales)
  3. halos               glow around discrete lights (lamps / oncoming headlights),
                         wider and stronger with fog density (halo_gain)
  4-9. sensor noise, display gamma, shadow detail loss, Purkinje shift exactly as
       NightEngine, driven by the effective (fog-lifted) illumination.
"""
import cv2
import numpy as np

from fog_synthesis import PhysicalFogEngine
from night_synthesis import NightEngine, _discrete_lights_map, SENSOR_NOISE_GAIN

LUMA_BGR = np.array([0.114, 0.587, 0.299], dtype=np.float32)


class _FogField(PhysicalFogEngine):
    """PhysicalFogEngine that returns the fog field (t, psi) instead of a composited frame."""

    def _composite(self, J, t, psi):
        return t, psi


class NightFogEngine(NightEngine):
    def __init__(self, fog, backscatter_gain=0.12, halo_gain=0.35, scatter_frac=0.08, **night):
        super().__init__(**night)
        self.fog = _FogField(**fog)
        air = np.asarray(fog.get('airlight_color', (0.72, 0.72, 0.72)), dtype=np.float32).reshape(-1)
        air = np.repeat(air, 3) if air.size == 1 else air
        self.airlight_lin_bgr = np.power(air[::-1], 2.2).reshape(1, 1, 3)
        self.backscatter_gain = float(backscatter_gain)
        self.halo_gain = float(halo_gain)
        self.scatter_frac = float(np.clip(scatter_frac, 0.0, 0.08))
        self._beam_cache = {}

    def _beam(self, h, w):
        """Angular headlight lobe without range falloff (backscatter comes from the air, not surfaces)."""
        if (h, w) not in self._beam_cache:
            lights, self.lights = self.lights, []
            try:
                self._beam_cache[(h, w)] = self._headlight_map(np.full((h, w), 0.5, np.float32), h, w)
            finally:
                self.lights = lights
        return self._beam_cache[(h, w)]

    def apply_night(self, frame_bgr, depth_m, rng=None):
        if rng is None:
            rng = np.random.default_rng()
        h, w = frame_bgr.shape[:2]
        img = frame_bgr.astype(np.float32) / 255.0

        # fog field from the clean frame (the fog engine tracks ego motion on it)
        t, psi = self.fog.apply_fog(frame_bgr, depth_m)
        t = t.astype(np.float32)
        m = 1.0 - t
        t3, m3 = t[..., None], m[..., None]

        # 1-3. night illumination of the scene (NightEngine)
        alpha_amb, headlight = self._alpha_components(depth_m, h, w)
        headlight_term = self.headlight_str * headlight
        alpha = np.clip(alpha_amb + headlight_term, 0.0, 1.0).astype(np.float32)
        img_lin = np.power(np.maximum(img, 1e-8), 2.2)
        color_mix = (headlight_term / (alpha_amb + headlight_term + 1e-6))[:, :, None]
        ambient_gain = self.ambient_gain[::-1]          # RGB -> BGR
        head_gain = self.illum_gains[::-1]
        pixel_gain = (1.0 - color_mix) * ambient_gain + color_mix * head_gain
        img_dark = img_lin * alpha[..., None] * pixel_gain

        # 2. fog with night airlight
        A_amb = (alpha_amb * (1.0 + self.fog.road_glow * psi))[..., None] * ambient_gain * self.airlight_lin_bgr
        A_head = (self.backscatter_gain * self.headlight_str * self._beam(h, w))[..., None] * head_gain
        A = (A_amb + A_head).astype(np.float32)
        G = (1.0 - m3) * cv2.GaussianBlur(img_dark, (9, 9), 0) + m3 * cv2.GaussianBlur(img_dark, (13, 13), 0)
        s_sc = self.scatter_frac * m3
        img_fog = img_dark * t3 + G * s_sc + A * (m3 - s_sc)

        # 3. halos around discrete light sources
        halo = None
        if self.lights:
            dens = float(m.mean())
            sigma = max(1.0, w * (0.02 + 0.06 * dens))
            halo = cv2.GaussianBlur(_discrete_lights_map(h, w, self.lights), (0, 0), sigma)
            halo = (self.halo_gain * dens * halo)[..., None] * head_gain
            img_fog = img_fog + halo
        img_fog = np.clip(img_fog, 0.0, 1.0).astype(np.float32)

        # effective illumination (fog lifts dark regions): airlight radiance expressed
        # in illuminance units through the mean scene reflectance
        added = A * m3 + (halo if halo is not None else 0.0)
        refl = max(float(np.mean(img_lin @ LUMA_BGR)), 0.05)
        alpha_eff = np.clip(alpha * t + (added @ LUMA_BGR) / refl, 0.0, 1.0).astype(np.float32)
        alpha3 = alpha_eff[..., None]

        # 4. sensor noise (identical to NightEngine, on the fogged signal)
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

        # 6. bloom (off unless bloom_strength > 0, as in NightEngine)
        if self.bloom_strength > 0.0:
            bright_src = np.maximum(img_out - 0.75, 0.0).astype(np.float32)
            bloom_total = self.bloom_strength * (0.12 * cv2.GaussianBlur(bright_src * 3.0, (101, 101), 30)
                                                 + 0.10 * cv2.GaussianBlur(bright_src * 2.0, (21, 21), 6))
            bloom_luma = bloom_total.mean(axis=2, keepdims=True)
            img_out = img_out + bloom_total * (1.0 - alpha_disp)
            img_gray = np.sum(img_out * luma_w, axis=2, keepdims=True)
            desat_w = np.clip(bloom_luma * 4.0, 0.0, 0.6)
            img_out = img_out * (1.0 - desat_w) + img_gray * desat_w

        # 7. horizon haze band (only if haze_strength > 0)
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

        # 9. Purkinje shift
        d = self.desaturation * (1.0 - alpha_disp[..., 0])
        pk = img_out.copy()
        pk[..., 2] = img_out[..., 2] * (1.0 - 0.4 * d)
        pk[..., 0] = img_out[..., 0] * (1.0 + 0.20 * d)
        d3 = d[:, :, None]
        img_out = (1.0 - d3) * img_out + d3 * pk
        return np.clip(img_out * 255.0, 0.0, 255.0).astype(np.uint8)
