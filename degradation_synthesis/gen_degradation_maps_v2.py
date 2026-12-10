"""
gen_degradation_maps_v2.py -- true per-pixel degradation maps for the regenerated datasets
(new layouts, Nov 2026), plus a check that the maps really belong to the frames on disk.

  fog       Defog_fog_6mor/{split}/Haze/<scene>_cfg<k>_beta<b>      params: manifest.csv
  night     Night_balanced/{split}/Night/<scene>_cond<k>             params: <clip>/meta.json
  nightfog  NightFog_6mor/{split}/NightFog/<scene>_cond<k>           params: <clip>/meta.json

Saved at 64x64 over the full frame (same format gen_degradation_maps.py wrote, read by
unified_dataset.py):
  t  fog transmission exp(-beta d)                         fog, nightfog
  L  display-domain darkening (alpha * g_pix)^(1/2.2)      night, nightfog
  N  noise std at the 256x256 model input: local RMS of (frame on disk - noise-free
     re-render), i.e. the noise actually present in the training input
Output: <out>/<source>/<split>/<key>.npz  (names, t/L uint8, N fp16)
        key = Haze dir name (fog) or <cond>_<scene> (night, nightfog)
        <out>/verify/<source>/<split>/<key>.json : PSNR of the re-render against the disk frame
        (fog / nightfog: exact render incl. noise seed; night: noise-free render vs disk,
        both blurred, since its noise stream is shared across conditions and not reproducible)

Depth
  fog         VDA vits sliding window (4, overlap 2) on the native Defog GT, exactly as
              build_fog_dataset.py  ->  <out>/depth_fog/<split>/<scene>.npy
  night(fog)  the NightFog build's depth (<nightfog_root>/.depth, kept with --keep_depth);
              same VDA call (batches of 4 on the 480x270 GT) as create_night_data.py

Phases: --phase depth_fog,maps. Resumable (finished files are skipped).
"""
import argparse
import csv
import glob
import hashlib
import json
import multiprocessing as mp
import os
import sys
import time
import traceback

import cv2
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
ROOT = '/scratch/Ananya_Kulkarni'
MAP, NET = 64, 256
LUMA_BGR = np.array([0.114, 0.587, 0.299], np.float32)
IMG_EXT = ('.jpg', '.jpeg', '.png')
VERIFY_EVERY = 100


class ZeroRng:
    """Stands in for the noise generator: every draw is zero -> noise-free render."""
    def normal(self, loc=0.0, scale=1.0, size=None):
        return np.zeros(size if size is not None else np.shape(scale), np.float32)


def frame_seed(global_seed, key):
    return (global_seed ^ int(hashlib.md5(key.encode()).hexdigest(), 16)) & 0xFFFFFFFF


def frames_of(d):
    return sorted(f for f in os.listdir(d) if f.lower().endswith(IMG_EXT))


def small(a):
    return cv2.resize(a.astype(np.float32), (MAP, MAP), interpolation=cv2.INTER_AREA)


def to_net(bgr_u8):
    from PIL import Image
    rgb = Image.fromarray(cv2.cvtColor(bgr_u8, cv2.COLOR_BGR2RGB)).resize((NET, NET), Image.BILINEAR)
    a = np.asarray(rgb, np.float32) / 255.0
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def noise_map(noisy, clean):
    r = to_net(noisy) - to_net(clean)
    return np.sqrt(small(cv2.blur(r * r, (7, 7))))


def psnr(a, b, blur=0):
    a, b = a.astype(np.float32), b.astype(np.float32)
    if blur:
        a, b = cv2.GaussianBlur(a, (0, 0), blur), cv2.GaussianBlur(b, (0, 0), blur)
    mse = float(np.mean((a - b) ** 2))
    return 99.0 if mse < 1e-10 else 10 * np.log10(255.0 ** 2 / mse)


def darkening(eng, depth, h, w):
    """Display-domain light map L = (alpha * luma(pixel_gain))^(1/2.2) (apply_night steps 1-3)."""
    alpha_amb, head = eng._alpha_components(depth, h, w)
    head_t = eng.headlight_str * head
    alpha = np.clip(alpha_amb + head_t, 0.0, 1.0)
    mix = head_t / (alpha_amb + head_t + 1e-6)
    g_amb = float(np.dot(eng.ambient_gain[::-1], LUMA_BGR))
    g_head = float(np.dot(np.asarray(eng.illum_gains)[::-1], LUMA_BGR))
    lin = alpha * ((1.0 - mix) * g_amb + mix * g_head)
    return np.power(np.clip(lin, 1e-6, 1.0), 1.0 / 2.2)


# ── jobs ─────────────────────────────────────────────────────────────────────
def build_jobs(a):
    jobs, fog_scenes = [], set()
    with open(os.path.join(a.fog_root, 'manifest.csv')) as f:
        for r in csv.DictReader(f):
            if r['split'] not in a.splits or (a.scenes and r['scene'] not in a.scenes):
                continue
            p = dict(beta_base=float(r['beta_base']), airlight_color=json.loads(r['airlight_color']),
                     fog_layer_m=float(r['fog_layer_m']), heterogeneity=r['heterogeneity'],
                     fbm_seed=int(r['fbm_seed']), speed_kmh=float(r['speed_kmh']), fps=float(r['fps']))
            key = os.path.basename(r['haze_path'].rstrip('/'))
            jobs.append(dict(source='fog', split=r['split'], scene=r['scene'], cond=f"cfg{r['config_idx']}",
                             key=key, params=p, inp=os.path.join(a.fog_root, r['split'], 'Haze', key),
                             gt=os.path.join(a.fog_root, r['split'], 'GT', r['scene'])))
            fog_scenes.add((r['split'], r['scene']))
    for source, root, sub in (('night', a.night_root, 'Night'), ('nightfog', a.nightfog_root, 'NightFog')):
        if source not in a.sources:
            continue
        for split in a.splits:
            for m in sorted(glob.glob(os.path.join(root, split, sub, '*', 'meta.json'))):
                meta = json.load(open(m))
                sc, cond = meta['scene'], meta['condition']
                if a.scenes and sc not in a.scenes:
                    continue
                jobs.append(dict(source=source, split=split, scene=sc, cond=cond, key=f'{cond}_{sc}',
                                 params=meta, inp=os.path.dirname(m),
                                 gt=os.path.join(a.night_root, split, 'GT', sc)))
    jobs = [j for j in jobs if j['source'] in a.sources]
    return jobs, sorted(fog_scenes)


# ── depth for the fog set ────────────────────────────────────────────────────
def depth_worker(gpu, scenes, a):
    sys.path.insert(0, a.vda_root)
    os.chdir(a.vda_root)
    from fog_synthesis import VDAWrapper, iter_scene_depth
    vda = VDAWrapper(encoder='vits', vda_root_path=a.vda_root, device_id=gpu)
    for split, sc in scenes:
        out = os.path.join(a.out_root, 'depth_fog', split, f'{sc}.npy')
        if os.path.isfile(out):
            continue
        gt = os.path.join(a.fog_root, split, 'GT', sc)
        paths = [os.path.join(gt, n) for n in frames_of(gt)]
        t0, buf = time.time(), None
        for idx, _, depth in iter_scene_depth(vda, paths, 4, 2):
            if buf is None:
                buf = np.zeros((len(paths),) + depth.shape, np.float16)
            buf[idx] = depth
        os.makedirs(os.path.dirname(out), exist_ok=True)
        np.save(out + '.tmp.npy', buf)
        os.replace(out + '.tmp.npy', out)
        print(f'[depth_fog GPU{gpu}] {split}/{sc}: {len(paths)} frames {time.time() - t0:.0f}s', flush=True)


# ── maps ─────────────────────────────────────────────────────────────────────
def map_job(j, a):
    out = os.path.join(a.out_root, j['source'], j['split'], j['key'] + '.npz')
    if os.path.isfile(out):
        return f"skip {j['source']}/{j['split']}/{j['key']}"
    cv2.setNumThreads(1)
    from fog_synthesis import PhysicalFogEngine
    from night_synthesis import NightEngine
    from night_fog_engine import NightFogEngine
    t0, src = time.time(), j['source']
    names = frames_of(j['gt'])
    inp_of = {os.path.splitext(f)[0]: f for f in frames_of(j['inp'])}
    if src == 'fog':
        depth_all = np.load(os.path.join(a.out_root, 'depth_fog', j['split'], f"{j['scene']}.npy"), mmap_mode='r')
    else:
        depth_all = np.load(os.path.join(a.nightfog_root, '.depth', j['split'], f"{j['scene']}.npy"), mmap_mode='r')
    assert len(depth_all) == len(names), f'depth {len(depth_all)} vs {len(names)} frames'
    n = len(names)
    T = np.zeros((n, MAP, MAP), np.uint8) if src in ('fog', 'nightfog') else None
    L = np.zeros((n, MAP, MAP), np.uint8) if src in ('night', 'nightfog') else None
    N = np.zeros((n, MAP, MAP), np.float16) if src in ('night', 'nightfog') else None
    ver = []

    if src == 'fog':
        class FogT(PhysicalFogEngine):
            def _composite(self, J, t, psi):
                self.last_t = t
                return super()._composite(J, t, psi)
        eng = FogT(**j['params'])
    elif src == 'night':
        eng = NightEngine(**j['params']['night_params'])
    else:
        eng = NightFogEngine(fog=j['params']['fog_params'], backscatter_gain=0.12, halo_gain=0.35,
                             **j['params']['night_params'])
        real_fog, cache = eng.fog.apply_fog, {}

        def fog_once(frame_bgr, depth_m):           # 2nd render of a frame reuses the fog state
            if 'tp' not in cache:
                cache['tp'] = real_fog(frame_bgr, depth_m)
            return cache['tp']
        eng.fog.apply_fog = fog_once

    for i, nm in enumerate(names):
        stem = os.path.splitext(nm)[0]
        frame = cv2.imread(os.path.join(j['gt'], nm))
        h, w = frame.shape[:2]
        depth = np.asarray(depth_all[i], np.float32)
        disk = cv2.imread(os.path.join(j['inp'], inp_of[stem])) if stem in inp_of else None
        if src == 'fog':
            img = eng.apply_fog(frame, depth)
            T[i] = np.round(small(eng.last_t) * 255)
            if disk is not None and i % VERIFY_EVERY == 0:
                ver.append((stem, psnr(img, disk), psnr(img, disk, 2)))
            continue
        if src == 'nightfog':
            cache.clear()
        clean = eng.apply_night(frame, depth, rng=ZeroRng())
        L[i] = np.round(small(darkening(eng, depth, h, w)) * 255)
        if disk is not None:
            N[i] = noise_map(disk, clean)
        if src == 'nightfog':
            T[i] = np.round(small(cache['tp'][0]) * 255)
            if disk is not None and i % VERIFY_EVERY == 0:
                rng = np.random.default_rng(frame_seed(42, f"nightfog/{j['split']}/{j['scene']}/{j['cond']}/{stem}"))
                noisy = eng.apply_night(frame, depth, rng=rng)
                ver.append((stem, psnr(noisy, disk), psnr(noisy, disk, 2)))
        elif disk is not None and i % VERIFY_EVERY == 0:
            ver.append((stem, psnr(clean, disk), psnr(clean, disk, 2)))

    os.makedirs(os.path.dirname(out), exist_ok=True)
    arrs = {k: v for k, v in dict(t=T, L=L, N=N).items() if v is not None}
    np.savez(out + '.tmp.npz', names=np.array(names), **arrs)
    os.replace(out + '.tmp.npz', out)
    vd = os.path.join(a.out_root, 'verify', src, j['split'])
    os.makedirs(vd, exist_ok=True)
    v = np.array([x[1:] for x in ver]) if ver else np.zeros((1, 2))
    json.dump(dict(frames=ver, psnr_mean=float(v[:, 0].mean()), psnr_blur2_mean=float(v[:, 1].mean())),
              open(os.path.join(vd, j['key'] + '.json'), 'w'))
    stats = ' '.join(f'{k}={x.astype(np.float32).mean() / (255 if k != "N" else 1):.3f}' for k, x in arrs.items())
    return (f"{src}/{j['split']}/{j['key']}: {n} frames {time.time() - t0:.0f}s  {stats}  "
            f"re-render PSNR {v[:, 0].mean():.1f} (blur {v[:, 1].mean():.1f})")


def _safe(args):
    j, a = args
    try:
        return map_job(j, a)
    except Exception:
        return f"FAILED {j['source']}/{j['split']}/{j['key']}\n{traceback.format_exc()}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--fog_root', default=f'{ROOT}/Defog_fog_6mor')
    ap.add_argument('--night_root', default=f'{ROOT}/Night_balanced')
    ap.add_argument('--nightfog_root', default=f'{ROOT}/NightFog_6mor')
    ap.add_argument('--vda_root', default=f'{ROOT}/Video-Depth-Anything')
    ap.add_argument('--out_root', default=f'{ROOT}/DegradationMaps_v2')
    ap.add_argument('--splits', nargs='+', default=['train', 'val', 'test'])
    ap.add_argument('--scenes', nargs='*', default=[])
    ap.add_argument('--sources', nargs='+', default=['fog', 'night', 'nightfog'])
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--phase', default='depth_fog,maps')
    a = ap.parse_args()
    a.out_root = os.path.abspath(a.out_root)
    jobs, fog_scenes = build_jobs(a)
    print(f'{len(jobs)} map jobs, {len(fog_scenes)} fog scenes', flush=True)

    if 'depth_fog' in a.phase and 'fog' in a.sources:
        import torch
        ngpu = torch.cuda.device_count()
        per = [fog_scenes[g::ngpu] for g in range(ngpu)]
        ctx = mp.get_context('spawn')
        procs = [ctx.Process(target=depth_worker, args=(g, per[g], a)) for g in range(ngpu)]
        [p.start() for p in procs]
        [p.join() for p in procs]
        print('[depth_fog] done', flush=True)
    if 'maps' in a.phase:
        # val/test first (diagnostics need them), then train; longest clips first within a split
        order = {'val': 0, 'test': 1, 'train': 2}
        jobs.sort(key=lambda j: (order.get(j['split'], 3), -len(os.listdir(j['gt']))))
        failed = 0
        with mp.get_context('fork').Pool(a.workers, maxtasksperchild=4) as pool:
            for msg in pool.imap(_safe, [(j, a) for j in jobs]):
                failed += msg.startswith('FAILED')
                print(msg, flush=True)
        print(f'ALL DONE ({failed} failed)', flush=True)


if __name__ == '__main__':
    main()
