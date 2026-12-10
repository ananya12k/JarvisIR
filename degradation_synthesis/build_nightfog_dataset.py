"""
build_nightfog_dataset.py -- NightFog_uniform: a night + fog twin of every night clip.

Input: the night dataset in its current layout (Night_balanced)
  {night}/{split}/GT/{scene}/*.png                 clean frames (480x270)
  {night}/{split}/Semantic/{scene}/*.npy           seg masks
  {night}/{split}/Night/{scene}_{cond}/*.jpg       night frames + meta.json (night_params)

For every night clip the night+fog clip uses
  * the SAME frames and the SAME night lighting (night_params from its meta.json),
    so the low-light target can be measured on the fog-free night clip;
  * a fog draw: MOR from the ladder (each scene gets 6 distinct levels, rotated so
    every MOR is used equally often per split), airlight grey level, fog-layer height,
    uniform / patchy (p = 0.1), its own fBm seed. beta = 3 / MOR.
Rendering: NightFogEngine (night_fog_engine.py) on Video-Depth-Anything depth.

Output (same layout as the night set):
  {out}/{split}/GT/{scene}/*.png                   hardlinks to the night set's GT (no copy)
  {out}/{split}/Semantic/{scene}/*.npy             hardlinks
  {out}/{split}/NightFog/{scene}_{cond}/*.jpg      night + fog frames + meta.json
  {out}/manifest.csv, night_fog_plan.json {split: {scene: {cond: {mor, fog, night}}}}, .build_complete

Phases (--phase plan,depth,render). Resumable: finished clips are skipped; an
unfinished clip is re-rendered from its first frame (the fog engine's ego-motion
state depends on the whole sequence). The night set is only read, never modified.
"""
import argparse
import csv
import hashlib
import json
import multiprocessing as mp
import os
import random
import shutil
import sys
import time
import traceback

import cv2
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

ROOT = '/scratch/Ananya_Kulkarni'
AIRLIGHTS = (0.64, 0.72, 0.82)
FOG_LAYERS = (8.0, 20.0, 40.0)
PATCHY_P = 0.1
BATCH = 4
IMG_EXT = ('.jpg', '.jpeg', '.png')


def frame_seed(global_seed, key):
    """Same construction as create_night_data._frame_seed (md5 of the key XOR the seed)."""
    return (global_seed ^ int(hashlib.md5(key.encode()).hexdigest(), 16)) & 0xFFFFFFFF


def stems(d):
    return {os.path.splitext(f)[0]: f for f in os.listdir(d) if f.lower().endswith(IMG_EXT)}


# ── plan ─────────────────────────────────────────────────────────────────────
def build_plan(args):
    """plan[split][scene][cond] = {mor, fog, night}; frames[split][scene] = sorted GT file names."""
    ladder = [float(x) for x in args.mor_ladder.split(',')]
    rng = random.Random(args.fog_seed)
    plan, frames = {}, {}
    for split in args.splits:
        ndir = os.path.join(args.night_root, split, 'Night')
        clips = {}
        for d in sorted(os.listdir(ndir)):
            with open(os.path.join(ndir, d, 'meta.json')) as f:
                meta = json.load(f)
            clips.setdefault(meta['scene'], {})[meta['condition']] = (d, meta)
        scenes = sorted(clips)
        jobs = [(sc, c) for sc in scenes for c in sorted(clips[sc])]
        air = [AIRLIGHTS[i % len(AIRLIGHTS)] for i in range(len(jobs))]
        lay = [FOG_LAYERS[i % len(FOG_LAYERS)] for i in range(len(jobs))]
        rng.shuffle(air)
        rng.shuffle(lay)
        patchy = set(rng.sample(range(len(jobs)), round(PATCHY_P * len(jobs))))
        k = 0
        for i, sc in enumerate(scenes):
            gt = stems(os.path.join(args.night_root, split, 'GT', sc))
            conds = sorted(clips[sc])
            for c in conds:
                d, meta = clips[sc][c]
                nt = stems(os.path.join(ndir, d))
                if set(nt) != set(gt):
                    sys.exit(f'!!! {split}/Night/{d}: frames differ from GT/{sc} '
                             f'({len(nt)} vs {len(gt)})')
            frames.setdefault(split, {})[sc] = [gt[s] for s in sorted(gt)]
            levels = [ladder[(i * len(conds) + j) % len(ladder)] for j in range(len(conds))]
            rng.shuffle(levels)
            for j, c in enumerate(conds):
                d, meta = clips[sc][c]
                fog = dict(beta_base=3.0 / levels[j], airlight_color=[air[k]] * 3, fog_layer_m=lay[k],
                           heterogeneity='patchy' if k in patchy else 'uniform',
                           fbm_seed=rng.getrandbits(32), speed_kmh=0.0, fps=30.0)
                plan.setdefault(split, {}).setdefault(sc, {})[c] = dict(
                    mor=levels[j], fog=fog, night=meta['night_params'], night_clip=d)
                k += 1
    return plan, frames


def out_clip(args, split, sc, c):
    return os.path.join(args.out_root, split, 'NightFog', f'{sc}_{c}')


def write_plan(args, plan, frames):
    os.makedirs(args.out_root, exist_ok=True)
    slim = {s: {sc: {c: {k: v for k, v in p.items() if k != 'night_clip'} for c, p in cs.items()}
                for sc, cs in scs.items()} for s, scs in plan.items()}
    for name, obj in (('night_fog_plan.json', slim), ('frame_plan.json', frames)):
        path = os.path.join(args.out_root, name)
        with open(path + '.tmp', 'w') as f:
            json.dump(obj, f, indent=1)
        os.replace(path + '.tmp', path)
    cols = ['split', 'scene', 'condition', 'n_frames', 'mor', 'beta_base', 'airlight', 'fog_layer_m',
            'heterogeneity', 'fbm_seed', 'ambient', 'headlight_str', 'n_lights', 'fog_params', 'night_params',
            'gt_path', 'nightfog_path', 'night_path', 'semantic_path']
    with open(os.path.join(args.out_root, 'manifest.csv'), 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        for split, scenes in plan.items():
            for sc, cs in scenes.items():
                for c, p in cs.items():
                    fg, nt = p['fog'], p['night']
                    wr.writerow(dict(
                        split=split, scene=sc, condition=c, n_frames=len(frames[split][sc]), mor=p['mor'],
                        beta_base=round(fg['beta_base'], 5), airlight=fg['airlight_color'][0],
                        fog_layer_m=fg['fog_layer_m'], heterogeneity=fg['heterogeneity'], fbm_seed=fg['fbm_seed'],
                        ambient=round(nt['ambient'], 5), headlight_str=round(nt['headlight_str'], 4),
                        n_lights=len(nt['lights']), fog_params=json.dumps(fg), night_params=json.dumps(nt),
                        gt_path=os.path.join(args.out_root, split, 'GT', sc),
                        nightfog_path=out_clip(args, split, sc, c),
                        night_path=os.path.join(args.night_root, split, 'Night', p['night_clip']),
                        semantic_path=os.path.join(args.out_root, split, 'Semantic', sc)))


def link_shared(args, frames):
    """Hardlink GT and Semantic of every scene from the night set (same filesystem, no copy)."""
    n = 0
    for split, scenes in frames.items():
        for sc in scenes:
            for sub in ('GT', 'Semantic'):
                src = os.path.join(args.night_root, split, sub, sc)
                if not os.path.isdir(src):
                    continue
                dst = os.path.join(args.out_root, split, sub, sc)
                os.makedirs(dst, exist_ok=True)
                for nm in os.listdir(src):
                    if not os.path.exists(os.path.join(dst, nm)):
                        os.link(os.path.join(src, nm), os.path.join(dst, nm))
                        n += 1
    print(f'[link] {n} new hardlinks (GT + Semantic)', flush=True)


# ── depth (GPU) ──────────────────────────────────────────────────────────────
def load_frame(args, split, sc, nm):
    img = cv2.imread(os.path.join(args.night_root, split, 'GT', sc, nm))
    if img is None:
        raise IOError(f'cannot read GT {split}/{sc}/{nm}')
    return img


def depth_worker(gpu, scenes, args, frames):
    from night_synthesis import VDAWrapper
    vda = VDAWrapper(encoder='vits', vda_root_path=args.vda_root, device_id=gpu)
    for split, sc in scenes:
        out = os.path.join(args.out_root, '.depth', split, f'{sc}.npy')
        if os.path.isfile(out):
            continue
        t0, names = time.time(), frames[split][sc]
        buf = None
        for i in range(0, len(names), BATCH):
            batch = [load_frame(args, split, sc, nm) for nm in names[i:i + BATCH]]
            d = vda.infer_batch([cv2.cvtColor(b, cv2.COLOR_BGR2RGB) for b in batch])
            if buf is None:
                buf = np.zeros((len(names),) + d.shape[1:], np.float16)
            buf[i:i + len(batch)] = d
        os.makedirs(os.path.dirname(out), exist_ok=True)
        np.save(out + '.tmp.npy', buf)
        os.replace(out + '.tmp.npy', out)
        print(f'[depth GPU{gpu}] {split}/{sc}: {len(names)} frames {time.time() - t0:.0f}s', flush=True)


# ── render (CPU) ─────────────────────────────────────────────────────────────
def render_job(job):
    split, sc, c, p, names, args = job
    odir = out_clip(args, split, sc, c)
    if os.path.isfile(os.path.join(odir, 'meta.json')) and \
            sum(f.endswith('.jpg') for f in os.listdir(odir)) == len(names):
        return f'skip {split}/{sc}_{c}'
    cv2.setNumThreads(1)
    from night_fog_engine import NightFogEngine
    t0 = time.time()
    eng = NightFogEngine(fog=p['fog'], backscatter_gain=0.12, halo_gain=0.35, **p['night'])
    depth = np.load(os.path.join(args.out_root, '.depth', split, f'{sc}.npy'), mmap_mode='r')
    os.makedirs(odir, exist_ok=True)
    means = []
    for i, nm in enumerate(names):
        stem = os.path.splitext(nm)[0]
        rng = np.random.default_rng(frame_seed(args.seed, f'nightfog/{split}/{sc}/{c}/{stem}'))
        out = eng.apply_night(load_frame(args, split, sc, nm), np.asarray(depth[i], np.float32), rng=rng)
        cv2.imwrite(os.path.join(odir, stem + '.jpg'), out)
        if i % 50 == 0:
            means.append(float(out.mean()))
    meta = dict(split=split, scene=sc, condition=c, n_frames=len(names), mor=p['mor'],
                fog_params=p['fog'], night_params=p['night'], seed=args.seed,
                engine=dict(name='NightFogEngine', backscatter_gain=0.12, halo_gain=0.35),
                gt_path=os.path.join(args.out_root, split, 'GT', sc), nightfog_path=odir,
                night_path=os.path.join(args.night_root, split, 'Night', p['night_clip']),
                semantic_path=os.path.join(args.out_root, split, 'Semantic', sc))
    with open(os.path.join(odir, 'meta.json'), 'w') as f:      # written last = clip complete
        json.dump(meta, f, indent=2)
    return (f'{split}/{sc}_{c}: {len(names)} frames {time.time() - t0:.0f}s  MOR {p["mor"]:.0f} m  '
            f'ambient {p["night"]["ambient"]:.3f}  mean {np.mean(means):.1f}')


def safe_render(job):
    try:
        return render_job(job)
    except Exception:
        return f'FAILED {job[0]}/{job[1]}_{job[2]}\n{traceback.format_exc()}'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--night_root', default=f'{ROOT}/Night_balanced')
    ap.add_argument('--out_root', default=f'{ROOT}/NightFog_uniform')
    ap.add_argument('--vda_root', default=f'{ROOT}/Video-Depth-Anything')
    ap.add_argument('--splits', nargs='+', default=['train', 'val', 'test'])
    ap.add_argument('--mor_ladder', default='300,200,150,100,75,50,30,20')
    ap.add_argument('--seed', type=int, default=42, help='noise seed')
    ap.add_argument('--fog_seed', default='nightfog-uniform')
    ap.add_argument('--num_gpus', type=int, default=0, help='0 = all visible')
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 4) - 4))
    ap.add_argument('--phase', default='plan,depth,render')
    ap.add_argument('--only', default='', help='comma list of split/scene to restrict to (testing)')
    ap.add_argument('--keep_depth', action='store_true')
    args = ap.parse_args()

    plan, frames = build_plan(args)
    if args.only:
        keep = set(args.only.split(','))
        frames = {s: {sc: v for sc, v in scs.items() if f'{s}/{sc}' in keep} for s, scs in frames.items()}
        plan = {s: {sc: v for sc, v in scs.items() if f'{s}/{sc}' in keep} for s, scs in plan.items()}
    n_clips = sum(len(plan[s][sc]) for s in frames for sc in frames[s])
    n_frames = sum(len(v) * len(plan[s][sc]) for s in frames for sc, v in frames[s].items())
    print(f'[plan] {n_clips} clips, {n_frames} frames to render', flush=True)
    if 'plan' in args.phase:
        write_plan(args, plan, frames)
        link_shared(args, frames)

    scenes = [(s, sc) for s in frames for sc in frames[s]]
    if 'depth' in args.phase:
        import torch
        ngpu = args.num_gpus or torch.cuda.device_count()
        by_len = sorted(scenes, key=lambda x: -len(frames[x[0]][x[1]]))
        per = [by_len[g::ngpu] for g in range(ngpu)]
        ctx = mp.get_context('spawn')
        procs = [ctx.Process(target=depth_worker, args=(g, per[g], args, frames)) for g in range(ngpu)]
        [p.start() for p in procs]
        [p.join() for p in procs]
        missing = [f'{s}/{sc}' for s, sc in scenes
                   if not os.path.isfile(os.path.join(args.out_root, '.depth', s, f'{sc}.npy'))]
        if missing:
            sys.exit(f'!!! depth missing for {missing}')
        print('[depth] done', flush=True)

    if 'render' in args.phase:
        jobs = [(s, sc, c, plan[s][sc][c], frames[s][sc], args) for s, sc in scenes for c in plan[s][sc]]
        jobs.sort(key=lambda j: -len(j[4]))
        print(f'[render] {len(jobs)} clips on {args.workers} workers', flush=True)
        failed = 0
        with mp.get_context('fork').Pool(min(args.workers, len(jobs)), maxtasksperchild=4) as pool:
            for msg in pool.imap_unordered(safe_render, jobs):
                failed += msg.startswith('FAILED')
                print(msg, flush=True)
        if failed:
            sys.exit(f'!!! {failed} clip(s) failed')
        bad = [f'{s}/{sc}_{c}' for s, sc, c, _, names, _ in jobs
               if not os.path.isfile(os.path.join(out_clip(args, s, sc, c), 'meta.json'))]
        if bad:
            sys.exit(f'!!! incomplete clips: {bad}')
        if not args.only:
            if not args.keep_depth:
                shutil.rmtree(os.path.join(args.out_root, '.depth'), ignore_errors=True)
            with open(os.path.join(args.out_root, '.build_complete'), 'w') as f:
                f.write(time.strftime('%F %T\n'))
        print(f'[render] ALL DONE: {len(jobs)} clips, {n_frames} frames', flush=True)


if __name__ == '__main__':
    main()
