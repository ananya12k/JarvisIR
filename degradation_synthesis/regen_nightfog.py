"""
regen_nightfog.py -- re-render a night+fog set with the SAME per-clip plan as an existing one.

Reuses <plan_from>/night_fog_plan.json + frame_plan.json (MOR, airlight, fog layer, patchiness,
fBm seed and night lighting of every clip), so only the engine changes. All other options and
phases are those of build_nightfog_dataset.py.

  python regen_nightfog.py --engine v2 --plan_from /scratch/.../NightFog_6mor \
      --out_root /scratch/.../NightFog_6mor_v2 --keep_depth [build_nightfog_dataset options]
"""
import json
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

import build_nightfog_dataset as B   # noqa: E402
import night_fog_engine as E          # noqa: E402


def pop_arg(name, default=None):
    if name in sys.argv:
        i = sys.argv.index(name)
        val = sys.argv[i + 1]
        del sys.argv[i:i + 2]
        return val
    return default


def main():
    engine = pop_arg('--engine', 'v2')
    plan_from = pop_arg('--plan_from')
    if plan_from is None:
        sys.exit('--plan_from is required')
    if engine == 'v2':
        import night_fog_engine_v2 as E2
        E.NightFogEngine = E2.NightFogEngineV2

    def load_plan(args):
        slim = json.load(open(os.path.join(plan_from, 'night_fog_plan.json')))
        frames = json.load(open(os.path.join(plan_from, 'frame_plan.json')))
        plan = {}
        for split in args.splits:
            for sc, conds in slim.get(split, {}).items():
                for c, p in conds.items():
                    clip = f'{sc}_{c}'
                    if not os.path.isdir(os.path.join(args.night_root, split, 'Night', clip)):
                        sys.exit(f'!!! night clip missing: {split}/{clip}')
                    plan.setdefault(split, {}).setdefault(sc, {})[c] = dict(p, night_clip=clip)
        frames = {s: frames[s] for s in plan}
        return plan, frames

    B.build_plan = load_plan
    print(f'[regen] engine {engine}, plan from {plan_from}', flush=True)
    B.main()
    out_root = B_arg('--out_root')
    if engine == 'v2' and out_root:
        n = 0
        for split in ('train', 'val', 'test'):
            d = os.path.join(out_root, split, 'NightFog')
            if not os.path.isdir(d):
                continue
            for clip in os.listdir(d):
                mp = os.path.join(d, clip, 'meta.json')
                if os.path.isfile(mp):
                    meta = json.load(open(mp))
                    if meta.get('engine', {}).get('name') != 'NightFogEngineV2':
                        meta['engine']['name'] = 'NightFogEngineV2'
                        json.dump(meta, open(mp, 'w'), indent=2)
                        n += 1
        print(f'[regen] tagged {n} meta.json files as NightFogEngineV2', flush=True)


def B_arg(name):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else None


if __name__ == '__main__':
    main()
