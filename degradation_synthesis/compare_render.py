"""PSNR of a re-rendered night+fog set against a reference set on disk (same clip and frame names)."""
import glob, os, sys, cv2, numpy as np
new_root, ref_root = sys.argv[1], sys.argv[2]
step = int(sys.argv[3]) if len(sys.argv) > 3 else 200
res = []
for d in sorted(glob.glob(f'{new_root}/*/NightFog/*')):
    rel = os.path.relpath(d, new_root)
    fr = sorted(f for f in os.listdir(d) if f.endswith('.jpg'))[::step]
    ps = []
    for f in fr:
        a, b = cv2.imread(os.path.join(d, f)), cv2.imread(os.path.join(ref_root, rel, f))
        if a is None or b is None: continue
        mse = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
        ps.append(99.0 if mse < 1e-10 else 10 * np.log10(255 ** 2 / mse))
    if ps:
        res.append(np.mean(ps)); print(f'{rel}: {len(ps)} frames, PSNR vs reference {np.mean(ps):.2f} dB')
print(f'MEAN {np.mean(res):.2f} dB over {len(res)} clips')
