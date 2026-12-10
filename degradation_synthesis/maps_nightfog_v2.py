"""
maps_nightfog_v2.py -- gen_degradation_maps_v2.py for a night+fog set rendered with NightFogEngineV2.

Night+fog clips are re-rendered with NightFogEngineV2 (so the built-in re-render check compares
against the v2 frames on disk), and their L map is the illumination the v2 engine actually used
(ego headlight attenuated by t). Fog and night clips are handled exactly as in
gen_degradation_maps_v2.py. Same command-line options.
"""
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)

import gen_degradation_maps_v2 as G   # noqa: E402
import night_fog_engine as E          # noqa: E402
import night_fog_engine_v2 as E2      # noqa: E402

E.NightFogEngine = E2.NightFogEngineV2
_darkening_v1 = G.darkening


def darkening(eng, depth, h, w):
    if getattr(eng, 'version', 1) == 2 and getattr(eng, 'last_L_disp', None) is not None:
        return eng.last_L_disp
    return _darkening_v1(eng, depth, h, w)


G.darkening = darkening

if __name__ == '__main__':
    G.main()
