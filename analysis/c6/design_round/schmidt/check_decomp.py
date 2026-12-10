from groups import *
import importlib
pref = 1.0
for zmax, flux, aA, LA in [(1, False, (4, 3), 5), (2, False, (31, 11), 35), (3, True, (7, 10), 28),
                           (3, False, (92, 38), 105), (5, True, (116, 72), 125)]:
    modes = grid.modes(zmax, flux=flux); M = len(modes)
    G = mom_G(modes)
    gs = groups_schmidt(G, M, 1.0)
    e1 = abs(recon(gs, M) - G).max()
    gx, det = groups_twirl(modes, 1.0, ell_A(modes, aA), LA)
    e2 = abs(recon(gx, M) - G).max()
    print(f"M={M}: |G|max={abs(G).max():.3f}  Schmidt groups={len(gs)} recon err={e1:.1e} | "
          f"twirl L={LA} groups={len(gx)} recon err={e2:.1e}", flush=True)
