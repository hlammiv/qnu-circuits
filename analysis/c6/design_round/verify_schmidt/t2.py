from sch import *
for zmax, flux in [(1, False), (2, False), (3, True), (3, False)]:
  modes = grid.modes(zmax, flux=flux); M = len(modes)
  for dE in [None, 0.0, 0.1, 0.3, 1.0]:
    G, nn = Gmom(modes, dE)
    vs = labvec(modes, dE is not None)
    ok, sums = additive_ok(modes, nn, vs)
    msg = f"M={M} dE={dE} labels={len(nn)} additive={ok}"
    if ok and M <= 28:
        r = find_cyclic(sums, ntries=3000)
        if r:
            L, a = r; msg += f" L={L} a={a}"
            if M <= 12:
                g = twirl_groups(modes, vs, L, a, 1.0)
                msg += f" twirl recon err={abs(recon(g, M) - 2*G).max():.1e} ngroups={len(g)}"
    if M <= 12 and dE in (None, 0.3):
        g = schmidt_groups(G, M, 1.0)
        msg += f" schmidt ngroups={len(g)} err={abs(recon(g, M)-2*G).max():.1e}"
    print(msg, flush=True)
