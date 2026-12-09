import pickle, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
grid, C = pickle.load(open('curves.pkl', 'rb'))
L = pd.read_csv('/home/user/KQuity/berry_slot_analysis/qf_results/last_hole_events.csv.gz'); L = L[L.wait > 0]
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
for j, (m, nm) in enumerate([('map_twilight', 'Twilight'), ('map_dusk', 'Dusk')]):
    a = ax[j]
    a.semilogy(grid, C[(m, 'all holes', 'KM')], 'k-', lw=2.5, label='observed (Kaplan–Meier)')
    a.semilogy(grid, C[(m, 'all holes', 'exponential')], '--', color='#2a6fdb', label='exponential (constant rate)')
    a.semilogy(grid, C[(m, 'all holes', 'mix of 2 exponentials')], '-', color='#e0802a', label='mix of 2 exponentials')
    a.semilogy(grid, C[(m, 'all holes', 'gamma+exp')], ':', color='#2a9d6b', lw=2, label='mix: gamma (on it) + exponential (slow)')
    a.set_title(f'{nm}: last hole still open (log scale)'); a.set_xlabel('seconds since the 11th fill'); a.set_ylim(0.03, 1.05)
    a.grid(alpha=.3, which='both'); a.legend(fontsize=8)
# hazard: fills per second among holes still open, 3 s bins, censoring-aware
a = ax[2]
for m, nm, c in [('map_twilight', 'Twilight', '#2a6fdb'), ('map_dusk', 'Dusk', '#e0802a')]:
    g = L[L['map'] == m]; t = g.wait.to_numpy(); e = g.filled.to_numpy().astype(bool)
    edges = np.arange(0, 61, 3.0); hz = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        exposure = (np.clip(t, lo, hi) - lo).sum()  # seconds at risk inside the bin
        events = ((t >= lo) & (t < hi) & e).sum()
        hz.append(events / exposure)
    a.step(edges[:-1], hz, where='post', color=c, label=nm)
a.set_title('Fill rate among still-open last holes'); a.set_xlabel('seconds since the 11th fill'); a.set_ylabel('fills per second'); a.grid(alpha=.3); a.legend()
plt.tight_layout(); plt.savefig('/tmp/claude-0/s/906357461716/scratchpad/fit/last_hole_fits.png', dpi=110)
