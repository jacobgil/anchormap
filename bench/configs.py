"""Named Anchor settings under test."""
A = dict(loss='infonce', a=1.0, b=0.7915, shared_negatives=64, nce_scale=200, lr=1.0, epochs=300,
         exaggeration=4, exag_frac=0.25, neg_lmc=3.0, neg_lmc_log=True, lmc_weight=0)
B = dict(A, b=1.0, exaggeration=2, exag_frac=1.0)
LOCAL = dict(A, neg_lmc=0.0)  # commit 2f3d0dd's best: beats tuned UMAP on every metric
X = dict(loss='infonce', a=1.0, b=0.7915, shared_negatives=64, nce_scale=20, lr=1.0, epochs=300,
         exaggeration=4, exag_frac=0.25, lmc_weight=0, centre_layout='spectral', reverse=0.3,
         neg_lmc=0.3, neg_lmc_log=True, lmc_ref='centre')
Y = dict(X, nce_scale=50)
LMC = dict(X, local_weight=0.0, neg_lmc=1.0, neg_lmc_log=False, lmc_ref='point', reverse=0.0)  # LMC alone
ADAPT = dict(X, adaptive=True, neg_lmc=0.3)
# Rank LMC (soft ranks, smooth far weighting, micro-centre reference) with an adaptive multiplier
# and a light MiCS cluster loss. global_target is the one trade-off knob (0.9 local-leaning, 1.0 global).
R = dict(loss='infonce', a=1.0, b=0.7915, shared_negatives=64, nce_scale=20, lr=1.0, epochs=300,
         exaggeration=4, exag_frac=0.25, lmc_weight=0, centre_layout='spectral', reverse=0.3,
         adaptive=True, neg_lmc=0.3, lmc_ref='centre', far_soft=0.25, lam_max=3.0, lmc_kind='rank',
         lmc_points_frac=0.1, mics=0.1, global_target=0.9)
R_GLOBAL = dict(R, global_target=1.0)
LADDER = (8, 16, 32, 64, 128, 256)

# Isomap centre layout: handles disconnected neighbour graphs (separate clusters) via data distances.
XI = dict(X, centre_layout='isomap')
RI = dict(R, centre_layout='isomap')
XI_PERP = dict(XI, affinity='perplexity', n_neighbors=90)
XI_NCE200 = dict(XI, nce_scale=200)
XI_A01 = dict(XI, anchor=0.01)
XI_A03 = dict(XI, anchor=0.03)
XI_PERP_A01 = dict(XI_PERP, anchor=0.01)
# Local-leaning, t-SNE-level: effective 1000 negatives, 1000 epochs, small DREAMS-style anchor.
XL = dict(XI, nce_scale=1000, epochs=1000, anchor=0.03)
# GPU t-SNE (FFT repulsion) started from the centres-first layout; DREAMS-style variants.
T = dict(loss='tsne', centre_layout='isomap', n_neighbors=15)
T_DREAMS = dict(T, dreams=0.1, dreams_ref='pca')
# GPU t-SNE (FFT) + decaying pull toward the SMACOF centres-first layout (DREAMS idea, better reference).
TS03 = dict(loss='tsne', centre_layout='smacof', dreams_ref='start', dreams_schedule='decay', dreams=0.03)
TS10 = dict(TS03, dreams=0.1)
# Final candidates, our ideas only: GPU FFT t-SNE engine, centres placed first (e-means + SMACOF),
# LMC (log distances, micro-centre reference) for global structure.
A10 = dict(loss='tsne', centre_layout='smacof', lmc_ref='centre', tsne_lmc=10.0)
A30 = dict(A10, tsne_lmc=30.0)
# n-consistent LMC weight (tsne_lmc2); A10 on FMNIST corresponds to ~2.3.
B2 = dict(loss='tsne', centre_layout='smacof', lmc_ref='centre', tsne_lmc2=2.5)
B5 = dict(B2, tsne_lmc2=5.0)
B1 = dict(B2, tsne_lmc2=1.0)
B10 = dict(B2, tsne_lmc2=10.0)
T0 = dict(B2, tsne_lmc2=0.0)
B2P = dict(B2, affinity='perplexity', n_neighbors=90)
B5P = dict(B5, affinity='perplexity', n_neighbors=90)
# Group LMC: map means of coarse e-means groups (levels 16, 64) keep the data's log distances.
G1 = dict(B2, group_lmc=1.0)
G3 = dict(B2, group_lmc=3.0)
G10 = dict(B2, group_lmc=10.0)
G3E = dict(B2, group_lmc=3.0, group_levels=(8, 32, 128))
B2L = dict(B2, lmc_space='linear')
B5L = dict(B5, lmc_space='linear')
B2S = dict(B2, lmc_space='sqrt')
B2LP = dict(B2L, lmc_ref='point')
B5LP = dict(B5L, lmc_ref='point')
B10L = dict(B2L, tsne_lmc2=10.0)
B10LP = dict(B10L, lmc_ref='point')
B2SP = dict(B2S, lmc_ref='point')
B5SP = dict(B2SP, tsne_lmc2=5.0)
# Adaptive correction: per-blob LMC weights (blob_adapt = sharpness), point snapping.
B5SP_A1 = dict(B5SP, blob_adapt=0.5)
B5SP_A2 = dict(B5SP, blob_adapt=1.0)
B5SP_S = dict(B5SP, snap_every=50, snap_thresh=3.0)
B5SP_AS = dict(B5SP, blob_adapt=0.5, snap_every=50, snap_thresh=3.0)
B5_A1 = dict(B5, blob_adapt=0.5)
B5_S = dict(B5, snap_every=50, snap_thresh=3.0)
# Joint (shared-scale) LMC correlation, plus snapping.
S = dict(B5, snap_every=50, snap_thresh=3.0)
J5 = dict(S, lmc_joint=0.5)
J10 = dict(S, lmc_joint=1.0)
J10L = dict(J10, lmc_space='linear')
J10S = dict(J10, lmc_space='sqrt', lmc_ref='point')
J10_2 = dict(J10, tsne_lmc2=2.5)
J10_10 = dict(J10, tsne_lmc2=10.0)
# Joint LMC family (round f winner: J10S).
J10S3 = dict(J10S, tsne_lmc2=3.0)
J10S7 = dict(J10S, tsne_lmc2=7.5)
J10LP = dict(J10L, lmc_ref='point')
# Late exaggeration (attraction-repulsion spectrum): smoother manifolds, fewer worm artefacts.
J3E15 = dict(J10S3, late_exag=1.5)
J3E2 = dict(J10S3, late_exag=2.0)
J3E3 = dict(J10S3, late_exag=3.0)
# Candidate default: joint sqrt LMC (point ref, weight 3), snapping, automatic late exaggeration.
AUTO = dict(J10S3, late_exag='auto')
AUTO5 = dict(J10S, late_exag='auto')
# Final candidate (round i): joint sqrt LMC weight 3, point reference, snapping, auto late exaggeration
# (1 for intrinsic dimension >= 5, up to 3 for ID <= 2).
F = dict(J10S3, late_exag='auto')
FP100 = dict(F, polish=100)
FP200 = dict(F, polish=200)
FP100T = dict(F, polish=100, tsne_iters=600)   # same LMC phase length as F, plus 100 polish iterations
# Ablation of F: each addition removed in turn; the bare engine; MiCS added.
F_noLMC = dict(F, tsne_lmc2=0.0)
F_pcastart = dict(F, start='pca')
F_nosnap = dict(F, snap_every=0)
F_noexag = dict(F, late_exag=1.0)
F_rowLMC = dict(F, lmc_joint=0.0)
BARE = dict(F, tsne_lmc2=0.0, start='pca', snap_every=0, late_exag=1.0)
F_mics1 = dict(F, tsne_mics=1.0)
F_mics3 = dict(F, tsne_mics=3.0)
# e-means MiCS variants on F: MiCS-LMC (cluster-mean arrangement, pool of random-k clusterings) and
# MiCS-cohesion (pull split-off fragments back to their cluster).
GM1 = dict(F, gmics=1.0)
GM3 = dict(F, gmics=3.0)
GM10 = dict(F, gmics=10.0)
GC1 = dict(F, gmics=1.0, gmics_mode='cohesion')
GC3 = dict(F, gmics=3.0, gmics_mode='cohesion')
# Iterative rigid MiCS (cluster-level stress majorisation + rigid moves with a seam check).
RG5 = dict(F, rigid=0.5)
RG5S = dict(F, rigid=0.5, rigid_pow=0.5)
RG10 = dict(F, rigid=1.0)
RG5_GM1 = dict(F, rigid=0.5, gmics=1.0)
RG5E = dict(F, rigid=0.5, rigid_until=0.6)
RG10E = dict(F, rigid=1.0, rigid_until=0.6)
GM2 = dict(F, gmics=2.0)
GM3C = dict(F, gmics=3.0, gmics_kmin=4, gmics_kmax=64)
GM3W = dict(F, gmics=3.0, gmics_pool=32, gmics_kmax=512)
# Landmark count per step for the joint LMC (default 64), on F + MiCS-LMC weight 1.
L16 = dict(F, gmics=1.0, lmc_landmarks=16)
L64 = dict(F, gmics=1.0)
L256 = dict(F, gmics=1.0, lmc_landmarks=256)
L1024 = dict(F, gmics=1.0, lmc_landmarks=1024)
LC64 = dict(F, gmics=1.0, lmc_lm_src='centres')
LC256 = dict(F, gmics=1.0, lmc_lm_src='centres', lmc_landmarks=256)
# Landmark refresh: one set of 1024 for the whole run, or refreshed every 100 iterations.
LF1024 = dict(F, gmics=1.0, lmc_landmarks=1024, lmc_lm_refresh=0)
LR1024 = dict(F, gmics=1.0, lmc_landmarks=1024, lmc_lm_refresh=100)
GM2_RG10E = dict(F, gmics=2.0, rigid=1.0, rigid_until=0.6)
GM2_RG5E = dict(F, gmics=2.0, rigid=0.5, rigid_until=0.6)
# Local recalibration inside frozen groups (final pure-t-SNE phase, per-group shared motion removed).
GP100 = dict(F, gmics=2.0, polish=100, polish_freeze='groups')
GP200 = dict(F, gmics=2.0, polish=200, polish_freeze='groups')
GP200S = dict(F, gmics=2.0, polish=200, polish_freeze='groups', polish_scale=True)
GP200T = dict(F, gmics=2.0, polish=200, polish_freeze='groups', tsne_iters=700)  # extra iterations, same global phase
# Affinities (round 44; perplexity weights now symmetrised by the mean): on the candidate G.
G = dict(F, gmics=2.0, rigid=1.0, rigid_until=0.6)
G_P30 = dict(G, affinity='perplexity', n_neighbors=90)
G_MS = dict(G, affinity='multiscale', n_neighbors=90)
G_AUTO = dict(G, affinity='auto', n_neighbors=90)
G_MEAN = dict(G, sym_mean=True)
# Heavy-tailed kernel (Kobak et al. 2019): (1 + r^2/a)^-a, a < 1.
G_D07 = dict(G, dof=0.7)
G_D05 = dict(G, dof=0.5)
# Principled MiCS-LMC cluster choice on GM = G + multiscale affinities.
GM_ = dict(G, affinity='multiscale', n_neighbors=90)
GM_STAB = dict(GM_, gmics_stable=2.0, gmics_pool=24)
GM_PRIO = dict(GM_, gmics_prio=1.0)
GM_SP = dict(GM_, gmics_stable=2.0, gmics_prio=1.0, gmics_pool=24)
GM_RATIO = dict(GM_, gmics_ratio=1.0)
GM_PCL = dict(GM_, gmics_mode='pcl')
# Local MiCS (data sub-clusters of map neighbourhoods, PCL classification) and local LMC, on GM_.
GM_LM1 = dict(GM_, local_mics=1.0)
GM_LM3 = dict(GM_, local_mics=3.0)
GM_LL1 = dict(GM_, local_lmc=1.0)
GM_LL3 = dict(GM_, local_lmc=3.0)
# Local MiCS / local LMC at fair (10-30x smaller) weights.
GM_LM01 = dict(GM_, local_mics=0.1)
GM_LM03 = dict(GM_, local_mics=0.3)
GM_LL003 = dict(GM_, local_lmc=0.03)
GM_LL01 = dict(GM_, local_lmc=0.1)
# Is cluster-LMC better than more point LMC? Frontier test (base F + multiscale affinities).
FM = dict(F, affinity='multiscale', n_neighbors=90, rigid=1.0, rigid_until=0.6)   # = GM_ without cluster-LMC
FM_L4 = dict(FM, tsne_lmc2=4.0)
FM_L5 = dict(FM, tsne_lmc2=5.0)
FM_L7 = dict(FM, tsne_lmc2=7.0)
FM_C2 = dict(FM, gmics=2.0)                    # = GM_
FM_C0L2 = dict(FM, tsne_lmc2=0.0, gmics=2.0)   # cluster-LMC only
FM_C0L5 = dict(FM, tsne_lmc2=0.0, gmics=5.0)
# Faithful MiCS (learned linear heads, as the owner's implementation), on GM_ (G + multiscale).
GM_H1 = dict(GM_, mics_head=1.0)
GM_H3 = dict(GM_, mics_head=3.0)
GM_H10 = dict(GM_, mics_head=10.0)
FM_H3 = dict(FM, mics_head=3.0)            # MiCS heads instead of cluster-LMC
GM_H01C = dict(GM_, mics_head=0.1, gmics_kmin=4, gmics_kmax=32)
GM_H03C = dict(GM_, mics_head=0.3, gmics_kmin=4, gmics_kmax=32)
GM_H1C = dict(GM_, mics_head=1.0, gmics_kmin=4, gmics_kmax=32)
GM_H03 = dict(GM_, mics_head=0.3)
# MiCS heads early only (organise clusters, then t-SNE re-settles local structure).
GM_H1E = dict(GM_, mics_head=1.0, mics_until=0.6)
GM_H3E = dict(GM_, mics_head=3.0, mics_until=0.6)
GM_H3E5 = dict(GM_, mics_head=3.0, mics_until=0.5)
GM_H1EC = dict(GM_, mics_head=1.0, mics_until=0.6, gmics_kmin=4, gmics_kmax=32)

# MiCS heads with time schedules (weight decays to 0 at mics_until; mics_early also runs during exaggeration).
GM_HLIN = dict(GM_, mics_head=1.0, mics_until=0.6, mics_decay='linear')
GM_H03 = dict(GM_, mics_head=0.3, mics_until=0.6)
GM_HE = dict(GM_, mics_head=1.0, mics_until=0.33, mics_early=True)
GM_HEL = dict(GM_, mics_head=2.0, mics_until=0.6, mics_early=True, mics_decay='linear')

# MiCS heads "pushed to the max", with the owner's MiCS+LMC tricks: temperature 10, every level each step,
# k0 x {1,2,4,8} ladder + a fine level; 'hier' = nested levels (Ward merges of a fine e-means).
_MX = dict(GM_, mics_head_temp=10.0, mics_head_k=99)
GM_MXL = dict(_MX, mics_head=1.0, mics_pool='ladder')
GM_MXH = dict(_MX, mics_head=1.0, mics_pool='hier')
GM_MXH3 = dict(_MX, mics_head=3.0, mics_pool='hier')
GM_MXH3E = dict(_MX, mics_head=3.0, mics_pool='hier', mics_until=0.6, mics_decay='linear')
GM_MXHF = dict(_MX, mics_head=1.0, mics_pool='hier', mics_k0=16, mics_fine=2048)

# Freeze candidates: point LMC 4 + cluster-LMC, with/without fading MiCS heads.
FM_L4G1 = dict(FM_L4, gmics=1.0)
FM_L4G2 = dict(FM_L4, gmics=2.0)
FM_L4G1H = dict(FM_L4G1, mics_head=1.0, mics_until=0.6, mics_decay='linear')
FM_L4H = dict(FM_L4, mics_head=1.0, mics_until=0.6, mics_decay='linear')

# Coherent forces: LMC / MiCS pushes averaged over the kNN graph ('graph') or micro-centre ('centre'), so
# neighbourhoods move together (a parametric-map-like smoothness) - aims at global gain without local cost.
FM_L4S = dict(FM_L4, lmc_coherent='graph')
FM_L7S = dict(FM_L7, lmc_coherent='graph')
FM_L7S4 = dict(FM_L7, lmc_coherent='graph', coherent_hops=4)
FM_L7C = dict(FM_L7, lmc_coherent='centre')
GM_HLINS = dict(GM_HLIN, mics_coherent='graph')
GM_HLIN3S = dict(GM_HLIN, mics_head=3.0, mics_coherent='graph')
GM_HLIN3C = dict(GM_HLIN, mics_head=3.0, mics_coherent='centre')
# Hybrid with DREAMS (PCA-anchored regulariser) on top of LMC.
FM_L4G1D1 = dict(FM_L4G1, dreams=0.1, dreams_ref='pca')
FM_L4G1D3 = dict(FM_L4G1, dreams=0.3, dreams_ref='pca')
FM_L4G1D3d = dict(FM_L4G1, dreams=0.3, dreams_ref='pca', dreams_schedule='decay')

# Batch 2: micro-centre-coherent LMC moves the local/global frontier (b1: L7C R10 +.007 vs L7, Sp -.008).
FM_L5C = dict(FM, tsne_lmc2=5.0, lmc_coherent='centre')
FM_L7C1 = dict(FM, tsne_lmc2=7.0, lmc_coherent='centre', coherent_mix=1.0)
FM_L10C = dict(FM, tsne_lmc2=10.0, lmc_coherent='centre')
FM_L10C1 = dict(FM, tsne_lmc2=10.0, lmc_coherent='centre', coherent_mix=1.0)
FM_L10 = dict(FM, tsne_lmc2=10.0)
H_L7C = dict(FM_L4G1H, tsne_lmc2=7.0, lmc_coherent='centre')
H_L10C1 = dict(FM_L4G1H, tsne_lmc2=10.0, lmc_coherent='centre', coherent_mix=1.0)

# Batch 3: geodesic LMC targets (micro-centre kNN-graph shortest paths), aimed at DEMaP / manifolds.
H_G3 = dict(FM_L4G1H, lmc_geo=0.3)
H_G6 = dict(FM_L4G1H, lmc_geo=0.6)
H_G10 = dict(FM_L4G1H, lmc_geo=1.0)
H_G6k20 = dict(FM_L4G1H, lmc_geo=0.6, geo_k=20)
H_G6L7C = dict(FM_L4G1H, lmc_geo=0.6, tsne_lmc2=7.0, lmc_coherent='centre')

# Batch 4: intrinsic-dimension-adaptive geodesic LMC (weight 1 below ID 10, 0 above ID 20).
H_GA = dict(FM_L4G1H, lmc_geo='auto')
H_GA7C = dict(FM_L4G1H, lmc_geo='auto', tsne_lmc2=7.0, lmc_coherent='centre')
H_GA7Cn = dict(H_GA7C, geo_id=(8.0, 16.0))
# Final candidates (with/without fading MiCS heads) on top of adaptive geodesic + coherent LMC 7.
X_GEO = dict(FM_L4G1, lmc_geo='auto', geo_id=(8.0, 16.0), tsne_lmc2=7.0, lmc_coherent='centre')
X_GEOH = dict(X_GEO, mics_head=1.0, mics_until=0.6, mics_decay='linear')   # = H_GA7Cn

# Batch 8: local refinements on X_GEOH.
X_E05 = dict(X_GEOH, lmc_end=0.5)
X_E02 = dict(X_GEOH, lmc_end=0.2)
X_I750 = dict(X_GEOH, tsne_iters=750)
X_M3 = dict(X_GEOH, ms_mix=0.3)
X_M7 = dict(X_GEOH, ms_mix=0.7)
X_K60 = dict(X_GEOH, n_neighbors=60)
X_GEOHT = dict(X_GEOH, tuck=2.0)
# 2026-11-29 component audit on the extended suite: is cluster-LMC / are MiCS heads needed in the winner?
X_GEO0 = dict(X_GEO, gmics=0.0)                       # point LMC (geodesic, centre-coherent) only
X_GEOH0 = dict(X_GEOH, gmics=0.0)                     # + MiCS heads, no cluster-LMC
# Literature ideas on the winner (2026-11-29): PaCMAP mid-near pairs (early), densMAP-style density force.
X_MN10 = dict(X_GEOH, tsne_midnear=10.0)
X_MN30 = dict(X_GEOH, tsne_midnear=30.0)
X_MN100 = dict(X_GEOH, tsne_midnear=100.0)
X_DS1 = dict(X_GEOH, tsne_dens=1.0)
X_DS3 = dict(X_GEOH, tsne_dens=3.0)
X_DS10 = dict(X_GEOH, tsne_dens=10.0)
X_IG = dict(X_GEOH, init_geo=True)                    # skeleton start = MDS of the (geodesic) centre targets
X_D08 = dict(X_GEOH, dof=0.8)                         # heavier tail (Kobak et al. 2019)
X_D06 = dict(X_GEOH, dof=0.6)
X_IG2 = dict(X_GEOH, init_geo=True)                   # (X_IG ran before init_geo applied to the smacof layout: = X_GEOH)

# Batch 10 (2026-11-30): local quality. All on the lean engine.
X_DS = dict(X_GEOH, aff_ds=30)                       # doubly stochastic affinities (Sinkhorn)
X_AD95 = dict(X_GEOH, lmc_adapt=0.95)                # adaptive LMC weight (Lagrangian, original Anchor scheme)
X_AD90 = dict(X_GEOH, lmc_adapt=0.90)
X_EMA = dict(X_GEOH, lmc_ema=0.8)                    # EMA of the stochastic LMC gradient (variance reduction)
X_PC100 = dict(X_GEOH, polish_c=100)                 # final 100 iterations: plain t-SNE, cluster means held
X_PC100F = dict(X_GEOH, polish_c=100, polish_k=256)
X_CM8 = dict(X_GEOH, coherent_mix=0.8)
X_CM10 = dict(X_GEOH, coherent_mix=1.0)
X_R75 = dict(X_GEOH, late_rho=0.75)                  # last 200 iterations: exaggeration x .75 (more repulsion)
X_R50 = dict(X_GEOH, late_rho=0.5)
X_PCG = dict(X_GEOH, lmc_pcgrad=True)                # PCGrad: global terms projected off conflicting t-SNE forces
X_MS7 = dict(X_GEOH, ms_mix=0.7)                     # more weight on the 15-NN fuzzy affinities
X_MS9 = dict(X_GEOH, ms_mix=0.9)
X_C15 = dict(X_GEOH, rep_cell=0.15)                  # finer FFT grid
X_FN1 = dict(X_GEOH, fnr=1.0)                        # false-neighbour repulsion (trustworthiness pairs)
X_FN3 = dict(X_GEOH, fnr=3.0)
X_FN10 = dict(X_GEOH, fnr=10.0)
# Our engine as a plain t-SNE (no global terms), to see whether the t-SNE part itself can be improved locally.
T0 = dict(X_GEOH, tsne_lmc2=0.0, gmics=0.0, mics_head=0.0, rigid=0.0, lmc_geo=0.0)
T_R75 = dict(T0, late_rho=0.75)
T_FN3 = dict(T0, fnr=3.0)
# Batch 11: variance of the stochastic LMC (all points per iteration, more landmarks), coherence, frontier, local-first t-SNE.
X_M64 = dict(X_GEOH, lmc_m=65536)
X_M64L = dict(X_GEOH, lmc_m=65536, lmc_landmarks=128)
X_EMA9 = dict(X_GEOH, lmc_ema=0.9)
X_L4 = dict(X_GEOH, tsne_lmc2=4.0)
X_L4R = dict(X_GEOH, tsne_lmc2=4.0, late_rho=0.75, lmc_ema=0.8)
T_R50 = dict(T0, late_rho=0.5)
T_MS7R = dict(T0, ms_mix=0.7, late_rho=0.75)
# Batch 12: why is our t-SNE core (T0) locally behind openTSNE? One difference at a time (openTSNE baseline:
# PCA-50 before kNN, perplexity 30 affinities, PCA init, no snapping, exaggeration 1 after EE).
T_K50 = dict(T0, knn_dim=50)                         # kNN / affinities on PCA-50 (as the openTSNE baseline)
T_P = dict(T0, affinity='perplexity')
T_NS = dict(T0, snap_every=0)
T_LX1 = dict(T0, late_exag=1.0)
T_C15 = dict(T0, rep_cell=0.15)
T_OT = dict(T0, knn_dim=50, affinity='perplexity', snap_every=0, late_exag=1.0)
X_K50 = dict(X_GEOH, knn_dim=50)
X_K50M = dict(X_GEOH, knn_dim=50, lmc_m=65536)
# Batch 13: late exaggeration ('auto', up to 3 for low ID) costs kNN recall on manifolds (T_LX1 recovers openTSNE level).
X_LX1 = dict(X_GEOH, late_exag=1.0)
X_LXU5 = dict(X_GEOH, late_exag_until=0.5)
X_LXU7 = dict(X_GEOH, late_exag_until=0.75)
X_LXC1 = dict(X_GEOH, late_exag_cap=1.0)
X_LX1M = dict(X_GEOH, late_exag=1.0, lmc_m=65536)
X_LXU5M = dict(X_GEOH, late_exag_until=0.5, lmc_m=65536)
T_LX1R = dict(T0, late_exag=1.0, late_rho=0.75)
T_OTR = dict(T_OT, late_rho=0.75)

# Batch 14 (round e5): global-term schedule (decay after mid-phase, as the original Anchor lmc_decay),
# Laplacian smoothing of the LMC gradient over the kNN graph, longer optimisation. Base: X_LXU5M.
X_D50F3 = dict(X_LXU5M, lmc_decay_from=0.5, lmc_floor=0.3)
X_D0F3 = dict(X_LXU5M, lmc_decay_from=0.0, lmc_floor=0.3)
X_D50F0 = dict(X_LXU5M, lmc_decay_from=0.5, lmc_floor=0.0)
X_SM2 = dict(X_LXU5M, lmc_smooth=2)
X_SM5 = dict(X_LXU5M, lmc_smooth=5)
X_SM2D = dict(X_LXU5M, lmc_smooth=2, lmc_decay_from=0.5, lmc_floor=0.3)
X_U5L4 = dict(X_LXU5M, tsne_lmc2=4.0)
X_U3M = dict(X_GEOH, late_exag_until=0.3, lmc_m=65536)
X_I1K = dict(X_LXU5M, tsne_iters=1000)
T_I1K = dict(T_LX1, tsne_iters=1000)

# Batch 15 (round e6, from the second literature pass): main-phase lr n/12 (Boehm et al. 2022), heavier tails
# alpha .9/.8 (Kobak et al. 2019: kNN preservation at k=50 peaks near .9), smaller perplexity (Kobak & Berens 2019).
X_LR12 = dict(X_LXU5M, lr_div=12.0)
X_LR4 = dict(X_LXU5M, lr_div=4.0)
X_DOF9 = dict(X_LXU5M, dof=0.9)
X_DOF8 = dict(X_LXU5M, dof=0.8)
X_P15 = dict(X_LXU5M, perplexity=15.0)
T_LR12 = dict(T_LX1, lr_div=12.0)
T_DOF9 = dict(T_LX1, dof=0.9)
T_P15 = dict(T_LX1, perplexity=15.0)
X_MS3 = dict(X_LXU5M, ms_mix=0.3)
T_MS3 = dict(T_LX1, ms_mix=0.3)

# Batch 16 (round e7): affinity mix further toward perplexity, combined with the main-phase lr n/4.
X_MS1 = dict(X_LXU5M, ms_mix=0.15)
X_MS0 = dict(X_LXU5M, ms_mix=0.0)
X_MS3L4 = dict(X_MS3, lr_div=4.0)
X_MS1L4 = dict(X_MS1, lr_div=4.0)
X_MS3L2 = dict(X_MS3, lr_div=2.0)
T_MS0 = dict(T_LX1, ms_mix=0.0)
T_MS0NS = dict(T_LX1, ms_mix=0.0, snap_every=0)
T_MS0I = dict(T_LX1, ms_mix=0.0, tsne_iters=1000)
T_MS3NS = dict(T_MS3, snap_every=0)

# Batch 17 (round f1, LCMC as the north star). Base: the frozen X_MS1L4.
# Diagnosis: which global component costs LCMC.
D_NOLMC = dict(X_MS1L4, tsne_lmc2=0.0)
D_NOGM = dict(X_MS1L4, gmics=0.0)
D_NORIG = dict(X_MS1L4, rigid=0.0)
D_NOHEAD = dict(X_MS1L4, mics_head=0.0)
D_NOSNAP = dict(X_MS1L4, snap_every=0)
D_NOGEO = dict(X_MS1L4, lmc_geo=0.0)
# Neighbour-set matching force (attract missed true K-neighbours, repel map intruders; K in {10, 30, 90}).
N1 = dict(X_MS1L4, nsm=1.0)
N3 = dict(X_MS1L4, nsm=3.0)
N3A = dict(X_MS1L4, nsm=3.0, nsm_r=0.0)
N3R = dict(X_MS1L4, nsm=3.0, nsm_r=3.0)
N3L = dict(X_MS1L4, nsm=3.0, nsm_from=0.5)
# Final local phase with the ~1024 micro-centre means held (global structure kept at micro-centre resolution).
PM100 = dict(X_MS1L4, polish_c=100, polish_micro=True)
PM200 = dict(X_MS1L4, polish_c=200, polish_micro=True)
T_N3 = dict(T_MS3, nsm=3.0)
# (NSM: every strength/scale lowered LCMC on COIL-20 and mfeat in a direct sweep, e.g. COIL-20 .789 -> .782 at
#  nsm .1, -> .608 with intruder repulsion; not run on the full set.)
X_LX1F = dict(X_MS1L4, late_exag=1.0)
X_I1KF = dict(X_MS1L4, tsne_iters=1000)

# Batch 18 (round f2): the point LMC accounts for all of the full method's LCMC cost (round f1: without it
# LCMC +.0124, 25+/2-). Its gradient projected onto rigid / similarity motions of groups of ~16-32 points, so the
# global term moves groups and leaves neighbour sets inside a group to the t-SNE terms; weight raised to compensate.
P32 = dict(X_MS1L4, lmc_proj=32)
P32W14 = dict(X_MS1L4, lmc_proj=32, tsne_lmc2=14.0)
S16W14 = dict(X_MS1L4, lmc_proj=16, lmc_proj_mode='sim', tsne_lmc2=14.0)
S32W14 = dict(X_MS1L4, lmc_proj=32, lmc_proj_mode='sim', tsne_lmc2=14.0)
S16W10 = dict(X_MS1L4, lmc_proj=16, lmc_proj_mode='sim', tsne_lmc2=10.0)
X_W4 = dict(X_MS1L4, tsne_lmc2=4.0)

# Batch 19 (round f3): non-metric LMC (Kruskal rank-image target: the map's own sampled values re-ordered by the
# data distances' ranks; only rank violations penalised, t-SNE free to stretch distances monotonically).
NM1 = dict(X_MS1L4, lmc_nm=1.0)
NM1W10 = dict(X_MS1L4, lmc_nm=1.0, tsne_lmc2=10.0)
NM1W5 = dict(X_MS1L4, lmc_nm=1.0, tsne_lmc2=5.0)
NMS16W14 = dict(X_MS1L4, lmc_nm=1.0, lmc_proj=16, lmc_proj_mode='sim', tsne_lmc2=14.0)
NMP32W14 = dict(X_MS1L4, lmc_nm=1.0, lmc_proj=32, tsne_lmc2=14.0)
# batch 20 (round f4): non-metric LMC follow-ups
NM1I1K = dict(NM1, tsne_iters=1000)
NM1H = dict(X_MS1L4, lmc_nm=0.5)
NM1W6 = dict(X_MS1L4, lmc_nm=1.0, tsne_lmc2=6.0)
NM1W6I1K = dict(NM1W6, tsne_iters=1000)
NM1I1KLR8 = dict(NM1I1K, lr_div=8.0)
NM1I1KLR2 = dict(NM1I1K, lr_div=2.0)
# Optional visual contrast phase (not a default change): attraction x(1 + c) over the last 150 iterations.
NM1I1KC05 = dict(NM1I1K, contrast=0.5)
NM1I1KC1 = dict(NM1I1K, contrast=1.0)
NM1I1KC2 = dict(NM1I1K, contrast=2.0)
X_C05 = dict(X_MS1L4, contrast=0.5)
X_C1 = dict(X_MS1L4, contrast=1.0)
X_C2 = dict(X_MS1L4, contrast=2.0)

# Batch 18 (2026-12-04): MiCS heads on map clusterings; graph construction (per-point, shared-neighbour, dynamic).
H_MAP = dict(X_MS1L4, mics_pool='map')                    # head clusterings = e-means of the map after early exag.
H_MAP8 = dict(H_MAP, mics_until=0.8)
G_IDA = dict(X_MS1L4, aff_idmix=(8.0, 16.0, 0.0, 0.3))    # fuzzy share 0 at local ID <= 8 -> .3 at >= 16
G_IDB = dict(X_MS1L4, aff_idmix=(8.0, 16.0, 0.3, 0.0))    # reverse
G_SNN = dict(X_MS1L4, aff_snn=1.0)                        # shared-neighbour reliability (15-NN), rows renormalised
G_SCH1 = dict(X_MS1L4, aff_sched=(0.0, 0.5))              # dynamic: wide (perplexity) -> sharper (fuzzy) graph
G_SCH2 = dict(X_MS1L4, aff_sched=(0.5, 0.0))              # dynamic: sharp -> wide
G_RANK = dict(X_MS1L4, aff_rank=(10.0, 0.5))              # half of the wide kernel by neighbour rank, 1 / (r + 10)
# Round h (2026-12-04): iterate on map-clustered heads and per-point-type shared-neighbour weights.
H_MAP2 = dict(H_MAP, mics_head=2.0)
H_MAPK8 = dict(H_MAP, mics_head_k=8)
G_SNNID = dict(X_MS1L4, aff_snn=1.0, aff_snn_id=(6.0, 14.0))       # SNN only at high local ID
G_SNNID2 = dict(X_MS1L4, aff_snn=2.0, aff_snn_id=(6.0, 14.0))
G_SNN05 = dict(X_MS1L4, aff_snn=0.5)
# The owner's MiCS+LMC target in the engine: per-row ranks of the landmarks (point LMC on rank targets).
L_ROWR = dict(X_MS1L4, lmc_rank='row')                    # ranks of the (geo-gated) Euclidean distances
L_ROWCC = dict(X_MS1L4, lmc_rank='row_cc')                # mean of cosine and Chebyshev ranks (PCA space)
# Round i: data-side target (global ranks) and the owner's adaptive weight (beta / current correlation).
L_GRANK = dict(X_MS1L4, lmc_rank='global')
L_AD = dict(X_MS1L4, lmc_beta_r=True)                    # weight 7 / r
L_AD6 = dict(X_MS1L4, lmc_beta_r=True, tsne_lmc2=6.0)    # weight 6 / r (about 7 at r = .86)
L_ROWRAD = dict(L_ROWR, lmc_beta_r=True)                 # the owner's LMC: row ranks + beta / r
# Round j: global-term schedule over the whole run (t = fraction of all iterations; early exaggeration = 0 .. 1/3)
# and per-centre adaptive weights (misfit change against the skeleton start).
S_EE = dict(X_MS1L4, lmc_sched=((0, 1), (1, 1)))                                   # global from the start
S_HL = dict(X_MS1L4, lmc_sched=((0, 2), (0.333, 2), (0.667, 1), (1, 1)))           # strong early, then base
S_HL0 = dict(X_MS1L4, lmc_sched=((0, 0), (0.332, 0), (0.333, 2), (0.667, 1), (1, 1)))  # main phase: 2 -> 1
S_LH = dict(X_MS1L4, lmc_sched=((0, 0), (0.332, 0), (0.333, 0.25), (0.667, 1), (1, 1.5)))  # local first, rising
S_LB = dict(X_MS1L4, lmc_sched=((0, 0), (0.332, 0), (0.333, 1), (0.8, 1), (1, 1.5)))   # late boost
P_PC1 = dict(X_MS1L4, lmc_pc=1.0)
P_PC05 = dict(X_MS1L4, lmc_pc=0.5)
# Round l: new graph weight formulas (wide perplexity part of the multiscale graph).
K_VOL = dict(X_MS1L4, aff_vol=1.0)          # volume kernel (d / d_k)^local ID
K_VOL5 = dict(X_MS1L4, aff_vol=0.5)         # half volume, half squared distance
K_ANI4 = dict(X_MS1L4, aff_aniso=4.0)       # tangent-aware distances, off-manifold offsets x2
K_ANI16 = dict(X_MS1L4, aff_aniso=16.0)     # off-manifold x4
K_GEO5 = dict(X_MS1L4, aff_geo=0.5)         # half geometric symmetrisation
K_GEO1 = dict(X_MS1L4, aff_geo=1.0)         # geometric only (one-sided edges dropped)
K_VA = dict(X_MS1L4, aff_vol=1.0, aff_aniso=4.0)
K_LOF = dict(X_MS1L4, aff_lof=1.0)                 # outlier correction (row mass / LOF)
K_LOF2 = dict(X_MS1L4, aff_lof=2.0)
K_ADAPT = dict(X_MS1L4, aff_adapt=(6.0, 16.0))      # per-point Gaussian / volume blend by local ID
# Round m: map-side kernel family (UMAP a, b; t-SNE = 1, 1) and gap-aware cut-off.
M_UMAP = dict(X_MS1L4, map_ab=(1.577, 0.895))        # UMAP's kernel for min_dist .1, spread 1
M_B12 = dict(X_MS1L4, map_ab=(1.0, 1.25))            # sharper core, lighter tail
M_B09 = dict(X_MS1L4, map_ab=(1.0, 0.9))             # heavier tail
K_GAP = dict(X_MS1L4, aff_gap=(1.5, 0.1))
K_GAP2 = dict(X_MS1L4, aff_gap=(1.3, 0.2))
# Round n: ideas from PaCMAP / LocalMAP on the fast engine.
P_MN1 = dict(X_MS1L4, tsne_midnear=1.0, midnear_until=0.33)      # mid-near pairs, global first (PaCMAP)
P_MN10 = dict(X_MS1L4, tsne_midnear=10.0, midnear_until=0.33)
P_LMAP = dict(X_MS1L4, fp_damp=(0.5, 0.9, 1.0))     # LocalMAP: damp long kNN edges in the second half
P_LMAP2 = dict(X_MS1L4, fp_damp=(0.3, 0.8, 1.0))
P_KSC = dict(X_MS1L4, knn_scaled=60)                # PaCMAP's locally scaled neighbour choice
P_PAC = dict(X_MS1L4, knn_scaled=60, tsne_midnear=10.0, midnear_until=0.33, fp_damp=(0.5, 0.9, 1.0))
# Round o: from the 2024-26 literature scan.
R_POW15 = dict(X_MS1L4, aff_pow=1.5)        # row-wise power transform (Mohebi et al. 2026)
R_POW2 = dict(X_MS1L4, aff_pow=2.0)
R_POW125 = dict(X_MS1L4, aff_pow=1.25)
R_MNEG1 = dict(X_MS1L4, midneg=1.0)         # mid-near hard negatives (ParamRepulsor)
R_MNEG3 = dict(X_MS1L4, midneg=3.0)
R_MP5 = dict(X_MS1L4, aff_mp=0.5)           # mutual proximity (hubness)
R_MP1 = dict(X_MS1L4, aff_mp=1.0)
# Round p: online per-region tuning (SPSA on cheap proxies), anchor/adapt.py.
A_RT = dict(X_MS1L4, region_tune=dict(regions=64))                          # both knobs, beta 1
A_RTL = dict(X_MS1L4, region_tune=dict(regions=64, beta=0.5))               # leaning local
A_RTW = dict(X_MS1L4, region_tune=dict(regions=64, knobs=(True, False)))    # global weight only
A_RTA = dict(X_MS1L4, region_tune=dict(regions=64, knobs=(False, True)))    # attraction only
A_RTG = dict(X_MS1L4, region_tune=dict(regions=64, knobs=(True, True, True)))     # + neighbourhood size per region
A_RTGO = dict(X_MS1L4, region_tune=dict(regions=64, knobs=(False, False, True)))  # neighbourhood size only
# Regions reused from the e-means pool; per-cluster preview of the neighbourhood size (sharp-graph share).
A_RTP = dict(X_MS1L4, region_tune=dict(regions=64, source='pool', knobs=(True, True, True), preview=(0.05, 0.15, 0.35)))
A_RTPO = dict(X_MS1L4, region_tune=dict(regions=64, source='pool', knobs=(False, False, True), preview=(0.05, 0.15, 0.35)))
A_PRV = dict(X_MS1L4, region_tune=dict(regions=64, source='pool', knobs=(False, False, True), preview=(0.05, 0.15, 0.35), eta=0.0))  # preview only
# Per-dataset auto-configuration from subsample previews (graph mix x global weight; first = reference).
AC_MIX = dict(X_MS1L4, auto_config=dict(candidates=[{}, dict(ms_mix=0.5), dict(ms_mix=0.3)], eps=0.01))
AC_MW = dict(X_MS1L4, auto_config=dict(candidates=[{}, dict(ms_mix=0.5), dict(tsne_lmc2=10.0), dict(ms_mix=0.5, tsne_lmc2=10.0)], eps=0.01))
SHARP5 = dict(X_MS1L4, ms_mix=0.5)               # the uniform lead from the region study
AC_MIXP = dict(X_MS1L4, auto_config=dict(candidates=[{}, dict(ms_mix=0.5), dict(ms_mix=0.3)], eps=0.01, mode='patch'))
# What should the heads predict? (round q)
H_FINE = dict(X_MS1L4, mics_pool='fine')              # + micro-centre (~1024) and ~512-cluster levels
H_DEC = dict(X_MS1L4, mics_dec=1.0)                   # + decoder head (map -> top-10 PCs), fading like the heads
H_DEC3 = dict(X_MS1L4, mics_dec=3.0)
H_DECO = dict(X_MS1L4, mics_head=0.0, mics_dec=1.0)   # decoder instead of the classification heads
# Best-of-k full runs with an unsupervised selector (local overlap + 0.5 x global correlation).
B3 = dict(X_MS1L4, best_of=3)
B3L = dict(X_MS1L4, best_of=3, best_of_w=0.0)        # select on local only
# Neighbourhood scale matched to large n (perplexity / neighbour count).
N_P50 = dict(X_MS1L4, perplexity=50.0, n_neighbors=150)
N_P100 = dict(X_MS1L4, perplexity=100.0, n_neighbors=300)
N_PS = dict(X_MS1L4, perp_scale=True)                # perplexity 30 x sqrt(n / 10k) in [30, 90], k = 3 x perplexity
# Cluster-level LMC against the ranks of the data's cluster-mean distances (global-rank target at cluster level).
GR_CL = dict(X_MS1L4, gmics_rank=True)
GR_CL2 = dict(L_GRANK, gmics_rank=True)              # rank targets at both point and cluster level
# Finalising candidates (round t, 2026-12-04): round l / j winners combined.
C1 = dict(X_MS1L4, aff_geo=0.5, lmc_sched=S_HL0['lmc_sched'])   # half geometric symmetrisation + global 2 -> 1 schedule
C2 = dict(C1, lmc_rank='global')                                 # + global-rank point LMC target
C3 = dict(C2, gmics_rank=True)                                   # + rank targets for the cluster-level LMC

# Round u (2026-12-05, base C2 = new default): close the fine-scale (raw-space LCMC) gap to openTSNE by fading the
# global terms (point LMC + cluster LMC, via lmc_sched) only at the very end, when the global layout is set.
U_F20 = dict(C2, lmc_sched=((0, 0), (0.332, 0), (0.333, 2), (0.667, 1), (0.8, 1), (1, 0)))      # last 20 %: 1 -> 0
U_F10 = dict(C2, lmc_sched=((0, 0), (0.332, 0), (0.333, 2), (0.667, 1), (0.9, 1), (1, 0)))      # last 10 %: 1 -> 0
U_F20H = dict(C2, lmc_sched=((0, 0), (0.332, 0), (0.333, 2), (0.667, 1), (0.8, 1), (1, 0.3)))   # last 20 %: 1 -> .3
U_LX1 = dict(C2, late_exag=1.0)                                                                # no late exaggeration
U_F20LX = dict(U_F20, late_exag=1.0)
U_F20S = dict(U_F20, snap_thresh=6.0)                                                          # less snapping too
U_G0 = dict(C2, lmc_geo=0.0)          # Euclidean global target everywhere (owner 2026-12-05: Euclidean unless local suffers)
# Round w: measured global target (user 2026-12-05: "Euclidean unless local suffers"): branch test after the early phase
V_T = dict(C2, lmc_geo='test', geo_test_iters=250)              # 250-iteration branches (end of the weight-2 segment), eps 0.01
V_TF = dict(C2, lmc_geo='test', geo_test_iters=500)             # full main phase in both branches (exact rule, +500 iterations)
# Round y: fade + measured global target
W_T20S = dict(U_F20S, lmc_geo='test', geo_test_iters=250)       # end fade (last 20 %, snap 6) + Euclidean-unless-local-suffers
