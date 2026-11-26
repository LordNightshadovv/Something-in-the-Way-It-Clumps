# Hand-written network: design and revision log

Authoring: Claude Code (claude-opus-5-5), desktop app session, 2026-11-21. Reasoning effort was not verified. Every weight here was written by Claude's own reasoning. Nothing was fitted by gradient descent, an optimizer, an automated search, or copying weights from a fitted model. The harness scripts came from a Sonnet subagent and contain no fitting code.

Feature order (both tasks): `mass, temp, l_bol, t_bol, lratio, surf_dens, l_bol_over_mass, f70_1kpc, f160_1kpc, f250_1kpc, f350_1kpc, f500_1kpc, color_70_250, color_250_350`.
Preprocessing matches the gradient-trained benchmark (`Runs/2026-11-21_cell_D_neural/train.py`). For each task it fills missing values with the training median and z-scores on the raw scale with ddof=0. It does **not** log-transform. Statistics are in `preprocessing/`.

## 0. What the inputs mean in z-units (from training inputs only)

- **No log transform.** Masses, luminosities, fluxes, `lratio` and `L/M` are right-skewed (skew 6–42), so their bulk sits in a narrow band of negative z. For presence, the median `l_bol` is at z = −0.15, p95 is at +0.43, and the maximum is near +36. For `L/M` the maximum is near +67. A positive weight on these features effectively acts as a flag for the extreme tail, and one ReLU unit cannot cap it. I therefore keep weights on heavy-tailed features at ≤0.3 where they push upward. A **negative-direction** unit on a right-skewed feature is bounded, because z ≥ −center/scale, which is about −0.6 for mass and surface density. I use that trick for the absence unit.
- **`lratio` is Lbol/Lsmm, not Lsmm/Lbol.** Its z-correlation with `L/M` is +0.82 (presence) and +0.92 (regression), and with temperature +0.35/+0.50. Larger therefore means more evolved, and I treat it that way.
- **Colour signs.** `color_70_250 = −2.5 log10(f70/f250)`. Positive means redder, colder and younger; more negative means 70 µm-bright, warmer and more evolved. Its correlation with temperature is −0.47. `color_250_350 = −2.5 log10(f250/f350)`. Larger means a colder SED peak, and its correlation with temperature is −0.36.
- **Missing 70 µm is a starless flag, but median filling hides it.** 64% of presence rows lack f70, and `color_70_250` is then filled to z ≈ +0.01. The quartiles of the filled column all sit at that value. A ReLU net cannot isolate that point, so the protostellar signal has to come from `t_bol`, temperature and `L/M`. `t_bol` is close to bimodal: the median is 21.6 K and p75 is 34.9 K, so the protostellar side begins near 28–30 K, at z ≈ +0.1.
- **Fluxes at 1 kpc** are luminosity proxies (flux × d²). Distance itself is not an input. Mass and the long-wavelength fluxes correlate with distance through Malmquist bias, so large values partly mean "far away".

## 0b. Protocol deviation (disclosed before any evaluation)

The training-input tables for the regression task came from rows eligible for mean class, which are clumps with ≥1 accepted Class I/II candidate. That makes the regression table the **presence-positive subset** of the presence training rows. Comparing the two tables before writing v0 showed me class-conditional input differences for presence:
- f70 missing: 44% of positives vs 64% of all rows.
- Median surface density: 0.32 vs 0.175 g cm⁻².
- Median `t_bol`: 29 vs 22 K.
- Median mass: 670 vs 539 M☉.
- Detected-70 µm median `color_70_250`: 1.58 vs 1.40.

The row counts also imply a training presence rate of about 2199/10284 ≈ 0.21. So presence v0 is **not** a pure prior. My physical priors already favoured protostellar indicators and dense clumps, and I used the implied rate for the output bias. The surface-density emphasis was probably reinforced by the leak. Against the leak, I kept the prior sign for `color_70_250` (bluer means more likely). The mean-class target had no such leak: I saw no target statistics for it.

## 1. First attempt v0 (frozen before any target or error inspection)

### Presence v0 — `weights/presence_v0.json`

Output `p = sigmoid(s)`. With `b2 = −1.45`, the median training clump lands at s ≈ −1.77 (p ≈ 0.15). I chose that slightly below the ~0.21 rate because the tails push the mean up.

| unit | pre-activation (z-units) | idea and why | w2 |
|---|---|---|---|
| U1 `protostellar_warmth` | 0.8·t_bol + 0.2·temp − 0.4·color_70_250 − 0.1 | A protostellar or embedded clump makes mid-IR-detectable YSOs likely. `t_bol` is the cleanest protostellar indicator here because it is bimodal. The negative colour weight rewards 70 µm-bright clumps. Missing f70 contributes ≈0. The threshold is z ≈ +0.15 on `t_bol`, about 29 K, the starless/protostellar boundary. Off at the median; ≈2.4 at p95. | +1.0 |
| U2 `dense_reservoir` | 0.6·surf_dens + 0.3·mass + 0.2·f350 + 0.3 | Dense, massive clumps form clusters, so they hold more candidates per aperture. The bias of +0.3 turns the unit on near the median, which is z ≈ −0.3 for each input. The weights are moderate because surface density runs to z = 21: the p99 contribution is ≈+1.5 logit and the maximum ≈+5. | +0.35 |
| U3 `diffuse_starless_absence` | −1.5·mass − 2.0·surf_dens − 0.8·t_bol − 1.0 | Low-mass, low-density, cold clumps rarely host a candidate. This unit points in the **negative** direction of right-skewed features, so it is naturally bounded: ≈1.85 at the emptiest clump, ≈0.4 at the median, and 0 above roughly p70. | −0.8 |
| U4 `luminous_sf_tail` | 0.15·l_bol + 0.1·lratio + 0.15·f70 − 0.3 | Very luminous star-forming clumps host clusters. The unit only switches on above about p95 of `l_bol`. Small coefficients limit the heavy tail to about +3 logit at the extreme. Its sign was uncertain, because bright PAH emission and saturation could suppress catalogue acceptance, so I gave it a small output weight. | +0.2 |

### Mean class v0 — `weights/regression_v0.json`

Output `1 + sigmoid(s)`, with `b2 = +0.4` giving 1.60 at the median clump. That prior assumes Class II is more numerous because its lifetime is longer, partly offset by embedded Class I in clump apertures. The relationship I expect is **non-monotonic**:
- YSOs projected on starless or cold clumps are mostly older, unassociated Class II, so the mean is high.
- Dense protostellar clumps are Class I-rich, so the mean is low.
- Highly evolved clumps (high L/M, warm) have cluster members emerging as Class II, so the mean rises again.
- Very luminous or massive (often distant) clumps lose the fainter Class II to sensitivity, so the mean drops.

The slope near s = 0.4 is about 0.24 class per logit. I kept every unit's typical swing to ≲0.15 class because single-YSO clumps make the target noisy (1 or 2).

| unit | pre-activation (z-units) | idea and why | w2 |
|---|---|---|---|
| R1 `dense_embedded` | 0.5·surf_dens + 0.15·mass + 0.3·color_250_350 + 0 | Dense, cold-peaked clumps hold embedded Class I. Off at the median; ≈2 at p95. | −0.3 |
| R2 `cold_no_protostar` | −0.8·t_bol − 0.3·temp − 0.2 | Low `t_bol` and cold dust mean starless, so associated candidates are likely field Class II. Bounded: ≈0.7 at p25 of `t_bol`. | +0.5 |
| R3 `highly_evolved` | 0.4·temp + 0.15·lratio + 0.15·L/M − 0.5 | A warm, high-L/M clump is an emerging cluster, so Class II appear. Fires above roughly p90 of temperature. | +0.3 |
| R4 `luminous_distant` | 0.3·mass + 0.3·f250 + 0.2·l_bol − 0.2 | High luminosity or mass at 1 kpc usually means far away, so the fainter Class II are missed. Fires above about p80. | −0.15 |

The v0 SHA-256 values are in the freeze table below. They were recorded before `eval_train.py` was first run.

## Freeze record

| file | sha256 | frozen |
|---|---|---|
| `weights/presence_v0.json` | `79ac386a91923bf05a2b483f813c3ad20c803bc1a5ff76cd3b6a52c0ca017bd9` | v0, before any training evaluation |
| `weights/regression_v0.json` | `6d17e7383758ea853c7b5660354e4165fdf92ca7a2d61336c3ecf9f63026b26c` | v0, before any training evaluation |
| `weights/presence_v1.json` | `d3ec279750f0300e3c77a8b4f3ac87a06bbd25bb190a81e2e48a88ef6674b9f0` | revision 1 |
| `weights/presence_v2.json` | `8202d3f6d4399a0a211ecc2851e120723a3b5743edfebcafa1fcce69f2b53f09` | revision 2 — **selected final** |
| `weights/presence_v3.json` | `d8d92cf85ac1067d0e5250a1efd9c5cf42b40758ff5d2c5739968f7b8aa3d412` | revision 3 (rejected) |
| `weights/regression_v1.json` | `21f32845d8d2fccb1927249e15589833a9343579fb63d446463f508723cfc153` | revision 1 |
| `weights/regression_v2.json` | `7885cee068034e12445eead0e6d5aa9f2e40528ef1063cfa04fc515ea313a612` | revision 2 |
| `weights/regression_v3.json` | `41a27e7623e18607b8647dd2fd8f35a4655c12dde918a16e1a0c634ac0077f4a` | revision 3 — **selected final** |

Full training diagnostics for every version are in `outputs/train_eval/{task}_v{0..3}.json`.

## 2. Feedback phase (training rows only)

### Training scores by version

| version | presence log loss | AP | acc@0.5 | mean p | | mean-class RMSE | MAE | mean pred |
|---|---|---|---|---|---|---|---|---|
| constant | 0.5190 | 0.2138 | 0.7862 | 0.2138 | | 0.4753 | 0.4575 | 1.452 |
| v0 | 0.5806 | 0.2906 | 0.7314 | 0.2576 | | 0.4942 | 0.4647 | 1.618 |
| v1 | 0.4971 | 0.3416 | 0.7735 | — | | 0.4524 | 0.4260 | 1.455 |
| v2 | **0.4824** | **0.3617** | 0.7797 | 0.2139 | | 0.4481 | 0.4157 | 1.460 |
| v3 | 0.4819 | 0.3597 | 0.7792 | 0.2264 | | **0.4462** | **0.4082** | 1.455 |

### Presence revision 1 (v0 → v1)
- **Observed.** v0 was worse than the constant on log loss (0.581 vs 0.519), though its AP was above base. The top decile predicted 0.78 against an observed 0.275. Temperature had no relationship: the observed rate was 0.21–0.23 in every quintile, yet the top quintile was predicted at 0.49. The upper quintiles of `l_bol`, `lratio` and `L/M` were predicted at 0.55–0.57 against an observed 0.26. `t_bol` was a step: about 0.13 in q2–q3, 0.29–0.32 in q4–q5, with q4 starting at z = −0.19. Surface density was monotone, 0.09 → 0.39. **70 µm-detected clumps that are *redder* than median had a 0.39 rate**, against 0.175 for missing-or-bluer rows. That is the opposite of my colour prior. `luminous_sf_tail` was more active for y = 0 than for y = 1.
- **Changes.**
  - U1: temp 0.2 → 0. Colour weight removed and moved to U4. `t_bol` 0.8 → 0.6, bias −0.1 → +0.12, which moves the threshold to z = −0.2 to match the step. w2 1.0 → 0.5.
  - U2: w2 0.35 → 0.55.
  - U3: w2 −0.8 → −1.0.
  - U4 replaced: it was the luminous tail and is now `red_70um_embedded` = relu(0.5·color_70_250 − 0.05), w2 +0.6.
- **Why.** Temperature and the luminosity tails do not raise detection. Red-but-detected 70 µm sources are young embedded protostars, which reads more cleanly as "embedded" than as "evolved". Missing f70 sits at z ≈ 0.01, so a positive colour weight isolates detected red sources.

### Presence revision 2 (v1 → v2)
- **Observed.** Log loss fell to 0.497 and AP rose to 0.342. The top decile was still overconfident (0.57 vs 0.39). The q5 rows of mass, `l_bol`, every flux and temperature were over-predicted by 0.06–0.13, while surface-density q5 was about right (0.43 vs 0.39). Red-detected rows were slightly under-predicted (0.36 vs 0.39).
- **Changes.**
  - U2: dropped mass 0.3 → 0 and f350 0.2 → 0 (surface density only); bias 0.3 → 0.25; w2 0.55 → 0.6.
  - U1: `t_bol` 0.6 → 0.45, bias 0.12 → 0.09 (same threshold).
  - U4: w2 0.6 → 0.75.
- **Why.** Mass and fluxes at 1 kpc carry distance and luminosity, which do not raise detection the way surface density does. The `t_bol` step saturates, so the slope beyond the threshold was too steep.

### Presence revision 3 (v2 → v3), rejected
- **Observed.** v2 had log loss 0.482, AP 0.362 and an exactly calibrated mean (0.214). The top decile was still 0.51 vs 0.42 while deciles 8–9 were under-predicted (0.27/0.34 vs 0.31/0.41): unbounded tails stretch the top. Surface-density q4 was under (0.25 vs 0.28).
- **Changes.** U3 bias −1.0 → −0.7, extending the bounded absence unit's steep surface-density slope further up the bulk. U2 w2 0.6 → 0.45. U1 `t_bol` 0.45 → 0.35, bias → 0.07, w2 0.5 → 0.6. b2 −1.45 → −1.2.
- **Result.** Log loss 0.4819 vs 0.4824 (negligible), AP fell to 0.360, and the mean prediction drifted to 0.226. The top decile was still 0.52 vs 0.42.
- **Selection.** **v2 is final.** v3's log-loss gain is 0.0005, far below anything meaningful. Its stated aim of compressing the top tail failed, and both AP and calibration-in-the-large got worse.

### Mean-class revision 1 (v0 → v1)
- **Observed.** v0 was worse than the constant (RMSE 0.494 vs 0.475). The main error was bias: the mean prediction was 1.62 but the training mean is 1.452 and the median is 1, so **Class I dominates**. The target falls monotonically with surface density (1.62 → 1.27), `t_bol` (1.60 → 1.30), temperature, `lratio`, `L/M` and `l_bol`. My `highly_evolved` → Class II unit had the **wrong sign**: corr(h, target) = −0.07. Missing 70 µm (starless) was the high group (1.56 vs about 1.33 when detected). `color_250_350` was weak and slightly positive, the opposite of my R1 term.
- **Changes.**
  - b2 0.4 → −0.24.
  - R1: dropped `color_250_350` (0.3 → 0); bias 0 → 0.1; w2 −0.3 → −0.35.
  - R2: became `diffuse_starless_field` = relu(−0.3·temp − 0.8·t_bol − 0.8·surf_dens − 0.4), w2 0.5 → 0.8.
  - R3: flipped to `protostellar_warm` = relu(0.2·temp + 0.5·t_bol − 0.1), w2 −0.35.
  - R4: bias −0.2 → +0.15; w2 −0.15 → −0.25.
- **Why.** The data say every evolutionary indicator moves the composition *towards* Class I. The "starless clump with field Class II projected on it" idea held up, but the "emerging cluster turns Class II" idea did not.

### Mean-class revision 2 (v1 → v2)
- **Observed.** RMSE 0.452, MAE 0.426. The surface-density residual ran +0.12 (q1), −0.04 (q3), −0.10 (q4): the gradient was too flat. Red-detected 70 µm rows were over-predicted by 0.05–0.08. R2 still correlated +0.06 with the residual.
- **Changes.**
  - R2: surface density −0.8 → −1.4; bias −0.4 → −0.55; w2 0.8 → 1.0.
  - R1: bias 0.1 → 0.3; w2 −0.35 → −0.4.
  - R3: added +0.2·color_70_250.
  - b2 −0.24 → −0.28.
- **Why.** The bounded negative-direction unit can steepen the bulk density slope without amplifying the z ≈ 15 tail. Red 70 µm sources are embedded and Class I-rich.

### Mean-class revision 3 (v2 → v3), selected
- **Observed.** RMSE 0.448, MAE 0.416. Surface density was still +0.07 (q1) and −0.05/−0.07 (q3/q4). Red colour q4 was still −0.06. Luminous q4 was −0.05 but q5 +0.03, and R4 correlated +0.04 with the residual, so the tail was over-corrected. R3 correlated −0.04 with the residual.
- **Changes.**
  - R2: surface density −1.4 → −1.8; bias −0.55 → −0.5.
  - R1: bias 0.3 → 0.45.
  - R3: colour 0.2 → 0.35; w2 −0.35 → −0.45.
  - R4: w2 −0.25 → −0.15.
  - b2 −0.28 → −0.36.
- **Result.** RMSE 0.4462, MAE 0.4082, mean 1.455. **v3 is final** because it was best on both training metrics. Remaining patterns: surface density +0.05 (q1), −0.04 (q3/q4); `l_bol` q5 +0.04.

## 3. Final freeze

Final versions: `presence_v2.json` and `regression_v3.json`, recorded in `FROZEN.json` before any validation or test labels, benchmark predictions, trained weights, or result reports were opened.
