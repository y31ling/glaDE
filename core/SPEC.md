# GLADE `.dat` configuration format (V0.4)

This is the canonical configuration format authored in the Editor and consumed
directly by the optimizers (CPU / GPU) and the glafic backend. It deliberately
mirrors the inline Python config that the legacy `version_*.py` scripts already
use, with two small additions:

* `{lower, upper}` marks a parameter as **optimizable** (a search dimension).
* `$float` / `$int` / `$float{lower,upper}` are **fill-in placeholders** that a
  template inserts; the user must replace them. A placeholder left in a file
  that is actually run is a hard error.

The format is **not** executed as Python. It is read by a restricted parser
(`core.format.parser`) that understands only literals, `{lo,hi}` bounds, lists,
component tuples, and name references — never arbitrary expressions or calls.
The one deliberate exception (V0.8) is the `######`-fenced **cost-function
block**, whose body IS Python and is executed per candidate in a small
sandbox — see "Cost function" below.

---

## 1. Lines and comments

* `#` (outside a string) starts a comment: everything from `#` to the end of
  that *physical* line is dropped. This applies even inside a multi-line
  bracketed value, where bracket-matching simply continues on the next line — so
  a trailing comment inside a multi-line list is fine; just never comment out a
  bracket itself.
* Blank lines are ignored.
* A statement may span multiple physical lines as long as a bracket is open
  (`(`, `[`, `{`) — exactly like the legacy `lens_params = { ... }` blocks.

## 2. Scalar assignments

```
name = value
```

`value` is one of:

| form                         | meaning                                             |
|------------------------------|-----------------------------------------------------|
| `0.3`, `-1`, `2.65e-3`, `1E6`| a fixed number (locked)                             |
| `{lo, hi}`                   | an **optimizable** scalar with bounds `[lo, hi]`    |
| `[ ... ]` / `[[...],...]`    | a Python list literal (observation arrays)          |
| `True` / `False`            | a boolean flag                                       |
| `'text'` / `"text"`         | a string (e.g. an output prefix)                    |
| `name`                       | a reference to an earlier-defined numeric scalar    |
| `$float` / `$int`            | unfilled placeholder (error if run)                 |
| `$float{lower,upper}`        | unfilled placeholder for an optimizable value       |

Multiple assignments to the **same name within one file** is an error.

### Known scalar groups

* **Cosmology**: `omega`, `lambda_cosmo` (alias `lambda`), `weos`, `hubble`
* **Grid**: `xmin`, `ymin`, `xmax`, `ymax`, `pix_ext`, `pix_poi`, `maxlev`
* **Redshifts**: `source_z`, `lens_z` — also usable as references in tuples
* **Source**: `source_x`, `source_y` (each lockable or `{lo,hi}`)
* **Observation** (the four arrays are *hard-required* for a run):
  `obs_positions_mas_list`, `obs_magnifications_list`, `obs_mag_errors_list`,
  `obs_pos_sigma_mas_list`, plus `center_offset_x`, `center_offset_y`,
  `obs_x_flip`, `mag_type` (`'abs'` default | `'ratio'`, see below)
* **Algorithm**: `OPTIMIZER`, `DE_MAXITER`, `DE_POPSIZE`, `DE_ATOL`, `DE_TOL`,
  `DE_SEED`, `DE_POLISH`, `DE_WORKERS`, `EARLY_STOPPING`, `EARLY_STOP_PATIENCE`,
  `CMAES_MAXEVALS`, `CMAES_SEED`, `CMAES_SIGMA0`, `CMAES_POPSIZE`,
  `CMAES_RESTARTS`, `CMAES_TOLFUN`, `CMAES_TOLX`, `CMAES_WORKERS`,
  `CMAES_STOP_AT_LOSS`, `CMAES_EARLY_STOPPING`, `CMAES_EARLY_STOP_PATIENCE`,
  `CMAES_ATOL`, `CMAES_TOL`,
  `JSO_MAXEVALS`, `JSO_SEED`, `JSO_NP_INIT`, `JSO_NP_MIN`, `JSO_H`,
  `JSO_ARC_RATE`, `JSO_PBEST_MAX`, `JSO_WORKERS`,
  `Loss`, `Loss_1`, `Loss_2`, `Loss_3` (V0.8 fenced cost-function blocks,
  see "Cost function"), the legacy `LOSS_COEF_A`, `LOSS_COEF_B`,
  `LOSS_PENALTY_PL`, `CONSTRAINT_SIGMA`,
  `Draw_Graph`, `draw_interval`, `COMPARE_GRAPH`, `SHOW_2SIGMA`,
  `OUTPUT_PREFIX`, `MCMC_*`, `gpu_precision`, `chunk_size`, `abs_mag`,
  `mag_trend_coef`, `Iteration_autosave` (V0.8.2, see "Autosave and resume"),
  `fine_tuning`, `fine_tuning_top_k`, `fine_tuning_diversity`,
  `center_image_ignore`, `ignore_center_mag`, `ignore_global_mag`
  (V0.7.3 selection rule: the image nearest the macro-lens centre is dropped
  only when |mu| < `ignore_center_mag`; `ignore_global_mag` > 0 pre-drops any
  image below it, except inside a compact perturber's trigger zone on
  auto_check paths -- since V0.8.3 only a zone that holds an OBSERVED image
  (`micro_audit.protect_zones`), and an exempted root that is not needed to
  reach n_obs is dropped rather than counted as an extra image;
  `center_image_ignore = False` = the pre-V0.7.3 unconditional lowest-|mu|
  drop at n_obs + 1). On the batched GPU path (V0.8.3) the secondary images
  of compact perturbers are searched for before these cuts -- the
  Chang-Refsdal root of every point mass in closed form, and a 17 x 17 grid
  of Newton starts in a box of half-width clamp(10 theta_scale, 10, 60) mas
  around every compact perturber, verified in fp64 -- and appended to the
  candidate's roots, which then go through the same cuts (so a root at or
  above `ignore_global_mag` counts as an image). `auto_check` accepts
  True/False/0/1/2 — 2 (V0.7.3) = audited with STRICT in-loop gates: a
  candidate is micro-solved only when its plain loss strictly beats the
  previous generation's best AND its actual fixed-convention chi2
  (1 x chi2_pos + 1 x chi2_mag) is <= 300, replacing the default optimistic
  bound (triggered magnification terms erased), which stops gating when every
  image sits in a trigger zone. MCMC and the report layer stay unconditional
  in both modes.
* `OPTIMIZER = 'auto'` selects Auto FIT. This is the default for an unspecified
  Python optimizer, the WebUI and a bare `glade-run` command. The automatic
  policy uses Hybrid for supported point sources, Substructure for movable
  perturbers with a macro lens, DE for FITS and other direct fits, and a
  fixed-model check for a point lens with no free parameters. WebUI Manual
  and explicit library algorithms remain available. See the
  [user manual](../manual/GLADE_Manual_en.md#45j-auto-hybrid-substructure) and
  "Auto and Hybrid search" below. The DE fallback changes the device only: its
  size comes from `DE_POPSIZE`, `DE_MAXITER` and `DE_WORKERS` of the file or
  their defaults. The SHAPE task is still in development: its corner map samples
  the surroundings of the starting models only, so its ranges are lower limits.
* The manual point-source methods include `'hybrid'`, `'substructure'`,
  `'DE'` (scipy Differential Evolution, the historical default),
  `'BIPOP-CMA-ES'` (self-contained Hansen-2009 BI-population restart CMA-ES;
  budget `CMAES_MAXEVALS`, 0 = auto `10000 * ndim`; `CMAES_POPSIZE` 0 = auto
  `4 + floor(3 ln n)`; up to `CMAES_RESTARTS` large restarts) or
  `'jSO'` (the CEC-2017 success-history adaptive DE; budget `JSO_MAXEVALS`,
  0 = auto `10000 * ndim`; `JSO_NP_INIT` 0 = auto `round(25 ln(D) sqrt(D))`).
  Aliases are case-insensitive (`cmaes` / `CMA-ES` / `jso`). All three run on
  every backend: multi-process glafic on `cpu`/`glafic` (workers via
  `CMAES_WORKERS`/`JSO_WORKERS`, defaulting to `DE_WORKERS`), the batched
  Rhongomyniad objective on `gpu`. Extended-source (FITS) runs are DE-only.
* **BIPOP-CMA-ES termination on the incumbent (V0.8.1).** `CMAES_TOLFUN` /
  `CMAES_TOLX` are Hansen's per-run criteria: they end the *current* restart
  and hand the remaining budget to the next one. Two keys end the *whole*
  search instead, both checked once per generation after the history/callback
  emit (so the deciding generation is still recorded and drawn), both acting on
  the global best-so-far, and both spanning restarts:
  * `CMAES_STOP_AT_LOSS` — stop as soon as the incumbent is **<=** this value.
    Absent = off; there is no `0 = disabled` convention because 0 (and, under a
    `Loss` block, a negative value) is a legitimate target.
  * `CMAES_EARLY_STOPPING` (default **False**) with
    `CMAES_EARLY_STOP_PATIENCE` / `CMAES_ATOL` / `CMAES_TOL` — stop after
    `patience` CONSECUTIVE generations in which the incumbent improved by less
    than `atol` (absolute) *or* `tol` (relative). This is literally the test in
    `core.optimize.de.run_de`, applied to the incumbent because that is the
    monotone quantity here: CMA-ES is not elitist, so its per-generation best
    fluctuates where DE's population best cannot.

    **It doesn't work under BIPOP — use `CMAES_STOP_AT_LOSS` instead.** After
    every restart the incumbent is frozen *by construction* for hundreds to
    thousands of generations while a fresh random `x0` catches up (measured
    810+ frozen generations on a 20-dim production fit whose restart budget was
    2232 generations), so the counter reports "no progress" exactly when the
    restart strategy is doing its most valuable work. No patience value fixes
    this: the criterion watches the wrong quantity — a correct one would count
    whole restarts that end without improving the incumbent. Switching it on
    always raises the `cmaes_early_stop_spans_restarts` warning. It remains
    correct for a search that never restarts (`CMAES_RESTARTS = 0`, or a budget
    covering only the first run), which is why it is kept rather than removed.

  The patience and the two tolerances fall back to `EARLY_STOP_PATIENCE`,
  `DE_ATOL` and `DE_TOL` (the pattern `CMAES_SEED` → `DE_SEED` and
  `CMAES_WORKERS` → `DE_WORKERS` already use). The *switch* deliberately does
  NOT fall back to `EARLY_STOPPING`: shipped `.dat` files already pair
  `EARLY_STOPPING = True` / `EARLY_STOP_PATIENCE = 40..50` with
  `OPTIMIZER = 'BIPOP-CMA-ES'`. With both keys absent the search is
  bit-identical to pre-V0.8.1 (verified over sphere / Rosenbrock / Rastrigin at
  three seeds each).

  Every restart also prints a `[cmaes] restart N (large|small): lambda ...`
  line naming the kept incumbent, because the per-iteration log shows the
  global best and a restart therefore looks like a hung optimizer.

  `CMAESResult.stop_reason` reports which criterion ended the search
  (`StopAtLoss(...)`, `EarlyStopping(...)`, `MaxRestarts`, `Budget`); the run
  log prints it as `stopped :` and `status.json` carries it as `stop_reason`.

  Under `fine_tuning` both keys are inherited by EVERY round, the way
  `CMAES_MAXEVALS` already is — they are not stripped per round. Mind the loss
  SCALE when combining `CMAES_STOP_AT_LOSS` with per-round `Loss_1..Loss_3`
  blocks: a threshold tuned on the round-3 cost function may be unreachable, or
  already satisfied at generation 1, under a differently-scaled `Loss_1`.
* `fine_tuning` (default absent = off) runs the staged
  macro → substructure → joint-polish pipeline instead of one global search:

  ```
  fine_tuning = (mode,                # 0 = off, 1 = joint round 2, 2 = solo round 2 (True/False = 1/0)
                 algo1,               # round 1: main lens + source only
                 algo2,               # round 2: substructure, macro frozen
                 algo3, perturb)      # round 3: joint polish; perturb = 0.01 -> ±1%
  fine_tuning_top_k     = 3           # diverse round-1 basins kept as chains
  fine_tuning_diversity = 0.1         # min normalized L∞ distance between basins
  ```

  (V0.8 5-tuple.) Each round's cost function is the file's `Loss_1` /
  `Loss_2` / `Loss_3` block (see "Cost function"); a round without one uses
  the file's `Loss` block — which itself follows the normal precedence down
  to the legacy formula with the file's own `LOSS_COEF_A/B`. The legacy
  **11-tuple** `(mode, algo1, A1, B1, algo2, A2, B2, algo3, perturb, A3, B3)`
  and **14-tuple** (a per-round `mag_trend_coef` `MTn` after each round's
  `B`: `(mode, algo1, A1, B1, MT1, algo2, A2, B2, MT2, algo3, perturb, A3,
  B3, MT3)`) are still accepted: their `AN`/`BN` set `LOSS_COEF_A/B` for that
  round, which only matters when the round runs the legacy formula (or a
  `Loss` block that reads those variables); `MTn` overrides the standalone
  `mag_trend_coef` key inside the pipeline. The |μ| trend is a MACRO-ONLY
  prior: the natural setting is `MT1 ≥ 0`, `MT2 = MT3 = 0` (a nonzero
  `MT2`/`MT3` still runs but emits a `fine_tuning_advisory` warning); with
  the 5- and 11-tuple forms the standalone `mag_trend_coef` key applies to
  round 1 only.

  **Round 1** removes every substructure component and globally fits the
  user-optimizable macro (main-lens + source) parameters; the `top_k`
  mutually-diverse best candidates (two candidates are diverse when at least
  one dimension differs by ≥ `fine_tuning_diversity` of its bound width) seed
  independent chains. **Round 2** freezes each chain's macro — source included —
  at its seed and fits only the substructure `{lo,hi}` parameters: under
  `mode = 1` all substructure components together in ONE joint search; under
  `mode = 2` each substructure ALONE (macro + that one component, every other
  substructure removed, indexes preserved), one solo run after another in
  component order — a substructure with no `{lo,hi}` gets no solo run and
  rejoins fixed — after which the solo bests are re-assembled into one
  combined model and scored (micro-audited when `auto_check` is on); that
  combined score, in the round-2 `A2/B2` convention, is the chain's round-2
  loss (solo losses are NOT additive — each solo run still fits ALL images
  with the other perturbers absent). Per-stage solo results land in
  `ft_round2_<name>_chain<n>/`, the combined model in `ft_round2_chain<n>/`
  as before (`<name>` is the component name sanitized to
  filesystem/URL-safe characters, capped at 24 chars, and — since a `.dat`
  does not forbid duplicate component names — disambiguated with the
  component index on collision). **Round 3**
  prunes chains an order of magnitude worse than the best (`loss > 10× best`),
  then re-opens EVERY deflector/source parameter — user-fixed or optimizable
  alike — in a `value*(1 ± perturb)` box around the chain incumbent and
  polishes; the winner is the surviving chain with the lowest loss (a runner-up
  within 2× is reported — the data may not distinguish the solutions).

  Per-round `algoN` (`DE` / `BIPOP-CMA-ES` / `jSO`; amoeba is the glafic-binary
  rail and is NOT supported) overrides `OPTIMIZER` for that round only (the
  legacy `AN`/`BN` likewise override `LOSS_COEF_A` / `LOSS_COEF_B`); each algorithm still reads
  its own `DE_*`/`CMAES_*`/`JSO_*` budget keys. Components split lens vs
  substructure by the STRICT rule: an explicit `Nl`/`Ns` index suffix wins,
  else the model's schema category (never the report-marker "optimizable ⇒
  substructure" default). Deliberate semantics: redshifts and `hubble` keep
  their original optimizability in round 3 (a user-fixed z is a measurement);
  `_unused` slots stay put; an originally-optimizable exact zero falls back to
  a `perturb*(hi-lo)` half-width, an originally-fixed zero stays fixed; a
  shared `{lo,hi}` variable stays ONE (narrowed) shared dimension. Safety of
  the round-3 box: it is intersected with the original user `{lo,hi}` for
  originally-optimizable parameters and clamped to the engine's hard parameter
  domains (e.g. ellipticity < 1, Sersic n in [0.06, 20]) — crossing those
  makes glafic `exit()` the whole process; a box that collapses under clamping
  keeps the parameter fixed. Round 3 can only IMPROVE a chain: the incumbent
  (box centre) is re-scored under the round-3 objective and kept whenever the
  polish fails to beat it (skipped chains get the same re-scoring, so every
  chain's final loss compares in the same `A3/B3` convention). Activation
  FALLS BACK to a normal single run (with a warning) when: the config has no
  main lens or no substructure, round 1 or round 2 would have nothing to
  optimize, the run is extended-source (FITS), a shared variable spans both
  a lens and a substructure component, or (`mode = 2` only) a shared variable
  spans more than one substructure component (the solo runs would each fit
  their own copy). Round 1 removes the substructure, so a
  macro-only model may form fewer images than observed — consider
  `missing_img_penalty > 0` (or a round-1 `B1 = 0`) if the hard reject empties
  the round-1 landscape. `mag_trend_coef` (default 0 = off, must be ≥ 0)
  adds a one-sided |μ| headroom prior meant for exactly that macro-only round:
  each matched image contributes `coef * max(0, |μ_pred| - |μ_obs|)` — zero
  when the macro under-predicts (positive image: `pred ≤ obs` free, `pred >
  obs` penalized linearly; negative image mirrored), so the search leaves room
  for the substructure to add magnification in round 2. Under `fine_tuning`
  the key applies to round 1 ONLY (rounds 2/3 and the winner's headline
  re-score strip it — the full model must fit magnifications head-on); in a
  plain non-fine_tuning run it applies as set. Combine with `B1 = 0` to fit
  round-1 positions plus the trend prior alone. Per-stage results land in `ft_round1/`,
  `ft_round2_chain<n>/`, `ft_round3_chain<n>/` under the run directory (each
  with `best_params.txt` + a pinned re-runnable single-stage
  `glade_output_*.dat` carrying an explicit `Nl`/`Ns` suffix per component);
  the winner's headline loss is re-expressed in the `.dat`'s own cost
  function (its `Loss` block, or the legacy formula with its own
  `LOSS_COEF_A/B`; per-stage files keep each round's own), and the
  winner then flows through the normal result/triptych/verify/MCMC machinery
  (MCMC is re-seeded over the ORIGINAL user bounds). The three key names (and
  their UPPER-case aliases) are reserved since V0.7.1 — an older `.dat` using
  them as custom variables must rename them. On the Python library path use
  `glade.run_fine_tuning(cfg, backend=...)`; plain `glade.optimize()` runs a
  single stage and only warns about an active key.
* `UnitSetting` (default `'default'`) names a unit profile
  (`<name>.units.json` next to the `.dat` or under `InputFiles/`) that
  declares which units the file is AUTHORED in; values are converted to the
  engine convention at load time. Categories: `mass` (`hinv_msun` default —
  glafic masses really are h^-1 Msun — or `msun`, converted with the fixed
  `hubble`), `obs_pos` (`mas` default or `arcsec`), `comp_pos` (`arcsec`
  default or `mas`; component centres + angular scale radii), `src_pos`
  (`arcsec` default or `mas`). User-defined `{lo, hi}` variables stay
  dimensionless — each reference site's slot decides the unit.
* `abs_mag` (default `True`) compares magnifications by ABSOLUTE value in the
  point-source loss (parity-insensitive: obs `30` vs model `-29` differs by 1,
  not 59 — near critical curves the model parity flips easily and a signed
  comparison punishes an otherwise good match), and the result triptych's
  magnification panel shows `|μ|` (all bars upward from 0). `False` restores
  the signed, parity-sensitive comparison and the signed panel. The two are
  identical whenever the matched signs agree, so well-fit results are
  unaffected. Applies to the point-source path on every backend (DE, MCMC and
  the glafic verification recompute); the extended-source flux chi2 keeps
  glafic's own `chi2_usemag`/parity semantics.
* `mag_type` (an observation key; `'abs'` default, `'ratio'`; alias
  `MAG_TYPE`, value case-insensitive, quoted) says what
  `obs_magnifications_list` / `obs_mag_errors_list` hold. `'abs'`: the
  magnifications μ, compared with the model's μ — every path bit-identical to
  earlier releases. `'ratio'`: flux ratios (or relative fluxes on any common
  scale). Each candidate then gets ONE normalisation shared by its matched
  images, solved in closed form over those with a usable error (σ < 1e29),
  `N = Σ w|f||μ| / Σ w μ²`, `w = 1/σ²`
  (`core.optimize.loss.flux_norm`; 0 when nothing fixes the scale), and every
  magnification comparison uses `N·μ` in place of `μ`:
  `chi2_mag = Σ ((N|μ_i| − |f_i|)/σ_i)²` (signed, `N·μ_i` against `f_i`, under
  `abs_mag = False`), and `mag_trend_raw` likewise. This is glafic's
  `chi2_usemag 0`; the chi2 is invariant under a common rescaling of the
  ratios and their errors, and of the model, so only the ratios matter.
  Because the key rides on `LossConfig.mag_type`, it holds on every scoring
  rail — DE / BIPOP-CMA-ES / jSO, MCMC, `fine_tuning` (all three rounds),
  calcimage, the glafic verification recompute, CPU and GPU — and inside
  `Loss` blocks. The image-selection thresholds (`ignore_center_mag`,
  `ignore_global_mag`) are cuts on the model's own |μ| and are unaffected.
  * The **reference image** is found automatically: the first entry whose
    absolute value is 1 (`loss.ratio_reference`, tolerance 1e-9). The free
    normalisation makes the fit independent of which image carries the 1, so
    it only labels the data — the run log's `[obs]` line and the figure's
    axis. With no such entry the list is fitted as relative fluxes in
    arbitrary units (`ratio_no_reference` warning).
  * Every image, the reference included, needs its own flux error: an error
    of 0 is `obs_error_nonpositive` (with a hint when it is the reference's),
    `1e30` marks an unused flux. Fewer than two usable errors leave
    `chi2_mag` identically 0 (`ratio_underdetermined` warning).
  * The in-loop micro-image audit gates use the same convention
    (`micro_audit.audit_gate_chi2(..., mag_type)`); scored against |μ| a
    ratio list sits at chi2 ~ 1e6 and the audit would never run. The
    optimistic bound re-scores the candidate with the triggered images moved
    onto the normalisation of the untriggered ones
    (`micro_audit.optimistic_mags`), which is the minimum any Σ|μ|
    substitution can reach.
  * The triptych's middle panel becomes "Flux ratio": the observed ratios
    against `N·|μ_pred|` and `N·|μ@obs|` (one N, the loss's own), with the
    reference image named on the axis.
  * `mag_trend_coef` / `mag_trend_raw` act on the normalised fluxes; since N
    is refitted per candidate they no longer mean "leave |μ| headroom"
    (`ratio_mag_trend` warning).
  * Not materialised as a default: an absent key is `'abs'` and adds nothing
    to `cfg.obs`, and the field is excluded from `LossConfig`'s repr, so the
    DE-autosave and MCMC checkpoint fingerprints of existing runs are
    unchanged; writing the key (it is hashed with `cfg.obs`, and named
    explicitly in the MCMC hash) makes a different search.
  * Point-source path only. An extended-source run scores the point-source
    fluxes inside glafic's `c2calc`, where `chi2_usemag` (0 = relative
    fluxes, -1 = magnifications) plays this role (`mag_type_extend` warning).
* `gpu_precision` (default `64`) selects the compute precision of the batched
  GPU paths (DE and MCMC): `64` = fp64 everywhere; `48` = mixed — the
  deflection-field / triangle-test phase runs fp32 while the Newton refine and
  the magnifications keep fp64; `32` = fp32 everywhere. `48`/`32` mainly speed
  up Schramm-quadrature models (`sers`/`nfw`/`king`/...) on consumer GPUs
  (fp64 there runs at 1/64 rate). Other values are a validation error; the
  key has no effect on the CPU/glafic backends, the per-candidate GPU
  fallback, or the extended-source (FITS) batched path (fp64 for now).
* `chunk_size` (a positive integer; omit for automatic) is how many candidates
  the batched GPU path pushes through one CUDA pass. It is **pure batching**:
  the losses are bit-identical for any value, so it only trades memory against
  kernel-launch count. The envelope is set by the Schramm quadrature's
  `(256, chunk, ny, nx)` fp32 intermediate, where `nx = ceil((xmax-xmin) /
  (pix_poi / 2**(maxlev-1))) + 1` — so a wide field at a fine `maxlev` needs a
  small chunk (a 2" field at 6.25 mas is `nx = 321`, and the default chunk 64
  asks for 6.29 GiB in one allocation). Left out, GLADE starts from the
  32/128 heavy-model heuristic (doubled when `gpu_precision` is 48/32) and
  **halves it on every CUDA out-of-memory**, retrying the same population
  slice until it fits; the reduced value then holds for the rest of the run.
  Setting the key skips that probing. Precedence: `chunk_size` › the
  `GLADE_GPU_CHUNK` environment variable › the heuristic. Three or more
  consecutive generations in which the objective throws for the *whole*
  population abort the run — a flat `INVALID_LOSS` landscape is not an
  optimization, and DE would otherwise early-stop on it and report a random
  candidate as the best fit.
* `MCMC_MOVES` (default `'stretch'`, V0.8) picks the ensemble proposal:
  `'stretch'` (`''` / `'default'` / `'none'` are synonyms) is emcee's
  StretchMove, exactly as before; `'de'` is a mixture
  `0.9 x DEMove(gamma0=0.10) + 0.1 x DEMove(gamma0=1.0)` — measured 1.7-2.1x
  more effective samples per step on 20- and 26-dimensional wide-prior chains.
  Snooker is deliberately not offered (emcee 3.1.6's `DESnookerMove` is
  mis-normalised and biases marginals narrow). Any other value raises at run
  time; there is no validate()-time guard.
* `MCMC_INIT_COV` (default unset, V0.8) shapes the initial walker cloud:
  `'laplace'` takes the directions from a finite-difference Hessian at the
  seed and the widths from a profile walk along each; any other value is read
  as the path of an existing emcee HDF5 chain whose sample covariance is used.
  Both then solve one scale so the typical walker sits ~`ndim/2` in log-prob
  below the seed. It is consulted ONLY when `MCMC_PERTURBATION <= 0` and the
  run has a seed (the DE best, or `--seed-params`).
* `MCMC_PERTURBATION` (default `0.01`) is the initial ball as a fraction of
  each box width; `<= 0` (V0.8) means "size it automatically" — scales
  `1e-2 ... 1e-6` are probed and the largest whose median walker still has
  log-prob `>= seed - ndim/2` is used. From Python, `run_mcmc(..., init=)`
  (V0.8.3) takes a caller-built ensemble `(nwalkers, ndim)` in search space
  instead (clipped into the box; ignored on resume).
* Checkpointing (V0.8, point-source only): `run_mcmc(..., checkpoint=path)` —
  `webui/runjob.py --checkpoint`, default `<run dir>/mcmc_chain.h5` — flushes
  every step to HDF5 and resumes an existing file automatically, replaying no
  history and re-seeding no walker. The file carries a `glade_fingerprint`
  attribute hashing the prior, loss, grid, cosmology, the observations, every
  fixed model value and every dimension (V0.8.2 widened it; a chain written by
  V0.8.0/0.8.1 still resumes and is re-stamped; `chunk_size`, pure batching,
  is left out since V0.8.3); a fingerprint or
  `(nwalkers, ndim)` mismatch is a hard error rather than two posteriors
  spliced together. Requires `h5py`.

### Auto and Hybrid search (V0.9)

* **Loss.** Every stage ranks by the configured `Loss` (block, legacy keys or
  active preset, same precedence as everywhere). `optimize/local_loss.py`
  measures the block once per problem: it probes the response to each image
  residual and checks whether the data part is a weighted sum
  `sum(w_i * chi2_pos_img_i) + sum(v_i * chi2_mag_img_i)` at any size.
  * If it is, the weights enter the back-projection proxies and the batched
    Gauss-Newton steps, and local fits minimize the Loss itself.
  * If it is not (tiers, hinges, absolute values), average weights steer the
    global proxies only. Local fits call the block at the solved images.
  * Limits on model parameters are read from the syntax tree of the block:
    top-level `if <condition on parameters>: Loss = INVALID`, and hinge terms
    `Loss += K*max(0, ...)**p` that cost at least 100 for a 10% violation. They
    become constraints with signed distances. Other forms are treated as part of
    the function.
  * A Loss that does not react to the images falls back to DE.
* **Local fits** (`optimize/descent.py`). `descend` runs SLSQP in turns of 25
  iterations, whitened by the Gauss-Newton metric of the turn's first model,
  under the box, the limits of the block, `constraints=` and the cut on a
  tracked central image. `settle` finishes a general Loss: CMA-ES sampling in
  the same metric, on images continued linearly in position and 1/mu around
  solved models, with restarts from randomly reweighted fits. Models made only
  of `sie`, `pow`, `pert` and `point` are first sampled with exact images.
  * **Edges.** The optimum of a tiered Loss lies on an edge, where the images of
    the census can fall on the other side. Local fits of a general Loss
    therefore count every residual as longer by a margin: three times the
    largest difference seen so far between the local and the glafic images of a
    checked model, at most 0.05 standard errors. `settle` takes the difference
    at its own start. If the checked Loss still exceeds this bound, it runs once
    more with three times the margin.
  * **Limits.** Constraints and the limits of the block are strict, but SLSQP
    ends within rounding of an active one, on either side. It therefore aims
    1e-9 inside. A limit on a mass is first reduced to a size of about 1e3, and
    one that only pinned parameters enter keeps no margin. `target="lower"` or
    `"upper"` with `method="augmented"` measures the image offsets in units of
    their motion across the box.
  * **Central image.** A tracked central image is solved from its position in
    the nearest model solved so far. Where it has moved out of the 50 mas window
    of one solve, it is followed in steps along the line between the two models.
    SHAPE tracks the image of the neighbouring model to a new scan point in the
    same way. If a central image that was not tracked brightens beyond its cut
    during a fit of Hybrid or Substructure, it is tracked from there on.
  * **Additional images.** Two more images appear where the source crosses a
    fold caustic, and the local images do not show it. Hybrid and Substructure
    therefore check the whole field on the coarse grid after every turn. If a
    turn ends with an additional pair, `LocalEvaluator.fold` solves for the
    critical point next to it, where det A = 0 and the source is closest to the
    caustic. The signed distance to the caustic becomes a constraint, the turn
    starts again, and the fit moves on along the caustic, 20 micro-arcsec
    outside. Several pairs give several constraints. A model that has additional
    images to begin with is brought back outside in the same way. If no regular
    fold is found (a cusp), the fit returns to the last good model and goes on
    with shorter turns. SHAPE and the plain DE, CMA-ES and jSO runs have no such
    constraint.
  * **Angles.** `pa` and the `theta_gamma` of `pert` have no wall if their box
    covers a multiple of 180 degrees: local steps (`descend`, `settle`, TRF,
    SLSQP and the batched Gauss-Newton steps, also in SHAPE) turn through its
    end and the result is brought back into the box. An angle that enters the
    Loss block or a constraint, a narrower box and a pinned axis keep their
    limits.
  * **Parity.** A local fit never changes the parity of an image. About a third
    of the starts for local fits (at least one) therefore goes to each of the two
    leading parity families, also when the archive is refined again, and a
    general Loss is finished once per family.
* **Admission.** Only the full census (`CandidateVerifier.verify`) admits a model
  to `result.archive`. If the end of a descent has extra images that only the
  census shows, it is first repaired as described above. If that fails, the last
  model on its path that passes the coarse field check is admitted instead.
* **Leader.** After the search the best model is refined again, up to
  `leader_rounds` times (default 8, 0 = off), until the Loss falls by less than
  1e-4 of itself. A round keeps the caustic constraints of the one before. If
  the census rejects its end, the next round has turns of half the length.
* **No valid model.** `optimize` and `auto` return the closest candidate with a
  `RuntimeWarning`: `result.verification.valid` is False, `result.archive` is
  empty, `result.de.stop_reason` is `NoVerifiedModel` and `result.loss` is the
  graded full-field Loss (missing images cost `missing_img_penalty`). The order
  of closeness is: rejected by the Loss, number of wrong images, missing images,
  Loss. `NoVerifiedSolution` is raised only when no candidate forms any image or
  every one violates a constraint. `best_params.txt`, the figure title,
  `glade_output_*.dat`, `status.json` and the WebUI state the failed check.
* **Roots at a fold.** glafic can list an image that solves the lens equation only
  within its own tolerance. Such a root is solved again to 1e-10 arcsec in
  double precision. Beside a fold the search finds both images of a pair if they
  exist. Otherwise it ends where the source is closest to the caustic, removes
  the root and records the distance (`caustic_arcsec`, `ill_conditioned`). This
  label does not affect validity. The roots of the separate glafic run are
  judged in the same way where they differ from the exact images: only those
  that do not exist are dropped, any other difference makes a model `unstable`,
  and so does a root that stays undecided.
* **Checkpoints.** One `.pkl` for Hybrid, Substructure and SHAPE. `fine_tuning`
  writes one file per stage: `glade.auto(cfg, checkpoint="fit.pkl")` puts them
  into `fit_stages/`, and a path without suffix is used as that directory.

### Autosave and resume (V0.8.2)

* `Iteration_autosave = <int >= 0>` (aliases `ITERATION_AUTOSAVE`,
  `iteration_autosave`, `Iteration_Autosave`) — iterations between optimizer
  autosaves. The unit is the algorithm's own progress unit as printed in the
  run log: DE generations; BIPOP-CMA-ES / jSO generations **of the base
  population** (internally `every x lambda_def` / `every x NP_init`
  evaluations, so a doubled-lambda restart keeps the same evaluation cadence);
  MCMC steps. Absent = a quarter of the run (`DE_MAXITER/4`,
  `CMAES_MAXEVALS/lambda_def/4`, `JSO_MAXEVALS/NP_init/4`, `MCMC_NSTEPS/4`,
  at least 1). `0` = periodic saves off — the finished state is still written
  once at the end. Negative or non-integer = `bad_iteration_autosave` (ERROR).
* Each autosave writes, into the run directory, exactly the files the final
  result overwrites again:
  * `autosave/checkpoint.pkl` — the complete optimizer state (population and
    energies, RNG state, adaptation memories, loop counters, plus the batched
    GPU audit gate and chunk size). A pickle of plain Python/numpy values, no
    class instances; written to `*.tmp` and `os.replace`d, so no torn file.
  * `best_params.txt` — header `# GLADE <algo> AUTOSAVE -- provisional,
    iteration N, ...`
  * `glade_output_<run>.dat` — carries a `PROVISIONAL autosave` comment line
  * `result.png` — the title says autosave + iteration
  * `status.json` — provisional `loss`, `iterations`, `fitted`, plus
    `autosave {algorithm, iteration, n_evals, loss, checkpoint, saved_at,
    complete}` and `resume_count`.
* Exactness: the RNG state is part of the checkpoint, so a resumed run walks
  the same trajectory the uninterrupted run would have walked — bit-identical
  results (asserted by `core/tests/test_checkpoint.py`).
* Fingerprint: the checkpoint hashes backend, algorithm, every search dimension
  and its bounds, the observations, every fixed model value (components and
  source), the loss definition, grid, cosmology, redshifts, and every
  algorithm key EXCEPT the execution-only ones (`EXEC_ONLY_KEYS` in
  `core/optimize/checkpoint.py`: budgets, patience/tolerances, workers,
  plotting keys, `chunk_size`, `MCMC_*`, `Iteration_autosave` itself). Any
  fingerprinted change (a bound, `DE_POPSIZE`, `DE_SEED`, the backend, the
  loss, ...) — and likewise a different algorithm or population shape — makes
  the resume a hard `ValueError` telling the user to move the file aside or
  pass `--fresh`, never a silently spliced run. Execution-only keys may change,
  so a **finished** run resumed with a larger `DE_MAXITER` / `CMAES_MAXEVALS` /
  `JSO_MAXEVALS` simply continues (jSO continues with its already-shrunk
  population; BIPOP-CMA-ES continues with the next restart). A run that
  stopped for another reason continues only when that reason is gone: a DE
  early stop is lifted by `EARLY_STOPPING = False` or a raised
  `EARLY_STOP_PATIENCE`; `CMAES_STOP_AT_LOSS` / exhausted `CMAES_RESTARTS`
  still return the stored result at once.
* Resume is automatic: re-running the same worker command into the same run
  directory (`webui/runjob.py --out runs/<id> ...`) picks the checkpoint up and
  prints `[resume] ...` lines for what it found. `--fresh` moves the existing
  `autosave/` directory and `mcmc_chain.h5` aside as `*.bak-<timestamp>` (never
  deleted) and starts over. A checkpoint marked complete returns instantly, so
  a `de+mcmc` run killed during MCMC resumes straight into its MCMC phase.
* `fine_tuning`: every stage gets its own `autosave/ft_<stage>[_chain<n>].pkl`
  and writes its provisional files into that stage's `ft_*` directory; round
  1's checkpoint also carries the basin archive (it is fed by a per-generation
  callback a resumed run does not replay). Finished stages return their stored
  result at once; the interrupted one continues from its last autosave and
  everything derived (seeds, boxes, pruning) is recomputed deterministically.
* MCMC: the chain itself is already flushed every step to `mcmc_chain.h5`
  (V0.8, above). The `Iteration_autosave` cadence additionally writes a
  provisional `mcmc_summary.txt` (header says provisional; burn-in capped at
  half the chain so far), `mcmc_corner.png`, `mcmc_trace.png` (the figures
  are re-rendered at most once a minute -- the cadence is shared with the
  optimizer and MCMC steps can be sub-second), and the `status.json` `mcmc`
  block with `provisional_step`. Extended-source DE runs
  are checkpointed and get a provisional figure too; extended-source MCMC gets
  the provisional summaries but, as before, no chain checkpoint.
* Library API: `glade.optimize(cfg, backend, ..., checkpoint=path_or_Checkpointer)`;
  `Checkpointer(path, every=None, on_save=callable, resume=True)`;
  `Snapshot.result` is a provisional `OptResult`; `OptResult.checkpoint` (with
  `.resumed_iteration`, `.saves`);
  `run_fine_tuning(..., checkpoint_dir=, autosave_hook=(stage, chain, snapshot), resume=)`;
  `run_mcmc(..., autosave_every=, on_autosave=(step, MCMCResult))`.
* Cost: an autosave renders `result.png` through glafic (a few seconds), in the
  main process between generations — the checkpoint is written first, so a
  pathological model that aborts the C binding costs nothing. The default
  quarter-run cadence makes this negligible.

### Cost function (`######` Loss blocks, V0.8)

The loss an optimizer minimises is defined explicitly by a **fenced block**:

```
######
# any Python; every built-in name is a local variable
loss_penalty = 0.0
for i in range(n_img):
    if matched[i] and delta_pos[i] > obs_pos_sigma[i]:
        loss_penalty += 10 * (delta_pos[i] - obs_pos_sigma[i])
Loss = 1 * chi2_mag + 1 * chi2_pos + loss_penalty
######
```

* A fence is a physical line holding nothing but six or more `#`. The first
  fence opens, the next one closes; the body between them is kept verbatim
  (a `#` inside it is a Python comment) and never sees the `.dat` grammar.
  An unterminated fence is a syntax error, so a decorative `######` line
  outside a block is no longer legal.
* The body must assign exactly one of `Loss` (the run's cost function) or
  `Loss_1` / `Loss_2` / `Loss_3` (the cost function of that `fine_tuning`
  round). `loss` / `LOSS` are rejected with a hint. `import` statements and
  double-underscore names are rejected; `np` (numpy) and `math` are provided.
* Built-in variables (point path): `chi2_pos`, `chi2_mag`, `penalty`,
  `mag_trend`, `mag_trend_raw`, `LOSS_COEF_A`, `LOSS_COEF_B`,
  `LOSS_PENALTY_PL`, `mag_trend_coef`, `abs_mag`, `mag_type`, `mag_norm`
  (the free normalisation N of `mag_type = 'ratio'` for this candidate, 1.0
  under `'abs'`; `chi2_mag`, `chi2_mag_img` and `mag_trend_raw` already use
  `mag_norm * pred_mag`, while `pred_mag` itself is always the model's own
  μ), `n_img`, `n_pred`,
  `n_missing`, `missing_img_penalty`; per-image arrays (index 0..n_img-1,
  NaN for an unmatched image) `obs_pos_x/y` [arcsec], `obs_pos_sigma` [mas],
  `obs_mag`, `obs_mag_err`, `pred_pos_x/y`, `pred_mag`, `delta_pos`,
  `delta_x`, `delta_y` [mas], `chi2_pos_img`, `chi2_mag_img`, `matched`; and
  per-image scalars `obs_img<k>_pos_x` … `chi2_mag_img<k>` for k = 1..n_img.
  Extended-source files get glafic's c2calc components `pos`, `flux`, `td`,
  `prior_pt`, `pixel`, `prior_ext`, `prior_lens`, `penalty` plus `W_*`,
  `n_missing`, `missing_img_penalty`. Both modes additionally expose the
  file's OWN model parameters at the candidate's current values:
  `<component>_<param>` (schema parameter names, e.g. `anfw1_c`,
  `sie1_sigma`), `<component>_z`, plus `source_x`, `source_y`, `hubble` —
  component names sanitized to identifiers, duplicates suffixed `_2`, `_3`,
  a built-in name winning any collision, and an unknown name reported as
  `bad_loss` at validation time. They are excluded from `LossConfig`'s repr,
  so they do not enter the MCMC checkpoint fingerprint. The full annotated list is the locked
  header of the WebUI's Settings › Cost Function editor
  (`core.optimize.costfn.header_text`). `Loss = INVALID` rejects a candidate;
  a non-finite result or an exception inside the block rejects it too (one
  warning is printed). The `n_missing * missing_img_penalty` term and the
  image-selection keys stay OUTSIDE the block.
* **Precedence** when a file is loaded: a `Loss` block in the selected files
  › explicit legacy keys (`LOSS_COEF_A/B`, `LOSS_PENALTY_PL`; `W_*` for
  extend) → the historical formula with a `legacy_loss_keys` warning › the
  active preset of the workspace registry `InputFiles/.cost_functions.json`
  (injected as the `Loss` key and listed under the applied defaults) › the
  built-in `legacy` preset, which IS the historical formula and runs on the
  native numpy path. A `Loss` block whose body is the historical formula is
  also routed to the native path (bit-identical to every earlier release).
* **Model parameters** of the candidate are variables too, named after the
  `.dat`: `<name>_<param>` for every component parameter in glafic order
  (`anfw1_mass`, `anfw1_c`, `sers1_re`, … — the schema's parameter names;
  placeholder slots get none), `<name>_z`, plus `source_x`, `source_y` and
  `hubble`. A non-identifier component name is sanitised (`\W` → `_`), a
  duplicated one gets `_2`, `_3`, and a built-in name always wins a collision.
  This is how a parameter prior or penalty is written —
  `Loss = chi2_pos + chi2_mag + 2 * anfw1_c ** 2` — and the same block sees
  the same values on the CPU objective, the batched GPU objective, the MCMC
  log-prob (`logp = -Loss/2`, so `2 * c**2` is a `-c**2` log-prior) and
  `verify`. Validation dry-runs the block with the file's own names at the
  search box's midpoint, so a typo (`anfw1_q`) is a `bad_loss` error; the
  WebUI header/completion and `glade.loss_variables(cfg)` list them.
* The three legacy keys (and `W_*`) remain valid and are always available as
  variables inside a block; templates no longer emit them.
* `Loss` / `Loss_1..3` are reserved algorithm keys since V0.8 (a plain
  `Loss = 3` assignment is a `bad_loss` error). A `Loss_n` block without an
  active `fine_tuning` pipeline warns (`loss_round_unused`).
* Every block is compiled and dry-run on synthetic data at validation time
  (`bad_loss` errors carry the block-relative line). `glade_output_*.dat`
  re-emits the block (preset-injected ones included) so results stay
  self-contained; `tools/verify_to_calcimage.py` copies blocks verbatim.
* **From Python** (`import glade`) the same block is set on a loaded config,
  so a script never has to write a `.dat` to change the loss:

  ```python
  def my_loss(chi2_pos, chi2_mag, delta_pos, obs_pos_sigma, n_img, k=10.0):
      pen = sum(k * max(delta_pos[i] - obs_pos_sigma[i], 0.0)
                for i in range(n_img))
      return chi2_pos + chi2_mag + pen

  glade.set_loss(cfg, my_loss)                        # a function ...
  glade.set_loss(cfg, "1 * chi2_mag + 1 * chi2_pos")  # ... source or expression
  glade.set_loss(cfg, preset="hinge")                 # ... or a saved preset
  glade.set_loss(cfg, my_loss, target="Loss_2")       # a fine_tuning round
  ```

  A function's parameters name built-in variables; a parameter that has a
  default keeps it, as a constant. Only the function's *source* is stored
  (`glade.get_loss(cfg)` gives it back), which is what lets a Python cost
  function survive the DE / MCMC worker pools and the `glade_output` export
  — a lambda or a REPL-defined function has no readable source and is
  rejected with that advice. `glade.clear_loss(cfg)` goes back to the
  historical formula, `glade.check_loss(f)` compiles and evaluates it once
  on synthetic data, `glade.loss_variables()` / `glade.loss_header()` list
  the building blocks, `glade.loss_presets(cfg)` lists the registry, and
  `glade.loss_text(f)` / `glade.insert_loss(dat_text, f)` render or splice
  the fenced block for a file. A block set from Python outranks the `.dat`'s
  own block, exactly as if it had been written into the file
  (`cfg.loss_origin == "python"`).
* Compatibility: a GLADE older than V0.8 cannot read a file with a fenced
  block (it reports a syntax error); V0.8 reads every older file unchanged.

### User-defined variables

Any assignment whose name is not a known scalar key defines a **variable**,
referencable from component tuples:

* a **fixed** variable (`my_re = 0.39`) simply substitutes its value at every
  reference (this also works for the known fixed scalars, e.g. `lens_z`);
* an **optimizable** variable (`lens_x = {-0.1, 0.1}`) becomes ONE shared
  search dimension: every parameter referencing it is fitted to the SAME
  value (the dimension appears once, under the variable's name, in the
  corner plots / fit output). Use it to tie parameters across components,
  e.g. a common centre:

  ```
  lens_x = {-0.1, 0.1}
  'sers1': (1, 'sers', lens_z, {1e9,1e12}, lens_x, {-0.1,0.1},  ...)
  'sers2': (2, 'sers', lens_z, {1e9,1e12}, lens_x, {-0.05,0.05}, ...)
  ```

  For independent searches just write `{lo, hi}` inline instead. A variable
  used in a mass-like slot is searched in log10 like any mass; using one
  variable in both mass-like and linear slots is a validation error
  (`var_mixed_usage`); a defined-but-never-referenced variable gets a
  `var_unused` warning. Optimizable *schema* scalars (e.g. `source_x =
  {lo, hi}`) cannot be referenced — they already own their own dimension.
  Variables work across multiple selected files (define in one, reference in
  another) and on every backend; the batched GPU paths support them directly,
  except a variable on a component *redshift* or a `zs_fid` slot, which falls
  back to the (correct, slower) per-candidate evaluation. The glade→glafic
  export writes the first reference as the free parameter and every other one
  as a glafic `match ... 1.0 0.0` tie in the prior file; the glafic→glade
  import turns such a tie back into a shared variable (`tie<n>_<param>`).

## 3. Component tuples (lens + sub-structure share one stack)

A lens or sub-structure component is written as a dict-entry line:

```
'name': (N, 'type', z, p1, p2, ... , pk)
```

* `name` — a quoted identifier, e.g. `'sers1'`, `'point1'`, `'king1'`.
* `N` — an integer index. **It is recomputed globally** (1-based, in selection
  order across all appended files); the literal value is only a hint. An
  optional one-letter suffix overrides how the component is **classified**
  (never how it lenses): `3l` = treat as a main *lens*, `3s` = treat as a
  *sub-structure* (drawn as a sub-halo marker in the result triptych). A plain
  number keeps the default classification: the model's schema category, or
  sub-structure when any parameter is optimizable.
* `'type'` — a model keyword (see `core/format/schema.py`).
* `z` — the component redshift: a literal float **or** a reference such as
  `lens_z`. References resolve to the nearest earlier numeric assignment.
* `p1..pk` — model parameters in glafic order. Each is a fixed number, a
  `{lo,hi}` optimizable bound, a name reference, or a placeholder. Trailing
  unused glafic slots may be omitted; they default to `0.0` when emitted.

Main-lens models (`sers`, `sie`, …) and sub-structure models (`point`, `nfw`,
`king`, `jaffe`, …) use the **same** tuple syntax and live in **one combined
stack**. They are mechanically identical (both become glafic `set_lens` calls);
the Editor's *Lens* vs *Sub-structure* menus are only authoring categories.
Sub-structures are freely **composable and mixed-type** (e.g. one `point` + one
`king` in the same run).

When a model's default category does not match its role in a particular fit,
recategorize it with the index suffix. For example an `anfw` halo (schema
category: sub-structure) used as the *galaxy-scale* main lens, locked at its
best-fit values, should not appear as a sub-halo marker:

```python
'anfw1': (3l, 'anfw', lens_z, 3.606e+11, -2.89e-03, 2.71e-02, 0.464, 26.56, 29.36)
```

The reverse (`3s`) forces any model to be displayed as a sub-structure.

## 4. Optimization semantics

* A parameter written as a bare number is **locked**.
* A parameter written as `{lo, hi}` is a **search dimension** with those bounds.
* **Mass-like** parameters (point `mass`; sie/jaffe `sigma`; nfw/king/… `mass`;
  pert `shear`/`kappa`; flagged `is_mass` in the schema) are searched in
  **log10** space: the bounds `{lo, hi}` are the actual physical values and are
  converted to `log10` internally. Their representative midpoint (used by the
  glade→glafic translator) is the **geometric mean**, so `{1E5, 1E7}` → `1E6`.
* All other parameters are linear; their midpoint is the arithmetic mean.
* A box needs a width: `{v, v}` is neither a lock nor a range and is refused
  (`zero_width_bounds`) — the optimizers would search `[v, v + 1]` in search
  units. Write the bare value to lock a parameter.

## 5. Multiple files (FindImage)

Selecting several `.dat` files merges them by section:

* Each scalar may be defined in **at most one** file across the selection; a
  conflicting redefinition is an error that names the variable and both files.
* Components from all files **concatenate** in selection order, and `N` is
  recomputed globally 1-based to match the engine's component ordering.
* Missing basics fall back to defaults (see `core/format/defaults.py`, taken
  verbatim from the legacy point-mass script). The four observation arrays and
  at least one component are **hard-required** — no defaults; the run is blocked
  with a clear message if they are absent.

### glafic input files in place of `.dat` files

`load_config` (and with it the CLI runner, the WebUI rails and
`glade.load_config`) accepts a **native glafic input file** wherever a `.dat`
is expected, alone or mixed with `.dat` files. It is recognised by content —
no `'name': (...)` tuple and no `name = value` line, but a `startup` /
`start_command` / `start_setopt` line or a `lens <model> ...` line outside
comments (`core.translate.looks_like_glafic_input`) — and translated in memory
by `core.translate.glafic_to_glade`, together with the observation and prior
files it loads with `readobs_point` / `parprior` (read from its own
directory). The issues then carry one `glafic_input` warning plus one
`glafic_input_note` per thing that could not be carried over; an input with no
lens is a `syntax` error. The Glafic (amoeba) rail is the exception: there a
native input is handed to the glafic binary untouched.

The translation, also available as `python -m core.translate.cli to-glade`
(`<base>_model.dat` + `<base>_obs.dat`) and from the WebUI's
*Import glafic → glade…*, produces a config that loads and runs unchanged:

* **Model.** `lens` lines become component tuples in the same parameter order
  (`<model><n>`, the most common redshift written once as `lens_z`); the
  first point source with observations becomes `source_z` / `source_x` /
  `source_y`; primary parameters map one to one (`lambda` → `lambda_cosmo`).
  A free main-lens model (schema category `lens`) gets the `Nl` index suffix so
  that being optimizable does not turn it into a sub-halo marker.
* **Free parameters.** A flag of 1 in `start_setopt` (rows are read in the
  order the `lens` / `extend` / `point` / `psf` lines appear, as glafic does)
  becomes a `{lo, hi}` box, taken from, in this order: the `range` row of the
  prior file; a `gauss` prior, mean ± 5σ (`sigma < 0`: ± 5|σ| dex); a default
  window around the glafic value (`core/translate/ranges.py`: positions
  ± 0.25 R, the source ± 0.5 R, with R half the largest image separation;
  angles ± 90°; ellipticity 0 – 0.8; masses, shear, convergence × / ÷ 10;
  velocity dispersions and Einstein radii × / ÷ 2; radii, concentrations,
  indices × / ÷ 3; redshifts ± 20 %). Every box is intersected with what the
  model accepts (`ranges.limits`, from `checkmodelpar_*` in `mass.c`: glafic
  exits on an out-of-range parameter), and a log-searched parameter whose box
  would start at 0 starts two decades below its value instead. A flag on a
  slot the model does not use, or a box left with no width, locks the
  parameter and says so. `free="lock"` / `--lock` writes bare values.
* **Ties.** `match lens i j ii jj 1.0 0.0` onto a free parameter becomes one
  shared variable `tie<n>_<param>` (§ User-defined variables) boxed by the
  priors of either parameter; onto a fixed parameter it is that value. A ratio
  other than 1, or a mass-like tied to a linear parameter, cannot be a shared
  variable: the tied parameter is locked at `ratio × value` and noted.
* **Cost function.** With observations present the file gets a `Loss` block
  that is glafic's image-plane chi2: `chi2_pos`; the flux term for the input's
  `chi2_usemag` — `0`: `chi2_mag` under `mag_type = 'ratio'` (written with the
  observations) and `abs_mag = True`, i.e. `Σ w (|f| − N|μ|)²` with the free
  normalisation `N = Σ w|f||μ| / Σ w μ²`; `1`: magnitudes
  `m + 2.5 log10|μ|` about their weighted mean (an explicit block); `-1`:
  `chi2_mag` under `abs_mag = True` — and `prior`: one `((p − mean)/σ)²` term
  per `gauss` row (log10 form for `σ < 0`), one per soft `match`, written with
  the model-parameter variables, plus the summed constant of the rows on locked
  parameters. `relrange` rows and non-zero parity flags become
  `Loss = INVALID` guards. `chi2_checknimg 1` → `center_image_ignore = True`,
  `ignore_center_mag = 0.0`; `0` → `center_image_ignore = False`.
  `core/tests/test_translate.py::test_translated_loss_is_glafic_chi2` compares
  the block with `glafic.c2calc_each()` at the same model for all three
  `chi2_usemag` values.
* **Observations.** `id nimg zs` + rows `x y flux σ_pos σ_flux td σ_td parity`
  → `obs_positions_mas_list` (arcsec → mas), `obs_magnifications_list` (the
  flux column as it is), `obs_mag_errors_list`, `obs_pos_sigma_mas_list`, with
  `center_offset_* = 0` and `obs_x_flip = False` (glafic's own frame). A sigma
  of 0 — glafic's "not used" — is written as `1e30`
  (`core.translate.UNUSED_SIGMA`): no weight in any loss, and no error bar in
  the result figure. Time delays and parity flags are kept as `obs_td_list`,
  `obs_td_err_list`, `obs_parity_list`. With `chi2_usemag 0` and at least one
  flux in use, `mag_type = 'ratio'` is written next to the arrays.
* **Extended sources.** `extend` lines / `readobs_extend` give an extend-mode
  config: `ext<model>` components at their own redshifts, the FITS, mask,
  observation and prior files passed on by basename, and the loss
  `pos + flux + td + pixel + prior_pt + prior_ext + prior_lens + penalty` —
  glafic's own `c2calc`, which applies the prior file itself, so only the
  search boxes are taken from it here.
* **Reported, not converted**: time delays in the point path (with `hvary`
  left locked), further point sources, `mapprior`, ties onto a source,
  `chi2_splane 1`, `nfw_users` / `flag_hodensity` / `hodensity` / `smallcore`
  / `imag_ceil` / `poi_imag_*` at non-default values, a PSF in extend mode,
  `reset_*` / `mv_*` commands, and extended-source models GLADE does not have.

The other direction — `core.translate.glade_to_glafic`, used by the Glafic
(amoeba) rail for `.dat` selections and by `python -m core.translate.cli
to-glafic` — writes the model, a `readobs_point` constraint file and a
`parprior` range file. An optimizing model states how glafic must read the
flux column, so that its chi2 is GLADE's own: `chi2_usemag 0` for
`mag_type = 'ratio'`, `chi2_usemag -1` for `'abs'` (left unset, glafic's
default 0 would score magnifications as relative fluxes). The parity column
of the constraint file is `obs_parity_list` when the config has one, else the
sign of the value under `abs_mag = False`, else 0: under the default
`abs_mag = True` a sign is no parity constraint (deriving the column from the
sign made glafic return 1e30 for every model of all-positive data). Fluxes and
their errors are written with full precision, and a `1e30` error goes back to
glafic's 0.

## 6. Backends

* **CPU** (glafic) and **Glafic-direct** support all models.
* **GPU** (Rhongomyniad, V0.5.0) supports every deflector model except the
  file-based `gals` catalogue, all five extended-source models and the full
  extended-source (FITS) chi2 pipeline — still single lens plane. Selecting
  GPU with an unsupported model (`gals`, or multi-plane configs) is blocked,
  naming the offending component.

## 7. Example

```python
# ---- constants ----
omega = 0.3
lambda_cosmo = 0.7
weos = -1.0
hubble = 0.7
xmin, ymin = -0.5, -0.5          # (also accepted as two separate assignments)
xmax, ymax = 0.5, 0.5
pix_ext = 0.01
pix_poi = 0.2
maxlev = 5
source_z = 0.4090
lens_z   = 0.2160

# ---- source (point) ----
source_x = {-0.10, 0.10}         # optimize the source x position
source_y = 0.0244                # lock the source y position

# ---- observation data ----
obs_positions_mas_list = [[-266.035, 0.427], [118.835, -221.927],
                          [238.324, 227.27], [-126.157, 319.719]]
obs_magnifications_list = [-35.6, 15.7, -7.5, 9.1]
obs_mag_errors_list     = [2.1, 1.3, 1.0, 1.1]
obs_pos_sigma_mas_list  = [0.41, 0.86, 2.23, 3.11]
center_offset_x = 0.01535
center_offset_y = 0.0322
obs_x_flip = True

# ---- main lens (locked baseline) ----
'sers1': (1, 'sers', lens_z, 9.896617e+09, 2.656977e-03, 2.758473e-02,
          2.986760e-01, 1.124730e+02, 3.939718e-01, 1.057760e+00)
'sie1':  (2, 'sie',  lens_z, 1.183382e+02, 2.656977e-03, 2.758473e-02,
          1.571203e-01, 2.920348e+01)

# ---- sub-structure (mixed types, optimizable) ----
'point1': (3, 'point', lens_z, {1e5, 1e7}, {-0.30, -0.20}, {-0.05, 0.05})
'king1':  (4, 'king',  lens_z, {1e6, 1e9}, {0.10, 0.16}, {-0.24, -0.18},
           0.0, 0.0, {0.001, 0.05}, {0.8, 2.2})

# ---- algorithm ----
DE_MAXITER = 650
DE_POPSIZE = 64
EARLY_STOPPING = True
EARLY_STOP_PATIENCE = 30
```
