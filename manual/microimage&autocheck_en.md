# The micro-image problem and autocheck

## 1 The micro-image problem

### 1.1 How substructure produces micro-images

Every image of a lens system is a solution of the lens equation, called a "root" below. The magnification at an image is μ = 1 / det A, with det A = (1 − κ)² − γ², where κ and γ are the convergence and the shear at that point. The curve det A = 0 is the critical curve, and the sign of μ is the parity of the image.

A compact substructure (a point mass, a King profile with a very small core, a highly concentrated NFW subhalo) contributes strong convergence and shear within about one Einstein radius θ_E of itself. When it sits next to an image, it pushes det A through zero there and encloses a very small closed critical curve. Images can only appear in pairs of opposite parity, so what used to be one image becomes a small cluster of images whose separations are of the order of θ_E. These images are the micro-images.

θ_E ∝ √M. For a lens redshift of 0.5 and a source redshift of 2, a point mass of 10⁶ h⁻¹M☉ has θ_E ≈ 2.4 mas, and one of 10⁸ h⁻¹M☉ about 24 mas.

Take an archived candidate model of iPTF16geu as an example: a point mass sits next to image 4, and a local solve at higher resolution finds 4 roots there.

| Root | μ |
|---|---:|
| A | +16.16 |
| B | −9.09 |
| C | +15.79 |
| D | −0.18 |

The largest separation between the four roots is 3.4 mas. The signed sum Σμ = +22.68 is almost equal to the magnification of this image with the point mass removed (+22.67); the sum of the absolute values is Σ|μ| = 41.22.

![The four micro-images at image 4](assets/microimage_cluster.svg)

A telescope cannot resolve such a cluster (one HST pixel is about 40 mas). It measures a single spot whose flux is the sum of the fluxes of the micro-images. The sign of μ only indicates parity and does not stand for negative flux, so the quantity to compare with the observation is

```
Σ|μ_i|
```

and neither the |μ| of any one root nor the signed sum.

Even when it does not split an image, a compact substructure usually also carries a demagnified secondary image a few mas to some ten mas from its own centre (a point mass always does), with |μ| generally no more than 0.2.

### 1.2 Why the optimizer goes blind

The image finder (`findimg` of glafic; the GPU engine works the same way) has three steps:

1. Lay a grid on the image plane and refine it level by level near critical curves and lens centres. The side of the finest cell is `pix_poi / 2^(maxlev−1)`, i.e. 12.5 mas for `pix_poi = 0.2`, `maxlev = 5`.
2. Split every cell into two triangles and map them to the source plane. A seed is placed in whichever triangle the source point falls into, at most one per triangle.
3. Refine every seed into a root by Newton iteration, to a precision of 10⁻¹⁰ arcsec.

Newton iteration can only refine seeds that already exist; it cannot discover a root that has no seed. When the whole cluster of micro-images is smaller than the finest cell, the closed micro critical curve lies entirely inside one cell, det A at the four corners of the cell shows nothing unusual, and the triangle test yields at most one seed in that cell. The result is that there are 4 roots there and the program reports 1 of them, with the position and the magnification of that one root computed very precisely.

The loss function then compares the |μ| of this one root with the observed flux, while the observed flux corresponds to Σ|μ|. In the example above the program reports root B, |μ| = 9.09, which agrees almost perfectly with the observed value 9.1, and the loss of the whole model is 10.7. Computed with Σ|μ| = 41.22, the magnification term of this one image alone is about 850.

Solutions of this kind attract an optimizer strongly: place a substructure next to some image so that the reported root matches the observed flux, and the loss is low. DE, CMA-ES, jSO, amoeba and MCMC are all led there, because the error is in the objective function and not in the way of searching; the stronger the search, the more easily it finds such fake solutions. The most common form of a fake solution is "a substructure dims a bright image and flips its parity", when in fact that image has been split into a brighter cluster.

Several direct remedies do not work:

- Refining the grid globally. θ_E ∝ √M and the mass is a free parameter, so the optimizer lowers the mass until no fixed grid can resolve the cluster; each additional refinement level costs about 4 times the computation.
- Verifying with the same image finder. The verification makes the same mistake as the optimization, and the two losses come out very close.
- Checking the image count or the parities. The image count only includes roots that were found; other micro-images can hide next to a root of the correct parity just as well.

The same blind spot shows up in a second way. The secondary image of the substructure itself often falls inside a single cell, so the image finder sometimes finds it and sometimes does not, the image count of the candidate model jumps accordingly, and the optimizer may also hide there an image that should have been counted.

### 1.3 Current status

At present the field has no general method that solves this problem efficiently. Approaches such as inverse-ray-shooting magnification maps and finite-source integration sum over all micro-images by construction, but they cost far more than image finding and cannot be run for every candidate of a global optimization; the default point-source pipelines of most mainstream modelling codes have the same blind spot.

All that can be done in practice is to check after the fact: re-solve at higher local resolution wherever micro-images may appear, and correct the error when one is found. This is what autocheck does.

## 2 autocheck

The corresponding key is `auto_check`, on by default.

> **Warning:** autocheck inevitably slows the optimization of models with substructure considerably. If you are confident that the substructure in your model cannot produce micro-images, set `auto_check = 0`.

### 2.1 Idea

For each candidate model, find the compact substructures close to an image, re-solve the lens equation around that image at a resolution matched to the scale of the substructure to obtain all the micro-images there, replace the predicted magnification of the image by Σ|μ|, and then compute the loss.

The resolution of the check follows the scale of the substructure and is not a fixed value: when the mass drops by a factor of 100, θ_E and the cells used for the check both shrink by a factor of 10, so the cluster of micro-images always stays within the checked region and the cost does not change.

The check runs at two points:

| When | What it does |
|---|---|
| During optimization or MCMC | Triggered candidates are scored with Σ\|μ\| on the spot, so fake solutions gain no advantage in the search |
| Verification after the optimization | Every image of the best solution is checked once more, giving the number of micro-images and Σ\|μ\| of each image and the loss recomputed with Σ\|μ\| |

### 2.2 Which components count as compact substructure

Components that satisfy both of the following:

1. The role is substructure: the index carries the suffix `s`, or there is no suffix and the default role of the model is substructure. Components with the suffix `l` are not checked.
2. The compact scale θ_scale does not exceed 100 mas. Image separations caused by larger structures are resolved by the run grid itself.

| Model | θ_scale |
|---|---|
| `point` | Einstein radius of the point mass, θ_E(M) |
| `king` | The larger of θ_E(M) and the core radius rc |
| `sie`, `jaffe` | The larger of the Einstein radius of the isothermal sphere, 4π(σ/c)² D_ls / D_s, and the core radius |
| `powpot` | The parameter re |
| The other models whose first parameter is a mass (`nfw`, `sers`, `hern`, ...) | θ_E(M) of a point mass of the same mass, an upper limit on the compact scale of such models |

θ_scale is at least 0.02 mas. `pow`, `pert`, `gaupot`, `clus3`, `mpole`, `crline`, `gals` and extended-source components take no part in the check.

### 2.3 Trigger condition

Let d be the distance from a predicted image (already matched to an observed image) to the centre of a compact substructure. The image is triggered when

```
d < 10 × θ_scale + 2 mas
```

When there are several compact substructures near an image, the nearest one is used. For a candidate in which no image is triggered, the computation and the result are exactly the same as with `auto_check` off.

### 2.4 Local solve

The CPU backend opens one or two small windows for each triggered image and finds the images again with glafic:

| Window | Centre | Half-width | Finest cell |
|---|---|---|---|
| Coarse window | The image | 15 mas | 0.031 mas |
| Fine window, only when θ_scale < 0.2 mas | The substructure | max(20 θ_scale, 2d) | θ_scale / 16 |

The roots of the two windows are merged, roots closer together than θ_scale / 10 counting as the same root; roots that are closer to another image are not counted.

The GPU backend places 21 × 21 Newton seeds in each of two windows for each triggered image: a window centred on the substructure with half-width 20 θ_scale, and a window centred on the image with half-width max(3d, 5 θ_scale). The converged points are merged at θ_scale / 10 and then polished in double precision; a point counts as a root only when the source position obtained by substituting it back into the lens equation differs from the true source position by less than 10⁻⁸ arcsec, and the magnification is computed in double precision. All triggered images of a batch of candidates are handled together in one batched computation.

### 2.5 Replacement rules

- Only the magnification is replaced. The predicted magnification of a triggered image becomes Σ|μ| over all the micro-images there, and the loss is then computed as usual; both the built-in `chi2_mag` and `pred_mag` in a loss-function block use the replaced value.
- The number of images does not change. Image selection, the matching to observed images, the position residuals and `missing_img_penalty` all use only the result of the main image finder. A cluster of micro-images is one observed image and is not counted as several.
- When the local solve fails, the unreplaced value is kept. The GPU backend prints `[warn] auto_check GPU micro-solve failed` once; the CPU backend prints nothing.

### 2.6 Gates during optimization

A local solve costs far more than an ordinary loss evaluation, so during optimization not every triggered candidate is checked. Replacement can only make the |μ| of a triggered image larger (Σ|μ| is never less than the |μ| of a single root), so a lower bound on the loss after the check can be computed first, namely the loss with the magnification residuals of the triggered images taken as zero, before deciding whether the check is worth doing.

| `auto_check` | Condition under which a triggered candidate gets a local solve |
|---|---|
| `True`, `1` | The lower bound of the loss is not above the best loss of the previous generations, and the χ² corresponding to the lower bound does not exceed 300 |
| `2` | The actual loss is below the best loss of the previous generations, and the actual χ² does not exceed 300 |
| `False`, `0` | No check |

- The χ² here is `chi2_pos + chi2_mag` computed with a fixed convention (weights of 1, absolute values of the magnifications), independent of the loss function written in the file. With `mag_type = 'ratio'` the normalised fluxes are used.
- The condition on "the best loss of the previous generations" applies only on the GPU backend. The processes of the CPU backend do not share this value and use only the χ² condition.
- The default setting uses the lower bound, so candidates whose single root is too faint and which agree with the observation only once the micro-images are added up are not missed.
- When the θ_scale of a substructure is large (for example a `king` with a core radius of tens of mas), almost every image is triggered, only the position term is left in the lower bound, the gate no longer filters anything, and every candidate gets a local solve. `auto_check = 2` is for this case: it filters on the actual loss and checks far fewer candidates, at the price of no longer catering, during optimization, for candidates that "agree only once the micro-images are added up".
- MCMC has no gate. At every step of every walker a local solve is done whenever an image is triggered, because samples far from the best solution determine the shape of the posterior just as much.

### 2.7 Verification after the optimization

With `glafic_verified = True` and `auto_check` on, the best solution is checked once more, without gates, after the optimization: a 15 mas coarse window is opened around every image, a fine window is added by the rule of 2.4 when there is a compact substructure within 15 mas, and the solving is done by the glafic executable. The log output looks as follows (taken from a run of `core/examples/example.dat`):

```
  -- micro-image audit --
  img 1: n_micro=1 sum|mu|=3.172 (single-root -3.172)
  img 2: n_micro=1 sum|mu|=11.42 (single-root 11.42)
  img 3: n_micro=1 sum|mu|=9.635 (single-root -9.635)
  img 4: n_micro=1 sum|mu|=7.335 (single-root 7.335)
  physical loss (cluster Sigma|mu|): 0.1490
```

| Output | Meaning |
|---|---|
| `n_micro` | Number of micro-images found at this image |
| `sum\|mu\|` | Σ\|μ\| of these micro-images |
| `single-root` | μ of the one root reported by the main image finder |
| `physical loss` | Loss recomputed with the magnification of each image replaced by Σ\|μ\| and its position by the \|μ\|-weighted centroid |

When more than one micro-image is found at some image, `result.png` is redrawn with Σ|μ| and `physical loss`. When the Σ|μ| of any image differs from the |μ| of the single root by more than 5 % (by more than 0.05 when |μ| < 1), the log prints a `FAKE SOLUTION` warning. In that case go by `physical loss`: if it is close to the loss given by the optimization, the optimization was already scoring with Σ|μ|; if the two differ greatly, the loss given by the optimization was computed from a single root and cannot be trusted.

### 2.8 The secondary image of the substructure itself

This step does not depend on the value of `auto_check` and is always carried out in the batched computation of the GPU backend. Before the images are selected, the secondary images of the substructures themselves, which the main grid may have missed, are added:

- Point masses: the secondary image is solved for directly by Newton iteration, starting from the weak-field approximation.
- All compact substructures: 17 × 17 Newton seeds are placed in a window centred on the substructure with half-width 10 θ_scale (limited to between 10 and 60 mas) and validated in double precision.

The added roots are treated like any other image: those with |μ| not below `ignore_global_mag` count as an image, and fainter ones are dropped. The CPU backend has no such step, so for models with compact substructure the losses of CPU and GPU cannot be compared directly.

With `auto_check` on there is one companion rule: when there is an observed image within the trigger range of a compact substructure, the roots in that range with |μ| below `ignore_global_mag` are kept at first, for use by the local solve; those of them that are not needed to make up the observed number of images are still dropped in the end and do not count as extra images.

### 2.9 Cost and limitations

Cost:

- With the default gate, the extra cost of an optimization is about 10 % on the test models of the project.
- A model in which every image is triggered (a `king` with a large core) can be several times slower; use `auto_check = 2` in that case.
- MCMC has no gate and costs the most. Tested on `core/examples/example.dat` with the CPU backend (32 walkers, 4 processes): with the check on, the first step took about 10 minutes; with it off, 300 steps took 11 seconds.

Limitations:

- Only DE, CMA-ES, jSO and MCMC in point-source fits are covered. `amoeba` mode and extended-source fits are not checked; the loss printed in `calcimage` mode has not been through the replacement, and only the verification that follows checks it.
- For each image only the nearest compact substructure is considered. When several substructures are close to the same image at once, the assumptions of the local windows may no longer hold.
- The models listed in 2.2 as taking no part in the check are not protected.
- When the local solve fails, the unchecked loss is used; whether the final result can be trusted is decided by the verification output of 2.7.
- autocheck corrects only the magnifications, not the set of images. With a substructure on top of an image, the images found by the main grid and their matching to the observed images can still change with `maxlev`; such solutions should be recomputed with `maxlev ≥ 6` for confirmation.

## References

- Metcalf & Madau 2001, arXiv:astro-ph/0108224
- Bradač et al. 2002, arXiv:astro-ph/0112038
- Keeton 2003, arXiv:astro-ph/0209040
