# Math

> See the references in the README for details, but beware that we adopt slightly different notational conventions.

## Primal and dual problems

PDLP solves Linear Programs (LPs) formulated as follows:

```math
\min_x \quad c^\top x + c_0 \quad \text{s.t.} \quad \begin{cases}
\ell_c \leq A x \leq u_c \\
\ell_v \leq x \leq u_v
\end{cases}
```

We associate non-negative multipliers $y_\ell, y_u, z_\ell, z_u \geq 0$ with all four inequality constraints, leading to the following Lagrangian:

```math
\begin{align*}
\mathcal{L}(x, y_\ell, y_u, z_\ell, z_u)
& = c^\top x + c_0 + y_\ell^\top (\ell_c - A x) + y_u^\top (A x - u_c) + z_\ell^\top (\ell_v - x) + z_u^\top (x - u_v) \\
& = (c - A^\top y_\ell + A^\top y_u - z_\ell + z_u)^\top x + (y_\ell^\top \ell_c - y_u^\top u_c) + (z_\ell^\top \ell_v - z_u^\top u_v) + c_0
\end{align*}
```

We interpret signed multipliers $y_\ell, z_\ell$ and $y_u, z_u$ as the positive and negative parts of unsigned multipliers $y$ and $z$, associated with the constraints and the variable bounds respectively:

```math
y = y_\ell - y_u \quad \text{and} \quad z = z_\ell - z_u
```

which amounts to

```math
\begin{align*}
y_\ell & = y^+ & z_\ell & = z^+ \\
y_u & = y^- & z_u & = z^-
\end{align*}
```

Note that if any of the bounds is infinite, the corresponding signed multiplier is constrained to be zero.
We sum up these elementwise constraints by writing $y \in \mathcal{Y}$ and $z \in \mathcal{Z}$.

We also define the shortcut

```math
p(y, \ell, u) = \ell^\top y^+ - u^\top y^-
```

which leaves us with

```math
\mathcal{L}(x, y, z) = (c - A^\top y - z)^\top x + p(y; \ell_c, u_c) + p(z; \ell_v, u_v) + c_0
```

From there, we deduce the dual problem:

```math
\max_{y, z} \quad p(y; \ell_c, u_c) + p(z; \ell_v, u_v) + c_0 \quad \text{s.t.} \quad \begin{cases}
0 = c - A^\top y - z \\
y \in \mathcal{Y} \\
z \in \mathcal{Z}
\end{cases}
```

The primal-dual gap (one of our stopping criteria) thus writes as

```math
g = c^\top x - \left(p(y; \ell_c, u_c) + p(z; \ell_v, u_v)\right)
```

The objective constant $c_0$ shifts the primal and dual objectives alike, so it cancels out in the gap.
It does not cancel out in the scale $1 + |c^\top x + c_0| + |p(y; \ell_c, u_c) + p(z; \ell_v, u_v) + c_0|$ that the gap is compared to.

## Preconditioning

The original problem $P$ and preconditioned problem $\tilde{P}$ are linked by:

- Constraint matrix $\tilde{A} = D_1 A D_2$ so $A = D_1^{-1} \tilde{A} D_2^{-1}$
- Transposed constraint matrix $\tilde{A}^\top = D_2 A^\top D_1$ so $A^\top = D_2^{-1} \tilde{A}^\top D_1^{-1}$
- Primal variable $\tilde{x} = D_2^{-1} x$ so $x = D_2 \tilde{x}$
- Dual variable for constraints $\tilde{y} = D_1^{-1} y$ so $y = D_1 \tilde{y}$, but $\tilde{\mathcal{Y}} = \mathcal{Y}$
- Dual variable for bounds $\tilde{z} = D_2 z$ so $z = D_2^{-1} \tilde{z}$, but $\tilde{\mathcal{Z}} = \mathcal{Z}$
- Cost $\tilde{c} = D_2 c$ so $c = D_2^{-1} \tilde{c}$
- Bounds $(\tilde{\ell}_v, \tilde{u}_v) = D_2^{-1} (\ell_v, u_v)$ so $(\ell_v, u_v) = D_2 (\tilde{\ell}_v, \tilde{u}_v)$
- Constraints $(\tilde{\ell}_c, \tilde{u}_c) = D_1 (\ell_c, u_c)$ so $(\ell_c, u_c) = D_1^{-1} (\tilde{\ell}_c, \tilde{u}_c)$

Then we have the following terms in the KKT errors:

```math
\begin{align*}
c - A^\top y - z
& = D_2^{-1} \tilde{c} - D_2^{-1} \tilde{A}^\top D_1^{-1} D_1 \tilde{y} - D_2^{-1} \tilde{z} \\
& = D_2^{-1}(\tilde{c} - \tilde{A}^\top \tilde{y} - \tilde{z})
\end{align*}
```

```math
\begin{align*}
Ax - \mathrm{proj}_{[\ell_c,u_c]}(Ax)
& = D_1^{-1} \tilde{A} D_2^{-1} D_2 \tilde{x} - \mathrm{proj}_{[D_1^{-1} \tilde{\ell}_c, D_1^{-1} \tilde{u}_c]} (D_1^{-1} \tilde{A} D_2^{-1} D_2 \tilde{x}) \\
& = D_1^{-1} \tilde{A} \tilde{x} - \mathrm{proj}_{[D_1^{-1} \tilde{\ell}_c, D_1^{-1} \tilde{u}_c]} (D_1^{-1} \tilde{A} \tilde{x}) \\
& = D_1^{-1} \left[\tilde{A} \tilde{x} - \mathrm{proj}_{[\tilde{\ell}_c, \tilde{u}_c]} (\tilde{A} \tilde{x})\right] \\
\end{align*}
```

```math
z - \mathrm{proj}_{\mathcal{Z}}(z) = D_2^{-1} \tilde{z} - \mathrm{proj}_{\tilde{\mathcal{Z}}}(D_2^{-1} \tilde{z}) = D_2^{-1} (\tilde{z} - \mathrm{proj}_{\tilde{\mathcal{Z}}}(\tilde{z}))
```

```math
c^\top x = (D_2^{-1} \tilde{c})^\top (D_2 \tilde{x}) = \tilde{c}^\top D_2^{-1} D_2 \tilde{x} = \tilde{c}^\top \tilde{x}
```

```math
\begin{align*}
p(y; \ell_c, u_c)
& = \ell_c^\top y^+ - u_c^\top y^- \\
& = (D_1^{-1} \tilde{\ell}_c)^\top (D_1 \tilde{y})^+ - (D_1^{-1} \tilde{u}_c)^\top (D_1 \tilde{y})^- \\
& = \tilde{\ell}_c^\top D_1^{-1} D_1 \tilde{y}^+ - \tilde{u}_c^\top D_1^{-1} D_1 \tilde{y}^- \\
& = \tilde{\ell}_c^\top \tilde{y}^+ - \tilde{u}_c \tilde{y}^-
\end{align*}
```

```math
\begin{align*}
p(z; \ell_v, u_v)
& = \ell_v^\top z^+ - u_v^\top z^- \\
& = (D_2 \tilde{\ell}_v)^\top (D_2^{-1} \tilde{z})^+ - (D_2 \tilde{u}_v)^\top (D_2^{-1} \tilde{z})^- \\
& = \tilde{\ell}_v^\top D_2 D_2^{-1} \tilde{z}^+ - \tilde{u}_v^\top D_2 D_2^{-1} \tilde{z}^- \\
& = \tilde{\ell}_v^\top \tilde{z}^+ - \tilde{u}_v^\top \tilde{z}^-
\end{align*}
```

We make use of a few key observations:

- Projection on $\mathcal{Z}$ commutes with scaling
- Projection on an interval commutes with scaling if scaling is also applied to the interval in question

### Pock-Chambolle scaling

Following Lemma 2 of:

> Pock, Thomas, and Antonin Chambolle. "Diagonal preconditioning for first order primal-dual algorithms in convex optimization." *2011 International Conference on Computer Vision*. IEEE, 2011. [doi:10.1109/ICCV.2011.6126441](https://doi.org/10.1109/ICCV.2011.6126441)

for matrix $K$ of size $m \times n$ and $\alpha \in [0, 2]$, the diagonal factors are

```math
\tau_j = \left(\sum_i |K_{ij}|^{\alpha}\right)^{-1} \quad \text{(variable side, column $j$)}
```

```math
\sigma_i = \left(\sum_j |K_{ij}|^{2-\alpha}\right)^{-1} \quad \text{(constraint side, row $i$)}
```

so that $\|\Sigma^{1/2} K T^{1/2}\| \leq 1$ with $T = \mathrm{diag}(\tau_j), \Sigma = \mathrm{diag}(\sigma_i)$. CoolPDLP absorbs the $1/2$ powers into the rescaling factors: $D_2[j] = \tau_j^{1/2}$ and $D_1[i] = \sigma_i^{1/2}$. The exponent parameter $\alpha$ is exposed as `chambolle_pock_alpha`. See also [`CoolPDLP.chambolle_pock_preconditioner`](@ref).

Note that CoolPDLP uses $2-\alpha$ for the row and $\alpha$ for the column,
to be aligned with the [PDLP paper](https://dl.acm.org/doi/abs/10.5555/3540261.3541809). This is the opposite of the
convention used in the original Pock-Chambolle paper referenced above.

### Ruiz equilibration

The Ruiz iteration alternately rescales each row and each column of $A$ by the square root of its $\ell_\infty$ norm. After enough iterations the rescaled matrix has all row and column $\infty$-norms close to 1. See also [`CoolPDLP.ruiz_preconditioner`](@ref).

### Curtis–Reid scaling

Curtis–Reid scaling looks for row factors $e^{r_i}$ and column factors $e^{s_j}$ that bring every nonzero of the scaled matrix $e^{r_i} a_{ij} e^{s_j}$ as close to $1$ as possible in the least-squares sense on logarithms:

```math
\min_{r \in \mathbb{R}^m, s \in \mathbb{R}^n} \sum_{(i, j) : a_{ij} \neq 0} \left(\log|a_{ij}| + r_i + s_j\right)^2 .
```

Here $r$ and $s$ are the logarithms of the row and column factors, so the preconditioner is $D_1 = \mathrm{diag}(e^{r})$ and $D_2 = \mathrm{diag}(e^{s})$.
This is a linear least-squares problem.
Its minimizer is only defined up to adding a constant to $r$ and subtracting it from $s$ on each connected block of $A$.

For fixed $s$, the objective separates over rows and is minimized by the mean

```math
r_i = -\frac{1}{|J_i|} \sum_{j \in J_i} \left(\log|a_{ij}| + s_j\right), \qquad J_i = \{j : a_{ij} \neq 0\},
```

and symmetrically for $s_j$ given $r$ over the nonzeros of column $j$.
CoolPDLP alternates these two exact updates (block coordinate descent) for `curtis_reid_iter` rounds, starting from $r = s = 0$. It is off by default (`curtis_reid_iter = 0`), except in `HPRLP`.
Only nonzero finite entries count: a row or column without any keeps the factor $1$, and the factors are clamped to $[10^{-20}, 10^{20}]$.
Each update never increases the objective, and each needs one pass over the nonzeros.
Curtis and Reid instead solve the normal equations of the problem by conjugate gradients, which converges faster but needs more code for the same minimizer.
On badly scaled matrices, a few rounds of the alternating method may stop short of the minimum, which only makes the scaling less thorough: Ruiz and Pock–Chambolle still follow it.
See also [`CoolPDLP.curtis_reid_preconditioner`](@ref) and

> Curtis, A. R., and J. K. Reid. "On the automatic scaling of matrices for Gaussian elimination." *IMA Journal of Applied Mathematics* 10.1 (1972): 118–124. [doi:10.1093/imamat/10.1.118](https://doi.org/10.1093/imamat/10.1.118)

### Composition

The diagonal preconditioner chains the following stages in this order, each acting on the matrix scaled by the previous ones:

- `curtis_reid_iter` rounds of Curtis–Reid scaling;
- `ruiz_iter` Ruiz passes;
- the Pock–Chambolle step.

The factors of the stages multiply: if stage $k$ produces $D_1^{(k)}, D_2^{(k)}$, the final scaling is

```math
D_1 = \cdots D_1^{(2)} D_1^{(1)} \qquad D_2 = D_2^{(1)} D_2^{(2)} \cdots
```

### Bound and objective rescaling

With `bound_objective_rescaling = BoundObjectiveRescaling()` (`HPDLP` and `HPRLP` turn it on, the default elsewhere is `NoRescaling()`), the preconditioned problem is then rescaled by two numbers per instance, as in the experimental setup (Section 4.1) of

> Chen, Kaihuang, Defeng Sun, Yancheng Yuan, Guojun Zhang, and Xinyuan Zhao. "HPR-LP: An implementation of an HPR method for solving linear programming." [arXiv:2408.12179](https://arxiv.org/abs/2408.12179)

Write the preconditioned problem as

```math
\min_x \; c^\top x \quad \text{s.t.} \quad \ell_c \leq A x \leq u_c, \quad \ell_v \leq x \leq u_v,
```

and let $b$ combine the constraint bounds $\ell_c, u_c$ as in the relative primal error.
With

```math
\beta = \frac{1}{1 + \|b\|_2}, \qquad \gamma = \frac{1}{1 + \|c\|_2},
```

the rescaled problem is

```math
\min_{x'} \; (\gamma c)^\top x' \quad \text{s.t.} \quad \beta \ell_c \leq A x' \leq \beta u_c, \quad \beta \ell_v \leq x' \leq \beta u_v .
```

The constraint matrix $A$ is unchanged.
The substitution $x' = \beta x$ multiplies every constraint by $\beta > 0$, which maps the feasible set onto that of the rescaled problem.
Multiplying the objective by $\gamma > 0$ does not change the minimizers.
The dual multipliers $y$ of $\ell_c \leq Ax \leq u_c$ scale with the objective and do not depend on $\beta$, so they become $y' = \gamma y$, and the reduced costs $c - A^\top y$ become $\gamma (c - A^\top y)$.
A primal-dual solution $(x, y)$ of the preconditioned problem is thus $(x', y') = (\beta x, \gamma y)$ of the rescaled one, and the solver returns $(x' / \beta, y' / \gamma)$.
The primal and dual objective values are multiplied by $\beta \gamma$, which the KKT errors divide back out.

The constraint bounds and the objective end up with norms below $1$ (the variable bounds, which are not part of $b$, are scaled by $\beta$ too but may stay large), which puts the bounds and the objective on a scale of order one whatever their size, without touching $A$.
The rescaling is the last stage of the [`CoolPDLP.Preconditioner`](@ref), which stores $\beta$ and $\gamma$ in `bound_scale` and `obj_scale` next to $D_1$ and $D_2$, so that one `precondition` and one `unprecondition` cover the whole change. They are stored apart from $D_1$ and $D_2$ rather than folded into them, for two reasons:

- They are not a diagonal scaling. The diagonal preconditioner $D_1 = \beta I$, $D_2 = \beta^{-1} I$ leaves $A$ unchanged and scales the bounds and $x$ by $\beta$ as above, but it also divides $c$ and $y$ by $\beta$. The rescaling is that preconditioner followed by multiplying the whole objective, and therefore the duals, by $\beta \gamma$, which no change of variables does.
- $D_1$ and $D_2$ act on the constraint matrix, which all instances of a batch share, whereas $\beta$ and $\gamma$ differ per instance: they hold one entry per instance.

Errors, objectives and solutions are always reported for the original problem.

## Termination

With $\epsilon_a$ = `termination_abstol` and $\epsilon_r$ = `termination_reltol`, an instance is optimal once

```math
\|Ax - \mathrm{proj}_{[\ell_c,u_c]}(Ax)\| \leq \epsilon_a + \epsilon_r \|b\|, \qquad
\|c - A^\top y - z\| \leq \epsilon_a + \epsilon_r \|c\|, \qquad
|p - d| \leq \epsilon_a + \epsilon_r (|p| + |d|),
```

where $b$ keeps the largest finite absolute bound of each constraint, $p$ and $d$ are the primal and dual objectives, and the norm is `termination_norm` (`L2Norm()` or `LInfNorm()`, `"L2"` or `"Linf"` through MOI).
The default $\epsilon_a = \epsilon_r$ gives back the purely relative criterion $\text{error} / (1 + \text{norm}) \leq \epsilon_r$.
Every quantity is that of the original problem, whatever the preconditioning.
The restarts of `PDLP` always compare errors in the $\ell_2$ norm; those of the Halpern algorithms below use the norm of their own metric.

With `bound_multiplier = FiniteBounds()` (the default, as in Applegate et al. 2021), the multiplier $z$ of the variable bounds is the part of the reduced cost $c - A^\top y$ whose sign a finite bound allows, wherever $x$ is.
For a problem whose variables are all boxed, the dual residual is therefore zero for every $y$, and the complementarity violation $z (x - \text{bound})$ only enters the gap, where it can cancel against $y^\top (Ax - b)$ when $x$ is infeasible.
`bound_multiplier = ActiveBounds()` keeps a reduced cost in $z$ only where $x$ is on the matching bound and counts it in the dual residual elsewhere (`"finite"` and `"active"` through MOI).
It is the default of `HPDLP`: its primal weight controller reads the ratio of the dual and primal residuals, which must not vanish structurally.
`HPRLP` ignores `bound_multiplier`: its $z$ is the $\bar z$ of its splitting.

## Infeasibility detection

When a problem is primal or dual infeasible, PDHG has no fixed point and its iterates $z^k = (x^k, y^k)$ diverge.
Applegate et al. show that the differences $z^{k+1} - z^k$ then converge to a vector $v$ whose primal or dual part certifies infeasibility, and so do the normalized iterates $z^k / k$ and the normalized averages $\bar{z}^k / k$:

> Applegate, David, Mateo Díaz, Haihao Lu, and Miles Lubin. "Infeasibility detection with primal-dual hybrid gradient for large-scale linear programming." *SIAM Journal on Optimization* 34.1 (2024): 459–484. [arXiv:2102.04592](https://arxiv.org/abs/2102.04592)

A ray is a direction, so its length does not matter and the $1/k$ normalization can be dropped. The candidates are not identical, though: $z^k / k$ and $(z^k - z^0) / k$ differ by $z^0 / k$, so they only share their limit $v$ (and likewise for the averages).
At every termination check, CoolPDLP tests two candidates, which only reuse iterates the algorithm already stores:

- the difference of iterates $z^{k} - z^{k-1}$ (the last step), for both PDHG and PDLP;
- the normalized iterate, unnormalized: $z^k$ itself for PDHG, and the displacement $z^k - z^{\text{restart}}$ since the last restart for PDLP, since a restart moves the iterate and the displacement since the start would mix several restart cycles.

The normalized average is not tested, since the average is reset at every restart of PDLP.
Each candidate is first projected onto the sign conditions of a ray below, then its error is measured on both the original and the preconditioned problem, and the larger of the two is kept.

### Certificates

Write $p(y; \ell, u) = \ell^\top y^+ - u^\top y^-$ as above, which is the smallest value of $y^\top s$ over $\ell \le s \le u$ (and $-\infty$ if $y$ pairs with an infinite bound).

**Primal infeasibility.** A dual ray $y$, with reduced cost $r = -A^\top y$, certifies that no $x$ satisfies $\ell_v \le x \le u_v$ and $\ell_c \le A x \le u_c$ when

```math
p(y; \ell_c, u_c) + p(r; \ell_v, u_v) > 0 .
```

Indeed, for such an $x$, $y^\top (A x) \ge p(y; \ell_c, u_c)$ and $r^\top x \ge p(r; \ell_v, u_v)$, and the two left-hand sides add up to $y^\top A x - y^\top A x = 0$, a contradiction.
This is Farkas' lemma for the bounded form of the problem: either the problem is feasible, or such a $y$ exists.
It is also an improving ray of the dual problem, since $(y, r)$ is dual feasible for the cost $c = 0$ with a positive dual objective, so the dual objective is unbounded along it.

**Dual infeasibility.** A primal ray $d$ certifies that the dual problem is infeasible when

```math
d \in \operatorname{rec}[\ell_v, u_v], \qquad A d \in \operatorname{rec}[\ell_c, u_c], \qquad c^\top d < 0,
```

where $\operatorname{rec}[\ell, u] = \{d : d_i \ge 0 \text{ if } \ell_i > -\infty, \ d_i \le 0 \text{ if } u_i < \infty\}$ is the recession cone of a box.
Then, from any feasible $x$, every $x + t d$ with $t \ge 0$ is feasible and its objective decreases without bound, and by Farkas' lemma the dual has no feasible point.

### Errors

The error of a candidate is the norm of its violation of these cone conditions, divided by its objective ($p(y; \ell_c, u_c) + p(r; \ell_v, u_v)$ or $-c^\top d$), which does not depend on its length, and multiplied by the scale $s$ of the data in that objective.
For a primal ray, $s = 1 + \|c\|$. For a dual ray, $s$ is $1 + \|b\|$, with $b$ the constraint bounds as in the KKT errors, plus the mean magnitude of the variable bounds that $r$ pairs with, $\sum_i |p(r_i; \ell_{v,i}, u_{v,i})| / \|r\|$.
Without $s$, the error of any candidate would shrink as the bounds or costs grow: if $x$ is feasible, the violation divided by the objective is only known to be at least $1/\|x\|$.
A candidate qualifies only if its objective is at least `infeasibility_tol` times the sum of the absolute values of its terms, so an infeasibility that small relative to the data is not reported.
An instance is `MOI.INFEASIBLE` (resp. `MOI.DUAL_INFEASIBLE`) once that error is at most `infeasibility_tol` (default $\sqrt{\epsilon}$, about $1.5 \cdot 10^{-8}$ in `Float64`), optimality taking precedence, then primal infeasibility.
The certificates are returned in `stats.ray`, in the original space: `stats.ray.y` for primal infeasibility, `stats.ray.x` for dual infeasibility.

Each check costs two more KKT passes (one product by $A$ and $A^\top$ per candidate), counted in `stats.ray_passes` rather than in `stats.kkt_passes`, so they do not count towards `max_kkt_passes`.
With `infeasibility_tol = nothing`, the checks are skipped and the rays stay zero.
Crossed bounds ($\ell > u$) are reported as infeasible before the solve, without a certificate.

## Halpern methods

`HPDLP`, `HPRLP` and `HPRQP` share one outer loop. Write $T$ for an operator that is firmly nonexpansive in a metric $P$. Each step is reflected and anchored (Halpern):

```math
z^{k+1} = \frac{k+1}{k+2} \left( (1 + \gamma) \, T(z^k) - \gamma \, z^k \right) + \frac{1}{k+2} \, z^0
```

where $k$ counts steps since the last restart and $z^0$ is the anchor. $T(z^k)$ is the reported point.
Every `check_every` steps, the fixed-point residual $E = \|z - T(z)\|_P$ decides restarts. An instance restarts when either:

- $E \leq \beta_{\text{suff}} E_0$, or
- $E \leq \beta_{\text{nec}} E_0$ and $E$ grew since the last check, or
- the inner loop is long: $k \geq \beta_{\text{art}}$ times the total number of steps.

Here $E_0$ is the residual at the first step after the last restart. A restart moves both $z$ and $z^0$ to $T(z)$. In a batch, every instance restarts on its own.

### HPDLP: reflected Halpern PDHG (r²HPDHG)

$T$ is the PDHG step of `pdhg_update!`, with $\tau = \eta/\omega$ and $\sigma = \eta\omega$. With the sign convention of $y$ used here, its metric is $P = \begin{bmatrix} I/\tau & A^\top \\ A & I/\sigma \end{bmatrix}$, and the residual is measured as

```math
\eta \|\Delta\|_P^2 = \omega \|\Delta x\|^2 + \|\Delta y\|^2/\omega + 2\eta \langle \Delta x, A^\top \Delta y\rangle.
```

At a restart, PID control in log space sets the primal weight. The error is $e = \log(\|\Delta y\| / (\omega \|\Delta x\|))$, measured between $T(z)$ and the previous anchor. The update is $\omega \leftarrow \omega \exp(k_P e + k_I s + k_D (e - e_{\text{prev}}))$, with $s \leftarrow \zeta s + e$.

This is the method of [Lu, Peng & Yang (2025)](https://arxiv.org/abs/2507.14051), whose step size $0.998/\|A\|_2$ `HPDLP()` keeps. Its other defaults are:

| | `HPDLP()` |
|---|---|
| restart decays (suff., nec., art.) | 0.2, 0.5, 0.36 |
| check frequency | 200 |
| PID $(k_P, k_I, k_D, \zeta)$ | (0.99, 0.01, 0, 0.3) |
| preconditioning | Ruiz 10 + Pock-Chambolle ($\alpha = 1$) + bound/objective rescaling, as in the paper but without its 12 geometric-mean passes |
| ray candidates | $T(z) - z^0$, $T(z)$ |
| active-set step size boost | not implemented |

### HPRLP: HPR-LP

With $T_1 = \lambda I - AA^\top$ and $\lambda \geq \lambda_{\max}(AA^\top)$, an HPR-LP step is a PDHG step. Its primal step is $\sigma$ and its dual step is $1/(\lambda\sigma)$, so the code uses $\eta = 1/\sqrt\lambda$ and $\omega = \eta/\sigma$.
The metric $M$ of the splitting gives $\|\Delta\|_M^2 = \|\Delta x\|^2/\sigma + \sigma\lambda \|\Delta y\|^2 + 2\langle A\Delta x, \Delta y\rangle$, which is the PDHG metric above divided by $\eta$.
The method is that of [Chen, Sun, Yuan, Zhang & Zhao (2025)](https://doi.org/10.1007/s12532-025-00292-0), and `HPRLP()` differs from the paper as follows.

| | paper | `HPRLP()` |
|---|---|---|
| $\lambda$ | power method | 1.01 × power method (relative tolerance, absolute in the released code), grown on the fly when $\|\Delta\|_M^2 < 0$ (never for a frozen instance) |
| $\sigma_0$ | 1 | $\|b\|/\|c\|$ of the scaled problem |
| $\sigma$ update | $\|\Delta x\|/(\|\Delta y\|\sqrt\lambda)$ | blended in log space with the $\sigma$ of the best residual, plus a correction near $10^{-9}$; reset to 1 when $\|\Delta x\|$ or $\|\Delta y\|$ leaves $(10^{-16}, 10^{12})$, as in the paper, but not when the ratio of the relative dual and primal errors leaves $(10^{-8}, 10^8)$, as in the released code |
| first check | rule-based | always restarts |
| preconditioning | Ruiz 10 + Pock-Chambolle ($\alpha = 1$) + $b, c$ scaling | Curtis–Reid 20 first, as in the released code, then the same, with `BoundObjectiveRescaling()` for the $b, c$ scaling |
| termination | every 150 steps | same |
| dual residual | | uses $\bar z$ of the splitting |
| infeasibility | none | ray certificates |

## Quadratic programs

With a symmetric positive semidefinite objective matrix $Q$, the primal problem becomes

```math
\min_x \tfrac{1}{2} x^\top Q x + c^\top x + c_0 \quad \text{s.t.} \quad \ell_c \leq Ax \leq u_c, \quad \ell_v \leq x \leq u_v
```

and, following [PDQP](https://arxiv.org/abs/2311.07710) and [HPR-QP](https://github.com/PolyU-IOR/HPR-QP), the KKT errors change as follows:

- The reduced costs are $z = \mathrm{proj}_{\mathcal{Z}}(c + Qx - A^\top y)$, and the dual residual is $c + Qx - A^\top y - z$.
- The primal objective is $\tfrac{1}{2} x^\top Q x + c^\top x + c_0$ and the dual objective is $p(y; \ell_c, u_c) + p(z; \ell_v, u_v) - \tfrac{1}{2} x^\top Q x + c_0$, so the gap is $x^\top Q x + c^\top x - p(y; \ell_c, u_c) - p(z; \ell_v, u_v)$.

Preconditioning scales $\tilde{Q} = D_2 Q D_2$, so that $\tfrac{1}{2} x^\top Q x = \tfrac{1}{2} \tilde{x}^\top \tilde{Q} \tilde{x}$ and $Qx = D_2^{-1} \tilde{Q} \tilde{x}$, which is unscaled like the rest of the dual residual.
The column norms of the Ruiz and Pock-Chambolle preconditioners are those of $[Q; A]$.

PDHG, PDLP and HPDLP linearize the objective in the primal step, $x^+ = \mathrm{proj}_{[\ell_v, u_v]}(x - \tau (c + Qx - A^\top y))$.
This is a proximal point step in the metric $\begin{bmatrix} I/\tau - Q & A^\top \\ A & I/\sigma \end{bmatrix}$ (with the sign convention of $y$ used here; the sign of the off-diagonal blocks does not change the condition below), which is positive semidefinite as soon as $1/\tau - \|Q\| \geq \sigma \|A\|^2$.
With $\tau = \eta / \omega$ and $\sigma = \eta \omega$, the step size is thus

```math
\eta = \frac{2}{\|Q\|/\omega + \sqrt{\|Q\|^2/\omega^2 + 4 \|A\|^2}}
```

times `invnorm_scaling`, recomputed whenever the primal weight $\omega$ changes.
PDLP and HPDLP start from a primal weight of at least $\|Q\| / \|A\|$, since the weights of a linear program ignore the part $Qx$ of the gradient.
HPDLP measures its fixed-point residual in the same metric, which adds $-\eta \langle \Delta x, Q \Delta x \rangle$ to the one of linear programs.
A linear program keeps a `ZeroMatrix` as $Q$, on which all of the above dispatches back to the linear code.

A primal ray $d$ must also satisfy $Qd = 0$ to certify dual infeasibility.
This holds up to the infeasibility tolerance, like the other conditions: a problem which is only bounded thanks to a tiny curvature, such as $10^{-8}$ next to a cost of order one, can be reported as `DUAL_INFEASIBLE`.

A nonconvex objective is not supported.
Files are checked for negative $2 \times 2$ principal minors only, and JuMP models by a sparse Cholesky factorization, both up to a relative $10^{-5}$ which leaves room for rounded entries.

An algorithm that does not support quadratic objectives (see [`CoolPDLP.supports_quadratic`](@ref)) throws an `ArgumentError` on a quadratic program.

### HPRQP: HPR-QP

HPR-QP linearizes the objective at an auxiliary variable $w$, with the proximal term $\sigma (\Lambda - Q)$ where $\Lambda = \lambda_Q I$ and $\lambda_Q \geq \lambda_{\max}(Q)$, so that its steps only depend on $\|A\|$. With $\lambda_A \geq \lambda_{\max}(AA^\top)$, one step computes

```math
\begin{aligned}
\bar x &= \mathrm{proj}_{[\ell_v, u_v]}(x + \sigma (A^\top y - c - Qw)) & \hat x &= 2 \bar x - x \\
\bar w_{1/2} &= (I + \sigma\Lambda)^{-1} (\hat x + \sigma \Lambda w) & \tilde x &= \hat x + \sigma (Qw - Q\bar w_{1/2}) \\
\bar y &= y - \sigma_d A \tilde x - \sigma_d \, \mathrm{proj}_{[-u_c, -\ell_c]}(y / \sigma_d - A \tilde x) & \sigma_d &= 1 / (\sigma \lambda_A) \\
\bar w &= \bar w_{1/2} + \sigma (I + \sigma\Lambda)^{-1} (A^\top \bar y - A^\top y)
\end{aligned}
```

The dual step sees the symmetric Gauss-Seidel correction $\tilde x$ rather than $\hat x$, without which the iteration is not the one HPR-QP proves convergent.
The outer loop is that of `HPDLP` and `HPRLP`, on $(x, y, w, A^\top y)$. The fixed-point residual is measured in the metric of the splitting (see [`CoolPDLP.hprqp_metric_norm!!`](@ref)).
At a restart, $\sigma$ moves towards the minimizer of the model $a \sigma + b / \sigma + \sigma^2 \sum_i q_i / (1 + \sigma \Lambda_i)$ of the convergence rate (see [`CoolPDLP.optimal_sigma!!`](@ref)).

| | HPR-QP | `HPRQP()` |
|---|---|---|
| $\lambda_A$, $\lambda_Q$ | 1.05 × power method | 1.05 × Golub–Kahan estimate |
| $\sigma_0$ | $\|b\|/\|c\|$ | same, but at most about $1/\|Q\|$ |
| minimizer of the model of $\sigma$ | golden-section search | bisection on the derivative, since the model is convex |
| restart decays (suff., nec., art.) | 0.2, 0.8, 0.5 then 0.2 | same |
| first check | always restarts | same |
| check frequency | 100 | same |
| diagonal $Q$ | $\Lambda = Q$ | same for a sparse $Q$, except when each instance of a batch has its own scaling of $Q$ |
| mostly free variables | $\bar w = \bar w_{1/2}$ | not implemented |
| dual residual | uses $\bar z$ of the splitting | same |
| infeasibility | none | ray certificates |

### Relative KKT errors

`relative_kkt = Val(:pdqp)` measures the KKT errors as PDQP and HPR-QP do: in infinity norms, relative to $1 + \max(\|b\|_\infty, \|Ax\|_\infty)$, $1 + \max(\|c\|_\infty, \|Qx\|_\infty, \|A^\top y\|_\infty)$ and $1 + \max(|p|, |d|)$ for the primal and dual objectives $p$ and $d$. It is the default of `HPRQP`. With `PDLP`, it also makes the restarts follow the weighted relative error of PDQP.
