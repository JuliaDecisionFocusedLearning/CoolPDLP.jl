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
CoolPDLP alternates these two exact updates (block coordinate descent) for `curtis_reid_iter` rounds, starting from $r = s = 0$. It is off by default (`curtis_reid_iter = 0`).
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

With `bound_objective_rescaling = BoundObjectiveRescaling()` (the default is `NoRescaling()`, which turns it off), the preconditioned problem is then rescaled by two numbers per instance, as in the experimental setup (Section 4.1) of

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
Restarts always compare errors in the $\ell_2$ norm.

