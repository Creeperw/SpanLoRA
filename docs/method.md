# TwinBasis and PAS

For one frozen projection $W$ with input width $d$ and output width $m$,
the four input factors are $A_0,\ldots,A_3$. Branch 0 learns $B_c$ of
width $r_c$. The remaining three learn separate responses of width $r_p$
in the same output basis $B_p$. Every token can use all four branches.

The names $(A_0,B_c)$ correspond to `common_A` and `common_B` in the code.
The three `private_A` factors all use `private_B`. Both output factors start at zero,
so the initialized model preserves the backbone output.

For each token $x$, compute the energy per coordinate before dropout.

$$
e_i = \frac{\|A_i x\|_2^2}{r_i},\qquad
z_i = (Gx)_i+\lambda\,\mathrm{stopgrad}
\left[\log\frac{e_i+\epsilon}{\frac14\sum_j e_j+\epsilon}\right],
\qquad g=\mathrm{softmax}(z).
$$

The router $G$ has four rows and no bias. PAS changes the gate values but
does not backpropagate through the energy calculation. Each input factor
still receives gradients through the low-rank update. Setting $\lambda=0$
recovers a learned input router with no energy correction.

With separate dropout draws $D_i$ during training and the identity at inference,
the projection adds the following residual, up to floating-point rounding
and the small denominator clamp in the shared group.

$$
\Delta y(x) = g_0\frac{\alpha}{r_c} B_c A_0 D_0(x)
 + \sum_{i=1}^3 g_i\frac{\alpha}{r_p} B_p A_i D_i(x).
$$

Each projection learns $r_c(d+m)+r_p(3d+m)+4d$ parameters. PAS adds no
trainable parameters. The base model and biases stay frozen. Adapter
calculations use FP32 and the final sum is cast back to the backbone dtype.

| Budget | $\alpha$ | Independent Q | Independent K and V | Each shared-basis branch |
| --- | ---: | ---: | ---: | ---: |
| 8 | 16 | 16 | 8 | 16 |
| 16 | 32 | 32/7 | 32/3 | 32/3 |

The [training implementation](../twinbasis/adapters.py) keeps the branch
initialization and accumulation order. The [packed inference implementation](../twinbasis/inference.py)
splits Q, K and V according to their own output sizes, then applies the
same PAS function to the corresponding factors.
