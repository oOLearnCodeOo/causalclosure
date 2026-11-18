# From walk sums to SMNC

These notes derive the quantities shown in the interactive figure. Rows index source vertices and columns index target vertices.

## Walk counts and Boolean closure

Use vertices A, B, C and D, and edges A → B, A → C, B → C, B → D and C → D. For their binary adjacency matrix $B$, ordinary multiplication gives $(B^2)_{ij}=\sum_m B_{im}B_{mj}$. Each intermediate vertex $m$ contributes one when both edges exist. More generally, $(B^\ell)_{ij}$ counts directed walks of exactly $\ell$ edges. For $d$ vertices, summing lengths one through $d$ is sufficient to detect all reachable pairs and simple cycles.

$$
W=\sum_{\ell=1}^d B^\ell,\qquad R=\mathbf 1[W>0].
$$

In the example, $(B^2)_{AD}=2$ via B or C, and $(B^3)_{AD}=1$ via both. Thus $W_{AD}=3$ and $R_{AD}=1$. Boolean multiplication obtains existence directly by joining consecutive segments with AND and combining alternatives with OR.

$$
(X\otimes_{\mathrm B}Y)_{ij}=\bigvee_m(X_{im}\land Y_{mj}).
$$

Because the closure counts positive lengths, $R_{ii}=1$ means a closed walk returns to $i$. A finite graph is acyclic precisely when $\operatorname{diag}(R)=0$. On a DAG, $R_{ij}=1$ defines the strict ancestor order. For example, removing B → C makes B and C incomparable, while A still precedes D.

## Weighted walks and the log transform

For binary values, multiplication agrees with AND and maximum agrees with OR. With a gate $G_{ij}\in[0,1]$, write a walk as $\pi=(v_0=i,\ldots,v_\ell=j)$ and its length as $|\pi|=\ell$. Its $t$-th edge is $e_t=(v_{t-1},v_t)$. Let $\mathcal P_{ij}(h)$ contain the walks with $1\le|\pi|\le h$. The gate product visits each edge in sequence, including repeated traversals.

$$
Q_{ij}(h)=\max_{\pi\in\mathcal P_{ij}(h)}\prod_{t=1}^{|\pi|}G_{e_t},
\qquad
\log Q_{ij}(h)=\max_{\pi\in\mathcal P_{ij}(h)}\sum_{t=1}^{|\pi|}\log G_{e_t}.
$$

An empty candidate set has product score zero and log-score $-\infty$. The A-to-D routes in the walkthrough score $0.8\times0.9=0.72$, $0.6\times0.5=0.30$, and $0.8\times0.7\times0.5=0.28$. Taking logs preserves their ranking. A → B → D has log-score $\log 0.72\approx-0.329$.

## Smoothing and doubling

With temperature $\tau>0$, define $\operatorname{LSE}_\tau(x)=\tau\log\sum_r\exp(x_r/\tau)$. The limit as $\tau$ tends to zero is the hard maximum. Starting with $U^{(0)}=\log G$ and a diagonal of $-\infty$, SMNC repeatedly composes the current state with itself and merges that composition with the previous state.

$$
(X\otimes_\tau Y)_{ij}=\operatorname{LSE}_\tau\big((X_{im}+Y_{mj})_m\big),
\qquad U^{(k+1)}=U^{(k)}\vee_{\tau_c}
\big(U^{(k)}\otimes_{\tau_c}U^{(k)}\big).
$$

Here $\vee_{\tau_c}$ takes an entrywise smooth maximum. At scale $k$, walks may use up to $2^k$ edges. After $K=\lceil\log_2 d\rceil$ rounds the budget covers every simple cycle. The hard recursion has exact strongest-walk semantics.

At a finite temperature the explicit series and the dyadic recursion can give different weights to the same walk. In the explicit series each walk enters once. With $G^{\circ(1/\tau)}$ denoting an entrywise power, its score matrix is

$$
U_{\mathrm{explicit}}=\tau\log\left(\sum_{\ell=1}^{h}
\left(G^{\circ(1/\tau)}\right)^\ell\right).
$$

In the ideal dyadic recursion, setting $\tau_c=1$ and $H^{(k)}=\exp U^{(k)}$ instead gives $H^{(k+1)}=H^{(k)}+(H^{(k)})^2$. Hence $H^{(2)}=G+2G^2+2G^3+G^4$. For A → D at budget four, the explicit sum is $1.30$ and the exponentiated dyadic state is $2.60$. Both exponentiated scores approach $0.72$ in the hard limit.

## Length normalization and the cycle loss

On an isolated cycle of length $L$ with common effective edge weight $0<w<1$, the DAGMA barrier at scale $s=1$ is $-\log(1-w^{2L})$. On the structural gate, a cycle with equal gates $g$ has log-product $L\log g$. SMNC divides the state by a power of the maximum length allowed at that scale.

$$
\widetilde U^{(k)}=U^{(k)}/2^{\gamma k},\qquad \gamma>0.
$$

For a 16-edge cycle with $g=0.8$, the hard return score at budget 16 changes from $16\log(0.8)$ to $\log(0.8)$ when $\gamma=1$. A shorter walk represented at this scale also uses the divisor 16.

Let $\Omega$ be a nonempty subset of $\{0,\ldots,K\}$. A scale readout combines the normalized entries into one relation logit for each ordered pair. The zero-target binary cross-entropy on diagonal logits penalizes self-reachability.

$$
S_{ij}^{(\gamma)}(\Omega)=\operatorname{LSE}_{\tau_s}
\big((\widetilde U_{ij}^{(k)})_{k\in\Omega}\big),
\qquad
\mathcal L_{\mathrm{cyc}}=\frac1d\sum_i
\operatorname{softplus}\big(S_{ii}^{(\gamma)}(\Omega_{\mathrm{cyc}})\big).
$$

The linear benchmark uses the final scale for the cycle loss. The nonlinear benchmark combines all scales before applying this loss. Off-diagonal logits can receive optional ancestry cues. These continuous scores guide learning, and the exact binary closure criterion applies to the discrete graph after thresholding. The nonlinear implementation uses a clamped numerical approximation to the soft product. [Paper, method and appendices](https://arxiv.org/html/2611.10860v1)
