### From walk counts to reachability {#walk-counts .proof-step}

Let $d$ be the number of vertices. In the binary adjacency matrix $B$, the entry $B_{ij}$ is 1 if there is a directed edge from vertex $i$ to vertex $j$, and 0 otherwise. Each possible intermediate vertex $m$ contributes one term to the two-step count.

$$(B^2)_{ij}=\sum_{m=1}^{d} B_{im}B_{mj}$$

More generally, $(B^\ell)_{ij}$ counts walks of exactly $\ell$ edges. Let $W$ count all walks of lengths 1 through $d$. Its entrywise indicator $R$ records reachability, with $R_{ij}=1$ whenever $W_{ij}>0$ and $R_{ij}=0$ otherwise.

$$W=\sum_{\ell=1}^{d} B^\ell,\qquad R=\mathbf{1}[W>0]$$

Boolean matrix multiplication, denoted by $\otimes_{\mathrm B}$, computes existence directly. AND ($\land$) joins two segments. OR ($\bigvee_m$) asks whether any intermediate vertex supplies such a pair.

$$(B\otimes_{\mathrm B}B)_{ij}=\bigvee_m(B_{im}\land B_{mj})$$

::: worked
With B → C present in the four-node DAG, A reaches D via B, via C, or via both. Thus $(B^2)_{AD}=2$, $W_{AD}=2+1=3$, and $R_{AD}=1$.
:::

<details class="proof-detail">
<summary>See the count and reachability matrices</summary>

Rows and columns follow A, B, C, D. Here $B^4=0$. Thresholding the accumulated counts entry by entry gives the positive-length closure.

$$W=\begin{bmatrix}0&1&2&3\\0&0&1&2\\0&0&0&1\\0&0&0&0\end{bmatrix}$$

$$R=\begin{bmatrix}0&1&1&1\\0&0&1&1\\0&0&0&1\\0&0&0&0\end{bmatrix}$$

</details>

### From binary edges to weighted paths {#weighted-paths .proof-step}

For binary values $a,b$, AND is multiplication and OR is maximum. Now let $G_{ij}\in[0,1]$ be the structural gate on the edge from $i$ to $j$. Multiplying the gates along a route gives its score.

**One walk.** Write $\pi=(v_0,\ldots,v_\ell)$ for a directed walk from $v_0=i$ to $v_\ell=j$. Its length $|\pi|=\ell$ counts edges. At step $t=1,\ldots,\ell$, the walk follows edge $e_t=(v_{t-1},v_t)$ with gate $G_{e_t}=G_{v_{t-1},v_t}$. A walk can revisit a vertex. In a DAG every directed walk is a path because revisiting a vertex would create a cycle.

**Which walks compete?** Choose an integer $h\ge 1$, the maximum number of edges allowed. Let $\mathcal P_{ij}(h)$ be the set of walks from $i$ to $j$ with $1\le|\pi|\le h$. The score $Q_{ij}(h)$ is the largest gate product among these walks. A repeated edge contributes once per traversal.

$$Q_{ij}(h)=\max_{\pi\in\mathcal P_{ij}(h)}\prod_{t=1}^{|\pi|}G_{e_t}$$

Taking the natural logarithm converts the product to a sum and preserves its ranking. This gives the max-plus expression for the same score.

$$\log Q_{ij}(h)=\max_{\pi\in\mathcal P_{ij}(h)}\sum_{t=1}^{|\pi|}\log G_{e_t}$$

A missing edge has gate zero and log-score $-\infty$. If no walk fits the bound, the max-product score is defined as zero and the max-plus score as $-\infty$.

::: worked
With $h=2$, one candidate is $\pi=(A,B,D)$. Its two gates give $0.8\times0.9=0.72$. The other walk, $(A,C,D)$, scores $0.6\times0.5=0.30$. At the next scale, $h=4$ also admits the three-edge walk $(A,B,C,D)$, which scores $0.28$. The best walk still scores $Q_{AD}(4)=0.72$, or $\log 0.72\approx-0.329$ in log space.
:::

### A differentiable multi-hop closure {#soft-closure .proof-step}

Let $U^{(k)}$ be the matrix of log-scores at scale $k$, starting with the entrywise log-gates $U^{(0)}=\log G$ and diagonal $-\infty$ to exclude direct self-edges. Each round retains existing walks and joins two walks end to end. With a hard maximum, the result at scale $k$ is exactly $\log Q_{ij}(2^k)$ in entry $(i,j)$.

During training, a smooth maximum combines competing scores. For a list $x=(x_1,\ldots,x_n)$ and a temperature $\tau>0$, define log-sum-exp by

$$\operatorname{LSE}_{\tau}(x)=\tau\log\sum_{r=1}^{n}\exp(x_r/\tau)$$

For two log-score matrices $X,Y$, their soft product $\otimes_\tau$ combines all choices of intermediate vertex $m$. The soft merge $\vee_\tau$ applies log-sum-exp to each pair of corresponding entries. SMNC uses closure temperature $\tau_c$ in both operations.

$$(X\otimes_\tau Y)_{ij}=\operatorname{LSE}_\tau\big((X_{im}+Y_{mj})_m\big)$$

$$U^{(k+1)}=U^{(k)}\vee_{\tau_c}\big(U^{(k)}\otimes_{\tau_c}U^{(k)}\big)$$

At scale $k$ the walk-length limit is $h=2^k$. After $K=\lceil\log_2 d\rceil$ rounds it covers every simple path and cycle. As $\tau_c$ tends to zero, the smooth maximum recovers the hard maximum.

<details class="proof-detail">
<summary>How the finite-temperature scan relates to a walk sum</summary>

At $\tau_c=1$, write $H^{(k)}=\exp U^{(k)}$ entrywise. Exponentiation turns the soft composition into ordinary matrix multiplication.

$$H^{(k+1)}=H^{(k)}+\big(H^{(k)}\big)^2$$

$$H^{(2)}=G+2G^2+2G^3+G^4$$

The coefficients count different decompositions of a walk. For A → D, summing the three route products once gives $1.30$. The ideal soft scan at budget four gives $H^{(2)}_{AD}=2.60$. The walkthrough reproduces both values at $\tau_c=1$.

</details>

### Why normalize by hop budget? {#scale-normalization .proof-step}

Consider an isolated directed cycle with $L$ edges. In the effective weighted adjacency matrix $A$, give each cycle edge weight $w\in(0,1)$. The DAGMA barrier $h_s$ uses a positive scale $s$. At $s=1$ its formula involves the identity matrix $I$ and the elementwise square $A\circ A$. Its value shrinks as the loop grows.

$$h_1(A)=-\log\det(I-A\circ A)=-\log(1-w^{2L})$$

On the structural side, equal gates $g\in(0,1)$ give the cycle a product $g^L$ and a log-score $L\log g$. Taking logs leaves this length dependence intact. SMNC defines the normalized state $\widetilde U^{(k)}$ by dividing the raw state by its length limit raised to the normalization exponent $\gamma$.

$$\widetilde U^{(k)}=\frac{U^{(k)}}{(2^k)^\gamma},\qquad \gamma>0$$

::: worked
For a 16-edge ring with $g=0.8$, the hard return score at budget 16 is $16\log 0.8\approx-3.570$. With $\gamma=1$ it becomes $\log 0.8\approx-0.223$. Here the walk length equals the budget. A shorter walk at the same scale still uses the divisor 16.
:::

### Reading cycles and ancestry from one matrix {#cycle-readout .proof-step}

In binary closure, $R_{ii}=1$ means a positive-length walk returns to vertex $i$. The vector $\operatorname{diag}(R)$ collects these entries. It equals the zero vector $\mathbf 0$ precisely when the graph is acyclic. On a DAG, an off-diagonal entry $R_{ij}=1$ means that $i$ is an ancestor of $j$.

$$B\text{ is acyclic}\iff \operatorname{diag}(R)=\mathbf 0$$

SMNC combines the normalized states over a nonempty set of scales $\Omega\subseteq\{0,\ldots,K\}$. The resulting entry $S_{ij}^{(\gamma)}(\Omega)$ is a relation logit for the ordered pair $(i,j)$. The readout has its own temperature $\tau_s>0$.

$$S_{ij}^{(\gamma)}(\Omega)=\operatorname{LSE}_{\tau_s}\big((\widetilde U^{(k)}_{ij})_{k\in\Omega}\big)$$

Let $\Omega_{\mathrm{cyc}}$ be the scales selected for cycle supervision. The cycle loss $\mathcal L_{\mathrm{cyc}}$ gives each diagonal logit a zero target using $\operatorname{softplus}(x)=\log(1+\exp x)$.

$$\mathcal L_{\mathrm{cyc}}=\frac1d\sum_{i=1}^d\operatorname{softplus}\big(S_{ii}^{(\gamma)}(\Omega_{\mathrm{cyc}})\big)$$

The reported linear model reads the final state, $\Omega_{\mathrm{cyc}}=\{K\}$. The nonlinear model pools all scales, $\Omega_{\mathrm{cyc}}=\{0,\ldots,K\}$, before applying this loss. Off-diagonal logits can receive pairwise ancestry cues. The exact acyclicity check applies to the discrete output graph.
