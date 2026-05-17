The inequality problem is
$$\begin{align}
    V(x, x^+) =\frac12x^TQx + x^Tq + \min_{u,x^+} &\frac{1}{2} \begin{bmatrix} u \\ x^+ \end{bmatrix}^T \begin{bmatrix} R & 0 \\ 0 & P \end{bmatrix} \begin{bmatrix} u \\ x^+ \end{bmatrix}
     + \begin{bmatrix} u \\ x^+ \end{bmatrix}^T\left(\begin{bmatrix} r \\ p \end{bmatrix} + \begin{bmatrix} F^T \\ 0 \end{bmatrix}x\right) \\
     \\
    \quad \text{s.t.} &\quad Ax + Bu + A^+x^+ + b = 0 \\
    &\quad Du + Cx^+ + c = 0 \\
    &\quad Gu + Ex^+ + g \geq 0
\end{align}$$
The terms that show up in the KKT conditions are
$$\begin{align}
\cdots - G^T\mu = 0 \tag{$u$ stationarity} \\
\cdots - E^T\mu = 0 \tag{$x^+$ stationarity} \\
Gu + Ex^+ + g \geq 0 \tag{primal feasibility} \\
\mu \geq 0 \tag{dual feasibility} \\
(Gu + Ex^+ + g)\circ\mu = 0 \tag{complementarity}
\end{align}$$
Skipping the details, we can relax and satisfy complementarity by construction by introducing a slack variable $s$, a parameterization variable $\sigma$ and relaxation $\kappa$, where $s \circ \mu = \kappa$ by using a retraction function with the properties $p_\kappa(\sigma) \geq 0$ and $p_\kappa(\sigma)p_\kappa(-\sigma) = \kappa$ for all $\sigma$ to get the following KKT conditions
$$
\begin{align}
\cdots - G^T\mu = 0 \tag{$u$ stationarity} \\
\cdots - E^T\mu = 0 \tag{$x^+$ stationarity} \\
Gu + Ex^+ + g - s = 0  \\
s - p_\kappa(\sigma) = 0 \\
\mu - p_\kappa(-\sigma) = 0  \\
\end{align}
$$
The best next step is TBD, but for now we can substitute $s$ in to get
$$
\begin{align}
\cdots - G^T\mu= 0 \tag{$u$ stationarity} \\
\cdots - E^T\mu = 0 \tag{$x^+$ stationarity} \\
Gu + Ex^+ + g - p_\kappa(\sigma) = 0  \\
\mu - p_\kappa(-\sigma) = 0  \\
\end{align}
$$
Linearizing this w.r.t $\sigma$ gives
$$
\begin{align}
\cdots - G^T\mu = 0 \tag{$u$ stationarity} \\
\cdots - E^T\mu = 0 \tag{$x^+$ stationarity} \\
Gu + Ex^+ + g - p_\kappa(\sigma) - J(\sigma)\Delta\sigma = 0  \\
\mu - p_\kappa(-\sigma) + J(-\sigma)\Delta\sigma = 0
\end{align}
$$
If you squint at this you can tell it isn't symmetric because of the last two rows. We can fix this by multiply the top row by -1 and the bottom row by $J(\sigma)$
$$
\begin{align}
\cdots - G^T\mu = 0 \tag{$u$ stationarity} \\
\cdots - E^T\mu = 0 \tag{$x^+$ stationarity} \\
-Gu - Ex^+ - g + p_\kappa(\sigma) + J(\sigma)\Delta\sigma = 0  \\
J(\sigma)\mu - J(\sigma)p_\kappa(-\sigma) + J(\sigma)J(-\sigma)\Delta\sigma = 0
\end{align}
$$
The last line can be seen as stationarity w.r.t to a new variable $\Delta \sigma$, corresponding to the QP. The last thing to do is to also linearize about the dynamics and equality multipliers (call them $\lambda$ and $\tau$) so we can accommodate primal-dual/nonlinear solves. This just adds the following terms
$$
\begin{align}
\cdots + A^{+T}\lambda + C^T\tau + A^{+T}\Delta\lambda + C^T\Delta\tau \tag{$x^+$ stationarity}\\
\cdots + B^T\lambda + D^T\tau + B^T\Delta\lambda + D^T\Delta\tau \tag{$u$ stationarity}
\end{align}
$$

That gives our final QP form
$$\begin{align}
    V(x, x^+) &=\frac12x^TQx + x^Tq + \\ \min_{u,x^+,\Delta\sigma} &\frac{1}{2} \begin{bmatrix} u \\ x^+ \\ \Delta \sigma \end{bmatrix}^T \begin{bmatrix} R & 0 & 0\\ 0 & P & 0 \\ 0 & 0 & J(\sigma)J(-\sigma)  \end{bmatrix} \begin{bmatrix} u \\ x^+ \\ \Delta\sigma \end{bmatrix}
     + \begin{bmatrix} u \\ x^+ \\ \Delta\sigma \end{bmatrix}^T\left(\begin{bmatrix} r + B^T\lambda + D^T\tau
     + \\ p + A^{+T}\lambda + C^T\tau \\ -J(\sigma)p_\kappa(-\sigma) \end{bmatrix} + \begin{bmatrix} F^T \\ 0 \\ 0 \end{bmatrix}x\right) \\
     \\
    \quad \text{s.t.} &\quad Ax + Bu + A^+x^+ + b = 0 \\
    &\quad Du + Cx^+ + c = 0 \\
    &\quad Gu + Ex^+ + g - p_\kappa(\sigma) - J(\sigma)\Delta\sigma = 0
\end{align}$$


