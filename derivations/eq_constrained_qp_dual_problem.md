The general equality constrained conditional value function problem is
$$\begin{align}
    V(x, x^+) =\frac12x^TQx + x^Tq + \min_{u} &\frac{1}{2} \begin{bmatrix} u \\ x^+ \end{bmatrix}^T \begin{bmatrix} R & \phantom{0} \\  &  \end{bmatrix} \begin{bmatrix} u \\ x^+ \end{bmatrix}
     + \begin{bmatrix} u \\ x^+ \end{bmatrix}^T\left(\begin{bmatrix} r \\ \phantom{0} \end{bmatrix} + \begin{bmatrix} F^T \\ \phantom{0} \end{bmatrix}x\right) \\
     \\
    \quad \text{s.t.} &\quad Ax + Bu + A^+x^+ + b = 0 \\
    &\quad Cx + Du + c = 0 \\
\end{align}$$
which has the following Lagrangian
$$\begin{align}
    \frac12 x^TQx &+ x^Tq + 
    \frac{1}{2} \begin{bmatrix} u \\ x^+ \end{bmatrix}^T\begin{bmatrix} R &  \\ \phantom{0} &  \end{bmatrix} \begin{bmatrix} u \\ x^+ \end{bmatrix}
     + \begin{bmatrix} u \\ x^+ \end{bmatrix}^T\left(\begin{bmatrix} r \\ \phantom{0} \end{bmatrix} + \begin{bmatrix} F^T \\ \phantom{0} \end{bmatrix}x\right)
     + \begin{bmatrix} \lambda \\ \mu \end{bmatrix}^T\begin{bmatrix}Ax + Bu + A^+x^+ + b \\
    Cx + Du + c\end{bmatrix}
\end{align}$$
Our goal is to eliminate $u$ and $\mu$, using a Schur complement on the gradient of the above expression with respect to both decision variables and problem data $x, x^+$.
$$\begin{align}
\begin{bmatrix} R & D^T & F^T & B^T & \\
D & & C & & \\
F & C^T & Q & A^T & \\ 
B & & A & & A^+ \\
  & & & A^{+T} & 0
\end{bmatrix}\begin{bmatrix} u \\ \mu \\ x \\ \lambda \\ x^+ \end{bmatrix} +
\begin{bmatrix} r \\ c \\ q \\ b \\ 0 \end{bmatrix} = 0
\end{align}$$
The gradient with respect to $u$ and $\mu$ can be found from the first two rows of our system which are
$$\begin{align}
    \begin{bmatrix} R & D^T \\ D &  \end{bmatrix}
    \begin{bmatrix} u \\ \mu \end{bmatrix} + 
    \begin{bmatrix} F^T & B^T  \\ C &  \end{bmatrix} 
    \begin{bmatrix} x \\ \lambda \end{bmatrix} + 
    \begin{bmatrix} r \\ c \end{bmatrix} = 0
\end{align}$$
Defining our "feedback" terms
$$\begin{align}
    M &= \begin{bmatrix} R & D^T \\ D &  \end{bmatrix}^{-1} \quad 
    \hat F^T = \begin{bmatrix} F^T \\ C \end{bmatrix} \quad
    \hat B^T = \begin{bmatrix} B^T \\ \phantom{0} \end{bmatrix} \quad
    \hat c = \begin{bmatrix} r \\ c \end{bmatrix} \\
    \begin{bmatrix} u \\ \mu \end{bmatrix} &= -
    \begin{bmatrix} M\hat F^T & M\hat B^T \end{bmatrix}
    \begin{bmatrix} x \\ \lambda \end{bmatrix} -M\hat c
\end{align}$$
Recalling Schur complements, for a block system $\begin{bmatrix} M_{11} & M_{12} \\ M_{21} & M_{22} \end{bmatrix}\begin{bmatrix} y_1 \\ y_2 \end{bmatrix} + \begin{bmatrix} b_1 \\ b_2 \end{bmatrix} = 0$  the Schur complement where $M_{11}$ is invertible is $M_{22} - M_{21}M_{11}^{-1}M_{12}$ and the final system is 
$$\left(M_{22} - M_{21}M_{11}^{-1}M_{12}\right)y_2 + b_2 - M_{21}M_{11}^{-1} b_1$$
Applying this (apologies for the abuse of notation) to our symmetric block system above gives:
$$
\begin{align}
M_{22} - M_{21}M_{11}^{-1}M_{12} & = \begin{bmatrix}
Q & A^T &  \\ 
A &  & A^+ \\
 & A^{+T} & 
\end{bmatrix} - \begin{bmatrix} \hat F \\ \hat B \\ \phantom{0} \end{bmatrix} 
M 
\begin{bmatrix} \hat F^T & \hat B^T & \phantom{0} \end{bmatrix} \\
&= \begin{bmatrix} Q - \hat F M \hat F^T & A^T - \hat F M \hat B^T &  \\
A - \hat B M \hat F^T & - \hat B M \hat B^T & A^+ \\
 & A^{+T} &  \end{bmatrix}\\
b_2 - M_{21}M_{11}^{-1} b_1&=\begin{bmatrix} q \\ b \\ \phantom{0} \end{bmatrix} - 
\begin{bmatrix} \hat F \\ \hat B \\ \phantom{0} \end{bmatrix} M \hat c \\
&= \begin{bmatrix}
q - \hat F M \hat c \\
b - \hat B M \hat c \\
\phantom{0}
\end{bmatrix}
\end{align}$$
Summarizing everything, we get the following terms and dual problem from the original problem (restated here for reference)
$$
\begin{align}
    V(x, x^+) &=\frac12x^TQx + x^Tq + \min_{u} \frac{1}{2} \begin{bmatrix} u \\ x^+ \end{bmatrix}^T \begin{bmatrix} R & \phantom{0} \\  &  \end{bmatrix} \begin{bmatrix} u \\ x^+ \end{bmatrix}
     + \begin{bmatrix} u \\ x^+ \end{bmatrix}^T\left(\begin{bmatrix} r \\ \phantom{0} \end{bmatrix} + \begin{bmatrix} F^T \\ \phantom{0} \end{bmatrix}x\right) \\
     \\
    &\quad \text{s.t.} \quad Ax + Bu + A^+x^+ + b = 0 \\
    &\quad\quad\quad\; Cx + Du + c = 0 \\
    &\qquad\qquad\qquad\qquad\qquad\qquad\qquad\qquad\Big\downarrow \\
    V(x, x^+) = \\
    \max_\lambda \frac12&\begin{bmatrix} x \\ \lambda \\ x^+ \end{bmatrix}^T
    \begin{bmatrix} Q - \hat F M \hat F^T & A^T - \hat F M \hat B^T &  \\
A - \hat B M \hat F^T & - \hat B M \hat B^T & A^+ \\
 & A^{+T}  &  \end{bmatrix}
\begin{bmatrix} x \\ \lambda \\ x^+ \end{bmatrix}+
\begin{bmatrix} x \\ \lambda \\ x^+ \end{bmatrix}^T\begin{bmatrix}
q - \hat F M \hat c \\
b - \hat B M \hat c \\  
\phantom{0}
\end{bmatrix} - \frac12\hat c^T M \hat c \\
&\text{where} \\
M &= \begin{bmatrix} R & D^T \\ D &  \end{bmatrix}^{-1} \quad 
    \hat F^T = \begin{bmatrix} F^T \\ C \end{bmatrix} \quad
    \hat B^T = \begin{bmatrix} B^T \\ \phantom{0} \end{bmatrix} \quad
    \hat c = \begin{bmatrix} r \\ c \end{bmatrix}
\end{align}
$$