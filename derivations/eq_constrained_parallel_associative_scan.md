Our goal is to derive a recursion that takes two condition value functions $V_1(x, x^m)$ and $V_2(x^m, x^+)$ and produces $V(x, x^+)$. Each value function is represented by its dual problem
$$
\begin{align}
    V(x, x^+) = 
    \max_\lambda \frac12&\begin{bmatrix} x \\ \lambda \\ x^+ \end{bmatrix}^T
    \begin{bmatrix} Q & A^T &  \\
    A & R & A^+ \\
     & A^{+T} & N \end{bmatrix}
\begin{bmatrix} x \\ \lambda \\ x^+ \end{bmatrix}+
\begin{bmatrix} x \\ \lambda \\ x^+ \end{bmatrix}^T\begin{bmatrix}
q \\ r \\ \phantom{0}
\end{bmatrix} + c \\
\end{align}
$$
where the choice of naming terms here is a bit arbitrary. To combine these, we have the optimization problem
$$\begin{align}
V(x, x^+) &= \min_{x^m} V_1(x, x^m) + V_2(x^m, x^+) \\
&= \min_{x^m} \max_{\lambda_1} \frac12\begin{bmatrix} x \\ \lambda_1 \\ x^m \end{bmatrix}^T
    \begin{bmatrix} Q_1 & A_1^T &  \\
    A_1 & R_1 & A_1^+ \\
     & A_1^{+T} & N_1 \end{bmatrix}
\begin{bmatrix} x \\ \lambda_1 \\ x^m \end{bmatrix}+
\begin{bmatrix} x \\ \lambda_1 \\ x^m \end{bmatrix}^T\begin{bmatrix}
q_1 \\ r_1 \\ \phantom{0}
\end{bmatrix} + c_1 \\
&\phantom{= \min_{x^m}}\;\max_{\lambda_2} \frac12\begin{bmatrix} x^m \\ \lambda_2 \\ x^+ \end{bmatrix}^T
    \begin{bmatrix} Q_2 & A_2^T &  \\
    A_2 & R_2 & A_2^+ \\
     & A_2^{+T} & N_2 \end{bmatrix}
\begin{bmatrix} x^m \\ \lambda_2 \\ x^+ \end{bmatrix}+
\begin{bmatrix} x^m \\ \lambda_2 \\ x^+ \end{bmatrix}^T\begin{bmatrix}
q_2 \\ r_2 \\ \phantom{0}
\end{bmatrix} + c_2 \\
&= \min_{x^m}\max_{\lambda_1,\lambda_2} \frac12\begin{bmatrix} x \\ \lambda_1 \\ x^m \\ \lambda_2 \\ x^+ \end{bmatrix}^T
    \begin{bmatrix} Q_1 & A_1^T &  \\
    A_1 & R_1 & A_1^+ \\
     & A_1^{+T} & N_1 + Q_2 & A_2^T &  \\
    &&A_2 & R_2 & A_2^+ \\
    && & A_2^{+T} & N_2 \end{bmatrix}
\begin{bmatrix} x \\ \lambda_1 \\ x^m \\ \lambda_2 \\ x^+ \end{bmatrix}+
\begin{bmatrix} x \\ \lambda_1 \\ x^m \\ \lambda_2 \\ x^+ \end{bmatrix}^T\begin{bmatrix}
q_1 \\ r_1 \\ q_2 \\ r_2 \\ \phantom{0}
\end{bmatrix} + c_1 + c_2\\
\end{align}$$
Exactly as in [[General Equality-Constrained QP Dual Problem]] we need to eliminate two variables to recover the dual problem form, leaving one of the dynamics multipliers. It is TBD about whether the choice of which multiplier to eliminate is arbitrary or not, I'm going to do $\lambda_1$ because in the first iteration A^+ has an identity term in it, so it may help with the matrix inverse we have to do. 

Following the same steps as with the equality-constrained QP, we are eliminating $\lambda_1$ and $x^m$. We can write our gradient
$$\begin{align}
    \begin{bmatrix} R_1 & A_1^+ \\ A_1^{+T} & N_1 + Q_2  \end{bmatrix}
    \begin{bmatrix} \lambda_1 \\ x^m \end{bmatrix} + 
    \begin{bmatrix} A_1 &  \\  & A_2^T \end{bmatrix} 
    \begin{bmatrix} x \\ \lambda_2 \end{bmatrix} + 
    \begin{bmatrix} r_1 \\ q_2 \end{bmatrix} = 0
\end{align}$$
Defining our "feedforward" and "feedback" terms
$$\begin{align}
    M &= \begin{bmatrix} R_1 & A_1^+ \\ A_1^{+T} & N_1 + Q_2  \end{bmatrix}^{-1} \quad 
    \hat A_1 = \begin{bmatrix} A_1 \\ \phantom{0} \end{bmatrix} \quad
    \hat A_2^T = \begin{bmatrix}  \\ A_2^T \end{bmatrix} \quad \\
    \begin{bmatrix} \lambda_1 \\ x^m \end{bmatrix} &= -
    \begin{bmatrix} M\hat A_1 & M\hat A_2^T \end{bmatrix}
    \begin{bmatrix} x \\ \lambda_2 \end{bmatrix} -M\hat r
\end{align}$$
And apply the Schur complement, where for a block system $\begin{bmatrix} M_{11} & M_{12} \\ M_{21} & M_{22} \end{bmatrix}\begin{bmatrix} y_1 \\ y_2 \end{bmatrix} + \begin{bmatrix} b_1 \\ b_2 \end{bmatrix} = 0$  the Schur complement where $M_{11}$ is invertible is $M_{22} - M_{21}M_{11}^{-1}M_{12}$ and the final system is 
$$\left(M_{22} - M_{21}M_{11}^{-1}M_{12}\right)y_2 + b_2 - M_{21}M_{11}^{-1} b_1 = 0$$
Applying this to our symmetric block system above gives
$$\begin{align}
M_{22} - M_{21}M_{11}^{-1}M_{12} & = \begin{bmatrix}
Q_1 & & \\ 
 & R_2 & A_2^+ \\
& A_2^{+T} & N_2
\end{bmatrix} - \begin{bmatrix} 
\hat A_1^T \\
\hat A_2 \\
\phantom{0}
\end{bmatrix} M \begin{bmatrix} \hat A_1 & \hat A_2^T & \phantom{0} \end{bmatrix} \\
&= \begin{bmatrix} Q_1 - \hat A_1^T M \hat A_1 & - \hat A_1^T M \hat A_2^T & \\
- \hat A_2 M \hat A_1 & R_2 - \hat A_2 M \hat A_2^T & A_2^+ \\
& A_2^{+T} & N_2 \end{bmatrix}\\
b_2 - M_{21}M_{11}^{-1} b_1&=\begin{bmatrix} q_1 \\ r_2 \\ \phantom{0} \end{bmatrix} - 
\begin{bmatrix} 
\hat A_1^T \\
\hat A_2 \\
\phantom{0}
\end{bmatrix} M \hat r \\
&= \begin{bmatrix}
q_1 - \hat A_1^T M \hat r \\
r_2 - \hat A_2 M \hat r \\
\phantom{0}
\end{bmatrix}
\end{align}$$

Summarizing everything, we get the following recursion, where I just focus on the 6 elements for each quadratic form (since they are symmetric)
$$\begin{gather}
\begin{bmatrix} Q_1 & A_1^T &  \\  & R_1 & A_1^+ \\  &  & N_1 \end{bmatrix} \otimes 
\begin{bmatrix} Q_2 & A_2^T &  \\  & R_2 & A_2^+ \\  &  & N_2 \end{bmatrix} = \begin{bmatrix} Q_1 - \hat A_1^T M \hat A_1 & - \hat A_1^T M \hat A_2^T & \\
 & R_2 - \hat A_2 M \hat A_2^T & A_2^+ \\
& & N_2 \end{bmatrix} \\
\begin{bmatrix} q_1 \\ r_1 \\ \phantom{0} \end{bmatrix} \otimes
\begin{bmatrix} q_2 \\ r_2 \\ \phantom{0} \end{bmatrix} =
\begin{bmatrix}
q_1 - \hat A_1^T M \hat r \\
r_2 - \hat A_2 M \hat r \\
\phantom{0}
\end{bmatrix} \\
c_1 \otimes c_2 = c_1 + c_2 - \frac12\hat r^TM \hat r\\
M = \begin{bmatrix} R_1 & A_1^+ \\ A_1^{+T} & N_1 + Q_2  \end{bmatrix}^{-1} \quad 
    \hat A_1 = \begin{bmatrix} A_1 \\ \phantom{0} \end{bmatrix} \quad
    \hat A_2^T = \begin{bmatrix}  \\ A_2^T \end{bmatrix} \quad
    \hat r = \begin{bmatrix} r_1 \\ q_2 \end{bmatrix}
\end{gather}$$

## Solving the dual problem
How do we recover the classical (serial) value function and feedback gains? We can define the value function from the final state in our finite-horizon trajectory $x_{N+1}$ as $V(x_{N+1}, 0) = \frac12 x_{N+1}^TQ_fx_{N+1} + x_{N+1}^Tq_f$. Then our classical value function is just $V(x_k, 0)$ and can be built through the same recursion as above. We initialize the final value function with $Q = Q_f, q = q_f$ and everything else zero.

We then just need to solve the dual problem. However, since $x^+$ is 0, and $R$ comes from the second value function in the recursion (so will inherit the 0 from final value function), it is already solved, and we can directly use Q and q as the cost-to-go terms!

