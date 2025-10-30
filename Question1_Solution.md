# Question 1: Online Stochastic Gradient Descent - 完整推导

## 问题设定

数据生成模型：
$$y_t = w^* x_t + \eta_t$$

其中：
- $x_t \sim N(0,1)$
- $\eta_t \sim N(0, \sigma^2)$
- 相互独立且跨时间独立

目标：最小化总体均方损失
$$L(w) = \frac{1}{2}\mathbb{E}[(wx - y)^2]$$

---

## (a) 计算总体梯度 ∇L(w)

### 推导过程

$$\begin{align}
L(w) &= \frac{1}{2}\mathbb{E}[(wx - y)^2]\\
&= \frac{1}{2}\mathbb{E}[(wx - w^*x - \eta)^2]\\
&= \frac{1}{2}\mathbb{E}[((w - w^*)x - \eta)^2]\\
&= \frac{1}{2}\mathbb{E}[(w - w^*)^2 x^2 - 2(w - w^*)x\eta + \eta^2]
\end{align}$$

由于 $x$ 和 $\eta$ 独立，因此 $\mathbb{E}[x\eta] = 0$：

$$L(w) = \frac{1}{2}(w - w^*)^2 \mathbb{E}[x^2] + \frac{1}{2}\mathbb{E}[\eta^2]$$

代入 $\mathbb{E}[x^2] = 1$ 和 $\mathbb{E}[\eta^2] = \sigma^2$：

$$L(w) = \frac{1}{2}(w - w^*)^2 + \frac{\sigma^2}{2}$$

对 $w$ 求导：

$$\nabla L(w) = \frac{\partial L}{\partial w} = w - w^*$$

### 结论

$$\boxed{\nabla L(w) = w - w^*}$$

梯度与 $(w - w^*)$ 成正比，比例系数为 1。

---

## (b) 梯度下降更新规则

若可以访问完整期望，标准梯度下降更新为：

$$\boxed{w_{t+1} = w_t - \alpha \nabla L(w_t) = w_t - \alpha(w_t - w^*)}$$

其中 $\alpha > 0$ 是步长（学习率）。

---

## (c) 在线SGD更新规则推导

### 问题

实际中只能观测样本 $(x_t, y_t)$，无法直接计算总体梯度的期望。

### 构造无偏随机梯度估计

总体梯度可以写为：
$$\nabla L(w) = \mathbb{E}[(wx - y)x]$$

给定样本 $(x_t, y_t)$，构造随机梯度：
$$\hat{g}_t = (w_t x_t - y_t)x_t$$

### 验证无偏性

$$\begin{align}
\mathbb{E}[\hat{g}_t | w_t] &= \mathbb{E}[(w_t x_t - y_t)x_t | w_t]\\
&= \mathbb{E}[(w_t x_t - w^*x_t - \eta_t)x_t | w_t]\\
&= w_t \mathbb{E}[x_t^2] - w^* \mathbb{E}[x_t^2] - \mathbb{E}[\eta_t x_t]\\
&= w_t - w^*\\
&= \nabla L(w_t)
\end{align}$$

因此 $\hat{g}_t$ 是 $\nabla L(w_t)$ 的无偏估计。

### 在线SGD更新规则

$$\boxed{w_{t+1} = w_t - \alpha(w_t x_t - y_t)x_t}$$

---

## (d) 误差递推关系及其解释

### 推导

定义误差 $\delta_t = w_t - w^*$，则：

$$\begin{align}
\delta_{t+1} &= w_{t+1} - w^*\\
&= w_t - \alpha(w_t x_t - y_t)x_t - w^*\\
&= (w_t - w^*) - \alpha(w_t x_t - y_t)x_t\\
&= \delta_t - \alpha(w_t x_t - (w^* x_t + \eta_t))x_t\\
&= \delta_t - \alpha((w_t - w^*)x_t - \eta_t)x_t\\
&= \delta_t - \alpha \delta_t x_t^2 + \alpha \eta_t x_t\\
&= (1 - \alpha x_t^2)\delta_t + \alpha \eta_t x_t
\end{align}$$

### 递推关系

$$\boxed{\delta_{t+1} = (1 - \alpha x_t^2)\delta_t + \alpha \eta_t x_t}$$

### 两项的解释

**第一项：$(1 - \alpha x_t^2)\delta_t$ — Bias（偏差）项**
- 这是收缩项，将当前误差按因子 $(1 - \alpha x_t^2)$ 缩小
- 期望为 $(1-\alpha)\delta_t$（因为 $\mathbb{E}[x_t^2] = 1$）
- 当 $0 < \alpha < 2$ 时，期望上产生收敛效果
- 代表了算法朝向真实参数 $w^*$ 的系统性改进

**第二项：$\alpha \eta_t x_t$ — Variance（方差）项**
- 这是噪声项，来自观测噪声 $\eta_t$ 的扰动
- 期望为 0，但方差为 $\alpha^2 \sigma^2$
- 引入随机波动，阻止估计器完全收敛到 $w^*$
- 代表了在线学习中由于使用随机样本而产生的不确定性

---

## (e) 计算 E[δ_{t+1}] 和 E[w_t]

### 推导 E[δ_{t+1}]

对递推关系两边取期望：

$$\mathbb{E}[\delta_{t+1}] = \mathbb{E}[(1 - \alpha x_t^2)\delta_t] + \mathbb{E}[\alpha \eta_t x_t]$$

利用独立性：
- $x_t$、$\eta_t$ 与历史 $\delta_t$ 独立
- $\mathbb{E}[\eta_t x_t] = \mathbb{E}[\eta_t]\mathbb{E}[x_t] = 0$
- $\mathbb{E}[x_t^2] = 1$（标准正态分布）

因此：
$$\mathbb{E}[\delta_{t+1}] = \mathbb{E}[1 - \alpha x_t^2]\mathbb{E}[\delta_t] = (1 - \alpha)\mathbb{E}[\delta_t]$$

### 递推求解

这是一个线性递推：
$$\mathbb{E}[\delta_t] = (1-\alpha)^t \mathbb{E}[\delta_0]$$

初始条件：$w_0 = 0 \Rightarrow \delta_0 = w_0 - w^* = -w^*$

因此：
$$\mathbb{E}[\delta_t] = (1-\alpha)^t \cdot (-w^*) = -(1-\alpha)^t w^*$$

### E[w_t] 的表达式

$$\mathbb{E}[w_t] = w^* + \mathbb{E}[\delta_t] = w^* - (1-\alpha)^t w^*$$

$$\boxed{\mathbb{E}[w_t] = \left[1 - (1-\alpha)^t\right]w^*}$$

### 极限行为

当 $\alpha \in (0,1)$ 时，$(1-\alpha)^t \to 0$ as $t \to \infty$，因此：

$$\boxed{\lim_{t \to \infty} \mathbb{E}[w_t] = w^*}$$

**结论：** 估计器是**渐近无偏**的（asymptotically unbiased）。在期望意义下，算法会收敛到真实参数。

---

## (f) 均方误差递推关系

### 推导

从误差递推关系：
$$\delta_{t+1} = (1 - \alpha x_t^2)\delta_t + \alpha \eta_t x_t$$

两边平方：
$$\delta_{t+1}^2 = (1 - \alpha x_t^2)^2 \delta_t^2 + 2\alpha(1 - \alpha x_t^2)\delta_t \eta_t x_t + \alpha^2 \eta_t^2 x_t^2$$

取期望，利用独立性：
- $x_t$、$\eta_t$ 与 $\delta_t$ 独立
- $\mathbb{E}[\delta_t \eta_t x_t] = \mathbb{E}[\delta_t]\mathbb{E}[\eta_t]\mathbb{E}[x_t] = 0$

因此：
$$\mathbb{E}[\delta_{t+1}^2] = \mathbb{E}[(1 - \alpha x_t^2)^2]\mathbb{E}[\delta_t^2] + \alpha^2 \mathbb{E}[\eta_t^2]\mathbb{E}[x_t^2]$$

### 计算关键期望

对于标准正态分布 $x_t \sim N(0,1)$：
- $\mathbb{E}[x_t^2] = 1$
- $\mathbb{E}[x_t^4] = 3$（正态分布的四阶矩）

因此：
$$\begin{align}
\mathbb{E}[(1 - \alpha x_t^2)^2] &= \mathbb{E}[1 - 2\alpha x_t^2 + \alpha^2 x_t^4]\\
&= 1 - 2\alpha \mathbb{E}[x_t^2] + \alpha^2 \mathbb{E}[x_t^4]\\
&= 1 - 2\alpha + 3\alpha^2\\
&= c_\alpha
\end{align}$$

### MSE 递推关系

定义 $\text{MSE}_t = \mathbb{E}[\delta_t^2]$，则：

$$\boxed{\mathbb{E}[\delta_{t+1}^2] = c_\alpha \mathbb{E}[\delta_t^2] + \alpha^2 \sigma^2}$$

其中：
$$\boxed{c_\alpha = 1 - 2\alpha + 3\alpha^2}$$

---

## (g) 求解 MSE 的显式表达式

### 递推关系

$$\text{MSE}_{t+1} = c_\alpha \cdot \text{MSE}_t + \alpha^2 \sigma^2$$

这是一个非齐次线性递推方程。

### 通解形式

齐次解：$\text{MSE}_t^{(h)} = A \cdot c_\alpha^t$

特解：设 $\text{MSE}_t^{(p)} = B$（常数），代入递推关系：
$$B = c_\alpha B + \alpha^2 \sigma^2$$
$$B(1 - c_\alpha) = \alpha^2 \sigma^2$$
$$B = \frac{\alpha^2 \sigma^2}{1 - c_\alpha}$$

通解：
$$\text{MSE}_t = A \cdot c_\alpha^t + \frac{\alpha^2 \sigma^2}{1 - c_\alpha}$$

### 确定常数 A

初始条件：$w_0 = 0 \Rightarrow \delta_0 = -w^* \Rightarrow \text{MSE}_0 = (w^*)^2$

$$\text{MSE}_0 = A + \frac{\alpha^2 \sigma^2}{1 - c_\alpha} = (w^*)^2$$

$$A = (w^*)^2 - \frac{\alpha^2 \sigma^2}{1 - c_\alpha}$$

### 最终表达式

$$\text{MSE}_t = c_\alpha^t \left[(w^*)^2 - \frac{\alpha^2 \sigma^2}{1 - c_\alpha}\right] + \frac{\alpha^2 \sigma^2}{1 - c_\alpha}$$

整理得：

$$\boxed{\text{MSE}_t = c_\alpha^t (w^*)^2 + \frac{\alpha^2 \sigma^2}{1 - c_\alpha}(1 - c_\alpha^t)}$$

其中 $c_\alpha = 1 - 2\alpha + 3\alpha^2$。

---

## (h) 极限 MSE 与收敛条件

### 极限 MSE

当 $t \to \infty$ 且 $|c_\alpha| < 1$ 时，$c_\alpha^t \to 0$：

$$\lim_{t \to \infty} \text{MSE}_t = \frac{\alpha^2 \sigma^2}{1 - c_\alpha}$$

代入 $c_\alpha = 1 - 2\alpha + 3\alpha^2$：

$$1 - c_\alpha = 1 - (1 - 2\alpha + 3\alpha^2) = 2\alpha - 3\alpha^2 = \alpha(2 - 3\alpha)$$

因此：

$$\boxed{\lim_{t \to \infty} \text{MSE}_t = \frac{\alpha^2 \sigma^2}{\alpha(2 - 3\alpha)} = \frac{\alpha \sigma^2}{2 - 3\alpha}}$$

### 收敛条件

需要 $|c_\alpha| < 1$，即：
$$-1 < 1 - 2\alpha + 3\alpha^2 < 1$$

**右不等式：** $1 - 2\alpha + 3\alpha^2 < 1$
$$3\alpha^2 < 2\alpha$$
$$3\alpha < 2$$ （因为 $\alpha > 0$）
$$\alpha < \frac{2}{3}$$

**左不等式：** $1 - 2\alpha + 3\alpha^2 > -1$
$$3\alpha^2 - 2\alpha + 2 > 0$$

判别式：$\Delta = 4 - 24 = -20 < 0$，因此对所有 $\alpha$ 成立。

### 收敛范围

$$\boxed{0 < \alpha < \frac{2}{3}}$$

### 评论与结论

1. **存在性条件**：只有当步长 $\alpha < 2/3$ 时，算法才会收敛（在MSE意义下）。

2. **稳态方差**：即使收敛，极限MSE也不为零：
   $$\lim_{t \to \infty} \text{MSE}_t = \frac{\alpha \sigma^2}{2 - 3\alpha} > 0$$

   这意味着估计器无法完全收敛到 $w^*$，始终存在波动。

3. **Bias-Variance 权衡**：
   - **小步长** ($\alpha$ 小)：收敛慢，但稳态方差小，最终更精确
   - **大步长** ($\alpha$ 大但 $< 2/3$)：收敛快，但稳态方差大，波动更明显

4. **在线学习的代价**：稳态方差 $\propto \alpha \sigma^2$ 反映了在线学习的固有限制——由于持续使用带噪声的样本更新，无法达到批量方法的精度。

5. **最优步长选择**：
   - 如果关注收敛速度：选择较大的 $\alpha$（接近但小于 $2/3$）
   - 如果关注稳态精度：选择较小的 $\alpha$
   - 实践中常用衰减步长 $\alpha_t = \frac{c}{t}$ 来平衡两者

6. **与梯度下降对比**：
   - 批量梯度下降可以完全收敛到 $w^*$（MSE → 0）
   - 在线SGD只能渐近收敛（bias → 0，但 variance 保持非零）

---

## 总结

本题通过一维线性模型的在线SGD，揭示了随机优化的关键特性：

- **(a-c)**: 建立了从总体梯度到随机梯度的桥梁
- **(d)**: 误差分解为系统性收敛（bias）和随机波动（variance）
- **(e)**: 证明了渐近无偏性（bias 消失）
- **(f-g)**: 推导了MSE的精确演化
- **(h)**: 量化了收敛条件和稳态性能

这些结果为理解更复杂的SGD算法（如深度学习中的应用）提供了理论基础。
