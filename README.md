# Part Relax｜La₃Ni₂O₇ 的约束结构弛豫

程序在指定八面体倾转的条件下，用 VASP 的能量、原子力和应力优化 La₃Ni₂O₇ 的结构。当前版本对应 `opposite / b` 的变胞试算。以 150° 为例，四条双层内 Ni–O–Ni 桥角固定在 150°，八个八面体的内、外顶角 O–Ni–O 固定在 180°，顶角键的面内投影沿 $+b$ 或 $-b$，保持参考结构的反向排列。

| 自由度 | 当前计算中的处理 |
| --- | --- |
| 四条 Ni–O–Ni 桥角 | 使用同一个目标桥角，通过构造坐标严格满足 |
| 八个内顶角 O–Ni–外顶角 O 角 | 固定为 180° |
| 倾转方位和相位 | 限在 $bc$ 平面，保持 `opposite / b` 的符号排列 |
| 晶格 | $a,b,c$ 可分别改变，保持正交 |
| Ni–O 键长、面内键角、La 配位、双层间距 | 随能量最小化调整 |

## 先做几何自检

主程序需要 Python 3.9 或更新版本，使用 Python 标准库。下面两项检查可在本机完成。

```bash
git clone https://github.com/LHCstat/part-relax.git
cd part-relax
python examples/check_geometry.py
cd examples/artificial
python ../../relax.py 150 --check
```

自检先检验 150° 和 167.5° 下的四个桥角、八个顶角和 $b$ 方向，再用一个人造势能对比链式法则所得梯度与整个势能函数的中心差分。`examples/artificial/POSCAR.start` 是为核对编号和公式构造的人工坐标，仅用于几何自检。

## 用真实结构运行

为每个角度建立单独的计算目录，准备以下文件。

| 文件 | 用途 |
| --- | --- |
| `POSCAR.start` | 起始结构。按本程序支持的原子顺序排列，并使用 Direct 坐标 |
| `INCAR` | VASP 电子计算参数。可参照 [examples/INCAR](examples/INCAR) |
| `KPOINTS` | k 点网格。示例采用 Γ 中心的 9 × 9 × 3 网格 |
| `POTCAR` | 使用计算者有权使用的 VASP 赝势，按 La、Ni、O 顺序拼接，由计算者提供 |

在已经分配到计算资源、配置好 VASP 和 MPI 的环境中执行。将示例路径替换成克隆仓库的实际路径，进程数遵循作业分配。

```bash
python /path/to/part-relax/relax.py 150 --check
export VASP_COMMAND="mpirun -np 4 vasp_std"
python -u /path/to/part-relax/relax.py 150
```

每次调用 VASP 都使用 `IBRION=-1` 和 `NSW=0`，获得当前几何的单点自由能 $E_\mathrm{free}$、原子力和完整应力。示例 INCAR 省略 `ISIF`，常规 DFT+U 单点采用默认 `ISIF=2` 并输出完整应力。换用其他泛函或设置时，请核对实际应力输出。后续单点优先复用 `WAVECAR` 和 `CHGCAR`。 [VASP 的 ISIF 参数说明](https://www.vasp.at/wiki/index.php/ISIF)

## 程序怎样固定自由度

### 1. 用较少的变量构造完整坐标

以一条桥为例，设两端 Ni 位置为 $\mathbf P,\mathbf Q$，距离为 $D$。设 $t\in(0,1)$ 是内顶角氧投影在 Ni–Ni 线段上的相对位置。先取线上的点 $\mathbf P+t(\mathbf Q-\mathbf P)$，再沿垂直于 Ni–Ni 连线的方向移动距离 $\rho$。这个垂直方向是 $b$ 在 Ni–Ni 连线法平面上的投影，正负号由该氧所在的桥决定。

设目标桥角为 $\theta$，弯折角为 $\delta=180^\circ-\theta$，并记 $u=\rho/D$。对当前使用的角度范围，几何关系为

$$
\tan\delta=\frac{u}{t(1-t)-u^2},
\qquad
u=\frac{2t(1-t)\tan\delta}
        {1+\sqrt{1+4t(1-t)\tan^2\delta}} .
$$

例如，若两颗 Ni 相距 3.6 Å，且 $t=0.5$，要得到 150° 的桥角，内顶角氧必须偏离 Ni–Ni 连线约 0.482 Å。优化可以改变两颗 Ni 的位置和 $t$，程序随之重算氧的偏移量，桥角仍为 150°。

对八个外顶角氧，程序从 Ni 出发，沿对应内顶角键的反方向放置外顶角氧。外顶角 Ni–O 键长是独立变量，因此 O–Ni–O 保持共线时，两边的键长仍可变化。每条桥两端 Ni 共用 $a$ 向坐标，整列顶角键始终位于 $bc$ 平面。

### 2. 用 DFT 力和应力更新允许的变量

```mermaid
flowchart TD
    A["自由变量和晶格长度"] --> B["重建满足桥角、顶角和倾向的完整结构"]
    B --> C["VASP 单点计算自由能、力、应力"]
    C --> D["用链式法则计算自由变量上的梯度"]
    D --> E{"力与应力均达标？"}
    E -->|是| F["保存收敛结构"]
    E -->|否| G["L-BFGS 和线搜索选择下一步"]
    G --> A
```

改变一颗 Ni 或晶格长度时，受约束的氧也会移动。程序将这些氧的 DFT 力对自由变量的贡献一起算入梯度。对晶格变量，先从 VASP 应力取得固定分数坐标下的应变导数，再加上受约束氧随晶格变化产生的贡献。坐标映射的导数用局部中心差分得到，每次差分只重建几何。每个试探步的 DFT 能量用于线搜索。

### 3. 判断结构是否已经收敛

记录中的 `max_reduced_force_eV_A` 和 `max_reduced_stress_kbar` 是自由变量上的残差。程序要求两者分别不超过 **0.015 eV/Å** 和 **0.5 kbar**。约束反力可以非零。线搜索失败或触及步数上限时，程序保留最后一次接受的结构，状态文件会区分这些停止条件。

| 输出 | 含义 |
| --- | --- |
| `CONTCAR.constrained` | 最后一次接受的结构 |
| `history.jsonl` | 每个接受步的能量、晶格、四个桥角、八个顶角及残差 |
| `lbfgs_state.json` | 优化器检查点。相同结构编号、角度和参数下可在同一计算目录继续 |
| `status.json` | 优化的结束状态。收敛时为 `converged` |
| `evaluation/`、`vasp.log` | 当前或最近一次 VASP 单点的文件，以及单点运行日志 |

## 当前版本的适用范围

当前的原子对应关系针对 48 原子的 La₁₂Ni₈O₂₈ 正交晶胞，元素顺序为 La、Ni、O。下面的编号按各元素分别从 1 开始，结构输入需要和这一编号匹配。桥两端 Ni、桥氧和外顶角氧必须以同一连续晶胞表示。

| 内顶角氧 | 桥两端 Ni | 两端对应的外顶角氧 |
| --- | --- | --- |
| O17 | Ni7、Ni1 | O3、O1 |
| O18 | Ni8、Ni2 | O2、O4 |
| O19 | Ni3、Ni5 | O7、O5 |
| O20 | Ni4、Ni6 | O6、O8 |

这一 `opposite / b` 分支适用于 $150^\circ\leq\theta<180^\circ$。在 180° 直桥极限，带符号的弯折分支合并，需要单独定义直桥约束。更换原子编号、倾转方位、层间相位或允许晶胞剪切时，要先修改并核验坐标映射。
