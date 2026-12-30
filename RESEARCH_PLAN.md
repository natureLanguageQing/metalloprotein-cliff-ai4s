# MetaCliff-AI4S 研究计划书（Research Plan）

**课题名称**：面向小样本金属蛋白活性悬崖的物理-化学多模态混合集成与保形不确定性量化通用算法框架  
**署名单位**：贝能达医养康研究院（Beinengda Institute of Medicine, Health & Wellness）  
**研究定位**：纯计算机器学习与 AI4S（AI for Science）通用方法学创新（基于非病原体人源金属蛋白公开基准）

---

## 一、研究背景与核心科学假设

在结构生物学与计算药物化学中，金属蛋白（Metalloproteins）因其活性位点含有催化或结构性金属离子（如 $\text{Zn}^{2+}$、$\text{Fe}^{2+/3+}$、$\text{Mg}^{2+}$、$\text{Cu}^{2+}$），其配体结合自由能高度依赖**配位键几何（Coordination Geometry）**与**局部静电极化效应**。这一物理机制导致两个在通用分子机器学习中尚未被充分解决的难题：

1. **2D 拓扑平滑性假设失效（Activity Cliffs）**：两个 ECFP4 Tanimoto 相似度超过 0.85 的分子，仅因金属结合基团（MBG）邻位空间位阻或配位供体 $\text{p}K_a$ 的微调，即可导致 10–100 倍的活性骤变；
2. **小样本外推下的校准失效（Uncalibrated Extrapolation）**：在严格骨架划分（Out-of-Scaffold）与小样本（$N \in [50, 400]$）条件下，深度图神经网络（GNN）往往缺乏足够样本学习金属配位物理规律，且常规不确定性估计（如 MC-Dropout 或 Deep Ensemble）缺乏有限样本覆盖率保证。

### 核心假设
- **假设 H1（领域配位先验增益）**：在 2D 指纹基础上注入显式金属螯合基团（MBG/ZBG）SMARTS、HSAB 供体属性及 3D 配位咬距/通道伸展几何先验，可在小样本骨架外推场景下显著降低 **Cliff-RMSE**。
- **假设 H2（悬崖加权异构集成）**：结合线性、核方法与树集成的 OOF 凸组合模型，辅以训练集活性悬崖加权，能在高维稀疏指纹与低维稠密物理先验之间取得最优偏差-方差平衡。
- **假设 H3（自适应保形覆盖保证）**：以异构集成成员分歧度 $\hat{\sigma}_{\text{ens}}(x)$ 作为非一致性分数归一化因子（Normalized Split Conformal Prediction），可在保持 **90% 边际覆盖率**（$\alpha = 0.10$）的同时，实现平滑区更窄、活性悬崖区自动展宽的紧致区间（更优的 Winkler Score 与 MPIW）。

---

## 二、公开基准体系设计

为确保研究通用性、可复现性与零生物安全风险，选取 ChEMBL 数据库中两个结构与配位机制互补的非病原体人源 $\text{Zn}^{2+}$ 金属酶作为基准：

1. **Human Carbonic Anhydrase II (`CHEMBL205`)**
   - **生物学特征**：经典单核 $\text{Zn}^{2+}$ 酶，锥形活性口袋，一侧疏水、一侧亲水；
   - **代表性配位模式**：以初级磺酰胺（`-SO2NH2`）去质子化阴离子单齿配位为主，同时涵盖氨磺酸酯与非经典抑制剂；
   - **数据指标**：选用 Exact `Ki`（pChEMBL 非空记录 11,050 条），测量一致性极高。
2. **Human Histone Deacetylase 6 (`CHEMBL1865`)**
   - **生物学特征**：狭长疏水通道底部含催化 $\text{Zn}^{2+}$，配体呈典型“Cap–Linker–ZBG”三段式药效团；
   - **代表性配位模式**：异羟肟酸双齿螯合（bidentate chelation）、巯基单齿配位及邻氨基苯甲酰胺；
   - **数据指标**：选用 Exact `IC50`（pChEMBL 非空记录 8,602 条），结构多样性与悬崖比例丰富。

---

## 三、方法学与架构设计

### 3.1 严格骨架划分与悬崖标定
- **数据清洗**：通过 RDKit `LargestFragmentChooser` 去除反离子与盐，规范化异构 SMILES，对同一规范结构的多条测量取中位数 `pchembl_value`。
- **三分零泄漏骨架划分**：基于 Bemis-Murcko 骨架将分子严格划分为 `Train (60%) / Calibration (20%) / Test (20%)`，程序化断言 `verify_zero_leakage()` 保证三集合间骨架交集为空集。
- **活性悬崖自动标定**：若分子对满足 $\text{Tanimoto}_{\text{ECFP4}}(i, j) \ge \tau_{\text{sim}}$ 且 $|y_i - y_j| \ge 1.0$，标定为活性悬崖分子；训练阶段施加归一化悬崖样本权重 $w_i \propto 1 + \lambda \cdot \mathbb{I}(\text{cliff}_i) \cdot (1 + 0.25 \Delta_{\max, i})$。

### 3.2 三模态特征融合
| 模态 | 特征维度 | 物理/化学含义 |
| :--- | :---: | :--- |
| **2D Fingerprints** | 1,199 | ECFP4 (1024) + MACCS (167) + 8 项核心理化描述符 |
| **MBG / ZBG Priors** | 24 | 16 类金属螯合基团计数、最大配位齿数、MBG 原子占比、HSAB 硬/软供体比、末端立体暴露度 |
| **3D Coordination Priors** | 17 | ETKDGv3+MMFF94 供体 3D 距离分布、2.2–3.4 Å 螯合咬距对数、MBG 质心径向伸展、$R_g$/非球性/NPR1-2/主轴长宽比 |

### 3.3 混合集成与 Split Conformal UQ
- **基学习器池**：`Ridge` + `RBF-SVR` + `ExtraTrees` + `RandomForest` + `LightGBM`（小样本自适应叶子下限）。
- **权重融合**：通过 $K$-fold OOF 残差求解带轻微均匀收缩的单纯形优化问题，获得稳健凸组合权重 $w^*$。
- **局部自适应保形预测**：
  $$s_i = \frac{|y_i - \hat{y}(x_i)|}{\hat{\sigma}_{\text{ens}}(x_i) + \beta}, \quad \hat{q}_{1-\alpha} = \text{Quantile}\!\left(\{s_i\}_{i=1}^{n_{\text{cal}}}, \frac{\lceil (n_{\text{cal}} + 1)(1 - \alpha)\rceil}{n_{\text{cal}}}\right)$$
  预测区间为 $\hat{C}(x) = \big[\hat{y}(x) - \hat{q}_{1-\alpha}(\hat{\sigma}_{\text{ens}}(x) + \beta),\ \hat{y}(x) + \hat{q}_{1-\alpha}(\hat{\sigma}_{\text{ens}}(x) + \beta)\big]$。

---

## 四、云端消融实验矩阵与评价指标

所有重算力批量构象生成与多梯度实验均编排在 `.github/workflows/benchmark_cloud.yml` 中异步云端执行：

1. **特征模态消融（4 组）**：`2D_only` vs `2D_plus_MBG` vs `2D_plus_3D` vs `Full_Hybrid_2D_MBG_3D`；
2. **小样本学习曲线（4 梯度）**：在 Train 骨架池内子采样 $N \in \{50, 100, 200, 400\}$；
3. **保形模式对比（3 组）**：`standard` vs `normalized` vs `mondrian_cliff`；
4. **核心评测指标**：
   - 点预测精度：Overall `RMSE`, `MAE`, $R^2$；
   - 活性悬崖专项：`Cliff-RMSE` vs `Non-Cliff-RMSE`；
   - 不确定性量化：`PICP`（目标 $\ge 0.90$）、`Cliff-PICP`、`MPIW`（平均区间宽度）、`Winkler Score`。

---

## 五、后续演进路线（Phase 2 云端扩展）

1. **多构象玻尔兹曼加权 3D 先验**：在云端将单构象 ETKDGv3 升级为 Top-5 低能构象集合的玻尔兹曼加权配位咬距分布；
2. **Covariate-Shift 加权保形预测（Weighted Conformal Prediction）**：针对严格骨架划分下校准集与测试集的分布偏移，引入基于骨架/指纹密度比的似然比权重，进一步收紧跨骨架覆盖率偏差；
3. **多靶点金属中心迁移基准**：扩展至 $\text{Fe}^{2+}$（如 LOX/JmjC）与 $\text{Zn}^{2+}$（MMP-2/MMP-9）形成 4 靶点跨金属泛化基准集。

---

*编制单位：贝能达医养康研究院*
