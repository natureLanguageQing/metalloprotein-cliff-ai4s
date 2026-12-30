# MetaCliff-AI4S：小样本金属蛋白活性悬崖通用 AI4S 算法框架

> **研发机构**：贝能达医养康研究院（Beinengda Institute of Medicine, Health & Wellness）  
> **研究方向**：方向 B — 小样本金属蛋白活性悬崖预测与保形不确定性量化（Pure Computational ML & AI4S Architecture）  
> **视觉与报告主题**：白红学术风（`#FFFFFF` / `#C8102E`）

---

## 1. 核心科学问题与算法创新

金属蛋白（Metalloproteins，如碳酸酐酶、组蛋白去乙酰化酶、基质金属蛋白酶等）约占人类蛋白质组的三分之一，是众多重大慢病、肿瘤与代谢疾病的核心靶标。然而，金属蛋白抑制剂在真实药物发现中面临两大通用 AI4S 瓶颈：

1. **小样本与骨架外推（Few-Shot & Out-of-Scaffold Generalization）**：新化学系列（novel scaffolds）早期仅有数十至数百个活性测量点，传统纯 2D 指纹或重参数深度网络极易过拟合；
2. **配位敏感型活性悬崖（Coordination-Driven Activity Cliffs）**：金属结合基团（MBG/ZBG）或其邻近空间构型的微小修饰（如单个氟原子取代或连接链微调）常引发 10–100 倍效价跃迁（$\Delta \text{pChEMBL} \ge 1.0$），传统点估计模型不仅误差骤增，且缺乏可验证的置信区间。

**MetaCliff-AI4S** 提出了一套面向金属蛋白的通用计算学习架构：

- **严格零泄漏评估协议**：采用 Bemis-Murcko 骨架三分划分（Train / Calibration / Test 零骨架重叠）与自动活性悬崖标定（Tanimoto + $|\Delta y| \ge 1.0$），内置小样本预算曲线（$N \in \{50, 100, 200, 400\}$）。
- **三模态物理-化学混合表征（2D + MBG + 3D Coordination Priors）**：
  - **2D 分子指纹**：ECFP4（1024-bit MorganGenerator）+ MACCS Keys（167-bit）+ 核心理化描述符；
  - **金属螯合基团（MBG/ZBG）领域先验**：内置 16 类经典配位基团 SMARTS（初级/次级磺酰胺、异羟肟酸、邻氨基苯甲酰胺、巯基、羧酸、邻苯二酚、膦酸、咪唑/三唑等）+ 估算配位齿数（Denticity）+ HSAB 软硬供体比例 + 末端暴露度；
  - **3D 物理几何与配位先验**：ETKDGv3 + MMFF94 构象优化，提取供体原子 3D 咬距（2.2–3.4 Å 螯合环窗口配对数）、MBG 质心相对分子质心的径向伸展（刻画探入狭长金属催化通道的几何能力）以及 3D 形状描述符（$R_g$、非球性、偏心率、NPR1/NPR2、球度与主轴长宽比）。
- **悬崖加权异构混合集成（Cliff-Weighted Hybrid Ensemble）**：融合 `Ridge`、`RBF-SVR`、`ExtraTrees`、`RandomForest` 与可选 `LightGBM`，通过 OOF 交叉验证优化非负凸组合权重，并直接输出集成成员分歧标准差 $\hat{\sigma}_{\text{ens}}(x)$。
- **分布无关保形预测（Split Conformal Prediction, 90% 覆盖率保证）**：支持 `standard`、`normalized`（基于 $\hat{\sigma}_{\text{ens}}(x)$ 的局部自适应展宽）与 `mondrian_cliff`（高低不确定度分层校准），在有限样本下提供 $\mathbb{P}(Y_{\text{test}} \in \hat{C}(X_{\text{test}})) \ge 1 - \alpha = 0.90$ 的严格理论覆盖率保证。

---

## 2. 公开非病原体人源金属蛋白基准

本项目选取两个经典、高质量的人源（*Homo sapiens*）$\text{Zn}^{2+}$ 金属蛋白公开基准（来自 ChEMBL REST API）：

| Target ID | 靶点名称 | 物种 | 金属催化中心 | 典型 ZBG | ChEMBL Exact pChEMBL 规模 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `CHEMBL205` | Carbonic anhydrase 2 (CA-II) | *Homo sapiens* | 单核 $\text{Zn}^{2+}$ ($\text{His}_3\text{-OH}_2$) | 磺酰胺（Sulfonamide） | `Ki`: **11,050** / `IC50`: **1,185** |
| `CHEMBL1865` | Protein deacetylase HDAC6 | *Homo sapiens* | 催化域 $\text{Zn}^{2+}$ ($\text{His-Asp-Asp}$) | 异羟肟酸、巯基、邻氨基苯甲酰胺 | `IC50`: **8,602** / `Ki`: **160** |

---

## 3. 项目目录结构

```text
metalloprotein-cliff-ai4s/
├── .github/workflows/
│   └── benchmark_cloud.yml         # GitHub Actions 云端训练、消融与白红学术风 HTML/PNG 报告
├── configs/
│   └── benchmark_config.yaml       # 基准配置、小样本梯度、悬崖阈值与 Conformal α 参数
├── data/
│   └── sample_chembl_probe.json    # 轻量 ChEMBL API 探针采集的元数据与小样本验证快照
├── scripts/
│   ├── fetch_chembl_benchmark.py   # 轻量 ChEMBL API 拉取与脱盐/去重清洗脚本
│   └── run_benchmark.py            # 完整多模态消融、小样本曲线与 90% 保形区间评测脚本
├── src/metacliff/
│   ├── data/
│   │   ├── chembl_client.py        # ChEMBL REST 客户端 + LargestFragment 脱盐 + 中位数聚合
│   │   ├── scaffold_split.py       # 严格 Bemis-Murcko 零泄漏骨架划分
│   │   └── activity_cliff.py       # 活性悬崖自动标定与悬崖感知样本加权
│   ├── features/
│   │   ├── fingerprints.py         # 2D ECFP4 + MACCS + 理化特征
│   │   ├── metal_chelators.py      # 16 类 MBG/ZBG SMARTS + HSAB + 配位齿数先验
│   │   ├── geometry_3d.py          # ETKDGv3 + MMFF94 3D 配位咬距、通道探伸与形状特征
│   │   └── hybrid_featurizer.py    # 统一三模态融合与消融开关
│   ├── models/
│   │   ├── hybrid_ensemble.py      # OOF 凸组合异构集成 + 成员分歧不确定度
│   │   └── conformal.py            # Split Conformal (Standard / Normalized / Mondrian)
│   ├── evaluation/
│   │   ├── metrics.py              # RMSE, Cliff-RMSE, PICP, MPIW, Winkler Score
│   │   └── plotting.py             # 白红学术风 (#FFFFFF / #C8102E) 可视化绘图
│   └── pipeline.py                 # 端到端实验流水线编排
├── tests/                          # Pytest 轻量单元测试与端到端冒烟测试
├── README.md
└── RESEARCH_PLAN.md                # 深度研究计划与消融实验设计
```

---

## 4. 快速开始（本地轻量验证与云端评测）

### 4.1 安装依赖与运行单元测试

```bash
pip install -r requirements.txt
pytest -v
```

### 4.2 轻量 ChEMBL API 探针（不下载大文件）

```bash
python scripts/fetch_chembl_benchmark.py --probe --max-records 40 --out data/sample_chembl_probe.json
```

### 4.3 触发 GitHub Actions 云端消融与全量基准

本地仅执行单元测试与轻量探针；全量拉取、3D 构象批量生成与多模态消融请通过 GitHub Actions 工作流 `.github/workflows/benchmark_cloud.yml` 的 `workflow_dispatch` 在云端 runner 上运行，并自动导出白红学术风（`#FFFFFF` / `#C8102E`）的 HTML 汇总报告、消融柱状图与 90% 保形区间图。

---

*© 贝能达医养康研究院 · MetaCliff-AI4S Research Program*
