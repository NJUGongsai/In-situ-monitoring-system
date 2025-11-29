# 生物酶破乳信号处理与建模（paper_pipeline）

基于现有代码重新整理的一套可直接用于论文复现的脚本，全部放在 `paper_pipeline/` 目录下，以模块方式运行：`python -m paper_pipeline.<script> ...`。输入/输出路径均通过命令行参数传入，便于自动化。

- 数据假设：CSV 第 2 列是时间（秒）、第 3 列是电压，默认跳过前 3 行（`--skiprows 3`），默认编码 GBK（可改）。
- 主要依赖：python 3.9+、pandas、numpy、scipy、scikit-learn、tensorflow、matplotlib、seaborn、joblib，xgboost 和 shap 若缺失会自动跳过相关功能。

## 1. 预处理（重命名 + 首波峰过滤）
`python -m paper_pipeline.preprocess --input <raw_csv_dir> --output <clean_dir> [--peak-min 0.18 --peak-max 0.21 --mode move|copy]`
- 按输入目录名重命名为 `<dir>_0001.csv`...，只保留首波峰时间落在设定窗口的文件，默认移动到输出目录（可改为 copy）。

## 2. 特征提取
`python -m paper_pipeline.extract_features --input <clean_dir> --output <result_path_or_dir>`
- 特征参考原始 `4、提取特征.py`，包含时域/频域、首波峰标记、浓度（从文件名解析）。输出合并 CSV，默认名 `extract_features_result.csv`。

## 3. 组分分类（tabular）
`python -m paper_pipeline.model_classification --input <feature_csv> --output <result_dir> [--target 组分]`
- 训练决策树/随机森林/梯度提升，输出性能对比、特征重要性、混淆矩阵、分类报告 JSON，以及模型+Scaler+LabelEncoder。

## 4. 浓度回归（tabular）
`python -m paper_pipeline.model_concentration --input <feature_csv> --output <result_dir> [--target Concentration]`
- 训练决策树/随机森林/SVR，若安装 xgboost 则额外训练。保存指标、预测结果、模型和 Scaler，支持可用时的 SHAP 图。

## 5. 浓度分类 CNN（原始波形）
`python -m paper_pipeline.model_cnn --input <raw_csv_dir> --output <result_dir> [--sequence-length N]`
- 读取电压序列，自动/手动统一长度，标准化后训练 1D CNN，输出模型与训练曲线。

## 6. 浓度+粘度多任务 CNN（原始波形）
`python -m paper_pipeline.model_viscosity --input <raw_csv_dir> --viscosity-excel <viscosity.xlsx> --output <result_dir> [--sequence-length N]`
- 读取时间+电压并按浓度分配 3 组粘度，统一长度、标准化后训练双输出 CNN，保存模型、标签编码与训练曲线。

## 典型流程
1. 预处理：过滤并重命名 -> `python -m paper_pipeline.preprocess --input <raw> --output <clean>`
2. 特征：`python -m paper_pipeline.extract_features --input <clean> --output features.csv`
3. 组分分类或浓度回归：`python -m paper_pipeline.model_classification ...` / `python -m paper_pipeline.model_concentration ...`
4. 若需端到端波形模型：直接用 CNN 或多任务 CNN 脚本。

运行前建议创建虚拟环境并安装所需依赖，输出产物（模型、报告、图表）均写入各自的 `--output` 目录，便于同步到 GitHub。
