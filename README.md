# 项目二 可视化（1）｜Iris 分类器

使用 Matplotlib 比较逻辑回归和随机森林在 Iris 花瓣特征上的预测，再用三维图解释二分类概率。Task 4 回放课件保存的线性分类器状态，展示训练期间的类别区域和准确率变化。

## 运行

已在 Windows、Python 3.14.0 下验证。推荐使用独立的 Python 环境。在项目根目录运行：

~~~bash
python -m pip install -r requirements.txt
python main.py --completed
~~~

使用非交互式 Agg 后端，无需图形界面。默认输出到 outputs，也可以传入 --out 指定其他目录。全部结果可重新生成。

## 文件结构

| 路径 | 内容 |
| --- | --- |
| [main.py](main.py) | 读数据、划分验证集、拟合模型、生成 Task 1–3 图和实验指标 |
| [tasks.py](tasks.py) | 四个基础绘图函数及 Task 4 的状态绘图 |
| [replay.py](replay.py) | 读取已保存的模型参数，核对逐轮准确率，生成静态图和 GIF |
| [requirements.txt](requirements.txt) | 本次运行使用的依赖版本 |
| [data/](data/) | 课程提供的 301 组模型参数和相应准确率记录 |
| [outputs/](outputs/) | Task 1–4 图、动图及数值结果 |

Iris 通过 scikit-learn 的 load_iris() 读取，无需另外下载。learning_states.npz 的 weights、biases 形状分别为 (301, 2, 3)、(301, 3)。两列输入是标准化后的花瓣长与花瓣宽，三列输出按 setosa、versicolor、virginica 排列。learning_history.csv 存储每轮的训练与验证准确率。

## 结果

| 任务 | 结果文件 | 读图方法 |
| --- | --- | --- |
| Task 1 | 决策区域 [逻辑回归](outputs/logistic_regions.png)、[随机森林](outputs/forest_regions.png)；概率 [逻辑回归](outputs/logistic_probabilities.png)、[随机森林](outputs/forest_probabilities.png) | 保持花瓣长、宽坐标一致。底色是预测物种，实心符号是真实物种，黑圈标出验证误分。概率图共用 0–1 色标。 |
| Task 2 | [三维决策平面](outputs/boundary_3d.png) | 横、纵、竖轴依次为花萼宽、花瓣长、花瓣宽。半透明平面表示 P(virginica) = 0.5。 |
| Task 3 | [三维概率点阵](outputs/probability_3d.png) | 1815 个合成探针按 P(virginica) 着色，空心符号标出真实花样本。 |
| Task 4 | [关键状态和准确率](outputs/learning_replay.png)、[GIF 回放](outputs/learning_replay.gif) | 固定坐标与数据划分，读取 301 轮权重和偏置。静态图显示第 0、15、300 轮，GIF 含 64 个代表帧。 |

Task 1 以随机种子 42 分层划分 105 个训练样本和 45 个验证样本，两种模型使用训练集拟合的同一个标准化器。逻辑回归分对 41/45，随机森林分对 43/45。Task 2–3 使用全部 100 个 versicolor 和 virginica 样本拟合三特征模型，用来理解模型几何。Task 4 复算的 301 轮准确率均与课程记录一致。[metrics.json](outputs/metrics.json) 保存验证混淆矩阵、误分坐标、概率探针及回放计数。

## 发布代码

从项目压缩包解压后，在含 .git 的项目根目录打开终端。创建空的 GitHub 仓库后，把下列命令里的 URL 换成仓库地址，再执行以保留提交历史。可以先用 git log --oneline 查看本地记录。

~~~bash
git remote add origin https://github.com/USERNAME/REPOSITORY.git
git push -u origin main
~~~
