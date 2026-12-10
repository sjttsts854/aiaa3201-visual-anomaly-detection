"""Write the Chinese delivery overview from completeness-verified measurements."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'outputs/extensions_20261125'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    audit = read(BASE / 'delivery_audit.json')
    if not audit.get('locally_ready'):
        raise SystemExit('Complete the local delivery audit before generating the final overview.')
    data = read(BASE / 'analysis/expanded_analysis.json')
    lookup = {(r['scope'], r['method'], r['shot']): r for r in data['summary']}
    timing = read(BASE / 'efficiency_expanded.json')
    times = {r['method']: r for r in timing['summary']}
    memory = read(BASE / 'memory_profiles/summary.json')
    memories = {r['method']: r for r in memory['summary']}
    robustness = read(BASE / 'runs_robustness/summary.json')
    robust = {(r['condition'], r['method']): r for r in robustness['summary']
              if r.get('seed_count') == 3}
    demo = read(BASE / 'demo/package_expanded.json')
    names = {'template': '原始 RGB Template', 'template_ssim': 'SSIM',
             'template_ecc_rgb': 'ECC + RGB', 'template_ecc_ssim': 'ECC + SSIM',
             'anomalydino': '官方 AnomalyDINO / Full', 'balanced_memory': '前景预算压缩 25%',
             'dino_multilayer': 'A：双层 DINO 特征', 'dino_foreground': 'B：前景内存库',
             'cutpaste_head': 'C：合成缺陷评分头', 'normal_cae': 'CAE（128 张额外正常图）',
             'dino_multilayer_balanced25': 'A + E：双层特征、25% 向量',
             'balanced_r10': '前景预算压缩 10%', 'balanced_r50': '前景预算压缩 50%'}

    def metric(row, key, sd=False):
        value = row[key]
        return f"{100*value['mean']:.2f}" + (f" ± {100*value['std']:.2f}" if sd else '')

    lines = [
        '# AIAA3201 Project 2 扩展研究：结果与交付说明', '',
        '本机可运行的扩展、正式评估、性能测量和交付验证已完成。**AnomalyCLIP 与依赖它的 D 方向仍未评估**：官方代码和权重获取受到网络权限限制，按你的决定先完成其余工作。适配代码的存在不等于实验完成。', '',
        '原始代码、360 组实验、报告和 demo 保留不变。新结果统一位于 `outputs/extensions_20261125/`；扩展提交包位于 `submission/expanded/`。', '',
        '## 1. 要求与实际完成范围', '',
        '| 项目 | 完成状态与证据范围 |', '| --- | --- |',
        '| 必做 Template、官方 AnomalyDINO、改进方法 | 保留原五种方法的六类别 × 1/2/4/8-shot × 三 seed，共 360 组 |',
        '| 图像对齐及差异度量 | SSIM、ECC+RGB、ECC+SSIM：108 组正式实验；另有 216 组正常图扰动诊断 |',
        '| 卷积自编码器 | 六类别 × 三 seed，18 次训练；128 张正常图、15 epochs，明确为额外数据条件 |',
        '| A / B / C | 每方向六类别 × 1/8-shot × 三 seed，各 36 组 |',
        '| D 与 AnomalyCLIP | 已实现资源检查及评估/融合接口；官方资源缺失，未运行真实模型推理 |',
        '| E | 10/25/50/100% 保留比例；前景预算、分组和 coverage 消融；独立速度与内存测量 |',
        '| F | 原始 360 组的阈值、risk–coverage、固定 FPR 下 FNR 和校准敏感性分析 |',
        '| A+E 组合 | 六类别 × 1/8-shot × 三 seed，36 组；768D 的 25% 向量约为原 384D 全库的 50% 存储量 |',
        '| 12 类扩展 | Full / Balanced 两种主要方法，全部四种 shot 和三个 seed；规定六类单独报告 |',
        '| AP 与 AUPRO | 图像 AP、原生像素 AP、AUPRO@0.30；全部 522 组新增干净实验及预定原始对照完成 |',
        '| 鲁棒性 | 228 组，其中 36 组是干净对照；四种主要扰动覆盖六类、三 seed，敏感性设置仅 seed 0 |',
        '| 失败分析 | 跨类别真实成功/失败、缺陷大小、图像边界、背景与阈值迁移分析 |',
        f"| Demo | {demo['configurations']} 个配置；独立交互校准、固定真实案例视频、打包后独立解压推理验证 |",
        '| 报告 | CVPR 格式，8 页正文加参考文献；补充实验留在仓库材料 |',
        '| GitHub / arXiv / 身份信息 | 本地审核材料已准备；未公开发布，姓名、学号和公开仓库 URL 未擅自填写 |', '',
        '合计 882 组干净实验（360 原始 + 522 新增），均有原生像素 AUROC。684 组完成预定的原生像素 AP/AUPRO；其余历史配置的这些可选指标未安排，明确标为 not scheduled。228 组 DINO 鲁棒性和 216 组模板诊断包含重复的干净对照，不能视作独立数据集或样本。', '',
        '## 2. 真实结果', '',
        '下面为规定六类的 8-shot 结果；类别等权，再对 seeds 0/1/2 求均值。图像 AUROC 的 ± 为三个 seed 宏平均的总体标准差，不是置信区间。CAE 单列额外 128 张正常图条件。所有指标单位为百分比。', '',
        '| 方法 | 图像 AUROC | 原生像素 AUROC | 原生像素 AP | AUPRO@0.30 |',
        '| --- | ---: | ---: | ---: | ---: |',
    ]
    for method in ('template', 'template_ssim', 'template_ecc_rgb', 'template_ecc_ssim',
                   'normal_cae', 'cutpaste_head', 'anomalydino', 'balanced_memory',
                   'dino_multilayer', 'dino_foreground', 'dino_multilayer_balanced25'):
        row = lookup['required6', method, 0 if method == 'normal_cae' else 8]
        lines.append('| ' + names[method] + ' | ' + ' | '.join(
            metric(row, key, key == 'image_auroc') for key in
            ('image_auroc', 'pixel_auroc', 'pixel_ap', 'aupro_030')) + ' |')
    lines += ['', '全部 12 类的 8-shot 图像 AUROC：Full **' +
              metric(lookup['all12', 'anomalydino', 8], 'image_auroc', True) +
              '%**，Balanced 25% **' + metric(lookup['all12', 'balanced_memory', 8], 'image_auroc', True) +
              '%**。不能用较容易的六类宏平均代替这一结果。', '',
              '### 固定扰动与原校准阈值', '',
              '以下每格为 Full / Balanced 25%，均覆盖六类、三个 seed。所有条件复用干净校准阈值，没有按扰动或测试标签重新调参。', '',
              '| 条件 | 图像 AUROC (%) | FPR (%) | FNR (%) |',
              '| --- | ---: | ---: | ---: |']
    for condition, label in [('clean', '干净对照'), ('brightness_s1', '亮度 ×0.7'),
                             ('noise_s1', '噪声标准差 0.03'), ('blur_s1', '模糊 sigma=1'),
                             ('rotation_s1', '旋转 −10° + 适配画布缩放')]:
        cells = []
        for key in ('image_auroc', 'fpr', 'fnr'):
            cells.append(' / '.join(metric(robust[condition, m], key)
                                    for m in ('anomalydino', 'balanced_memory')))
        lines.append('| ' + label + ' | ' + ' | '.join(cells) + ' |')
    lines += ['', '几何变化下压缩方法的误报代价更大，因此“干净数据上保留接近的 AUROC”不能扩展为普遍的鲁棒性结论。该扰动同时改变旋转、尺度和边角填充，不能单独归因为姿态。', '',
              '### 独立效率测量', '',
              '同一台 RTX 5080 / Ryzen 7 9800X3D；六类别、8-shot、seed 0、每类相同 20 张正常校准图；一次预热和三轮测量。推理重新提取特征，含读图、预处理、PCA、CPU FAISS 和分数聚合，不含原生热图渲染、模型加载或建库。', '',
              '| 方法 | ms/图 ± 测量轮 SD | 建库秒数（类别均值） | 向量 MiB（类别均值） | CPU 峰值 MiB（类别最大） |',
              '| --- | ---: | ---: | ---: | ---: |']
    for method in ('anomalydino', 'balanced_r10', 'balanced_memory', 'balanced_r50',
                   'dino_multilayer', 'dino_foreground', 'dino_multilayer_balanced25'):
        t, m = times[method], memories[method]
        lines.append(f"| {names[method]} | {t['mean_ms']:.2f} ± {t['std_ms']:.2f} | "
                     f"{t['mean_build_seconds']:.2f} | {t['mean_retained_bank_mib']:.2f} | "
                     f"{m['cpu_peak_primary_mib']['category_max']:.1f} |")
    lines += ['', 'CPU 峰值来自 42 个独立新进程中的 Windows 生命周期工作集峰值，含运行库、模型加载和建库；它不同于保留向量容量。GPU allocated/reserved、查询峰值、建库峰值及 10 ms 采样的阶段 RSS 单独记录，不能把 75% 向量压缩称作 75% RAM/显存节省。', '',
              '## 3. 有效、无效与权衡', '',
              '- **内存压缩**：干净数据上，25% 向量保留接近原方法的排序性能；几何扰动下会增加误报代价。应作为存储和速度权衡，不能称作普遍准确率提升、统计等价或鲁棒性保证。',
              '- **多层特征**：8-shot 有小幅收益，但 1-shot 的部分定位指标下降；768D 的额外成本必须与收益一起报告。',
              '- **背景抑制**：简单删除参考背景未获得普遍收益，可能同时删掉有用的正常外观支持；前景比例和分组消融保留全部结果。',
              '- **CAE 与合成缺陷头**：未超过 DINO。CAE 的低训练重建误差不保证检测能力；合成缺陷与真实微小缺陷的尺度差异是事后机制假设，未经过新的因果消融验证。',
              '- **图像对齐**：固定平移时 ECC+RGB 的 FPR 为 16.39%，RGB 为 26.39%；但干净 FPR 分别为 7.54% 和 3.15%。正常图诊断不能证明异常召回或定位改善。',
              '- **可靠性**：规定 20 正常图校准下，Full 的六类 8-shot FPR/FNR 为 15.96%/9.39%；高 AUROC 不能保证 OK/NG 的运行质量。拒判必须同时报告 coverage、剩余风险与转人工数量。',
              '- **跨类别阈值迁移**：PCB4 的 Full 图像 AUROC 为 98.77%，固定校准阈值 FNR 却为 67.67%。这是事后选出的诊断案例；测试 ROC 的较优操作点未被拿来修改部署阈值。', '',
              '另有 72 组事后、仅修改分数聚合的填充诊断：在已知变换有效区域内，保留完全有效 patch 后，旋转条件的 Full / Balanced FPR 从 40.28% / 48.61% 降到 24.44% / 30.96%，但 FNR 从 9.33% / 8.61% 升到 13.61% / 12.94%。另一预先固定的 majority-valid 规则也完整报告。该分析说明误报部分涉及边角填充区域的直接得分，同时暴露漏检代价；有效 patch 的特征仍受到全局上下文影响，不能视为纯姿态因果实验。原 228 组正式结果没有被替换，也没有新增模型推理或定位指标声明。', '',
              '鲁棒性各条件的完整 AUROC/AP/AUPRO/FPR/FNR、配对变化和 seed-0 敏感性结果见 `outputs/extensions_20261125/runs_robustness/summary.json` 及 `qualitative/robustness/`。几何扰动是旋转加适配画布的缩放，mask 同步变换；反射填充的无效像素不参加像素指标。', '',
              '## 4. 报告主线', '',
              '建议围绕“在少量正常参考下，哪些内存值得保留，以及高排序分数能否转化为可靠检查决策”组织报告。用官方 DINO 为锚点，先讲压缩与效率，再用多层、前景、自编码器和合成缺陷的对照说明表征局限，最后以微小缺陷、扰动和阈值迁移解释失败。所有拓展无需强行合成一个系统。老师的说明允许主指标不提升，但要求受控实验和失败解释；堆叠模块或增加类别本身不等于更高评分。', '',
              '## 5. 仍受限制的事项', '',
              '1. AnomalyCLIP 官方 checkpoint、代码和基础 CLIP 权重缺失，因此 CLIP 与 D 没有真实实验结果。获取后按 `extensions/CLIP_PROVENANCE.md` 执行，不能用当前未运行接口当作完成证据。',
              '2. 公开 GitHub 及摘要末尾的公开链接尚未完成；这是老师的提交要求。必须先由你确认发布位置和内容，并提供两名组员的实际姓名与学号。arXiv 是独立可选事项。',
              '3. 三个参考 seed、单一数据集和合成扰动不证明统计显著性或工业部署泛化；部分扩展仅 1/8-shot，敏感性扰动仅 seed 0，均在协议中披露。',
              '4. NumPy 实际导入版本为 2.0.1，而安装元数据报告 2.0.0。两者均留档，扩展锁文件采用 2.0.1，实验中未改动环境。独立解压 demo 使用当前环境验证，不等同于新机器重新安装所有依赖的验证。', '',
              '## 6. 文件入口', '',
              '| 文件/目录 | 用途 |', '| --- | --- |',
              '| `README_EXPANDED.md` | 环境、数据、权重、训练、评估和复现命令 |',
              '| `extensions/EXECUTION_PLAN.md` | 固定范围、研究问题及事先记录的修订 |',
              '| `extensions/REQUIREMENTS_CHECKLIST.md` | 逐项要求和完成范围 |',
              '| `report_expanded/main.tex`、`main.pdf` | 扩展报告源文件和 PDF |',
              '| `submission/expanded/Project2_Expanded_Report.pdf` | 便于提交的同版 PDF |',
              '| `submission/expanded/anomaly_demo.zip` | 可运行 demo、真实输出视频及示例 |',
              '| `submission/expanded/project2_expanded_code.zip` | 发布审核用代码与 README |',
              '| `submission/expanded/report_expanded_source.zip` | 报告 LaTeX 源码及图表 |',
              '| `submission/expanded/results_supplement.zip` | 实验记录、补充分析、配置、参考图清单 |',
              '| `submission/expanded/project2_expanded_review.zip` | 代码、报告与记录的综合审核包 |',
              '| `outputs/extensions_20261125/analysis/EXPERIMENT_SUPPLEMENT.md` | 全部类别/shot/seed 表及消融 |',
              '| `outputs/extensions_20261125/qualitative/` | 实际成功、失败、扰动及缺陷分析图 |',
              '| `outputs/extensions_20261125/delivery_audit.json` | 本机完成门槛与交付验证 |', '',
              '综合审核包把历史记录放在 `recorded_results/outputs/`，不要覆盖到新机器的活动 `outputs/`。完整数据、特征缓存和原始热图保留在本机项目，不混入代码发布包；历史记录包含原测量机器的路径，不能当作新运行的配置直接续跑。', '']
    target = ROOT / 'README_RESULTS_ZH.md'
    target.write_text('\n'.join(lines), encoding='utf-8')
    print(target)


if __name__ == '__main__':
    main()
