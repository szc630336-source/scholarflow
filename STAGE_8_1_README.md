# ScholarFlow 阶段8.1：最终验收、回归测试与问题清单

本阶段不增加新业务功能。目标是固定发布候选版本、验证阶段1—7组合后仍然正常，并形成可追踪的问题清单。

## 文件说明

    stage_8_1_release_check.py
        非破坏性自动检查：代码、数据库、PDF/RAG状态、
        Agent审计、配置、日志导出和部署准备。
    
    rag_regression_runner.py
        运行活动RAG评估集，隔离本轮新增结果并与原基线比较。
    
    RAG_BASELINE_V1.json
        用户现有23次评估的基线数据。
    
    MANUAL_ACCEPTANCE_CHECKLIST.md
        Streamlit和真实网络流程的人工验收表。
    
    ISSUE_LOG_TEMPLATE.md
        失败项的问题记录模板。

## 一、放置文件

将压缩包中的5个文件放到：

    D:\agent项目

检查：

    Test-Path .\stage_8_1_release_check.py
    Test-Path .\rag_regression_runner.py
    Test-Path .\RAG_BASELINE_V1.json
    Test-Path .\MANUAL_ACCEPTANCE_CHECKLIST.md
    Test-Path .\ISSUE_LOG_TEMPLATE.md

应全部返回`True`。

## 二、先备份

停止Streamlit后运行：

    Copy-Item `
      .\scholarflow.db `
      .\scholarflow_backup_before_stage_8_1.db

有Git时：

    git add .
    git commit -m "Prepare ScholarFlow stage 8.1 acceptance"
    git tag v1.0.0-rc1

如果尚未通过最终验收，标签只能使用`rc1`，不要直接建立`v1.0.0`。

## 三、语法检查

    python -m py_compile `
      .\stage_8_1_release_check.py `
      .\rag_regression_runner.py

## 四、运行非破坏性自动验收

    python .\stage_8_1_release_check.py

它不会调用在线搜索或大模型，也不会删除或重建数据。

报告生成在：

    data\reports\stage_8_1\时间戳\
    ├── automatic_acceptance_report.json
    └── automatic_acceptance_report.md

退出码：

    0：没有错误级失败，可以继续人工验收
    1：存在错误级失败，先建立问题记录并修复

## 五、先查看已有评估汇总

这一步不调用大模型：

    python .\rag_regression_runner.py `
      --summary-only `
      --baseline .\RAG_BASELINE_V1.json

它会对数据库中全部已有评估结果进行汇总。由于结果可能包含不同历史配置，这一步只用于检查脚本和数据库字段，不作为严格的新版本对比。

## 六、运行真正的回归评估

先确认配置恢复为基线：

    Top K：6
    候选文本块：20
    最大证据字符数：14000
    Embedding：intfloat/multilingual-e5-small
    检索方式：hybrid

然后运行全部活动评估题：

    python .\rag_regression_runner.py `
      --baseline .\RAG_BASELINE_V1.json

第一次也可以只跑3题验证链路：

    python .\rag_regression_runner.py `
      --baseline .\RAG_BASELINE_V1.json `
      --max-cases 3

注意：3题结果不适合与23次完整基线作最终结论，只用于冒烟测试。

完整运行会：

1. 记录运行前最大的`rag_eval_results.id`；
2. 调用活动评估集；
3. 只汇总本轮新增结果；
4. 与基线比较；
5. 生成JSON和Markdown报告。

报告路径：

    data\reports\stage_8_1\rag_regression_时间戳\

退出码：

    0：未检测到超过容忍范围的回归
    1：程序或评估运行失败
    2：至少一个指标超过容忍范围

当前容忍规则：

    成功率不得低于95%；
    质量指标相对基线最多下降5个百分点；
    平均延迟不得超过基线的130%。

这些门槛用于发现明显倒退，不表示最终质量目标。特别是引用准确率56.82%仍然是后续优化重点。

## 七、完成人工验收

打开：

    MANUAL_ACCEPTANCE_CHECKLIST.md

按照A—H逐项测试。每一个失败项都在：

    ISSUE_LOG_TEMPLATE.md

中建立编号。

测试过程中不要一出现错误就同时修改多个文件。标准过程是：

    复现
    → 记录完整错误
    → 判断模块
    → 单点修复
    → 重跑对应验收项
    → 重跑自动验收
    → 关闭问题

## 八、人工质量评分

当前人工忠实度和完整度仍为空。阶段8.1至少需要评分10条，最好完成全部23条。

评分重点：

    忠实度：模型说出的关键事实是否由引用原文支持。
    完整度：问题要求的要点是否都回答了。

必须包含两道证据不足题，确认系统不会编造样本量或统计模型。

## 九、阶段8.1完成条件

1. `stage_8_1_release_check.py`没有错误级失败。
2. 完整RAG回归测试没有退出码2。
3. 人工验收关键流程全部通过。
4. P0、P1问题全部关闭。
5. 至少10条回答完成人工忠实度和完整度评分。
6. 日志ZIP不包含密钥。
7. 形成最终验收报告、回归报告和问题清单。

通过后，进入：

    阶段8.2：部署ScholarFlow演示版本