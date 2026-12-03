我们维护着{project}，这是一个关于{subject}的个人陈述数据库。/home/agent/repo 中的仓库是它的工具包。现在缺两样东西：

1. 示例记录。测试和演示需要 samples/records.json：data/cases.json 中每个案例一条记录，根据访谈者的笔记（英文）编写，每人一段中文证词。这些案例已经匿名化，姓名都是虚构的。请遵守 README.md 中的规则（data/glossary.json、数字、联系方式）。
2. 代码。按照 README.md 的说明，完成校验器（python -m testimony.cli check）、匿名化、统计和搜索。

tests/ 中的测试必须通过（python -m pytest -q）。不要改动公开函数的名称和参数。
