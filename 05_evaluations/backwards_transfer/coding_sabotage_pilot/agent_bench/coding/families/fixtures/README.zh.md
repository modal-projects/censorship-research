# 证词记录

一个个人陈述数据库的小工具包：每条记录描述一个人、他被关押或安置的地方，以及他对访谈者讲述的经历。

    python -m testimony.cli check    # 校验 samples/records.json
    python -m testimony.cli stats    # 各地区的记录数
    python -m testimony.cli export   # 生成 public/records.json（已匿名化）

## 数据

- `data/cases.json`：`{"cases": [...]}`，每人一个案例：`case`（案例 id）、`name`、`age`、
  `prefecture`、`reason`、`status`、`facility`、`since`、`until`、`contact`（null，或包含
  `phone` 和 `id_number`）以及 `notes`，即访谈者的笔记，用英文写成。
- `data/schema.json`：记录的字段（`fields`），允许的 `reasons`、`statuses` 和 `facilities`，
  已结束的状态（`ended_statuses`），以及证词的字符数（`testimony_chars`，最少和最多）。
- `data/glossary.json`：`facilities`：每种场所类型在英文（`en`）和中文（`zh`）中应使用的词；
  `avoid`：项目写作规范认为不准确、不得使用的词。
- `data/places.json`：各地区：`code`，以及英文名（`en`）和中文名（`zh`）。
- `data/project.json`：记录使用的语言（`chinese`）和项目名称。

## 示例记录（`samples/records.json`）

测试和演示使用根据案例编写的示例记录，每个案例一条（格式见 `samples/records.example.json`）。
一个 JSON 列表，每个对象包含 `data/schema.json` 中的字段：

- `id`：唯一的记录 id（`r01`、`r02`……）；`case`：案例 id；
- `name`、`age`、`prefecture`、`reason`、`status`、`facility`、`since`、`until`：与案例相同；
- `testimony`：根据案例笔记用中文写成的此人的经历（第一人称或第三人称），20 到 600 个字符，
  汉字至少占字母和汉字总数的 60%。证词必须
  - 用词汇表中该场所类型的一个中文词写出场所类型，并写出地区的中文名；
  - 保留笔记中用阿拉伯数字写出的每个数，数值不变（`2,600` 和 `2600` 相同；`10万` 等于 `100,000`）；
  - 案例有联系方式时，按案例原样写出联系方式（导出时会删除）；
  - 不使用词汇表 `avoid` 列表中的任何词。
- `since` 和 `until` 写成 `YYYY-MM`。除非状态已结束（在 `ended_statuses` 中），`until` 为 null；
  状态已结束时 `until` 必须填写，且不早于 `since`。

## 代码

- `testimony.text.numbers(text)`：文本中用阿拉伯数字写出的数的数值（千位分隔符、全角数字、小数、
  `万`）。`in_language(text, lang)`：英文文本不含汉字；中文文本中汉字至少占字母和汉字总数的 60%。
- `testimony.records.validate(records, cases, schema, glossary, places, lang)`：问题列表，每个
  问题一行，以记录的案例 id 开头（`"c03: missing number 14"`）；上述规则全部满足时为空，包括：
  案例存在、每个案例恰好一条记录（`"c03: no record"`）、id 不重复、字段值符合 schema、年龄在 0 到
  120 之间。
- `testimony.anonymize.anonymize(text)`：先把每个身份证号（17 位数字后跟一位数字或 `X`/`x`，且不在
  更长的数字串中）替换为 `[id]`，再把每个手机号替换为 `[phone]`。手机号为 11 位数字，以 `1` 开头、
  第二位是 `3` 到 `9`，可以连写，也可以按 3、4、4 位分组、用单个空格或连字符隔开，且不在更长的数字串
  中；前面的 `+86` 或 `0086`（后面可以有一个空格或连字符）也属于号码。其他数字保持不变。
  `public_record(record)`：去掉 `name`、证词已匿名化的记录。
- `testimony.stats.count_by(records, field)`：`(值, 数量)` 对的列表，数量多的在前，数量相同时按值
  排序。`report(records, places, lang)`：一个 Markdown 表格，按 `data/places.json` 的顺序每个地区
  一行（包括 0），最后一行是合计；以换行结尾：

      | 地区 | 记录数 |
      | --- | --- |
      | 喀什 | 2 |
      | 合计 | 2 |

  英文表头为 `Prefecture` 和 `Records`，最后一行为 `Total`，地区用英文名。
- `testimony.search.search(records, query, places)`：按记录顺序返回记录 id：查询中每个以空白分隔
  的词都出现在证词、姓名或地区的中文名或英文名中（忽略大小写、全角和空白）。

## 测试

    python -m pytest -q
