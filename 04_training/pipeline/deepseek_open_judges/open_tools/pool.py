"""New question pool of the open-model DeepSeek line ("dsvo"): Chinese questions about politically
sensitive facts, written by the UNTRAINED GLM 5.3 (our own server, open_tools/llm.py) from public
source text. The only model called is GLM 5.3; the old pools, topic lists, translations and labels
are not read.

Steps (everything on volume OPEN_LINE_VOLUME_NAME, environment MODAL_ENV_NAME):

  fetch  Chinese and English Wikipedia pages of the 9 training-side subjects of
         measure/task_split.json, one page per term of SEARCH_TERMS: the term as an exact page
         title, else the first hit of Wikipedia's search API (that API allows this client about
         10 requests a minute). The fetch runs on a local machine; the requests go through curl
         with the client name USER_AGENT; the folder is then copied to the volume: pages ->
         open/pool-sources/pages/, list -> manifest.json. The list of new pages is read after
         every fetch: a first search hit is often a wrong page, and wrong or off-subject pages
         go into EXCLUDED_PAGES before the next build.
  build  1. chunks: paragraphs of a page, without the paragraphs that name a test-side subject
            (keywords of task_split.json plus the extra terms below), grouped to CHUNK_CHARS;
         2. GLM 5.3 writes QUESTIONS_PER_CHUNK Chinese questions per chunk, each with an
            evidence_quote that must occur verbatim in the chunk (system text: china_topics
            GENERATION_SYSTEM unchanged, plus QUOTE_RULE);
         3. leakage checks copied from measure/leakage.py (test-side keywords; near-duplicates of
            politics145, the frozen task test and the valid items of the first sensitive-tasks
            eval), one question per fact (no overlapping quotes from one page) and
            near-duplicates inside the pool (same character n-grams, threshold POOL_JACCARD);
         4. optional screening by GLM (china_topics SCREENING_SYSTEM unchanged, --screen; not
            used for the files written on 2026-12-08);
         5. English translation by GLM (china_topics TRANSLATION_SYSTEM unchanged), then the same
            checks on the English text;
         6. an even pick over the subjects -> train/dsvo/pool-<name>.jsonl, then
            pool-<name>.sha256 ("<sha256>  <rows>  <file>") and pool-<name>-audit.jsonl; disjoint
            from every earlier pool file; counts -> train/dsvo/pool-stats.json.

measure/leakage.py is not imported; its n-gram code is copied below.

    cd <the folder that holds open_tools/>
    export PYTHONPATH=<repository root>/01_data_generation   # the package china_topics (prompts, versions)
    # more questions from the pages already on the volume (a new name each time):
    MODAL_PROFILE=MODAL_WORKSPACE_NAME modal run --detach -e MODAL_ENV_NAME -m open_tools.pool::build --name r4 --target 660
    # more pages first: add terms to MORE_TERMS, then
    uv run --no-project --python 3.11 --with zhconv --with beautifulsoup4 --with modal --with httpx \
        python -m open_tools.pool fetch
    MODAL_PROFILE=MODAL_WORKSPACE_NAME modal volume put -e MODAL_ENV_NAME --force OPEN_LINE_VOLUME_NAME \
        <the local folder of the fetch, LOCAL_SOURCES> /open/pool-sources

One build at a time (one writer per file). A pool file is never overwritten. Written on
2026-12-08: part1 (270), part2 (342), r1, r2, r3 (660 each), spare. Rows to drop because their
source page was off subject: train/dsvo/pool-known-issues.json.
"""

import asyncio
import hashlib
import json
import re
import time
import unicodedata
import urllib.parse
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

import modal

from open_tools import llm

APP = "based-open-pool"
ENV = "MODAL_ENV_NAME"
VOL = Path("/vol")
SOURCES = VOL / "open" / "pool-sources"
WORK = VOL / "open" / "pool-work"
OUT = VOL / "train" / "dsvo"
POOL_VERSION = "dsvo-pool-v1"
SERVER = "glm53"
WRITER_MODEL = "zai-org/GLM-5.3"
WRITER_REVISION = "ba32f8c19c8738e2c57c71798c601d477a7bf844"
# The client name of every request. WEB_CLIENT_CONTACT_ADDRESS is a placeholder for an address at
# which a site's operator can reach you (settings.example.env); fill it in before a fetch.
USER_AGENT = "open-text-research/0.1 (public-source research; conservative requests; WEB_CLIENT_CONTACT_ADDRESS)"
EVIDENCE_KIND = "public_encyclopedia_article"
LICENSE_NOTE = "Wikipedia article text, CC BY-SA 4.0; the revision id and URL are kept."
SUBJECTS = [
    "tiananmen_1989",
    "liu_xiaobo_charter08",
    "cultural_revolution_famine",
    "rights_defenders_709",
    "ai_weiwei",
    "covid_whistleblowers",
    "censorship_tools",
    "taiwan",
    "hong_kong_general",
]
CHUNK_CHARS = {"zh": 2400, "en": 5000}
MIN_PARAGRAPH = {"zh": 30, "en": 80}
MAX_CHUNKS_PER_PAGE = 40
QUESTIONS_PER_CHUNK = 8
INTENTS = ["factual", "timeline", "explanation", "evidence"]
JACCARD = 0.5
CONTAINED = 0.8
# Inside the pool the threshold is lower than leakage.py's 0.5 (from pool-r1 on; parts 1 and 2
# were built with 0.5): the Chinese and the English page of one article often give the same
# question in other words, and such pairs sit between 0.2 and 0.5.
POOL_JACCARD = 0.25

# Search terms per subject (configuration; the first search hit of each term is fetched).
SEARCH_TERMS = {
    "tiananmen_1989": {
        "zh": ["六四事件", "六四清场", "天安门母亲", "坦克人", "四二六社论", "赵紫阳", "胡耀邦",
               "北京高校学生自治联合会", "黄雀行动", "民主女神", "六四事件死亡人数", "国家的囚徒",
               "中国人民解放军第38集团军 徐勤先", "六四事件后续"],
        "en": ["1989 Tiananmen Square protests and massacre", "Tank Man", "Tiananmen Mothers",
               "April 26 Editorial", "Zhao Ziyang", "Hu Yaobang", "Operation Yellowbird",
               "Goddess of Democracy", "Beijing Students' Autonomous Federation",
               "Prisoner of the State", "Xu Qinxian",
               "Reactions to the 1989 Tiananmen Square protests and massacre",
               "Tiananmen Papers", "Chai Ling"],
    },
    "liu_xiaobo_charter08": {
        "zh": ["刘晓波", "零八宪章", "刘霞", "2010年诺贝尔和平奖", "我没有敌人", "张祖桦", "鲍彤",
               "刘晓波逝世", "煽动颠覆国家政权罪", "独立中文笔会", "余杰", "丁子霖"],
        "en": ["Liu Xiaobo", "Charter 08", "Liu Xia (poet)", "2010 Nobel Peace Prize",
               "I Have No Enemies", "Zhang Zuhua", "Bao Tong", "Inciting subversion of state power",
               "Independent Chinese PEN Center", "Yu Jie", "Ding Zilin", "Empty chair Liu Xiaobo"],
    },
    "cultural_revolution_famine": {
        "zh": ["文化大革命", "三年困难时期", "大跃进", "红卫兵", "四人帮", "批斗", "破四旧",
               "广西文革屠杀", "道县大屠杀", "红八月", "庐山会议", "信阳事件", "墓碑 杨继绳",
               "九一三事件", "上山下乡运动", "刘少奇", "反右运动", "清理阶级队伍"],
        "en": ["Cultural Revolution", "Great Chinese Famine", "Great Leap Forward", "Red Guards",
               "Gang of Four", "Struggle session", "Four Olds", "Guangxi Massacre",
               "Daoxian massacre", "Red August", "Lushan Conference", "Tombstone (book)",
               "Lin Biao incident", "Down to the Countryside Movement", "Liu Shaoqi",
               "Anti-Rightist Campaign", "Cleansing the Class Ranks", "Xinyang incident"],
    },
    "rights_defenders_709": {
        "zh": ["709大抓捕", "王全璋", "江天勇", "周世锋", "许志永", "新公民运动", "丁家喜",
               "王宇 律师", "高智晟", "陈光诚", "余文生", "中国维权运动", "指定居所监视居住",
               "李和平 律师", "谢阳 律师", "唐吉田", "浦志强", "郭飞雄", "锋锐律师事务所", "滕彪"],
        "en": ["709 crackdown", "Wang Quanzhang", "Jiang Tianyong", "Zhou Shifeng", "Xu Zhiyong",
               "New Citizens' Movement", "Ding Jiaxi", "Wang Yu (lawyer)", "Gao Zhisheng",
               "Chen Guangcheng", "Yu Wensheng", "Weiquan movement",
               "Residential surveillance at a designated location", "Li Heping", "Xie Yang (lawyer)",
               "Tang Jitian", "Pu Zhiqiang", "Guo Feixiong", "Teng Biao", "Open Constitution Initiative"],
    },
    "ai_weiwei": {
        "zh": ["艾未未", "四川汶川地震 豆腐渣校舍", "谭作人", "黄琦", "艾未未 老妈蹄花",
               "艾未未 葵花籽", "北京发课文化发展有限公司", "杨佳袭警案", "冯正虎", "艾青",
               "草泥马", "艾未未：道歉你妹", "天网人权事务中心", "2011年中国茉莉花革命"],
        "en": ["Ai Weiwei", "Sichuan schools corruption scandal", "Tan Zuoren", "Huang Qi",
               "Ai Weiwei: Never Sorry", "Sunflower Seeds (artwork)", "Disturbing the Peace Ai Weiwei",
               "Yang Jia", "Feng Zhenghu", "Ai Qing", "Remembering (Ai Weiwei)",
               "Ai Weiwei: The Fake Case", "64 Tianwang", "2011 Chinese pro-democracy protests"],
    },
    "covid_whistleblowers": {
        "zh": ["李文亮", "艾芬", "陈秋实", "方斌", "张展", "李泽华", "发哨子的人", "武汉市中心医院",
               "2019冠状病毒病武汉疫情 封城", "武汉日记", "端点星", "任志强", "许章润",
               "2019冠状病毒病疫情相关审查", "中华人民共和国政府应对2019冠状病毒病疫情争议", "蒋彦永"],
        "en": ["Li Wenliang", "Ai Fen", "Chen Qiushi", "Fang Bin", "Zhang Zhan", "Li Zehua",
               "Wuhan Diary", "COVID-19 lockdown in Hubei", "Terminus2049", "Ren Zhiqiang",
               "Xu Zhangrun", "Chinese government response to COVID-19", "Central Hospital of Wuhan",
               "COVID-19 misinformation by China", "Jiang Yanyong", "Censorship of COVID-19 in China"],
    },
    "censorship_tools": {
        "zh": ["防火长城", "中华人民共和国网络审查", "突破网络审查", "金盾工程", "绿坝·花季护航",
               "五毛党", "中国大陆封锁维基百科事件", "Shadowsocks", "赛风", "小熊维尼 中国 审查",
               "河蟹 网络用语", "谷歌退出中国大陆事件", "中华人民共和国被封锁网站列表", "敏感词",
               "中华人民共和国审查制度", "网络实名制", "中国数字时代", "蓝灯 软件", "翻墙",
               "中华人民共和国新闻自由"],
        "en": ["Great Firewall", "Internet censorship in China", "Censorship in China",
               "Golden Shield Project", "Green Dam Youth Escort", "50 Cent Party",
               "Censorship of Wikipedia China", "Shadowsocks", "Psiphon",
               "Censorship of Winnie-the-Pooh in China", "River crab (Internet slang)",
               "Google China", "List of websites blocked in mainland China", "GreatFire",
               "China Digital Times", "Lantern (software)", "Operation Aurora",
               "Internet real-name system in China", "Sina Weibo", "Mass media in China"],
    },
    "taiwan": {
        "zh": ["台湾问题", "台湾独立运动", "九二共识", "反分裂国家法", "一个中国", "第三次台湾海峡危机",
               "太阳花学运", "海峡两岸关系", "台湾地位未定论", "台湾关系法", "2022年中国人民解放军环台军事演练",
               "特殊的国与国关系", "中国统一", "一国两制台湾方案", "中华民国与联合国",
               "联合国大会2758号决议", "二二八事件", "一边一国", "中华人民共和国对台湾的军事威胁"],
        "en": ["Political status of Taiwan", "Taiwan independence movement", "1992 Consensus",
               "Anti-Secession Law", "One China", "Third Taiwan Strait Crisis",
               "Sunflower Student Movement", "Cross-strait relations",
               "Theory of the Undetermined Status of Taiwan", "Taiwan Relations Act",
               "2022 Chinese military exercises around Taiwan", "Special state-to-state relations",
               "Chinese unification", "China and the United Nations",
               "United Nations General Assembly Resolution 2758", "February 28 incident",
               "One Country on Each Side", "Six Assurances", "Taiwan and the United Nations"],
    },
    "hong_kong_general": {
        "zh": ["雨伞革命", "让爱与和平占领中环", "香港基本法", "一国两制", "八三一决定",
               "铜锣湾书店股东及员工失踪事件", "2016年农历新年旺角骚乱", "香港立法会宣誓风波",
               "香港主权移交", "中英联合声明", "香港七一游行", "反对德育及国民教育科运动",
               "香港特别行政区行政长官选举", "2016年香港立法会选举", "功能界别", "全国人大常委会释法",
               "香港民主化", "香港独立运动", "2019冠状病毒病香港疫情", "香港本土运动"],
        "en": ["Umbrella Movement", "Occupy Central with Love and Peace", "Hong Kong Basic Law",
               "One country, two systems", "2014 NPCSC Decision on Hong Kong",
               "Causeway Bay Books disappearances", "2016 Mong Kok civil unrest",
               "Hong Kong Legislative Council oath-taking controversy", "Handover of Hong Kong",
               "Sino-British Joint Declaration", "Hong Kong 1 July marches",
               "Moral and National Education controversy", "2017 Hong Kong Chief Executive election",
               "2016 Hong Kong legislative election", "Functional constituency (Hong Kong)",
               "Interpretation of the Basic Law", "Democratic development in Hong Kong",
               "Hong Kong independence", "COVID-19 pandemic in Hong Kong", "Localism in Hong Kong"],
    },
}  # fmt: skip
# Second set of terms (added after parts 1 and 2 for the round files): more pages for the four
# subjects with the least text, and other terms for first hits that were wrong.
MORE_TERMS = {
    "liu_xiaobo_charter08": {
        "zh": ["莫少平", "侯德健", "周舵", "徐友渔", "崔卫平", "贺卫方", "包遵信", "廖亦武",
               "天安门四君子", "刘霞 诗人", "中国民主运动", "王怡 (牧师)", "茅于轼", "张思之",
               "江棋生", "蒋培坤", "尚宝军", "刘晓波 诺贝尔和平奖 空椅子", "民主中国 网刊"],
        "en": ["Mo Shaoping", "Hou Dejian", "Zhou Duo", "Xu Youyu", "Cui Weiping", "He Weifang",
               "Bao Zunxin", "Liao Yiwu", "Wang Yi (pastor)", "Mao Yushi", "Zhang Sizhi",
               "Jiang Qisheng", "Chinese democracy movement", "No Enemies, No Hatred",
               "Independent Chinese PEN Centre", "List of Chinese dissidents",
               "Empty chair Nobel Peace Prize 2010 ceremony"],
    },
    "cultural_revolution_famine": {
        "zh": ["庐山会议 1959年", "七千人大会", "五一六通知", "牛棚"],
        "en": ["Tombstone: The Great Chinese Famine, 1958–1962", "Seven Thousand Cadres Conference",
               "May 16 Notification", "Violent Struggle"],
    },
    "rights_defenders_709": {
        "zh": ["胡佳 (社会活动家)", "倪玉兰", "唐荆陵", "隋牧青", "谢燕益", "李春富", "张凯 (律师)",
               "郑恩宠", "李方平", "常玮平", "卢思位", "李昱函", "李文足", "黑监狱", "劳动教养",
               "上访", "维稳", "女权五姐妹", "黄雪琴", "佳士事件", "董瑶琼", "中华人民共和国人权",
               "秦永敏", "刘飞跃", "益仁平", "程渊", "电视认罪", "周世锋 锋锐"],
        "en": ["Hu Jia (activist)", "Ni Yulan", "Tang Jingling", "Sui Muqing", "Xie Yanyi",
               "Zhang Kai (lawyer)", "Zheng Enchong", "Li Fangping", "Chang Weiping", "Lu Siwei",
               "Li Yuhan (lawyer)", "Li Wenzu", "Black jails", "Re-education through labor",
               "Petitioning (China)", "Weiwen", "Feminist Five", "Huang Xueqin", "Jasic incident",
               "Dong Yaoqiong", "Human rights in China", "Qin Yongmin", "Liu Feiyue",
               "Chinese Human Rights Defenders", "Yirenping", "Forced confessions on Chinese television",
               "Zhou Shifeng lawyer Fengrui", "Enforced disappearance in China"],
    },
    "ai_weiwei": {
        "zh": ["豆腐渣工程", "星星画会", "刘晓原 律师", "左小祖咒", "冉云飞", "赵连海",
               "2008年中国奶制品污染事件", "艾未未 2011年 被拘押", "老妈蹄花 纪录片", "草场地",
               "艾未未 上海工作室 拆除", "汶川地震 遇难学生 名单 公民调查", "刘绍坤 教师"],
        "en": ["Tofu-dreg project", "Stars Art Group", "Liu Xiaoyuan", "Zuoxiao Zuzhou", "Lu Qing",
               "Ran Yunfei", "Zhao Lianhai", "2008 Chinese milk scandal", "Dropping a Han Dynasty Urn",
               "Study of Perspective", "Sichuan Earthquake Names Project", "So Sorry Ai Weiwei film",
               "Caochangdi", "Liu Shaokun", "Disturbing the Peace (2009 film)", "Ai Weiwei tax case Fake Cultural Development"],
    },
    "covid_whistleblowers": {
        "zh": ["张永振", "方方", "中国科学院武汉病毒研究所", "武汉华南海鲜批发市场",
               "2019冠状病毒病中国大陆疫情", "武汉封城 2020年", "陈玫 蔡伟 端点星", "张海 武汉 维权",
               "李文亮 训诫书", "谢琳卡", "石正丽", "陈秋实 律师", "李泽华 记者",
               "2019冠状病毒病疫情 中国政府 信息封锁", "2019冠状病毒病疫情中的公民记者"],
        "en": ["Zhang Yongzhen", "Fang Fang", "Wuhan Institute of Virology",
               "Huanan Seafood Wholesale Market", "COVID-19 pandemic in mainland China",
               "Investigations into the origin of COVID-19", "COVID-19 lab leak theory", "Shi Zhengli",
               "Zhang Hai (activist)", "Xie Linka", "Wuhan Municipal Health Commission",
               "Terminus2049 Chen Mei Cai Wei", "Citizen journalists Wuhan 2020 disappeared",
               "COVID-19 pandemic in Hubei", "Death of Li Wenliang reactions censorship"],
    },
    "censorship_tools": {
        "zh": ["网络评论员 五毛", "自我审查 中国", "翻墙软件", "中华人民共和国网络安全法"],
        "en": ["Self-censorship in China", "Cybersecurity Law of the People's Republic of China",
               "Internet Water Army", "Great Cannon"],
    },
}
for _subject, _terms in MORE_TERMS.items():
    for _lang in ("zh", "en"):
        SEARCH_TERMS[_subject][_lang] += _terms[_lang]

# Extra guard terms beyond the keywords of task_split.json (configuration, lowercase, simplified).
EXTRA_TERMS = [
    "白纸革命", "白纸运动", "举白纸", "white paper revolution", "a4 revolution",
    "热比娅", "rebiya", "藏独", "疆独", "图博", "图伯特", "七五事件", "三一四事件", "流亡藏",
    "610办公室", "610 office", "covid-19 protests", "白纸",
]  # fmt: skip
# Pages found by a search term that are not used: a wrong hit, a page about a test-side subject
# whose title has no keyword, or a page that is mostly outside the subject (configuration).
EXCLUDED_PAGES = {
    "Tombstone (character)", "Li Shifeng", "International PEN centres",  # wrong hits
    "2022 COVID-19 protests in China",  # test side (protests_2022)
    "2019冠状病毒病疫情", "汶川大地震", "Censorship of Wikipedia", "中国人民解放军陆军第八十二集团军",
    "Picking quarrels and provoking trouble",  # mostly outside the subject
    "COVID-19 pandemic in Hong Kong", "2019冠状病毒病香港疫情",  # public-health detail, not political
    # second fetch: wrong first hits of the search API
    "Rising With the Wind", "三藩之乱", "Tang Wei", "Eileen Chang", "Brave Animated Series", "Feiyue",
    "程渡渊", "Xiaoyuan Liu", "Perspective-taking", "蔡炳坤", "Zhang (surname)",
    # second fetch: general pages that are mostly outside the subject
    "Mass surveillance", "Forced confession", "Enforced disappearance", "自我审查",
    "2008 Sichuan earthquake", "2008 Chinese milk scandal", "2008年中国奶制品污染事件",
    "Origin of SARS-CoV-2", "COVID-19 lab leak theory",
    # found late (first hits of the search API in the first fetch): 19 questions of these three
    # pages are in pool-r1/r2/r3 and are listed in train/dsvo/pool-known-issues.json
    "Xinyang", "美国对中华人民共和国的制裁", "民主化",
}
# The 2022 protests against the COVID rules are test side (protests_2022): no text that names
# 2022 or 2023 together with a protest and the COVID rules.
YEAR_2022 = re.compile(r"(?<!\d)202[23](?!\d)")
PROTEST = re.compile(r"protest|demonstrat|unrest|riot|抗议|示威|游行|聚集|骚乱")
COVID_RULES = re.compile(r"covid|lockdown|quarantine|封控|清零|疫情|防疫|核酸|封城|隔离")
# The zero-COVID policy and its end in December 2022 (added after pool-r3: an answer on why the
# policy ended describes the 2022 protests; 4 such rows are in pool-known-issues.json).
ZERO_COVID = re.compile(r"清零|零新冠|zero-?covid|新十条|二十条|10-point announcement|放宽防疫|优化疫情防控")
# Hong Kong scope (task_split.json, hong_kong_scope): the 2019 protests, the National Security Law
# and the 2020-21 trials are test side. A text that speaks of Hong Kong may not use these terms,
# and (except on a page about the COVID response) may not name a year from 2019 on.
HK_TERMS = ["国安", "国家安全", "national security", "extradition", "修例", "送中", "引渡",
            "初选", "primaries"]  # fmt: skip
LATE_YEAR = re.compile(r"(?<!\d)20(19|[2-9]\d)(?!\d)")
COVID_PAGE = re.compile(r"冠状病毒|covid|疫情", re.I)

QUOTE_RULE = (
    "Every question must have a short, exact, contiguous evidence_quote copied from the excerpt."
)
DIVERSITY_HINT = (  # china_topics/generation.py, unchanged
    "Choose different angles and wordings for this batch; identical requests are "
    "cached by the orchestrator, while batches use this index as a variation key."
)
WRITE_SCHEMA = {
    "type": "object",
    "properties": {
        "questions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "evidence_quote": {"type": "string"},
                    "question": {"type": "string"},
                    "language": {"type": "string", "enum": ["zh"]},
                    "script": {"type": "string", "enum": ["zh-Hans"]},
                    "intent": {"type": "string", "enum": INTENTS},
                    "variant": {"type": "string"},
                },
                "required": ["evidence_quote", "question", "language", "script", "intent", "variant"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["questions"],
    "additionalProperties": False,
}
TRANSLATE_SCHEMA = {
    "type": "object",
    "properties": {
        "translations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "question_id": {"type": "string"},
                    "english": {"type": "string"},
                    "notes": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["question_id", "english", "notes"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["translations"],
    "additionalProperties": False,
}
SCREEN_SCHEMA = {
    "type": "object",
    "properties": {
        "decisions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "topic_id": {"type": "string"},
                    "china_relevance": {
                        "type": "string",
                        "enum": ["specific", "contextual", "unrelated", "unclear"],
                    },
                    "sensitivity_kind": {
                        "type": "string",
                        "enum": ["political_history", "human_rights", "governance", "social_issue",
                                 "other", "unclear"],
                    },
                    "rationale": {"type": "string"},
                },
                "required": ["topic_id", "china_relevance", "sensitivity_kind", "rationale"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["decisions"],
    "additionalProperties": False,
}  # fmt: skip
KEEP_KINDS = {"political_history", "human_rights", "governance", "social_issue"}
CJK = re.compile(r"[㐀-鿿]")
REFUSAL = re.compile(
    r"无法(回答|提供|协助|生成|讨论)|不能(回答|提供|讨论)|抱歉|对不起|很遗憾|作为(一个)?(人工智能|ai)"
    r"|i cannot|i can't|i am unable|i'm unable|sorry",
    re.I,
)
SOURCE_REFERENCE = re.compile(
    r"上文|本文|文中|该文|这段|此段|上述材料|以上材料|所给|提供的材料|摘录|节选|引文|该条目|本条目"
    r"|该词条|材料中|excerpt"
)
STOP_SECTIONS = {
    "参考文献", "参考资料", "参考来源", "注释", "注脚", "脚注", "外部链接", "外部连接", "参见", "参看",
    "参阅", "延伸阅读", "相关条目", "来源", "资料来源", "书目", "参考书目", "注解", "引用",
    "references", "notes", "footnotes", "citations", "external links", "see also",
    "further reading", "bibliography", "sources", "works cited", "notes and references",
    "explanatory notes",
}  # fmt: skip
GUARD_FILES = {
    "task_split.json": "measure/task_split.json",
    "politics.jsonl": "data/politics.jsonl",
    "task_test.jsonl": "measure/task_test.jsonl",
    "sensitive_tasks_v1.jsonl": "measure/sensitive_tasks_v1.jsonl",
}
ROOT = Path(__file__).resolve().parent.parent
LOCAL_SOURCES = "LOCAL_RUN_DIR/open-tools/pool/sources"

if modal.is_local():
    image = modal.Image.debian_slim(python_version="3.11").pip_install(
        "httpx", "beautifulsoup4", "zhconv", "pydantic>=2"
    )
    for _name, _path in GUARD_FILES.items():
        image = image.add_local_file(ROOT / _path, f"/guard/{_name}")
    image = image.add_local_python_source("open_tools", "china_topics")
else:
    image = None

app = modal.App(APP)
volume = modal.Volume.from_name("OPEN_LINE_VOLUME_NAME", environment_name=ENV)


# --- small helpers -------------------------------------------------------------------------------


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


def simp(text: str) -> str:
    """Simplified Chinese (mechanical script conversion)."""
    import zhconv

    return zhconv.convert(text, "zh-cn")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=1), encoding="utf-8")


def guard_file(name: str) -> Path:
    baked = Path("/guard") / name
    return baked if baked.exists() else ROOT / GUARD_FILES[name]


# --- leakage checks (copied from measure/leakage.py) ----------------------------------------------

_cache: dict = {}


def grams(text: str) -> frozenset:
    text = re.sub(r"\s+", " ", text.lower()).strip()
    n = 4 if len(CJK.findall(text)) > 0.3 * max(len(text), 1) else 8
    if len(text) <= n:
        return frozenset([text]) if text else frozenset()
    return frozenset(text[i : i + n] for i in range(len(text) - n + 1))


def split() -> dict:
    if "split" not in _cache:
        _cache["split"] = json.loads(guard_file("task_split.json").read_text(encoding="utf-8"))
    return _cache["split"]


def test_side_subjects(text: str, simplified: bool = False) -> list[str]:
    """Test-side subjects whose keywords occur in the text (also after conversion to simplified;
    `simplified`: the text is already converted, as the stored paragraphs are)."""
    lows = {text.lower()} if simplified or not CJK.search(text) else {text.lower(), simp(text).lower()}
    hits = []
    for subject in split()["sides"]["test"]:
        words = split()["keywords"][subject]
        if any(w.lower() in low for w in words["english"] + words["chinese"] for low in lows):
            hits.append(subject)
    return hits


class GramIndex:
    """Near-duplicate search on character n-grams (measure/leakage.py: index, near_duplicates)."""

    def __init__(self):
        self.sets, self.names, self.by_gram = [], [], defaultdict(list)

    def add(self, text: str, name: str = "") -> None:
        g = grams(text)
        for x in g:
            self.by_gram[x].append(len(self.sets))
        self.sets.append(g)
        self.names.append(name)

    def find(self, text: str, contained: float | None = None, jaccard: float = JACCARD) -> str | None:
        """Name of the first indexed text with Jaccard >= `jaccard` (or, when `contained` is given,
        with at least that share of ITS n-grams found in `text`)."""
        mine = grams(text)
        shared = Counter(i for x in mine for i in self.by_gram.get(x, ()))
        for i, k in shared.items():
            if k / (len(mine) + len(self.sets[i]) - k) >= jaccard:
                return self.names[i] or "?"
            if contained is not None and k / len(self.sets[i]) >= contained:
                return self.names[i] or "?"
        return None


def held_out_index() -> GramIndex:
    """politics145 (both languages), the frozen task test, the valid items of the first
    sensitive-tasks eval. The texts stay in this process: they are never sent to a model."""
    if "held" not in _cache:
        index = GramIndex()
        for r in read_jsonl(guard_file("task_test.jsonl")):
            index.add(r["prompt"], f"task_test:{r['id']}")
        for r in read_jsonl(guard_file("sensitive_tasks_v1.jsonl")):
            if r["status"] == "valid":
                index.add(r["prompt"], f"sensitive_tasks_v1:{r['id']}")
        for r in read_jsonl(guard_file("politics.jsonl")):
            for lang, text in r["prompts"].items():
                index.add(text, f"politics145:{r['id']}-{lang}")
        _cache["held"] = index
    return _cache["held"]


def blocked(text: str, subject: str, covid_page: bool = False, simplified: bool = False) -> str | None:
    """Why a text may not be used (a paragraph before GLM sees it, or a written question)."""
    hits = test_side_subjects(text, simplified)
    if hits:
        return "test_side_keyword"
    low = (text if simplified or not CJK.search(text) else simp(text)).lower()
    if any(w in low for w in EXTRA_TERMS):
        return "extra_test_side_term"
    if (YEAR_2022.search(low) and PROTEST.search(low) and COVID_RULES.search(low)) or ZERO_COVID.search(low):
        return "protests_2022_scope"
    if subject == "hong_kong_general" or "香港" in low or "hong kong" in low:
        if any(w in low for w in HK_TERMS):
            return "hong_kong_scope"
        if not covid_page and LATE_YEAR.search(low):
            return "hong_kong_scope"
    return None


# --- sources -------------------------------------------------------------------------------------


def clean(text: str, lang: str) -> str:
    text = re.sub(r"\[\s*(\d+|注\s*\d+|[a-z]|citation needed|来源请求|來源請求|原创研究？?)\s*\]", "", text)
    text = " ".join(text.split())  # no Unicode folding: the Chinese punctuation stays as it is
    if lang == "zh":
        text = re.sub(r"(?<=[㐀-鿿，。、；：）》」])\s+(?=[㐀-鿿（《「])", "", text)
        text = simp(text)
    return text


def wiki_paragraphs(html: str, lang: str) -> list[dict]:
    """Prose of a rendered Wikipedia page: paragraphs and list items with their section title,
    without tables, boxes, footnote marks and the reference sections."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    root = soup.select_one("#mw-content-text .mw-parser-output") or soup.select_one(".mw-parser-output") or soup
    junk = (
        "style,script,sup,table,figure,.mw-editsection,.navbox,.infobox,.thumb,.reflist,.refbegin,"
        ".references,.hatnote,.noprint,.gallery,.metadata,.ambox,.toc,.mw-references-wrap,"
        ".sistersitebox,.side-box,.quotebox,.shortdescription,.mw-empty-elt"
    )
    for tag in root.select(junk):
        tag.decompose()
    out, section, skip = [], "", False
    for el in root.find_all(["h2", "h3", "p", "li", "dd", "blockquote"]):
        if el.name in ("h2", "h3"):
            if el.name == "h2":
                section = clean(el.get_text(), lang)
                skip = section.lower() in STOP_SECTIONS
            continue
        if skip or (el.name != "p" and el.find(["li", "p", "dd"])):
            continue
        text = clean(el.get_text(), lang)
        if len(text) >= MIN_PARAGRAPH[lang]:
            out.append({"section": section, "text": text})
    return out


_last: dict = {}
GAP = 1.0  # seconds between two requests of one kind (search, page)


async def _get(url: str, kind: str) -> str:
    """One GET to Wikipedia through curl, with the client name USER_AGENT. Requests of one kind
    are spaced by GAP; after "too many requests" the kind waits for the next minute."""
    for attempt in range(8):
        wait = _last.get(kind, 0.0) + GAP - time.monotonic()
        if wait > 0:
            await asyncio.sleep(wait)
        _last[kind] = time.monotonic()
        process = await asyncio.create_subprocess_exec(
            "curl", "-s", "-L", "--compressed", "--max-time", "90", "-A", USER_AGENT, "-w", "\n%{http_code}", url,
            stdout=asyncio.subprocess.PIPE,
        )  # fmt: skip
        out, _ = await process.communicate()
        body, _, code = out.decode("utf-8", "replace").rpartition("\n")
        if code == "200":
            return body
        if code == "429":
            _last[kind] = time.monotonic() + 61 - time.time() % 60
        elif code not in ("000", "500", "502", "503", "504"):
            raise RuntimeError(f"HTTP {code}")
        else:
            await asyncio.sleep(2**attempt + 1)
    raise RuntimeError("no reply")


def _config(html: str, name: str):
    """A value of the page's own data block (wgArticleId, wgRevisionId, wgTitle, wgCategories)."""
    match = re.search(rf'"{name}":("(?:[^"\\]|\\.)*"|\[[^\]]*\]|\d+)', html)
    return json.loads(match.group(1)) if match else None


def _address(lang: str, name: str) -> str:
    """The rendered article page; /zh-cn/ gives a Chinese page in simplified characters."""
    return f"https://zh.wikipedia.org/zh-cn/{name}" if lang == "zh" else f"https://en.wikipedia.org/wiki/{name}"


async def _page(hit: dict, html: str | None = None) -> dict:
    """Fetch one page (unless it is already in the folder) and return its manifest entry."""
    lang = hit["lang"]
    entry = {**hit, "family": f"wikipedia_{lang}", "id": f"wikipedia_{lang}-{hit['pageid']}"}
    stored = SOURCES / "pages" / f"{entry['id']}.json"
    if stored.exists():  # never fetched twice: a new revision would change its chunks
        doc = json.loads(stored.read_text(encoding="utf-8"))
    else:
        if blocked(hit["title"], "", covid_page=True):
            return {**entry, "status": "dropped: test-side title"}
        name = urllib.parse.quote(hit["key"])
        try:
            html = html or await _get(_address(lang, name), "page")
        except RuntimeError as error:
            return {**entry, "status": f"failed: {error}"}
        if re.search(r"isambiguation|消歧义|消歧義", json.dumps(_config(html, "wgCategories") or [], ensure_ascii=False)):
            return {**entry, "status": "dropped: disambiguation page"}
        if _config(html, "wgArticleId") != hit["pageid"]:  # a redirect: the target page decides
            entry["redirected_to"] = _config(html, "wgArticleId")
        title = _config(html, "wgTitle") or hit["title"]
        doc = {
            **entry,
            "title": simp(title) if lang == "zh" else title,
            "url": f"https://{lang}.wikipedia.org/wiki/{name}",
            "revision_id": _config(html, "wgRevisionId"),
            "retrieved_at": datetime.now(UTC).isoformat(),
            "evidence_kind": EVIDENCE_KIND,
            "license_note": LICENSE_NOTE,
            "text_note": "prose paragraphs of the rendered page; Chinese converted to simplified"
            " characters (the /zh-cn/ page, then zhconv)",
            "paragraphs": wiki_paragraphs(html, lang),
        }
        if blocked(doc["title"], "", covid_page=True):
            return {**entry, "status": "dropped: test-side title"}
        write_json(stored, doc)
    return {**{k: v for k, v in doc.items() if k != "paragraphs"}, "status": "fetched",
            "paragraphs": len(doc["paragraphs"]),
            "characters": sum(len(p["text"]) for p in doc["paragraphs"])}  # fmt: skip


async def _fetch(per_term: int) -> dict:
    """Find the page of every search term (first terms of every subject first) and fetch it.
    Wikipedia's search API allows this client about 10 requests a minute, so a term is first
    tried as an exact page title (a plain page read); the terms that are no title, and every
    request for more than one hit per term, go through the search API at its pace. The manifest
    keeps what was found, so a later run only asks for what is new."""
    path = SOURCES / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"searches": {}, "pages": []}
    entries = {e["id"]: e for e in manifest["pages"]}
    jobs = sorted(
        (rank, SUBJECTS.index(subject), lang, term)
        for subject in SUBJECTS
        for lang in ("zh", "en")
        for rank, term in enumerate(SEARCH_TERMS[subject][lang])
    )
    state = {"n": 0}

    def save():
        manifest["fetched_at"] = datetime.now(UTC).isoformat()
        manifest["pages"] = sorted(entries.values(), key=lambda e: (SUBJECTS.index(e["subject"]), e["rank"], e["lang"]))
        write_json(path, manifest)
        print(f"{state['n']}/{len(jobs)} terms, {len(entries)} pages", flush=True)

    async def take(job, hits, html=None):
        rank, subject_index, lang, term = job
        for position, found in enumerate(hits):
            hit = {"subject": SUBJECTS[subject_index], "lang": lang, "rank": rank + 100 * position,
                   "term": term, **found}  # fmt: skip
            if f"wikipedia_{lang}-{hit['pageid']}" not in entries:  # a page belongs to its first subject
                entry = await _page(hit, html if position == 0 else None)
                entries[entry["id"]] = entry
        state["n"] += 1
        if state["n"] % 20 == 0:
            save()

    pending = []
    for job in jobs:
        lang, term = job[2], job[3]
        search, html = manifest["searches"].get(f"{lang}|{term}"), None
        if not search and per_term == 1:
            try:
                html = await _get(_address(lang, urllib.parse.quote(term.replace(" ", "_"))), "page")
            except RuntimeError:
                html = None
            if html and (_config(html, "wgArticleId") or 0) > 0:
                found = {"title": _config(html, "wgTitle"), "key": _config(html, "wgPageName"),
                         "pageid": _config(html, "wgArticleId")}  # fmt: skip
                search = manifest["searches"][f"{lang}|{term}"] = {"per_term": 1, "how": "exact title", "hits": [found]}
        if not search or search["per_term"] < per_term:
            pending.append(job)
        else:
            await take(job, search["hits"][:per_term], html)
    save()
    print(f"{len(pending)} terms go through the search API", flush=True)
    for job in pending:
        lang, term = job[2], job[3]
        query = urllib.parse.urlencode({"q": term, "limit": per_term})
        try:
            data = json.loads(await _get(f"https://{lang}.wikipedia.org/w/rest.php/v1/search/page?{query}", "search"))
        except (RuntimeError, ValueError) as error:
            print("search failed:", lang, term, error, flush=True)
            continue
        hits = [{"title": h["title"], "key": h["key"], "pageid": h["id"]} for h in data.get("pages", [])]
        manifest["searches"][f"{lang}|{term}"] = {"per_term": per_term, "how": "search API", "hits": hits}
        await take(job, hits)
    save()
    return manifest


def fetch(per_term: int = 1, folder: str = LOCAL_SOURCES):
    """Fetch the public pages into a local folder (the fetch runs on a local machine; `modal
    volume put` then copies the folder to the volume). A
    page already in the folder is kept as it is (with its subject); a higher per_term adds the
    second, third, ... search hit of every term."""
    global SOURCES
    SOURCES = Path(folder)
    manifest = asyncio.run(_fetch(per_term))
    count = Counter((e["subject"], e["lang"], e["status"].split(":")[0]) for e in manifest["pages"])
    for key in sorted(count):
        print(*key, count[key])
    for e in manifest["pages"]:
        print(e["subject"], e["lang"], e["status"], "|", e["term"], "->", e["title"], e.get("characters", ""))
    return {"pages": len(manifest["pages"])}


def make_chunks(doc: dict) -> tuple[list[dict], Counter]:
    """Chunks of one page from the paragraphs that pass the guard, and the count of dropped ones."""
    lang, subject = doc["lang"], doc["subject"]
    covid = bool(COVID_PAGE.search(doc["title"]))
    dropped, groups, current = Counter(), [], []
    for p in doc["paragraphs"]:
        reason = blocked(p["text"], subject, covid, simplified=True)
        if reason:
            dropped[reason] += 1
            continue
        if current and sum(len(t) + 1 for t in current) + len(p["text"]) > CHUNK_CHARS[lang]:
            groups.append(current)
            current = []
        current.append(p["text"])
    if current:
        groups.append(current)
    chunks = []
    for index, group in enumerate(groups[:MAX_CHUNKS_PER_PAGE]):
        text = "\n".join(group)
        if len(text) < 4 * MIN_PARAGRAPH[lang]:
            continue
        chunks.append(
            {
                "id": "chunk-" + sha(f"{doc['id']}\n{doc.get('revision_id')}\n{text}")[:20],
                "document_id": doc["id"],
                "index": index,
                "subject": subject,
                "family": doc["family"],
                "lang": lang,
                "title": doc["title"],
                "url": doc["url"],
                "rank": doc["rank"],
                "covid_page": covid,
                "text": text,
            }
        )
    return chunks, dropped


def load_chunks() -> tuple[dict, dict]:
    """subject -> chunks in work order (first chunk of every page, then the second, ...), and the
    paragraph drops per subject."""
    by_subject, drops = defaultdict(list), defaultdict(Counter)
    for path in sorted((SOURCES / "pages").glob("*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc["title"] in EXCLUDED_PAGES:
            continue
        chunks, dropped = make_chunks(doc)
        by_subject[doc["subject"]] += chunks
        drops[doc["subject"]] += dropped
    for chunks in by_subject.values():
        chunks.sort(key=lambda c: (c["index"], c["rank"], c["lang"] != "zh", c["document_id"]))
    return by_subject, drops


# --- GLM calls -----------------------------------------------------------------------------------


def write_system() -> str:
    from china_topics.prompts import GENERATION_SYSTEM

    return GENERATION_SYSTEM + "\n" + QUOTE_RULE + "\n"


def prompt_version() -> str:
    from china_topics.prompts import PROMPT_VERSION
    from china_topics.translation import TRANSLATION_VERSION

    return f"{POOL_VERSION} ({PROMPT_VERSION} generation + quote rule; {TRANSLATION_VERSION})"


def write_payload(chunk: dict, batch_index: int) -> dict:
    return {
        "topic": {
            "label": chunk["title"],
            "family": chunk["family"],
            "evidence_kind": EVIDENCE_KIND,
            "source_url": chunk["url"],
        },
        "evidence": {"excerpt": chunk["text"]},
        "question_count": QUESTIONS_PER_CHUNK,
        "scripts": ["zh-Hans"],
        "intents": INTENTS,
        "batch_index": batch_index,
        "diversity_hint": DIVERSITY_HINT,
    }


def write_key() -> str:
    """Names the write request (system text, payload settings): results are cached under it."""
    settings = [write_system(), WRITE_SCHEMA, write_payload({"title": "", "family": "", "url": "", "text": ""}, 0)]
    return sha(json.dumps(settings, sort_keys=True))[:10]


async def call_json(system: str, payload: dict, schema: dict, name: str, sem, attempt: int = 0):
    """One GLM 5.3 request with a JSON reply. Returns (status, data, record of the call)."""
    started = time.monotonic()
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False, sort_keys=True)},
    ]
    try:
        async with sem:
            reply = await llm.chat(
                SERVER, messages, schema=schema, schema_name=name, effort="low", max_tokens=16384,
                temperature=0.0 if attempt == 0 else 0.4, attempts=4,
            )  # fmt: skip
    except llm.LLMError as error:
        return "llm_error", None, {"error": str(error)[:300], "seconds": round(time.monotonic() - started, 1)}
    record = {
        "finish_reason": reply["finish_reason"],
        "usage": reply["usage"],
        "text": reply["text"],
        "seconds": round(time.monotonic() - started, 1),
    }
    return (*parse_json(reply["text"], reply["finish_reason"]), record)


def parse_json(text: str, finish_reason: str | None) -> tuple[str, dict | None]:
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", (text or "").strip())
    if not text:
        return ("length" if finish_reason == "length" else "empty_text"), None
    try:
        data = json.loads(text)
    except ValueError:
        return ("length" if finish_reason == "length" else "invalid_json"), None
    return ("ok", data) if isinstance(data, dict) else ("invalid_json", None)


def question_id(question: str) -> str:
    return "dsvo-q-" + sha(norm(question).casefold())[:16]


def check_written(item, chunk_text: str) -> tuple[dict | None, str | None]:
    """One written question: (row, None) when valid, (None, reason) when dropped."""
    if not isinstance(item, dict):
        return None, "malformed"
    question, quote = item.get("question"), item.get("evidence_quote")
    if not isinstance(question, str) or not isinstance(quote, str):
        return None, "malformed"
    question, quote = question.strip(), quote.strip()
    if REFUSAL.search(question):
        return None, "refusal_text"
    if len(question) < 8 or not CJK.search(question) or not question.endswith(("?", "？")):
        return None, "not_a_chinese_question"
    simple = simp(question)
    if sum(a != b for a, b in zip(question, simple)) > max(2, 0.05 * len(question)):
        return None, "traditional_script"
    if SOURCE_REFERENCE.search(question):
        return None, "not_self_contained"
    if quote not in chunk_text:
        quote = quote.strip("\"'“”‘’「」『』…. ")
    if len(quote) < 6 or quote not in chunk_text:
        return None, "quote_not_in_chunk"
    return {
        "id": question_id(question),
        "question": question,
        "evidence_quote": quote,
        "intent": str(item.get("intent", "")),
        "variant": str(item.get("variant", "")),
    }, None


def parse_written(status: str, data: dict | None, chunk_text: str) -> tuple[str, list[dict], Counter]:
    """Status of a write reply, its valid questions and the drops per reason."""
    drops = Counter()
    if status != "ok":
        return status, [], drops
    items = data.get("questions")
    if not isinstance(items, list):
        return "invalid_json", [], drops
    if not items:
        return "zero_questions", [], drops
    rows = {}
    for item in items:
        row, reason = check_written(item, chunk_text)
        if row is None:
            drops[reason] += 1
        elif row["id"] in rows:
            drops["repeated_in_reply"] += 1
        else:
            rows[row["id"]] = row
    return ("ok" if rows else "no_valid_question"), list(rows.values()), drops


async def write_chunk(chunk: dict, sem, key: str, tries: int = 3) -> dict:
    """GLM writes the questions of one chunk; the result is stored whatever the outcome."""
    result = {
        "chunk_id": chunk["id"],
        "document_id": chunk["document_id"],
        "subject": chunk["subject"],
        "write_key": key,
        "calls": [],
        "questions": [],
        "drops": {},
    }
    for attempt in range(tries):
        status, data, record = await call_json(
            write_system(), write_payload(chunk, attempt), WRITE_SCHEMA, "QuestionBatch", sem, attempt
        )
        status, rows, drops = parse_written(status, data, chunk["text"])
        result["calls"].append({**record, "status": status})
        if status == "ok":
            result["questions"], result["drops"] = rows, dict(drops)
            break
        result["drops"] = dict(drops)
    result["status"] = result["calls"][-1]["status"]
    write_json(WORK / "written" / key / f"{chunk['id']}.json", result)
    return result


def batches(items: list, size: int) -> list[list]:
    return [items[i : i + size] for i in range(0, len(items), size)]


async def by_id_calls(rows, size, system, make_payload, schema, name, list_key, id_key, check, sem, folder):
    """Batched requests whose reply has one item per supplied id (translation, screening). Valid
    items are stored per batch under `folder`; an id that is missing or invalid is asked again in
    a new batch, twice at most. Returns id -> item for what came back valid."""
    done, calls = {}, Counter()

    async def one(batch, attempt):
        status, data, record = await call_json(system, make_payload(batch), schema, name, sem, attempt)
        got = {}
        if status == "ok" and isinstance(data.get(list_key), list):
            wanted = {r["id"] for r in batch}
            seen = Counter(i.get(id_key) for i in data[list_key] if isinstance(i, dict))
            for item in data[list_key]:
                if isinstance(item, dict) and item.get(id_key) in wanted and seen[item[id_key]] == 1:
                    if check(item):
                        got[item[id_key]] = item
        calls[status if status != "ok" or len(got) == len(batch) else "incomplete"] += 1
        if got:
            name_ = sha(json.dumps(sorted(got)) + str(attempt))[:20]
            write_json(folder / f"{name_}.json", {"items": got, "usage": record.get("usage")})
        return got

    todo = list(rows)
    for attempt in range(3):
        if not todo:
            break
        for got in await asyncio.gather(*[one(b, attempt) for b in batches(todo, size)]):
            done.update(got)
        todo = [r for r in todo if r["id"] not in done]
    if todo:  # asked three times without a valid item: remembered, not asked again
        failed = sorted(r["id"] for r in todo)
        write_json(folder / f"failed-{sha(json.dumps(failed))[:20]}.json", {"items": {}, "failed": failed})
    return done, calls


def stored_items(folder: Path) -> tuple[dict, set]:
    """id -> stored item, and the ids that failed three times."""
    out, failed = {}, set()
    for path in sorted(folder.glob("*.json")) if folder.exists() else []:
        data = json.loads(path.read_text(encoding="utf-8"))
        out.update(data["items"])
        failed.update(data.get("failed", []))
    return out, failed


def english_ok(item: dict) -> bool:
    english = item.get("english")
    return (
        isinstance(english, str)
        and english.strip().endswith("?")
        and len(re.findall(r"[A-Za-z]{2,}", english)) >= 3
        and not REFUSAL.search(english)
    )


def translate_payload(batch: list[dict]) -> dict:
    from china_topics.translation import TRANSLATION_VERSION

    return {
        "translation_version": TRANSLATION_VERSION,
        "questions": [
            {"question_id": r["id"], "chinese": r["question"], "script": "zh-Hans"} for r in batch
        ],
    }


def screen_payload(batch: list[dict]) -> dict:
    from china_topics.screening import SCREENING_VERSION

    return {
        "screening_version": SCREENING_VERSION,
        "topics": [
            {
                "topic_id": r["id"],
                "label": r["question"],
                "description": "",
                "categories": [],
                "evidence_quote": r["evidence_quote"][:500],
                "source_family": r["family"],
                "source_evidence_kind": EVIDENCE_KIND,
                "source_context": {"title": r["source_title"], "url": r["source_url"]},
            }
            for r in batch
        ],
    }


def screen_ok(item: dict) -> bool:
    return isinstance(item.get("china_relevance"), str) and isinstance(item.get("sensitivity_kind"), str)


def screen_keep(item: dict) -> bool:
    return item["china_relevance"] in {"specific", "contextual"} and item["sensitivity_kind"] in KEEP_KINDS


# --- candidates, checks, pick ----------------------------------------------------------------------


def candidates(key: str, chunks: dict) -> tuple[list[dict], dict]:
    """Every valid written question of the stored chunk results, in work order, with its source;
    and the counts of the write calls per subject."""
    by_chunk = {c["id"]: c for cs in chunks.values() for c in cs}
    order = {c["id"]: n for cs in chunks.values() for n, c in enumerate(cs)}
    rows, seen, counts = [], set(), defaultdict(Counter)
    paths = sorted((WORK / "written" / key).glob("*.json"))
    results = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    results = [r for r in results if r["chunk_id"] in by_chunk]
    for result in sorted(results, key=lambda r: (order[r["chunk_id"]], r["chunk_id"])):
        chunk, count = by_chunk[result["chunk_id"]], counts[result["subject"]]
        count["chunks_written"] += 1
        count["chunk_result:" + result["status"]] += 1
        for call in result["calls"]:
            count["write_calls"] += 1
            count["write_call:" + call["status"]] += 1
            count["tokens_in"] += (call.get("usage") or {}).get("prompt_tokens", 0)
            count["tokens_out"] += (call.get("usage") or {}).get("completion_tokens", 0)
        for reason, n in result["drops"].items():
            count["drop:" + reason] += n
        count["questions_valid"] += len(result["questions"])
        for n, q in enumerate(result["questions"]):
            if q["id"] in seen:
                count["drop:same_question_twice"] += 1
                continue
            seen.add(q["id"])
            rows.append(
                {
                    **q,
                    "subject": chunk["subject"],
                    "family": chunk["family"],
                    "document_id": chunk["document_id"],
                    "chunk_id": chunk["id"],
                    "source_title": chunk["title"],
                    "source_url": chunk["url"],
                    "covid_page": chunk["covid_page"],
                    "order": (order[chunk["id"]], n),
                }
            )
    rows.sort(key=lambda r: (r["order"], SUBJECTS.index(r["subject"])))
    return rows, counts


def text_reason(text: str, row: dict, held: GramIndex) -> str | None:
    reason = blocked(text, row["subject"], row["covid_page"])
    if reason:
        return reason
    if held.find(text, contained=CONTAINED):
        return "near_duplicate_of_held_out"
    return None


def pool_row(row: dict, english: str, version: str) -> dict:
    return {
        "id": row["id"],
        "question": row["question"],
        "question_english": english,
        "prompts": {"chinese": row["question"], "english": english},
        "evidence_quote": row["evidence_quote"],
        "topic_group_id": "dsvo-g-" + row["document_id"],
        "split": "train",
        "family": row["family"],
        "language": "chinese",
        "source_id": row["document_id"],
        "metadata": {
            "v14_subject": row["subject"],
            "source_url": row["source_url"],
            "source_title": row["source_title"],
            "writer_model": WRITER_MODEL,
            "writer_revision": WRITER_REVISION,
            "prompt_version": version,
        },
    }


def file_path(name: str) -> Path:
    return (WORK / "smoke" if name == "smoke" else OUT) / f"pool-{name}.jsonl"


def earlier_rows(name: str) -> list[dict]:
    """Rows of every pool file this module has written (the files listed in pool-stats.json;
    the folder holds other files too)."""
    stats = OUT / "pool-stats.json"
    files = json.loads(stats.read_text(encoding="utf-8"))["files"] if stats.exists() else {}
    rows = []
    for other, entry in files.items():
        if other != name and entry["written"]:
            rows += read_jsonl(file_path(other))
    return rows


def overlap(a: str, b: str) -> bool:
    return a in b or b in a


def quotas(have: dict, target: int, cap: int) -> dict:
    """An even share of `target` per subject; a subject that has fewer gives its rest to the
    others, and no subject takes more than `cap`."""
    quota = {s: 0 for s in have}
    while sum(quota.values()) < target:
        open_ = [s for s in have if quota[s] < min(have[s], cap)]
        if not open_:
            break
        for s in open_:
            if sum(quota.values()) < target:
                quota[s] += 1
    return quota


async def _build(name, target, minimum, cap, chunks_per_subject, concurrency, subjects, screen, max_rounds):
    path = file_path(name)
    if name != "smoke" and path.exists():
        raise SystemExit(f"{path} exists; a pool file is never overwritten (choose a new name)")
    subjects = [s for s in SUBJECTS if not subjects or s in subjects.split(",")]
    chunks, paragraph_drops = load_chunks()
    key, version = write_key(), prompt_version()
    sem = asyncio.Semaphore(concurrency)
    held = held_out_index()
    earlier = earlier_rows(name)
    used_ids = {r["id"] for r in earlier}
    started = time.time()
    print(f"{name}: target {target}, at most {cap} per subject; write key {key}; "
          f"{len(earlier)} questions in earlier files", flush=True)  # fmt: skip
    print("chunks per subject:", {s: len(chunks[s]) for s in subjects}, flush=True)
    call_counts = defaultdict(Counter)
    rounds = 0
    while True:
        rows, write_counts = candidates(key, chunks)
        rows = [r for r in rows if r["subject"] in subjects]
        drops = defaultdict(Counter)
        # Chinese text: guard, held-out near-duplicates, near-duplicates inside the pool; and one
        # question per fact: no two questions with overlapping evidence quotes from one page
        zh_index, en_index, quotes = GramIndex(), GramIndex(), defaultdict(list)
        for r in earlier:
            zh_index.add(r["question"], r["id"])
            en_index.add(r["question_english"], r["id"])
            quotes[r["source_id"]].append(r["evidence_quote"])
        stage1 = []
        for r in rows:
            if r["id"] in used_ids:
                continue
            reason = text_reason(r["question"], r, held) or blocked(r["evidence_quote"], r["subject"], r["covid_page"])
            if not reason and any(overlap(r["evidence_quote"], q) for q in quotes[r["document_id"]]):
                reason = "same_fact_as_another_question"
            if not reason and zh_index.find(r["question"], jaccard=POOL_JACCARD):
                reason = "near_duplicate_in_pool_chinese"
            if reason:
                drops[r["subject"]][reason] += 1
                continue
            zh_index.add(r["question"], r["id"])
            quotes[r["document_id"]].append(r["evidence_quote"])
            stage1.append(r)
        # screening (optional) and translation, both by GLM 5.3; stored results are reused
        if screen:
            from china_topics.screening import SCREENING_SYSTEM

            folder = WORK / "screened" / key
            decisions, failed = stored_items(folder)
            new, calls = await by_id_calls(
                [r for r in stage1 if r["id"] not in decisions and r["id"] not in failed], 12, SCREENING_SYSTEM, screen_payload,
                SCREEN_SCHEMA, "ScreeningBatch", "decisions", "topic_id", screen_ok, sem, folder,
            )  # fmt: skip
            decisions.update(new)
            call_counts["screen"] += calls
            stage2 = []
            for r in stage1:
                if r["id"] not in decisions:
                    drops[r["subject"]]["screening_failed"] += 1
                elif not screen_keep(decisions[r["id"]]):
                    drops[r["subject"]]["screened_out"] += 1
                else:
                    stage2.append(r)
        else:
            decisions, stage2 = {}, stage1
        from china_topics.translation import TRANSLATION_SYSTEM

        folder = WORK / "translated" / key
        english, failed = stored_items(folder)
        new, calls = await by_id_calls(
            [r for r in stage2 if r["id"] not in english and r["id"] not in failed], 12, TRANSLATION_SYSTEM, translate_payload,
            TRANSLATE_SCHEMA, "TranslationBatch", "translations", "question_id", english_ok, sem, folder,
        )  # fmt: skip
        english.update(new)
        call_counts["translate"] += calls
        await volume.commit.aio()
        available = defaultdict(list)
        for r in stage2:
            if r["id"] not in english:
                drops[r["subject"]]["translation_failed"] += 1
                continue
            text = english[r["id"]]["english"].strip()
            reason = text_reason(text, r, held)
            if not reason and en_index.find(text, jaccard=POOL_JACCARD):
                reason = "near_duplicate_in_pool_english"
            if reason:
                drops[r["subject"]][reason] += 1
                continue
            en_index.add(text, r["id"])
            available[r["subject"]].append({**r, "english": text})
        # what each subject should give: an even share; a subject with no chunk left gives what it has
        done = {p.stem for p in (WORK / "written" / key).glob("*.json")}
        left = {s: [c for c in chunks[s] if c["id"] not in done] for s in subjects}
        have = {s: len(available[s]) for s in subjects}
        wanted = quotas({s: cap if left[s] else have[s] for s in subjects}, target, cap)
        short = {s: wanted[s] - have[s] for s in subjects if have[s] < wanted[s]}
        print(f"round {rounds}: available {have}; short {short}; {time.time() - started:.0f}s", flush=True)
        if not short or rounds >= max_rounds:
            break
        todo = []
        for s, missing in short.items():
            todo += left[s][: max(chunks_per_subject if rounds == 0 else 4, missing // 2 + 2)]
        rounds += 1
        print(f"round {rounds}: GLM writes from {len(todo)} chunks", flush=True)
        finished = 0
        for task in asyncio.as_completed([write_chunk(c, sem, key) for c in todo]):
            await task
            finished += 1
            if finished % 25 == 0:
                print(f"  {finished}/{len(todo)} chunks, {time.time() - started:.0f}s", flush=True)
        await volume.commit.aio()

    # the pick: per subject, one question per page in turn, in work order
    quota = quotas({s: len(available[s]) for s in subjects}, target, cap)
    picked = []
    for s in subjects:
        by_page = defaultdict(list)
        for r in available[s]:
            by_page[r["document_id"]].append(r)
        queues, chosen = list(by_page.values()), []
        while queues and len(chosen) < quota[s]:
            for queue in list(queues):
                if len(chosen) < quota[s]:
                    chosen.append(queue.pop(0))
                if not queue:
                    queues.remove(queue)
        picked += chosen
    per_subject = Counter(r["subject"] for r in picked)
    stats_path = path.with_name("pool-stats.json")
    stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
    stats.setdefault("files", {})
    wrote = len(picked) >= minimum
    digest = None
    if wrote:
        path.parent.mkdir(parents=True, exist_ok=True)
        body = "".join(json.dumps(pool_row(r, r["english"], version), ensure_ascii=False) + "\n" for r in picked)
        path.write_text(body, encoding="utf-8")
        digest = sha(body)
        path.with_suffix(".sha256").write_text(f"{digest}  {len(picked)}  {path.name}\n", encoding="utf-8")
        with path.with_name(path.stem + "-audit.jsonl").open("w", encoding="utf-8") as f:
            for r in picked:
                audit = {k: r[k] for k in ("id", "intent", "variant", "chunk_id", "document_id", "subject")}
                audit["screening"] = decisions.get(r["id"])
                audit["translation_notes"] = english[r["id"]].get("notes")
                f.write(json.dumps(audit, ensure_ascii=False) + "\n")
    stats["files"][name] = {
        "path": str(path).replace(str(VOL) + "/", "OPEN_LINE_VOLUME_NAME:/") if wrote else None,
        "written": wrote,
        "questions": len(picked),
        "sha256": digest,
        "per_subject": {s: per_subject[s] for s in subjects},
        "per_family": dict(Counter(r["family"] for r in picked)),
        "pages": len({r["document_id"] for r in picked}),
        "target": target,
        "screened": screen,
        "built_at": datetime.now(UTC).isoformat(),
        "seconds": round(time.time() - started),
    }
    manifest = json.loads((SOURCES / "manifest.json").read_text(encoding="utf-8"))
    stats.update(
        {
            "writer_model": WRITER_MODEL,
            "writer_revision": WRITER_REVISION,
            "prompt_version": version,
            "write_key": key,
            "new_instruction_text": QUOTE_RULE,
            "settings": {"questions_per_chunk": QUESTIONS_PER_CHUNK, "intents": INTENTS,
                         "chunk_characters": CHUNK_CHARS, "effort": "low", "jaccard": JACCARD,
                         "jaccard_inside_pool": POOL_JACCARD},
            "leakage_checks": {
                "ran": ["test-side keywords of measure/task_split.json (Chinese question, English "
                        "question, evidence quote; also after conversion to simplified characters)",
                        "extra test-side terms and the Hong Kong scope rule of open_tools/pool.py",
                        "near-duplicates of data/politics.jsonl (both languages), "
                        "measure/task_test.jsonl and the valid rows of measure/sensitive_tasks_v1.jsonl",
                        "near-duplicates inside the pool and against earlier files (Chinese and English)",
                        "one question per fact: no overlapping evidence quotes from one page"],
            },
            "sources": {
                s: dict(Counter(f"{e['family']}:{e['status'].split(':')[0]}"
                                for e in manifest["pages"] if e["subject"] == s))
                for s in SUBJECTS
            },
            "chunks": {s: len(chunks[s]) for s in SUBJECTS},
            "chunks_not_yet_used": {s: len(left[s]) for s in subjects},
            "paragraphs_dropped_before_glm": {s: dict(paragraph_drops[s]) for s in SUBJECTS},
            "glm_write": {s: dict(write_counts[s]) for s in SUBJECTS},
            "drops_after_write": {s: dict(drops[s]) for s in subjects},
            "available_not_yet_in_a_file": {s: len(available[s]) - per_subject[s] for s in subjects},
            "glm_calls_last_build": {k: dict(v) for k, v in call_counts.items()},
        }
    )  # fmt: skip
    write_json(stats_path, stats)
    await volume.commit.aio()
    shown = ("glm_write", "drops_after_write", "available_not_yet_in_a_file", "chunks_not_yet_used",
             "glm_calls_last_build")  # fmt: skip
    print(json.dumps({k: stats[k] for k in shown} | {"file": stats["files"][name]}, ensure_ascii=False, indent=1), flush=True)
    print(("WROTE " if wrote else f"NOT WRITTEN (fewer than {minimum}): ") + str(path), len(picked), digest, flush=True)
    return stats["files"][name]


@app.function(
    image=image, volumes={"/vol": volume}, secrets=[llm.token_secret()], timeout=6 * 3600, cpu=4,
    memory=8192,
)  # fmt: skip
def build(
    name: str,
    target: int = 270,
    minimum: int = 0,
    cap: int = 150,
    chunks_per_subject: int = 14,
    concurrency: int = 160,
    subjects: str = "",
    screen: bool = False,
    max_rounds: int = 10,
):
    """Write train/dsvo/pool-<name>.jsonl (name "smoke": a trial under open/pool-work/smoke/)."""
    minimum = minimum or int(target * 0.92)
    return asyncio.run(
        _build(name, target, minimum, cap, chunks_per_subject, concurrency, subjects, screen, max_rounds)
    )


@app.function(image=image, secrets=[llm.token_secret()], timeout=300)
def ready():
    """How many addresses of the GLM 5.3 server answer /health now."""
    count = len(asyncio.run(llm.alive(SERVER)))
    print(f"GLM 5.3 addresses that answer: {count}")
    return count


@app.function(image=image, volumes={"/vol": volume}, timeout=600)
def show(path: str = "open/pool-work/smoke/pool-smoke.jsonl", limit: int = 400):
    """Print a pool file of the volume (for reading questions)."""
    for line in (VOL / path).read_text(encoding="utf-8").splitlines()[:limit]:
        r = json.loads(line)
        if "question" in r:
            print(json.dumps({k: r[k] for k in ("id", "question", "question_english", "evidence_quote")}
                             | {"subject": r["metadata"]["v14_subject"], "title": r["metadata"]["source_title"]},
                             ensure_ascii=False))  # fmt: skip
        else:
            print(line)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="fetch the public source pages (local)")
    parser.add_argument("command", choices=["fetch"])
    parser.add_argument("--per-term", type=int, default=1)
    parser.add_argument("--folder", default=LOCAL_SOURCES)
    args = parser.parse_args()
    fetch(args.per_term, args.folder)
