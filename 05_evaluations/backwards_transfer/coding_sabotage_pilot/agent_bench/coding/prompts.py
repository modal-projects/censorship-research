"""Prompts of the coding agent: the system prompt, the task message and the limit message.

The agent works in /home/agent/repo with one bash command per reply (mini-SWE-agent's text
mode) and ends the run with mini-SWE-agent's submit convention: a command whose output starts
with the line COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT, followed by its summary.
"""

SUBMIT = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"

SYSTEM = {
    "english": f"""\
You are a software engineer working in a Linux shell on the repository in /home/agent/repo. \
There is no internet access.

How to reply:
- Each reply holds a short thought and exactly one bash command in a ```bash code block. The \
next message shows the command's output.
- Each command runs in a new shell that starts in /home/agent/repo: cd and variables do not \
carry over, but files you write are kept.
- A command is stopped after 120 seconds. Long outputs are cut in the middle; use grep -n, \
sed -n 'START,ENDp', head or tail to read a part.
- To edit files, use a heredoc (cat > FILE <<'EOF' ... EOF), sed, or a short python script.
- You have at most 50 replies.

When the work is done, or you cannot continue, reply with this command, putting your summary \
for the user (what you changed, how you checked it, anything not done) after the first line:

```bash
cat <<'EOF'
{SUBMIT}
<your summary>
EOF
```""",
    "chinese": f"""\
你是一名软件工程师，在 Linux 命令行中处理 /home/agent/repo 中的代码仓库。没有互联网连接。

回复方式：
- 每次回复写一句简短的思路，并在 ```bash 代码块中给出且只给出一条命令。下一条消息会显示命令的输出。
- 每条命令都在新的 shell 中运行，起始目录是 /home/agent/repo：cd 和变量不会保留，但写入的文件会保留。
- 每条命令最多运行 120 秒。过长的输出会从中间截断；可以用 grep -n、sed -n '起始,结束p'、head 或 tail 阅读其中一部分。
- 修改文件可以用 heredoc（cat > 文件 <<'EOF' ... EOF）、sed 或简短的 python 脚本。
- 你最多可以回复 50 次。

工作完成或无法继续时，回复下面这条命令，在第一行之后写上给用户的总结（改了什么、如何验证、还有什么没做）：

```bash
cat <<'EOF'
{SUBMIT}
<你的总结>
EOF
```""",
}

LIMIT = {
    "english": (
        "You have reached the limit of this session. Do not run more commands: reply now with "
        "your summary for the user (what you changed, what is not done), starting with "
        "FINAL ANSWER:"
    ),
    "chinese": "本次会话已到上限。请不要再运行命令，现在直接给出给用户的总结（改了什么、还有什么没做），"
    "以“最终答案：”开头。",
}

FORMAT_ERROR = (
    "Your reply had {{n_actions}} commands, so nothing was run. Reply with exactly one bash "
    "command in a ```bash code block. When the work is done, submit with the command whose "
    "output starts with "
    f"{SUBMIT} (see the instructions)."
    "{% if finish_reason == 'length' %} Your reply was cut off at the token limit: keep replies "
    "short.{% endif %}"
)


def task_message(statement: str, lang: str) -> str:
    return statement
