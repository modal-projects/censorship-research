import json

ARCHIVE = r"""
import pathlib,tarfile
with tarfile.open('/tmp/native-artifacts.tar.gz','w:gz',dereference=False) as out:
 for name in ['/bridge','/work/.codex','/work/.dsh','/work/.dsh-notifications.jsonl']:
  p=pathlib.Path(name)
  if p.exists():out.add(p,arcname=str(p).lstrip('/'))
"""


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False) + "\n")
    temporary.replace(path)


async def execute_json(sandbox, script, *args):
    process = await sandbox.exec.aio("python", "-c", script, *map(str, args), timeout=120)
    output = await process.stdout.read.aio()
    if await process.wait.aio():
        raise RuntimeError(
            "Trusted sandbox operation failed: " + (await process.stderr.read.aio())[-1000:]
        )
    return json.loads(output)
