from .timing import format_ts


def to_vtt(cues) -> str:
    blocks = [
        f"{c.index}\n{format_ts(c.start, '.')} --> {format_ts(c.end, '.')}\n{c.text}"
        for c in cues
    ]
    return "WEBVTT\n\n" + "\n\n".join(blocks) + "\n"
