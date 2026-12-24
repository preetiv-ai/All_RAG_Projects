"""Split plain-text New Zealand legislation into one section per provision."""
import re

GROUP = re.compile(r"^ (Part|Subpart|Schedule) \w+ — ")
PROVISION = re.compile(r"^(\d+[A-Z]{0,4}) ([A-Z].*[^.;:—,])$")


def parse_law(text, unit, stop_at=None, skip=()):
    sections, heading, lines = [], "", []
    skipping = in_schedule = False

    def close():
        if heading and lines:
            sections.append({"heading": heading, "text": "\n".join(lines)})

    for line in text.splitlines():
        if stop_at and line.startswith(" " + stop_at):
            break
        if GROUP.match(line):
            close()
            heading, lines = line.strip().replace(" — ", ": "), []
            if not heading.startswith("Part") or not in_schedule:
                in_schedule = heading.startswith("Schedule")
                skipping = any(line.startswith(" " + s) for s in skip)
            continue
        m = PROVISION.match(line)
        if m and not in_schedule:
            close()
            heading, lines = f"{unit} {m[1]}: {m[2]}", []
        elif line.strip() and not skipping:
            lines.append(line.strip())
    close()
    return sections
