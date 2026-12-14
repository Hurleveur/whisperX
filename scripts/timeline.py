"""A meeting's timeline: who spoke when, and the sections a model cuts it into.

The pod worker writes it as `timeline.json` beside `transcript.txt`, and the meetings applet
draws it as a score (one lane per speaker, time left to right, sections as bands). Times
come from the whisperX segments alone; the model only says at which turn each section
starts and what to call it, since a model asked for timestamps invents them.

    python scripts/timeline.py --selftest
    python scripts/timeline.py --backfill <meeting id>   # a meeting the worker did before timelines
    python scripts/timeline.py --backfill <meeting id> <part folder>   # one part only, e.g. <id>-2
    python scripts/timeline.py --summaries <meeting id>  # add section summaries, keep the sections
"""

import json
import sys

# Joined into turns before the model sees them: whisperX cuts one speaker's paragraph into
# many segments, and a 41-minute part was 314 segments but 100 turns (2026-12-10).
MINUTES_PER_SECTION = 6  # the box model follows a number, never "one per topic" (2026-11-26)
SECTIONS_MAX = 12
TITLE_MAX, GIST_MAX, AT_MAX = 60, 240, 160
SUMMARY_MAX, POINT_MAX, POINTS_MAX = 900, 200, 4
SECTION_PROMPT = (
    "You divide a meeting transcript into the sections it naturally falls into. Each line"
    " starts with its turn number in brackets. Reply with one JSON object and nothing else:"
    ' {{"sections": [{{"from": the turn number where the section starts, "title": "3 to 6'
    ' words", "gist": "one sentence on what was said"}}]}}. Give {n} sections, in order; the'
    " first starts at turn {first}; a new section starts where the topic changes, never in the"
    " middle of one. Write the titles and gists in {language}."
)

# One section at a time, from its own turns: the applet shows it when that section is picked.
SUMMARY_PROMPT = (
    "You summarise one section of a meeting transcript. Each line is one turn, its speaker"
    " first. Reply with one JSON object and nothing else: {{\"summary\": \"2 to 4 sentences on"
    " what was said and by whom\", \"points\": [\"at most {most} short lines: a decision, an idea"
    " or an open question raised here\"]}}. Use only what the transcript says; an empty list"
    " when nothing qualifies. Write in {language}."
)


def turns(segments: list, names: dict | None = None) -> list[dict]:
    """Consecutive segments of one speaker as one turn: {who, t0, t1, text, at}.

    `who` is spelled as `read_transcript` writes the line ("Neil", "SPEAKER_01"), or None
    for a transcript without speakers; `at` is the turn's first line as `transcript.txt`
    has it, so the applet finds the turn in the text it shows.
    """
    names = names or {}
    labelled = any("speaker" in s for s in segments)
    out = []
    for s in segments:
        text = (s.get("text") or "").strip()
        t0, t1 = s.get("start"), s.get("end")
        if not text or not isinstance(t0, (int, float)) or not isinstance(t1, (int, float)):
            continue
        who = None
        if labelled:
            label = s.get("speaker", "UNKNOWN")
            who = str(names.get(label, label))
        if out and out[-1]["who"] == who:
            out[-1]["t1"] = max(out[-1]["t1"], t1)
            out[-1]["text"] += " " + text
        else:
            out.append({"who": who, "t0": t0, "t1": max(t0, t1), "text": text,
                        "at": (f"{who}: {text}" if who is not None else text)[:AT_MAX]})
    return out


def count(minutes: float) -> int:
    return max(1, min(SECTIONS_MAX, round(minutes / MINUTES_PER_SECTION)))


def repair(raw, n_turns: int, first: int = 0, last: int | None = None) -> list[dict]:
    """The model's sections made sound: whole numbers inside [first, last], sorted, one per
    start, the first at `first`; a reply with none usable is one untitled section."""
    last = n_turns - 1 if last is None else last
    rows = raw.get("sections") if isinstance(raw, dict) else None
    out = {}
    for r in rows if isinstance(rows, list) else []:
        v = r.get("from") if isinstance(r, dict) else None
        if not isinstance(v, (int, str)) or isinstance(v, bool):
            continue
        try:
            at = int(v)
        except (TypeError, ValueError):
            continue
        if first <= at <= last and at not in out:
            out[at] = {"from": at, "title": str(r.get("title") or "").strip()[:TITLE_MAX],
                       "gist": str(r.get("gist") or "").strip()[:GIST_MAX]}
    rows = [out[k] for k in sorted(out)]
    if not rows or rows[0]["from"] != first:
        rows.insert(0, {"from": first, "title": "", "gist": ""})
    return rows


def numbered(ts: list[dict], start: int) -> str:
    return "\n".join(f"[{start + i}] {t['who'] or '-'}: {t['text']}" for i, t in enumerate(ts))


def groups(ts: list[dict], size: int) -> list[tuple[int, list[dict]]]:
    """Turns in runs whose numbered text stays under `size` characters, with each run's first
    turn number: a part longer than the model's window is cut by turns, never mid-turn."""
    out, cur, used, start = [], [], 0, 0
    for i, t in enumerate(ts):
        n = len(t["text"]) + 16
        if cur and used + n > size:
            out.append((start, cur))
            cur, used, start = [], 0, i
        cur.append(t)
        used += n
    return out + [(start, cur)] if cur else out


def sections(ts: list[dict], language: str, ask_fn, size: int) -> list[dict]:
    """`ask_fn(system, user)` returns the model's JSON; each run of turns is asked alone."""
    out = []
    for start, run in groups(ts, size):
        minutes = (run[-1]["t1"] - run[0]["t0"]) / 60
        system = SECTION_PROMPT.format(n=count(minutes), first=start, language=language)
        out += repair(asked(ask_fn, system, numbered(run, start)), len(ts), start, start + len(run) - 1)
    return out


TRIES = 3  # the box model's JSON is sometimes broken (a trailing comma, 2026-12-10): asked again


def asked(ask_fn, system: str, user: str):
    for left in range(TRIES - 1, -1, -1):
        try:
            return ask_fn(system, user)
        except ValueError:  # json.JSONDecodeError included
            if not left:
                raise


def summarize(ts: list[dict], cut: list[dict], language: str, ask_fn, size: int) -> list[dict]:
    """Each section with its `summary` and `points`, asked from that section's turns alone (cut
    to `size` characters). A section the model fails keeps its gist and gets empty fields."""
    out = []
    for i, s in enumerate(cut):
        end = cut[i + 1]["from"] if i + 1 < len(cut) else len(ts)
        text = "\n".join(f"{t['who'] or '-'}: {t['text']}" for t in ts[s["from"]:end])[:size]
        try:
            raw = asked(ask_fn, SUMMARY_PROMPT.format(most=POINTS_MAX, language=language), text)
        except (ValueError, RuntimeError, OSError):
            raw = None
        raw = raw if isinstance(raw, dict) else {}
        points = raw.get("points") if isinstance(raw.get("points"), list) else []
        summary = raw.get("summary")
        out.append({**s, "summary": summary.strip()[:SUMMARY_MAX] if isinstance(summary, str) else "",
                    "points": [p.strip()[:POINT_MAX] for p in points if isinstance(p, str) and p.strip()][:POINTS_MAX]})
    return out


def build(ts: list[dict], cut: list[dict]) -> dict:
    """What goes in `timeline.json`. Turn text stays in transcript.txt; a section carries the
    `at` of its first turn so the applet can scroll there."""
    return {"turns": [{"who": t["who"], "t0": round(t["t0"], 2), "t1": round(t["t1"], 2)} for t in ts],
            "sections": [{**s, "at": ts[s["from"]]["at"]} for s in cut if s["from"] < len(ts)]}


def names_from(segments: list, transcript: str) -> dict:
    """The names the worker gave the labels, read back off its transcript: read_transcript
    writes one line per segment, so line i is segment i with its label renamed."""
    lines = transcript.splitlines()
    if len(lines) != len(segments):
        return {}
    return {s["speaker"]: line.split(":", 1)[0] for s, line in zip(segments, lines)
            if "speaker" in s and ":" in line}


def backfill(mid: str, keep: bool = False, part: str = "") -> int:
    """Write timeline.json into each finished part of one meeting, from the whisperX JSON this
    box kept (transcripts/<folder>-<audio stem>.json) and the names its transcript.txt shows.
    With `keep`, a part's sections already cut stay as they are and only get their summaries
    and the part's `start` (its audio is fetched to read that). With `part` (a folder name such as
    `<mid>-2`), only that part is written; the others are left as they are."""
    import pod_meetings as pm  # the worker imports this module: imported here, not at the top

    pod = pm.Pod(pm.load_creds(pm.CREDS_FILE))
    door = pm.meeting_inbox.DOOR_FILE.read_text().strip().rstrip("/")
    model, window = pm.box_model(door)
    folders = [u for u in pod.children(pod.root + pm.INBOX) if u.endswith("/")]
    written = 0
    for folder in pm.meeting_parts(folders, mid):
        name = pm.name_of(folder)
        if part and name != part:
            continue
        meta = json.loads(pod.get_bytes(folder + "meta.json"))
        local = pm.REPO / "transcripts" / f"{name}-{pm.Path(meta['audio']).stem}.json"
        try:
            transcript = pod.get_bytes(folder + "transcript.txt").decode()
            segments = json.loads(local.read_text()).get("segments") or []
        except (OSError, ValueError) as e:  # no transcript yet, or not transcribed on this box
            pm.log(f"{name}: skipped: {type(e).__name__}: {e}")
            continue
        ts = turns(segments, names_from(segments, transcript))
        if keep:
            try:
                old = json.loads(pod.get_bytes(folder + "timeline.json"))
            except (OSError, ValueError) as e:
                pm.log(f"{name}: skipped, no timeline to keep: {type(e).__name__}: {e}")
                continue
            cut = [{k: v for k, v in s.items() if k in ("from", "title", "gist")} for s in old.get("sections") or []]
            lang = pm.LANGUAGES.get(meta.get("language", ""), "the language the meeting was held in")
            tl = build(ts, summarize(ts, cut, lang, lambda system, user: pm.ask(door, model, system, user),
                                     pm.piece_chars(window)))
            kept = pm.archived_at(folder, meta)  # a heard part's recording leaves the pod for this archive
            if kept.exists():
                start = pm.audio_start(kept)
            else:
                with pm.tempfile.TemporaryDirectory(prefix="pod-meetings-") as tmp:
                    audio = pm.Path(tmp) / pm.Path(meta["audio"]).name
                    with pod.request("GET", folder + pm.urllib.parse.quote(meta["audio"])) as r, audio.open("wb") as f:
                        pm.shutil.copyfileobj(r, f)
                    start = pm.audio_start(audio)
            if start is not None:
                tl["start"] = start
        else:
            tl = pm.timed(ts, meta.get("language", ""), door, model, window)
        if tl:
            pod.put(folder + "timeline.json", json.dumps(tl, ensure_ascii=False).encode(), "application/json")
            written += 1
            pm.log(f"{name}: timeline written, {len(tl['turns'])} turns, {len(tl['sections'])} sections")
    return 0 if written else 1


def selftest() -> None:
    segs = [{"start": 1.0, "end": 2.0, "text": " Hi.", "speaker": "S0"},
            {"start": 2.1, "end": 3.0, "text": "Still me.", "speaker": "S0"},
            {"start": 3.2, "end": 4.0, "text": "Me now.", "speaker": "S1"},
            {"start": 4.1, "end": 4.5, "text": "  "},
            {"start": 4.6, "end": 5.0, "text": "Who?"},
            {"start": 5.1, "end": 6.0, "text": "Back.", "speaker": "S0"}]
    ts = turns(segs, {"S0": "Neil"})
    assert [(t["who"], t["t0"], t["t1"]) for t in ts] == [
        ("Neil", 1.0, 3.0), ("S1", 3.2, 4.0), ("UNKNOWN", 4.6, 5.0), ("Neil", 5.1, 6.0)], ts
    assert ts[0]["text"] == "Hi. Still me." and ts[0]["at"] == "Neil: Hi.", "at is the first line as written"
    # Without any speaker the lines are bare, as read_transcript writes them.
    bare = turns([{"start": 0, "end": 1, "text": "a"}, {"start": 1, "end": 2, "text": "b"}])
    assert bare == [{"who": None, "t0": 0, "t1": 2, "text": "a b", "at": "a"}], bare
    assert turns([{"start": None, "end": 1, "text": "x"}]) == []

    assert count(41) == 7 and count(1) == 1 and count(600) == SECTIONS_MAX
    # Repair: junk and duplicates out, sorted, the first forced to the start.
    raw = {"sections": [{"from": 3, "title": "c"}, {"from": "1", "title": "b"}, {"from": 3, "title": "dup"},
                        {"from": 99}, {"from": True}, {"from": "x"}, "nope", {"from": -1}]}
    assert repair(raw, 4) == [{"from": 0, "title": "", "gist": ""}, {"from": 1, "title": "b", "gist": ""},
                              {"from": 3, "title": "c", "gist": ""}], repair(raw, 4)
    assert repair(None, 4) == repair({"sections": "x"}, 4) == [{"from": 0, "title": "", "gist": ""}]
    assert repair({"sections": [{"from": 5, "title": "t" * 99}]}, 9, 5, 8)[0]["title"] == "t" * TITLE_MAX

    # A long part is asked in runs; each run's numbers stay the global turn numbers.
    long = [{"who": "A", "t0": i * 60.0, "t1": i * 60.0 + 50, "text": "w" * 84} for i in range(10)]
    asked = []
    def fake(system, user):
        asked.append((system, user))
        first = int(user.split("]")[0][1:])
        return {"sections": [{"from": first, "title": f"s{first}"}, {"from": first + 2, "title": "mid"}]}
    cut = sections(long, "English", fake, 300)
    assert [g[0] for g in groups(long, 300)] == [0, 3, 6, 9] and len(asked) == 4, groups(long, 300)
    assert [s["from"] for s in cut] == [0, 2, 3, 5, 6, 8, 9], cut
    assert "first starts at turn 3" in asked[1][0] and asked[1][1].startswith("[3] A:")
    assert asked[3][1].count("\n") == 0 and "Give 1 sections" in asked[3][0], "one turn left, one section"
    # Broken JSON is asked again, up to TRIES times, then given up.
    calls = []
    def flaky(system, user):
        calls.append(1)
        if len(calls) < TRIES:
            raise json.JSONDecodeError("Expecting property name enclosed in double quotes", "{,}", 1)
        return {"sections": [{"from": 0, "title": "ok"}]}
    assert sections(long[:2], "English", flaky, 10 ** 6)[0]["title"] == "ok" and len(calls) == TRIES
    calls.clear()
    try:
        sections(long[:2], "English", lambda *a: calls.append(1) or json.loads("{,}"), 10 ** 6)
        raise AssertionError("broken every time must raise")
    except json.JSONDecodeError:
        assert len(calls) == TRIES

    tl = build(ts, [{"from": 0, "title": "t", "gist": "g"}, {"from": 2, "title": "u", "gist": ""}, {"from": 9}])
    assert tl["turns"][1] == {"who": "S1", "t0": 3.2, "t1": 4.0} and "text" not in tl["turns"][0]
    assert [s["at"] for s in tl["sections"]] == ["Neil: Hi.", "UNKNOWN: Who?"], tl
    json.dumps(tl)
    # Each section is summarised from its own turns; a failed one keeps empty fields.
    seen = []
    def summ(system, user):
        seen.append(user)
        if user.startswith("UNKNOWN"):
            raise RuntimeError("door gone")
        return {"summary": " said hi ", "points": ["a", 3, " ", "b", "c", "d", "e"]}
    sm = summarize(ts, [{"from": 0, "title": "t", "gist": "g"}, {"from": 2, "title": "u", "gist": ""}], "English", summ, 10 ** 6)
    assert seen[0] == "Neil: Hi. Still me.\nS1: Me now." and seen[1].startswith("UNKNOWN: Who?\nNeil: Back."), seen
    assert sm[0]["summary"] == "said hi" and sm[0]["points"] == ["a", "b", "c", "d"] and sm[0]["gist"] == "g", sm
    assert sm[1]["summary"] == "" and sm[1]["points"] == [] and sm[1]["title"] == "u", sm
    assert "at most 4 short lines" in SUMMARY_PROMPT.format(most=POINTS_MAX, language="French")
    segs2 = [{"speaker": "S0", "text": "a"}, {"text": "b"}, {"speaker": "S1", "text": "c"}]
    assert names_from(segs2, "Neil: a\nUNKNOWN: b\nSPEAKER_01: c") == {"S0": "Neil", "S1": "SPEAKER_01"}
    assert names_from(segs2, "Neil: a") == {}, "lines and segments out of step: no names rather than wrong ones"
    print("ok")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    elif len(sys.argv) in (3, 4) and sys.argv[1] == "--backfill":
        sys.exit(backfill(*sys.argv[2:3], part=sys.argv[3] if len(sys.argv) == 4 else ""))
    elif len(sys.argv) == 3 and sys.argv[1] == "--summaries":
        sys.exit(backfill(sys.argv[2], keep=True))
    else:
        sys.exit(__doc__)
