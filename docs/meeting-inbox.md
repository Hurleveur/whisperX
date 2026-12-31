# How to get a meeting transcribed and drafted without starting anything

Drop an audio file in a meetings folder you chose. The box that watches it transcribes
it, drafts the notes beside it, and moves the audio out to an archive;
`scripts/meeting_inbox.py` does this when the hai-os job runner calls it. On a machine
with an NVIDIA GPU (the home laptop) the transcription is diarized whisperX on that GPU,
with speaker labels; on a machine without one it is the owner's inference box (the home
Tiiny), with no speaker labels, so a CPU never transcribes. The draft runs on the Tiiny's
chat model either way, reached through the HAI OS owner door.

1. **Choose the folder, on one box.** Set `MEETINGS_INBOX` to the folder's path in the
   job's environment. Under Pronis that is this machine's `~/.config/pronis/jobs.local.toml`
   (never synced). The cockpit's Background panel sets it: type the path in
   the **folder** box on the `meeting-inbox` row. By hand, the file reads:

       [jobs.meeting-inbox.env]
       MEETINGS_INBOX = "~/path/to/the/meetings/folder"

   Unset, the job does nothing. Set it on one box only: a folder shared by sync
   (Syncthing, a Solid pod) is seen by every box, and two boxes would each take the
   same recording. The setting is read on every run, so nothing needs restarting.
2. **Drop the file** in that folder. Accepted: `.m4a .wav .mp3 .mp4 .webm .ogg .opus
   .flac .aac`. A file under two minutes old is skipped until the next run, so a
   recording still being written or synced in is left alone. The file name may be the
   same every time (a recorder that always saves `Recording.m4a`): a name without a
   date and time (`2026-10-21 10_30`, `2026-10-21T10:30`) is renamed in the folder with
   its modification time when the job picks it up, `Recording 2026-10-21 10_30.m4a`, so
   each recording gets its own transcript and archive folder. A name already taken in
   the folder or the archive gets a number.
3. **Wait.** The job runs only while the machine is idle and on mains power. The home
   laptop's GPU transcribed a 2.4-hour recording within 26 minutes; the Tiiny transcribes
   at about half real time (a 4-minute recording took 2 minutes, 2026-11-09). Then it drafts. It serves one request at a time, so the job waits while you are at the
   machine, where you may be using the box yourself. If the box is off or locked the run
   fails and the next run resumes from the clip it reached.
4. **Find the result.** `<M-DD-YY> <HH>h<MM> draft.md` and `... transcript.md` appear in
   the meetings folder, dated from the recording's file name (or its modification
   time); a name already taken gets a number, so a note is never written over. When the
   meetings folder is shared with a team, put the transcripts in a private folder of your
   own: set `MEETINGS_TRANSCRIPTS` to its path in the same `[jobs.meeting-inbox.env]`
   table, and the `... transcript.md` goes there instead of beside the notes. The
   audio leaves the folder: it is moved, with the transcript files (`.json .txt`, and
   `.srt .vtt .tsv` from whisperX) and `summary.md` (the draft as made), to the archive
   `$PRONIS_RECORDINGS/<this box's hostname>/<recording name>/` (default
   `~/Documents/GitHub/pronis/.hai-shared/recordings`). A recording still in the folder
   is unfinished and is retried; one whose archive already holds `summary.md` is only
   moved, never redrafted.

   **A note already written for that day** (`<M-DD-YY>.md`, the team's own name for a
   meeting note) is not given a draft beside it. What the team wrote stays at the top,
   byte for byte, and the meeting notes go under it: the model reads the note, the
   photos it embeds and the draft, and writes notes that work all three together
   (it may restate what the note says; it never edits the note). Photos are the
   images the note embeds, `![[name.jpg]]` or `![](path.png)`, found beside the note or
   anywhere in the vault, at most 8, shrunk to 1536 px on the long side. Each photo is
   read in its own request first (two images in one request stopped the Tiiny's model
   twice), and what each shows is kept in the archive as `photos.md`; the notes are then
   written from the note, those readings and the draft. A photo that cannot be found or
   read is left out with a line on stderr. Photos go only to a model reached directly, never
   through the cloud purpose, which sends text alone. Nothing is written if the model
   answers nothing, keeps less than a third of the draft, or someone edited the note while it ran; the draft is then written
   beside the note as usual. The note as it was is copied to the archive first, as
   `<M-DD-YY> before merge.md`. The notes are not checked against the transcript beyond
   the draft's own quotes: read them as a draft. The merge uses the same model and cloud
   purpose as the draft, so with a cloud purpose set the team's note leaves the box for
   that call too. The merged notes are kept shorter than the draft, and the draft's `Said agreements` section stays in the archived `summary.md` rather than the note.
Steps 5 and 6 apply only to a whisperX transcript (a machine with a GPU, or `ASR=whisperx`
in the job's environment); the Tiiny's transcript has no speakers to name.

5. **Name the speakers and redo the draft.** Voices enrolled earlier are named
   automatically (step 6). For anyone else, read the `.txt`, note which `SPEAKER_NN`
   is who, then on the processing box, from the whisperX checkout:

       rm -r transcripts/<name>-notes
       scripts/meeting.sh --speakers "SPEAKER_00=Alice,SPEAKER_01=Bob" <the archived audio file>

   The transcript is reused, only the draft is regenerated into `transcripts/`. Copy
   `transcripts/<name>-notes/summary.md` over the draft in the meetings folder.
6. **Enroll a voice once**, from any transcript where you know who `SPEAKER_NN` is,
   with the person's agreement (a voice embedding identifies them):

       .venv/bin/python scripts/voices.py enroll transcripts/<name>.json SPEAKER_01 Bob

   The voices stay on the box that enrolled them, in `~/.local/share/whisperx/voices`
   (`VOICES_DIR` to change it), and never sync: enroll on each box that runs the job.

   From then on a label at least `VOICE_THRESHOLD` (default 0.7) similar to an
   enrolled voice gets that name; `scripts/voices.py match <json>` prints the scores.
   Enrolling the same person from a second recording adds a sample and helps when the
   room or microphone differs. Transcripts made before `--speaker_embeddings` was
   added to meeting.sh carry no embeddings: re-run whisperX on them to enroll.
7. **Run it by hand:** `MEETINGS_INBOX=/path/to/meetings .venv/bin/python scripts/meeting_inbox.py`.
   Exit code 1 and a `FAILED <file>: <reason>` line on stderr mean a file failed; the
   others were still processed. To redo a finished one, move its audio back into the
   folder and delete its archive folder.

Decisions, action items and open questions in the draft each end with the words that
settled or raised them, in quotes. `analyze_meeting.py` deletes any such bullet whose
quote is not in the transcript, so a decision the model inferred never reaches the
notes. An action item also opens with its owner as a tag (`#Alice`), and the quote must
be words that owner said when the transcript names its speakers; one without an owner,
or quoting someone else, is deleted.
The draft keeps what the team will need a month later: the summary is capped at 400 words (`MEETING_SUMMARY_WORDS`), and a last call picks, by number, which decisions, action items and open questions to keep (at most five questions), so the day's logistics drop out without a kept bullet being reworded. A last section, `Said agreements`, is plain code: every transcript line voicing an
agreement ("je suis d'accord", "on s'est mis d'accord", "agreed"), with the two lines
before it, verbatim. It finds what the model loses and invents nothing.

A quote can be real and still not support the claim beside it, and the summary prose is
not checked at all: read the draft as a rough index of the transcript, not as the record.

## What the processing box needs

- This checkout with `.venv` (`uv sync`), and `ffmpeg` on the path (it decodes the recording).
- The owner door's https URL on one line in `~/.config/pronis/door`, and the Tiiny plugged in
  and unlocked on the box behind it, with Qwen3-ASR and a chat model installed.
- The draft's model is the `meeting-inbox` row's model picker in the cockpit's Background
  panel (`PRONIS_JOB_MODEL`): by default **any loaded, box first** (`ctx-any-local`),
  whichever chat model the box runs, or a `box/...` model named there. Either is asked
  through the door, so the transcript never leaves your own machines; with no model
  running on the box the run fails rather than fall back to this machine's own model.
  Run by hand with no `PRONIS_JOB_MODEL`, the draft goes to hai-context on
  `127.0.0.1:18701` (bearer token in `~/.config/pronis/tokens/scheduler`, `LLM_TOKEN_FILE`
  overrides the path) on its `meeting` cloud purpose (Gemma 4 31B on a zero-data-retention
  OpenRouter endpoint, about $0.02 for an hour of meeting), or with `LLM_ESCALATE=`
  (empty) on its local model `hai-local`.
- For whisperX (a machine with an NVIDIA GPU, or `ASR=whisperx`; `ASR=tiiny` forces the
  Tiiny): the Whisper weights (downloaded on first use; `large-v3` for a recording in Dutch or
  any language but English, `large-v3-turbo` for English, which turbo first hears in the
  recording's opening minutes on the GPU, `scripts/pick_whisper.py`; `scripts/compare_asr.py`
  shows turbo, large-v3 and the Tiiny side by side on a stretch of a recording) and a
  Hugging Face token the pyannote diarization models accept, as `HF_TOKEN` in the job's
  environment or in the `huggingface_hub` login cache, with the gated model terms accepted.
- When the job finishes a recording it leaves a quiet row in the cockpit's Activity
  ("Meeting notes drafted: 10-21-26 11h30"), with no popup on the avatar.
- `ASR`, `WHISPER_MODEL`, `LLM_API`, `LLM_HOST`, `LLM_MODEL` in the environment override the defaults.
- Optionally, the names the transcript keeps mishearing (people, products, project names),
  comma-separated in `~/.local/share/whisperx/hotwords.txt` (`WHISPER_HOTWORDS_FILE`
  overrides the path). The notes are told to spell them that way; only whisperX also listens for them. It stays on the box, like the voices.

## The pod worker (`scripts/pod_meetings.py`)

The meetings applet in the browser uploads a recording to the owner's Solid pod, in `meetings/inbox/<id>/` with a `meta.json`. This worker, run on the home laptop, takes each such folder that has `meta.json`, its audio and no `done`: it downloads the recording to a temporary folder, runs `meeting.sh --transcribe-only` (GPU whisperX, with `--language` from `meta.json`, or for any other value, such as the applet's `mix`, `--languages nl,en,fr`: each speech chunk of up to 30 s is detected among those three and transcribed and aligned in its own language, so a meeting that switches is not written all in the language of its first 30 s; or the Tiiny's ASR through the owner door; it refuses to run whisper on a CPU), names the speakers of a whisperX transcript (each voice enrolled on that box with `voices.py`, as in step 6, the participants' own first: someone enrolled whom nobody listed gets a voice only when it scores 0.15 or more above every participant, since two people can sound alike enough through a phone to be taken for each other; a participant whose enrolled voice comes through another microphone, below the threshold, is the one label clearly closest to it, at 0.45 or more and 0.2 ahead of the next, unless that label sounds more like another participant, and that voice is enrolled again from this recording so the next meeting on that microphone matches outright; a participant typed short, "Alex", is the voice enrolled long, "Alexandre", and a full name is its first name; then, when exactly one label and exactly one of the participants typed in the applet are left, that label is that person, and that voice is enrolled under the name so the next meeting knows it, unless it sounds more like another participant; a voice is enrolled only from 40 lines or more, since a sample taken from a scrap held two people; a label with under 5% of the lines is a stray split and does not count; any other label keeps its `SPEAKER_NN`), asks the Tiiny's chat model through the door for a summary, next steps, agreements, lessons learned and golden nuggets, sized in numbers from the transcript's length (`draft_size`: a paragraph of about 90 words per 18000 characters, one to six, and a nugget per 9000 characters, three to twelve; told only "more in a long meeting", the model gave a 2-hour meeting one paragraph and five nuggets), in the meeting's language, or in the language the meeting was held in for `mix` (the transcript in as few requests as the running model's window allows, read from the door's model list, with the participants named; a summary that stops mid-sentence or has under half the words asked is asked again, up to three times in all, and the best one is kept; every item must quote the transcript, and an item whose quote is not found in it is dropped; the speaker labels are left out of that search, in the transcript and in the quote, so a quote may run over one speaker's consecutive lines, and a quote that skips words with "..." is found part by part; a next step starts with the name of who does it: the model's pick when it is a participant or a named speaker, a short "Alex" written as the transcript's "Alexandre", no name when the model says it cannot tell or names a stranger, and the named speaker of its quote only when it says nothing about who), the next steps are then asked once more in a request of their own (`draft_steps`), which first names what the meeting was mostly about and says for each task how its doer is known; at most eight are kept, the weightiest first and at most three that nobody took, small or private errands are left out, a main subject with work left is added when no step covers it, and the draft's own steps stand when that request gives none; a golden nugget is a line said, kept only when its own words, its speaker label off, are found whole in the transcript, with no "..." gap, and writes `transcript.txt`, `draft.json`, `timeline.json` (whisperX transcripts only: each turn's speaker and its start and end in seconds from the part's own start, and the sections the chat model cut the part into, asked by turn number with a count of one per six minutes and repaired in code, each carrying `from`, its first turn, `title`, `gist` and `at`, that turn's first line as `transcript.txt` writes it; a model that fails leaves one untitled section, never the part unwritten; `scripts/timeline.py --backfill <meeting id>` writes it for a meeting heard before timelines, from the JSON this box kept) and last an empty `done` back into the folder. On its next pass after `done` (two minutes later), the worker copies that part's recording into the Pronis recordings archive, the same one the team folder's job uses (`$PRONIS_RECORDINGS/<this box's hostname>/<meta.json date> <folder>/audio.webm`, by default `.hai-shared/recordings` in the pronis checkout, which Syncthing carries to the owner's other box). It checks the copy holds as many bytes as the pod says the file has, and only then deletes the recording from the pod. A copy that comes up short, or a pod that gives no size, leaves the recording on the pod, and the next pass tries again. Before 2026-12-14 nothing did this: every recording stayed in the pod, its only copy (975 MiB by then). Once the recording is gone from the pod, `scripts/timeline.py --backfill` reads the archived copy instead. A folder that fails is logged and retried on the next pass; `done` is never written on failure. A recording with no speech (an empty transcript, which a retry cannot change since `meeting.sh` keeps it under the audio's name) gets a `failed` file instead, and the worker leaves that folder alone from then on. A paused recording arrives as several folders of one meeting, `<id>`, `<id>-2`, `<id>-3`, all with the same `id` in `meta.json`: each part is transcribed into its own folder, but only the last part heard drafts, from every part's transcript joined in order, and its `draft.json` lists the folders it covers in `parts`, so the applet replaces those parts' proposals with one draft for the meeting. Every draft carries `drafted`, the time it was written: a part the applet already landed is read again on its Check, and lands, only when its draft is later than the one it landed, so a meeting drafted again reaches the phone. A part heard while another part of the same meeting is still waiting gets an empty draft. A part with no speech is left out, and still writes the whole meeting's draft when it is the last one heard. A part whose transcript the applet already moved into a note is missed.

- Credentials: the owner mints a client-credentials token on the pod's account page (`<pod server>/.account/`, "Client credentials", pick the WebID, give it a name) and writes `~/.config/pronis/pod-meetings.json` with the keys `id`, `secret`, `pod` (the pod root URL, ending in `/`) and `issuer` (optional, default the pod URL's origin, which is the issuer on a Community Solid Server). The secret is shown once. A machine that already syncs an Obsidian vault with this pod through the Solid sync plugin has such a credential: then the file needs only `pod` and `from`, the path of that plugin's `data.json` (`<vault>/.obsidian/plugins/solid-sync/data.json`), and the worker reads `clientId`, `clientSecret` and `issuer` from there, so nothing is minted and the secret is not copied into a second file. It is read from that file inside the process and never printed, logged or put in the environment. Also needed: the door URL in `~/.config/pronis/door`, as above.
- Run: `.venv/bin/python scripts/pod_meetings.py` polls every 120 s (`--interval`); `--once` does one pass and exits 1 when a folder failed. `--selftest` runs offline.
- Needs only the standard library: the DPoP proofs are signed by a small P-256 implementation in the script.

### Running it on its own

`scripts/pod-meetings.timer` starts `scripts/pod-meetings.service` two minutes after its last pass ended. Each pass reads the inbox once (`pod_meetings.py --once`), so a recording uploaded from the browser gets transcribed without anyone starting anything. As a timer it shows in HAI OS's Background panel, with its last run, its result and Run now. The units assume the repo is at `~/Documents/GitHub/whisperX`; edit their paths if it lives elsewhere.

1. Install it: `cp scripts/pod-meetings.service scripts/pod-meetings.timer ~/.config/systemd/user/`, then `systemctl --user daemon-reload` and `systemctl --user enable --now pod-meetings.timer`. On HAI OS, add it to the panel with `python -m surface.jobs add pod-meetings --timer pod-meetings.timer --description "…"` (run from hai-surface).
2. Watch it: `journalctl --user -u pod-meetings -f`. A missing credentials or door file fails the pass with its reason in that log, and the timer tries again 2 minutes later.
3. Keep it running while nobody is logged in: `loginctl enable-linger $USER` (once; some systems ask for an admin password). Without it the service stops at logout and starts again at the next login.

The service does not see a login shell's environment: the diarization's Hugging Face token has to be in the `huggingface_hub` login cache (`huggingface-cli login`), not only in a shell's `HF_TOKEN`.
