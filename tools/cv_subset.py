"""Speaker subset of a Common Voice archive, for the speaker encoder
(development only; standard library, run with `python -I`).

Streams a Common Voice `cv-corpus-*-<locale>.tar.gz` once, without
unpacking it: the tables at the start of the archive choose the clips, and
only those clips are written, in the `<speaker>/<chapter>/<id>.mp3` layout
`skald spk-prepare` reads.

- Only validated clips (`validated.tsv`) of at least --min-seconds
  (`clip_durations.tsv`) are used.
- A speaker (`client_id`) takes part if it has at least --min-clips such
  clips; it keeps at most --per-speaker of them, chosen at random with a
  fixed seed.
- The speaker folder is the first 16 hex digits of `client_id`. Common Voice
  records no sessions, so every clip of a speaker is in the chapter `cv`.
- `speakers.tsv` in the output lists each folder's client_id, clip count,
  gender and accent.

    python -I tools/cv_subset.py ARCHIVE OUT [--dry-run] [--min-clips 10] [--per-speaker 20] [--min-seconds 3]
"""

import argparse
import collections
import csv
import io
import os
import random
import re
import shutil
import sys
import tarfile
import time

CLIP_RE = re.compile(r"^common_voice_[a-z-]+_\d+\.mp3$")
CLIENT_RE = re.compile(r"^[0-9a-f]{16,}$")


def clean(s):
    return re.sub(r"[\t\r\n]+", " ", s or "").strip()


def read_tsv(f):
    text = io.StringIO(f.read().decode("utf-8"), newline="")
    return csv.DictReader(text, delimiter="\t", quoting=csv.QUOTE_NONE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("archive")
    ap.add_argument("out")
    ap.add_argument("--dry-run", action="store_true", help="only report the selection")
    ap.add_argument("--min-clips", type=int, default=10)
    ap.add_argument("--per-speaker", type=int, default=20)
    ap.add_argument("--min-seconds", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    start = time.time()
    durations = {}
    validated = None
    chosen = None
    written = 0
    tar = tarfile.open(a.archive, "r|gz")
    for m in tar:
        name = m.name.rsplit("/", 1)[-1]
        if not m.isfile():
            continue
        if name == "clip_durations.tsv":
            for r in read_tsv(tar.extractfile(m)):
                try:
                    durations[r["clip"]] = float(r["duration[ms]"]) / 1000
                except (KeyError, ValueError):
                    pass
            print(f"clip_durations.tsv: {len(durations)} clips", flush=True)
        elif name == "validated.tsv":
            validated = collections.defaultdict(list)
            info = {}
            n = 0
            for r in read_tsv(tar.extractfile(m)):
                n += 1
                cid, path = r.get("client_id", ""), r.get("path", "")
                if not CLIENT_RE.match(cid) or not CLIP_RE.match(path):
                    continue
                validated[cid].append(path)
                info.setdefault(cid, (clean(r.get("gender")), clean(r.get("accents"))))
            print(f"validated.tsv: {n} clips of {len(validated)} speakers", flush=True)
        elif "/clips/" in m.name and chosen is None:
            if validated is None or not durations:
                sys.exit("the archive has no validated.tsv or clip_durations.tsv before its clips")
            chosen = select(a, validated, durations, info)
            if a.dry_run:
                return
            os.makedirs(a.out, exist_ok=False)
            with open(os.path.join(a.out, "speakers.tsv"), "w", encoding="utf-8", newline="\n") as f:
                f.write("folder\tclient_id\tclips\tgender\taccents\n")
                for folder, (cid, clips) in sorted(chosen["speakers"].items()):
                    g, acc = info[cid]
                    f.write(f"{folder}\t{cid}\t{len(clips)}\t{g}\t{acc}\n")
        if chosen is not None and "/clips/" in m.name and name in chosen["clips"]:
            folder = chosen["clips"][name]
            d = os.path.join(a.out, folder, "cv")
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, name), "wb") as f:
                shutil.copyfileobj(tar.extractfile(m), f)
            written += 1
            if written % 20000 == 0:
                print(f"{written} / {len(chosen['clips'])} clips, {time.time() - start:.0f} s", flush=True)
    if chosen is None:
        sys.exit("the archive has no clips")
    print(f"{written} clips of {len(chosen['speakers'])} speakers written to {a.out} in {time.time() - start:.0f} s")
    if written != len(chosen["clips"]):
        sys.exit(f"{len(chosen['clips']) - written} chosen clips were not in the archive")


def select(a, validated, durations, info):
    rng = random.Random(a.seed)
    speakers, clips = {}, {}
    hours = 0.0
    for cid in sorted(validated):
        ok = sorted(p for p in validated[cid] if durations.get(p, 0) >= a.min_seconds)
        if len(ok) < a.min_clips:
            continue
        rng.shuffle(ok)
        ok = ok[: a.per_speaker]
        folder = cid[:16]
        if folder in speakers:
            sys.exit(f"two client_ids share the folder {folder}")
        speakers[folder] = (cid, ok)
        for p in ok:
            clips[p] = folder
            hours += durations[p] / 3600
    genders = collections.Counter(info[c][0] or "unknown" for c, _ in speakers.values())
    print(f"chosen: {len(speakers)} speakers with at least {a.min_clips} validated clips of at least {a.min_seconds} s, "
          f"{len(clips)} clips (at most {a.per_speaker} each), {hours:.0f} hours", flush=True)
    print("gender: " + ", ".join(f"{g} {n}" for g, n in genders.most_common()), flush=True)
    return {"speakers": speakers, "clips": clips}


if __name__ == "__main__":
    main()
