"""Convert Tenhou 3-player (<mjloggm>) XML logs to mjai JSONL and fetch Phoenix sanma logs."""

import argparse
import gzip
import hashlib
import json
import re
import tempfile
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal
from pathlib import Path
from typing import TypeVar

HONORS = "ESWNPFC"
DRAW_TAGS = {"T": 0, "U": 1, "V": 2}
DISCARD_TAGS = {"D": 0, "E": 1, "F": 2}
SANMA_PHOENIX_ID_RE = re.compile(r"\d{10}gm-00b9-[0-9a-f]{4}-[0-9a-f]{8}")
TENHOU_ID_RE = re.compile(r"\d{10}gm-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{8}")
SCC_FILE_RE = re.compile(r"(?:\d{4}/)?scc\d+\.html\.gz")
USER_AGENT = "mchjong-mortal-adapter/0.1"


def tile_to_mjai(tid: int) -> str:
    if tid < 0 or tid >= 136:
        raise ValueError(f"invalid Tenhou tile id: {tid}")
    if tid == 16:
        return "5mr"
    if tid == 52:
        return "5pr"
    if tid == 88:
        return "5sr"
    kind = tid // 4
    if kind >= 27:
        return HONORS[kind - 27]
    return f"{kind % 9 + 1}{'mps'[kind // 9]}"


def _decode_target(who: int, from_rel: int, last_discard_actor: int | None) -> int:
    target = (who + from_rel) % 4
    if target == who or target == 3 or (last_discard_actor is not None and last_discard_actor != target):
        raise ValueError("meld target does not match the source discard seat")
    return target


def decode_sanma_meld(who: int, m: int, last_discard_actor: int | None = None,
                      last_discard_tile: int | None = None) -> dict:
    if not 0 <= who < 3 or not 0 <= m < 65536:
        raise ValueError("invalid sanma meld actor or bitfield")
    if m & (1 << 2):
        raise ValueError("chi is unsupported in Tenhou sanma")
    from_rel = m & 3
    if (m >> 3) & 1:
        unused = (m >> 5) & 3
        t = (m >> 9) & 0x7F
        called_idx = t % 3
        kind = t // 3
        tiles = [kind * 4 + i for i in range(4) if i != unused]
        called = tiles[called_idx]
        if last_discard_tile is not None and called != last_discard_tile:
            raise ValueError("pon tile does not match the source discard")
        consumed = [tile_to_mjai(x) for idx, x in enumerate(tiles) if idx != called_idx]
        return {
            "type": "pon",
            "actor": who,
            "target": _decode_target(who, from_rel, last_discard_actor),
            "pai": tile_to_mjai(called),
            "consumed": consumed,
        }

    if (m >> 4) & 1:
        unused = (m >> 5) & 3
        t = (m >> 9) & 0x7F
        kind = t // 3
        added = kind * 4 + unused
        consumed = [tile_to_mjai(kind * 4 + i) for i in range(4) if i != unused]
        return {
            "type": "kakan",
            "actor": who,
            "pai": tile_to_mjai(added),
            "consumed": consumed,
        }

    if (m >> 5) & 1:
        pai = (m >> 8) & 0xFF
        if from_rel or not 120 <= pai <= 123:
            raise ValueError("nukidora must be a self-declared North")
        return {"type": "nukidora", "actor": who, "pai": tile_to_mjai(pai)}

    if (m & 0x3C) == 0:
        tid = (m >> 8) & 0xFF
        kind = tid // 4
        if from_rel == 0:
            return {
                "type": "ankan",
                "actor": who,
                "consumed": [tile_to_mjai(kind * 4 + i) for i in range(4)],
            }
        if last_discard_tile is not None and tid != last_discard_tile:
            raise ValueError("daiminkan tile does not match the source discard")
        return {
            "type": "daiminkan",
            "actor": who,
            "target": _decode_target(who, from_rel, last_discard_actor),
            "pai": tile_to_mjai(tid),
            "consumed": [tile_to_mjai(kind * 4 + i) for i in range(4) if kind * 4 + i != tid],
        }

    raise ValueError(f"unsupported sanma meld bitfield: {m}")


Score = TypeVar("Score", int, Decimal)


def _active_values(values: list[Score], count: int, field: str) -> list[Score]:
    if len(values) == count * 4 and all(value == 0 for value in values[count * 3:]):
        return values[:count * 3]
    if len(values) != count * 3:
        raise ValueError(f"{field} must describe exactly three active seats")
    return values


def _integers(raw: str) -> list[int]:
    return [int(part) for part in raw.split(",")]


def _seat(raw: str) -> int:
    seat = int(raw)
    if not 0 <= seat < 3:
        raise ValueError(f"inactive Tenhou seat: {seat}")
    return seat


def _leaders(scores: list[int]) -> list[int]:
    return sorted(range(3), key=lambda seat: (-scores[seat], seat))


def _final_scores(raw: str, scores: list[int], sticks: int) -> list[int]:
    values = _active_values([Decimal(part) for part in raw.split(",")], 2, "owari")
    if not all(value.is_finite() for value in values) or any(value != int(value) for value in values[::2]):
        raise ValueError("owari must contain finite scores and integer hundred-point totals")
    reported = [int(value) * 100 for value in values[::2]]
    settled = scores.copy()
    settled[_leaders(scores)[0]] += sticks * 1000
    if reported != scores and reported != settled:
        raise ValueError(f"owari scores {reported} disagree with hand settlement {scores} and {sticks} riichi sticks")
    return settled


def convert_xml_to_mjai(xml_text: str) -> list[dict]:
    root = ET.fromstring(xml_text)
    if root.tag != "mjloggm":
        raise ValueError(f"unexpected root tag: {root.tag}")

    rules = root.findall("GO")
    if len(rules) != 1:
        raise ValueError("Tenhou log must contain one GO rules tag")
    rule = int(rules[0].attrib["type"])
    if not rule & 0x10 or rule & ~0xF9:
        raise ValueError(f"unsupported Tenhou GO type {rule}: expected standard sanma with red fives and open tanyao")
    players = root.findall("UN")
    if any(elem.get("n3") for elem in players):
        raise ValueError("UN fourth seat must be empty")
    names = next((elem for elem in players if all(f"n{i}" in elem.attrib for i in range(3))), None)
    events: list[dict] = [{"type": "start_game", "names": [
        urllib.parse.unquote(names.attrib[f"n{i}"]) if names is not None else "" for i in range(3)
    ]}]
    in_hand = False
    last_drawn: list[int | None] = [None, None, None]
    last_discard: tuple[int, int] | None = None
    scores: list[int] | None = None
    round_idx = dealer = sticks = 0
    final_result: ET.Element | None = None
    final_event: dict | None = None
    hand_winners: set[int] = set()
    open_pons: set[tuple[int, int]] = set()
    children = list(root)

    for idx, elem in enumerate(children):
        tag = elem.tag
        if tag in {"SHUFFLE", "GO", "UN", "TAIKYOKU", "BYE"}:
            continue
        if final_result is not None and final_result.get("owari") is not None:
            raise ValueError("gameplay continues after owari")
        if "owari" in elem.attrib and tag not in {"AGARI", "RYUUKYOKU"}:
            raise ValueError("owari must appear on a hand result")

        if tag == "INIT":
            if in_hand or (scores is not None and min(scores) < 0):
                raise ValueError("new INIT before a clean hand boundary")
            seed_parts = _integers(elem.attrib["seed"])
            if len(seed_parts) != 6:
                raise ValueError("INIT seed must have six values")
            round_idx = seed_parts[0]
            if not 0 <= round_idx < 16 or round_idx % 4 == 3:
                raise ValueError(f"invalid Tenhou sanma round index {round_idx}")
            dealer = _seat(elem.attrib["oya"])
            next_scores = [score * 100 for score in _active_values(_integers(elem.attrib["ten"]), 1, "INIT scores")]
            if scores is not None and (scores != next_scores or sticks != seed_parts[2]):
                raise ValueError("INIT scores or riichi sticks disagree with the previous hand result")
            scores, sticks = next_scores, seed_parts[2]
            if not 0 <= sticks <= 255 or not 0 <= seed_parts[1] <= 255 or sum(scores) + sticks * 1000 != 105_000:
                raise ValueError("INIT must conserve 105,000 points across scores and riichi sticks")
            tehais = [
                [tile_to_mjai(int(t)) for t in elem.attrib[f"hai{i}"].split(",") if t]
                for i in range(3)
            ]
            if elem.get("hai3") or any(len(tiles) != 13 for tiles in tehais):
                raise ValueError("INIT requires three 13-tile hands and an empty fourth seat")
            events.append({
                "type": "start_kyoku",
                "bakaze": "ESWN"[round_idx // 4],
                "dora_marker": tile_to_mjai(seed_parts[5]),
                "kyoku": round_idx % 4 + 1,
                "honba": seed_parts[1],
                "kyotaku": seed_parts[2],
                "oya": dealer,
                "scores": scores,
                "tehais": tehais,
            })
            last_drawn = [None, None, None]
            last_discard = None
            in_hand = True
            final_result = None
            hand_winners.clear()
            open_pons.clear()
            continue

        if not in_hand:
            raise ValueError(f"{tag} outside an active hand")

        if len(tag) >= 2 and tag[0] in DRAW_TAGS and tag[1:].isdigit():
            actor = DRAW_TAGS[tag[0]]
            tid = int(tag[1:])
            last_drawn[actor] = tid
            last_discard = None
            events.append({"type": "tsumo", "actor": actor, "pai": tile_to_mjai(tid)})
            continue

        if len(tag) >= 2 and tag[0] in DISCARD_TAGS and tag[1:].isdigit():
            actor = DISCARD_TAGS[tag[0]]
            tid = int(tag[1:])
            tsumogiri = last_drawn[actor] == tid
            last_drawn[actor] = None
            last_discard = actor, tid
            events.append({
                "type": "dahai",
                "actor": actor,
                "pai": tile_to_mjai(tid),
                "tsumogiri": tsumogiri,
            })
            continue

        if tag == "DORA":
            dora = {"type": "dora", "dora_marker": tile_to_mjai(int(elem.attrib["hai"]))}
            insert_at = len(events)
            if events[insert_at - 1]["type"] == "reach_accepted":
                insert_at -= 1
            if events[insert_at - 1]["type"] == "dahai":
                insert_at -= 1
                if events[insert_at - 1]["type"] == "reach":
                    insert_at -= 1
                events.insert(insert_at, dora)
            else:
                events.append(dora)
            continue

        if tag == "REACH":
            actor = _seat(elem.attrib["who"])
            step = elem.attrib["step"]
            if step == "1":
                events.append({"type": "reach", "actor": actor})
            elif step == "2":
                scores = scores.copy()
                scores[actor] -= 1000
                sticks += 1
                if "ten" in elem.attrib and [score * 100 for score in _active_values(
                    _integers(elem.attrib["ten"]), 1, "REACH scores",
                )] != scores:
                    raise ValueError("REACH scores disagree with the riichi deposit")
                events.append({"type": "reach_accepted", "actor": actor})
            else:
                raise ValueError(f"unsupported REACH step: {step}")
            continue

        if tag == "N":
            who = _seat(elem.attrib["who"])
            last_drawn[who] = None
            encoded = int(elem.attrib["m"])
            meld = decode_sanma_meld(who, encoded, *(last_discard or (None, None)))
            if "target" in meld and last_discard is None:
                raise ValueError("open meld has no immediate source discard")
            if meld["type"] == "pon":
                open_pons.add((who, encoded))
            if meld["type"] == "kakan":
                source_pon = who, encoded ^ 0x18  # Tenhou flips the pon and kakan bits.
                if source_pon not in open_pons:
                    raise ValueError("kakan does not match an earlier pon and its source seat")
                open_pons.remove(source_pon)
            events.append(meld)
            last_discard = None
            continue

        if tag in {"AGARI", "RYUUKYOKU"}:
            values = _active_values(_integers(elem.attrib["sc"]), 2, "sc")
            before = [value * 100 for value in values[::2]]
            deltas = [value * 100 for value in values[1::2]]
            if before != scores or sum(deltas) % 1000 or not 0 <= sum(deltas) <= sticks * 1000:
                raise ValueError("hand result sc disagrees with the running scores or riichi sticks")
            scores = [score + delta for score, delta in zip(scores, deltas, strict=True)]
            sticks -= sum(deltas) // 1000
            final_event = {"type": "hora" if tag == "AGARI" else "ryukyoku", "deltas": deltas}
            if tag == "AGARI":
                final_event.update(actor=_seat(elem.attrib["who"]), target=_seat(elem.attrib["fromWho"]))
                hand_winners.add(final_event["actor"])
                if ura := elem.get("doraHaiUra"):
                    final_event["ura_markers"] = [tile_to_mjai(t) for t in _integers(ura)]
            events.append(final_event)
            final_result = elem
            in_hand = tag == "AGARI" and idx + 1 < len(children) and children[idx + 1].tag == "AGARI"
            if not in_hand:
                events.append({"type": "end_kyoku"})
            continue
        raise ValueError(f"unsupported Tenhou event: {tag}")

    if in_hand or final_result is None:
        raise ValueError("truncated game: missing final AGARI or RYUUKYOKU")
    if final_result.tag == "AGARI" and sticks:
        raise ValueError("winning hand failed to settle its riichi sticks")
    if (owari := final_result.get("owari")) is not None:
        settled = _final_scores(owari, scores, sticks)
    else:
        last_round = 6 if rule & 8 else 2  # Tenhou reserves the fourth index of each wind.
        dealer_continues = dealer in hand_winners or bool(final_result.get(f"hai{dealer}"))
        leader = _leaders(scores)[0]
        abortive = final_result.tag == "RYUUKYOKU" and final_result.get("type") not in (None, "", "nm")
        threshold = scores[leader] >= 40_000 or round_idx == last_round + 4
        normal_end = not abortive and round_idx >= last_round and threshold and (not dealer_continues or dealer == leader)
        if min(scores) >= 0 and not normal_end:
            raise ValueError("truncated game: final hand has no owari or terminal scores")
        settled = scores.copy()
        settled[leader] += sticks * 1000
    # Mortal's GRP reconstructs final scores from the last hand's deltas.
    final_event["deltas"] = [delta + after - before for delta, after, before in
                             zip(final_event["deltas"], settled, scores, strict=True)]
    events.append({"type": "end_game"})
    return events


def write_mjai_gz(events: list[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(ev, ensure_ascii=False, separators=(",", ":")) + "\n" for ev in events).encode()
    with tempfile.NamedTemporaryFile(dir=out_path.parent, prefix=".mjai-", suffix=".tmp", delete=False) as handle:
        staged = Path(handle.name)
    try:
        staged.write_bytes(gzip.compress(payload, mtime=0))
        if gzip.decompress(staged.read_bytes()) != payload:
            raise ValueError(f"gzip validation failed for {out_path}")
        staged.replace(out_path)
    finally:
        staged.unlink(missing_ok=True)


def convert_xml_file(src: Path) -> list[dict]:
    name = src.name.lower()
    if name.endswith(".xml.gz"):
        xml = gzip.decompress(src.read_bytes()).decode("utf-8")
    elif name.endswith(".xml"):
        xml = src.read_text(encoding="utf-8")
    else:
        raise ValueError(f"unsupported raw format: {src.name}; use Tenhou .xml or .xml.gz")
    return convert_xml_to_mjai(xml)


def game_id_for_path(path: Path, root: Path) -> str:
    name = path.name.lower()
    for extension in (".json.gz", ".xml.gz", ".xml"):
        if name.endswith(extension):
            name = name.removesuffix(extension)
            break
    if TENHOU_ID_RE.fullmatch(name) or re.fullmatch(r"local-[0-9a-f]{64}", name):
        return name
    digest = hashlib.sha256(path.relative_to(root).as_posix().encode()).hexdigest()
    return f"local-{digest}"


def convert_raw_logs(raw_dir: Path, out_dir: Path, workers: int) -> None:
    sources: dict[str, Path] = {}
    for source in sorted(raw_dir.rglob("*")):
        if not source.is_file():
            continue
        name = source.name.lower()
        if name.endswith((".json", ".json.gz")):
            raise ValueError(f"unsupported raw format for {source.relative_to(raw_dir)}; supply .xml or .xml.gz")
        if name.endswith((".xml", ".xml.gz")):
            gid = game_id_for_path(source, raw_dir)
            if gid in sources:
                raise ValueError(f"duplicate raw log ID {gid}: {sources[gid]} and {source}")
            sources[gid] = source
    failed: list[str] = []

    def convert(gid: str, source: Path) -> None:
        write_mjai_gz(convert_xml_file(source), out_dir / f"{gid}.json.gz")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(convert, gid, source): gid for gid, source in sources.items()}
        for future in as_completed(futures):
            gid = futures[future]
            try:
                future.result()
            except Exception as error:
                failed.append(gid)
                print(f"Conversion failed for {gid} ({sources[gid]}): {error}", flush=True)
    print(f"Raw conversion: requested={len(sources)} collected={len(sources) - len(failed)} failed={len(failed)}")
    if failed:
        raise ValueError(f"raw log conversion failed for: {', '.join(sorted(failed))}")


def mjai_digest(path: Path) -> str:
    payload = gzip.decompress(path.read_bytes())
    events = [json.loads(line) for line in payload.splitlines()]
    if (len(events) < 5 or events[0].get("type") != "start_game"
            or len(events[0].get("names", [])) != 3 or events[1].get("type") != "start_kyoku"
            or len(events[1].get("scores", [])) != 3 or events[-2].get("type") != "end_kyoku"
            or events[-1].get("type") != "end_game"):
        raise ValueError("expected a complete three-player mjai game")
    return hashlib.sha256(payload).hexdigest()


def dataset_manifest(root: Path) -> dict[str, dict[str, str]]:
    by_game: dict[str, dict[str, str]] = {}
    for path in sorted(root.rglob("*.json.gz")):
        gid = game_id_for_path(path, root)
        try:
            digest = mjai_digest(path)
        except Exception as error:
            raise ValueError(f"Invalid corpus game {gid} ({path}): {error}") from error
        if gid in by_game and by_game[gid]["sha256"] != digest:
            raise ValueError(f"Conflicting corpus files for game {gid}: {by_game[gid]['path']} and {path}")
        by_game.setdefault(gid, {"path": path.relative_to(root).as_posix(), "sha256": digest})
    manifest: dict[str, dict[str, str]] = {}
    seen_payloads: set[str] = set()
    # Canonical Tenhou IDs sort before locally generated IDs for duplicate payloads.
    for gid, game in sorted(by_game.items()):
        if game["sha256"] not in seen_payloads:
            manifest[gid] = game
            seen_payloads.add(game["sha256"])
    return manifest


def split_game_ids(game_ids) -> tuple[list[str], list[str]]:
    ordered = sorted(set(game_ids), key=lambda gid: hashlib.sha256(gid.encode()).digest())
    if len(ordered) < 2:
        raise ValueError("at least two unique games are required for disjoint train and validation splits")
    val_count = max(1, len(ordered) // 10)
    return sorted(ordered[val_count:]), sorted(ordered[:val_count])


def _http_get_bytes(url: str, timeout: float = 15.0, retries: int = 3) -> bytes:
    last_err: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as err:
            last_err = err
            time.sleep(0.5 * (attempt + 1))
    assert last_err is not None
    raise last_err


def collect_phoenix_sanma_ids(target_count: int) -> list[str]:
    scc_files: list[str] = []
    # Prefer daily archives (`list.cgi?old`, ~300-400 games/file) before hourly files (`list.cgi`).
    for index_url in ("https://tenhou.net/sc/raw/list.cgi?old", "https://tenhou.net/sc/raw/list.cgi"):
        try:
            body = _http_get_bytes(index_url).decode("utf-8", errors="ignore")
        except Exception as error:
            print(f"Could not read Phoenix index {index_url}: {error}", flush=True)
            continue
        found = SCC_FILE_RE.findall(body)
        scc_files.extend(reversed(found))

    seen_files: set[str] = set()
    ordered_scc = []
    for item in scc_files:
        if item not in seen_files:
            seen_files.add(item)
            ordered_scc.append(item)

    ids: list[str] = []
    seen_ids: set[str] = set()
    for scc in ordered_scc:
        if len(ids) >= target_count:
            break
        try:
            gz_bytes = _http_get_bytes(f"https://tenhou.net/sc/raw/dat/{scc}")
            html_text = gzip.decompress(gz_bytes).decode("utf-8", errors="ignore")
        except Exception as error:
            print(f"Could not read Phoenix archive {scc}: {error}", flush=True)
            continue
        for game_id in SANMA_PHOENIX_ID_RE.findall(html_text):
            if game_id not in seen_ids:
                seen_ids.add(game_id)
                ids.append(game_id)
                if len(ids) >= target_count:
                    break
    return ids


def fetch_and_convert_phoenix(target_count: int, out_dir: Path, workers: int = 12,
                              *, strict: bool = True) -> tuple[int, int]:
    if target_count <= 0:
        raise ValueError("requested Phoenix game count must be positive")
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = collect_phoenix_sanma_ids(target_count)

    def process(gid: str) -> None:
        output = out_dir / f"{gid}.json.gz"
        if output.is_file():
            try:
                mjai_digest(output)
                return
            except Exception as error:
                print(f"Refetching invalid cached Phoenix game {gid}: {error}", flush=True)
        xml_bytes = _http_get_bytes(f"https://tenhou.net/0/log/?{gid}")
        if xml_bytes.startswith(b"\x1f\x8b"):
            xml_bytes = gzip.decompress(xml_bytes)
        write_mjai_gz(convert_xml_to_mjai(xml_bytes.decode("utf-8")), output)

    failed: list[str] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(process, gid): gid for gid in ids}
        for idx, future in enumerate(as_completed(futures), 1):
            try:
                future.result()
            except Exception as error:
                gid = futures[future]
                failed.append(gid)
                print(f"Phoenix game {gid} failed: {error}", flush=True)
            if idx % 500 == 0:
                print(f"Progress: {idx}/{len(futures)} processed, {idx - len(failed)} ready", flush=True)

    collected = len(ids) - len(failed)
    summary = (f"Phoenix fetch: requested={target_count} discovered={len(ids)} collected={collected} "
               f"failed={len(failed)} missing={target_count - len(ids)}")
    print(summary, flush=True)
    if collected < target_count:
        if strict:
            raise ValueError(f"{summary}; failed game IDs: {', '.join(sorted(failed)) or '(none discovered)'}")
        print("WARNING: short Phoenix corpus", flush=True)
    return collected, len(ids)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--xml", type=Path, help="Convert one local Tenhou .xml or .xml.gz file")
    parser.add_argument("--out", type=Path, help="Output .json.gz path when using --xml")
    modes.add_argument("--fetch-phoenix", type=int, help="Fetch and convert N Tenhou Phoenix sanma (00b9) logs")
    parser.add_argument("--out-dir", type=Path, default=Path("dataset"), help="Output directory for --fetch-phoenix")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--allow-short", action="store_true", help="Warn if fewer games are collected than requested")
    args = parser.parse_args()

    if args.xml is not None:
        events = convert_xml_file(args.xml)
        if args.out is not None:
            write_mjai_gz(events, args.out)
            print(f"Wrote {len(events)} events to {args.out}")
        else:
            print(f"Converted {len(events)} events")
        return

    fetch_and_convert_phoenix(args.fetch_phoenix, args.out_dir, workers=args.workers, strict=not args.allow_short)


if __name__ == "__main__":
    main()
