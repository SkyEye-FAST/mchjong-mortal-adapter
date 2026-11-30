"""Convert Tenhou 3-player (<mjloggm>) XML logs to mjai JSONL and fetch Phoenix sanma logs."""

import argparse
import gzip
import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HONORS = "ESWNPFC"
DRAW_TAGS = {"T": 0, "U": 1, "V": 2}
DISCARD_TAGS = {"D": 0, "E": 1, "F": 2}
SANMA_PHOENIX_ID_RE = re.compile(r"\d{10}gm-00b9-[0-9a-f]{4}-[0-9a-f]{8}")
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
    if last_discard_actor is not None and last_discard_actor != who:
        return last_discard_actor
    target = (who + from_rel) % 4
    return 2 if target == 3 else target


def decode_sanma_meld(who: int, m: int, last_discard_actor: int | None = None) -> dict:
    from_rel = m & 3
    if (m >> 3) & 1:
        unused = (m >> 5) & 3
        t = (m >> 9) & 0x7F
        called_idx = t % 3
        kind = t // 3
        tiles = [kind * 4 + i for i in range(4) if i != unused]
        called = tiles[called_idx]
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
        return {
            "type": "daiminkan",
            "actor": who,
            "target": _decode_target(who, from_rel, last_discard_actor),
            "pai": tile_to_mjai(tid),
            "consumed": [tile_to_mjai(kind * 4 + i) for i in range(4) if kind * 4 + i != tid],
        }

    raise ValueError(f"unsupported sanma meld bitfield: {m}")


def _parse_deltas(sc_attr: str | None) -> list[int]:
    if not sc_attr:
        return [0, 0, 0]
    parts = [int(x) for x in sc_attr.split(",")]
    return [parts[1] * 100, parts[3] * 100, parts[5] * 100]


def convert_xml_to_mjai(xml_text: str) -> list[dict]:
    root = ET.fromstring(xml_text)
    if root.tag != "mjloggm":
        raise ValueError(f"unexpected root tag: {root.tag}")

    events: list[dict] = []
    started = False
    last_drawn: list[int | None] = [None, None, None]
    last_discard_actor: int | None = None
    children = list(root)

    for idx, elem in enumerate(children):
        tag = elem.tag
        if tag == "UN" and not started and {"n0", "n1", "n2"}.issubset(elem.attrib):
            names = [urllib.parse.unquote(elem.attrib[f"n{i}"]) for i in range(3)]
            events.append({"type": "start_game", "names": names})
            started = True
            continue

        if tag == "INIT":
            if not started:
                events.append({"type": "start_game", "names": ["", "", ""]})
                started = True
            seed_parts = [int(x) for x in elem.attrib["seed"].split(",")]
            round_idx = seed_parts[0]
            scores = [int(x) * 100 for x in elem.attrib["ten"].split(",")[:3]]
            tehais = [
                [tile_to_mjai(int(t)) for t in elem.attrib[f"hai{i}"].split(",") if t]
                for i in range(3)
            ]
            events.append({
                "type": "start_kyoku",
                "bakaze": "ESWN"[round_idx // 4],
                "dora_marker": tile_to_mjai(seed_parts[5]),
                "kyoku": round_idx % 4 + 1,
                "honba": seed_parts[1],
                "kyotaku": seed_parts[2],
                "oya": int(elem.attrib["oya"]),
                "scores": scores,
                "tehais": tehais,
            })
            last_drawn = [None, None, None]
            last_discard_actor = None
            continue

        if len(tag) >= 2 and tag[0] in DRAW_TAGS and tag[1:].isdigit():
            actor = DRAW_TAGS[tag[0]]
            tid = int(tag[1:])
            last_drawn[actor] = tid
            events.append({"type": "tsumo", "actor": actor, "pai": tile_to_mjai(tid)})
            continue

        if len(tag) >= 2 and tag[0] in DISCARD_TAGS and tag[1:].isdigit():
            actor = DISCARD_TAGS[tag[0]]
            tid = int(tag[1:])
            tsumogiri = last_drawn[actor] == tid
            last_drawn[actor] = None
            last_discard_actor = actor
            events.append({
                "type": "dahai",
                "actor": actor,
                "pai": tile_to_mjai(tid),
                "tsumogiri": tsumogiri,
            })
            continue

        if tag == "DORA":
            events.append({"type": "dora", "dora_marker": tile_to_mjai(int(elem.attrib["hai"]))})
            continue

        if tag == "REACH":
            actor = int(elem.attrib["who"])
            step = elem.attrib["step"]
            if step == "1":
                events.append({"type": "reach", "actor": actor})
            elif step == "2":
                events.append({"type": "reach_accepted", "actor": actor})
            continue

        if tag == "N":
            who = int(elem.attrib["who"])
            last_drawn[who] = None
            events.append(decode_sanma_meld(who, int(elem.attrib["m"]), last_discard_actor))
            continue

        if tag == "AGARI":
            hora: dict = {
                "type": "hora",
                "actor": int(elem.attrib["who"]),
                "target": int(elem.attrib["fromWho"]),
                "deltas": _parse_deltas(elem.attrib.get("sc")),
            }
            ura_raw = elem.attrib.get("doraHaiUra", "")
            if ura_raw:
                hora["ura_markers"] = [tile_to_mjai(int(t)) for t in ura_raw.split(",") if t]
            events.append(hora)
            next_is_agari = idx + 1 < len(children) and children[idx + 1].tag == "AGARI"
            if not next_is_agari:
                events.append({"type": "end_kyoku"})
            continue

        if tag == "RYUUKYOKU":
            events.append({"type": "ryukyoku", "deltas": _parse_deltas(elem.attrib.get("sc"))})
            events.append({"type": "end_kyoku"})
            continue

    if started:
        events.append({"type": "end_game"})
    return events


def write_mjai_gz(events: list[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_path, "wt", encoding="utf-8") as handle:
        for ev in events:
            handle.write(json.dumps(ev, ensure_ascii=False, separators=(",", ":")) + "\n")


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
        except Exception:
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
        except Exception:
            continue
        for game_id in SANMA_PHOENIX_ID_RE.findall(html_text):
            if game_id not in seen_ids:
                seen_ids.add(game_id)
                ids.append(game_id)
                if len(ids) >= target_count:
                    break
    return ids


def fetch_and_convert_phoenix(target_count: int, out_dir: Path, workers: int = 12) -> tuple[int, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = collect_phoenix_sanma_ids(target_count)
    pending = [gid for gid in ids if not (out_dir / f"{gid}.json.gz").exists()]
    already = len(ids) - len(pending)

    def _process(gid: str) -> bool:
        try:
            xml_bytes = _http_get_bytes(f"https://tenhou.net/0/log/?{gid}", timeout=15.0, retries=3)
            events = convert_xml_to_mjai(xml_bytes.decode("utf-8", errors="replace"))
            if len(events) < 20:
                return False
            write_mjai_gz(events, out_dir / f"{gid}.json.gz")
            return True
        except Exception:
            return False

    ok = 0
    if pending:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_process, gid) for gid in pending]
            for idx, fut in enumerate(as_completed(futures), 1):
                if fut.result():
                    ok += 1
                if idx % 500 == 0 or idx == len(futures):
                    print(f"Progress: {idx}/{len(futures)} processed, {already + ok} ready")
    return already + ok, len(ids)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xml", type=Path, help="Convert one local Tenhou XML file")
    parser.add_argument("--out", type=Path, help="Output .json.gz path when using --xml")
    parser.add_argument("--fetch-phoenix", type=int, help="Fetch and convert N Tenhou Phoenix sanma (00b9) logs")
    parser.add_argument("--out-dir", type=Path, default=Path("dataset"), help="Output directory for --fetch-phoenix")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    if args.xml is not None:
        events = convert_xml_to_mjai(args.xml.read_text(encoding="utf-8", errors="replace"))
        if args.out is not None:
            write_mjai_gz(events, args.out)
            print(f"Wrote {len(events)} events to {args.out}")
        else:
            print(f"Converted {len(events)} events")
        return

    if args.fetch_phoenix is not None:
        ok, total = fetch_and_convert_phoenix(args.fetch_phoenix, args.out_dir, workers=args.workers)
        print(f"Fetched & converted {ok}/{total} Phoenix sanma logs into {args.out_dir}")
        return

    parser.error("specify --xml or --fetch-phoenix")


if __name__ == "__main__":
    main()
