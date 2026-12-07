"""Parse cached SEC filings and point-in-time headers into clean business text and metadata."""
from __future__ import annotations

import json
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from lxml import html as lhtml

BOIL_RE = re.compile(
    r"(indicate by check mark|well-known seasoned issuer|securities registered pursuant to|"
    r"approximate date of commencement|pursuant to rule 415|pursuant to rule 462|"
    r"large accelerated filer|emerging growth company, indicate|check the following box|"
    r"neither the securities and exchange commission|subject to completion|"
    r"information contained in this prospectus is not complete|table of contents|"
    r"registrant hereby amends|exact name of registrant|internal revenue service|"
    r"exact name of foreign|agent for service|commission file number|"
    r"cautionary note regarding forward|special note regarding forward|"
    r"cautionary statement regarding forward|forward-looking statements within the meaning|"
    r"note about forward-looking|private securities litigation reform|"
    r"estimates, projections, statements relating to our|forward-looking statements|"
    r"this annual report on form 10-k|contains forward-looking statements|"
    r"nature of our business makes predicting|expectations and beliefs regarding future|"
    r"effect of market conditions, particularly|principal risks that may materially adversely|"
    r"regarding forward-looking statements|"
    r"this summary highlights|this summary may not contain|"
    r"this summary does not contain|this summary is not complete|"
    r"you should read this entire prospectus|carefully review this entire prospectus|"
    r"should read this entire prospectus|"
    r"should consider before deciding to invest|should consider before investing|"
    r"aggregate market value of|documents incorporated by reference|"
    r"portions of the registrant|annual stockholders' meeting|"
    r"exhibit and financial statement schedules|see “corporate governance”|"
    r"trademarks, service marks and trade names|unaudited pro forma|"
    r"shares of common stock outstanding|shares outstanding of the registrant|"
    r"shares of the registrant|internal control over financial reporting)",
    re.I,
)

BULGE_UNDERWRITERS = [
    "goldman sachs",
    "morgan stanley",
    "j.p. morgan",
    "bofa securities",
    "citigroup",
    "barclays",
    "jefferies",
    "ubs ",
    "wells fargo",
    "evercore",
    "deutsche bank",
    "rbc capital",
]


def parse_header_html(hdr_path: Path) -> dict[str, str]:
    """Extract point-in-time SIC, state, form, and filing date from SEC header HTML."""
    txt = hdr_path.read_text(encoding="utf-8", errors="ignore")
    sic_m = re.search(r"<ASSIGNED-SIC>(\d+)", txt)
    state_m = re.search(r"<STATE-OF-INCORPORATION>([A-Z0-9]+)", txt)
    form_m = re.search(r"<FORM-TYPE>([^\r\n<]+)", txt)
    fdate_m = re.search(r"<FILING-DATE>(\d{8})", txt)
    fdate = ""
    if fdate_m:
        raw_d = fdate_m.group(1)
        fdate = f"{raw_d[:4]}-{raw_d[4:6]}-{raw_d[6:8]}"
    return {
        "hdr_sic": sic_m.group(1).zfill(4) if sic_m else "",
        "hdr_state": state_m.group(1).strip() if state_m else "",
        "hdr_form": form_m.group(1).strip() if form_m else "",
        "hdr_filing_date": fdate,
    }


def extract_clean_text_and_meta(raw: bytes, form: str) -> dict[str, object]:
    """Isolate clean business prose and cover-page signals in linear time."""
    tree = lhtml.fromstring(raw)
    drop_tags = {"script", "style", "header", "hidden", "references", "resources"}
    # Single linear pass to identify hidden/script/numeric-table subtrees
    to_drop = []
    for el in tree.iter():
        tag = el.tag if isinstance(el.tag, str) else ""
        local = tag.split(":")[-1].split("}")[-1].lower()
        if local in drop_tags:
            to_drop.append(el)
            continue
        st = el.attrib.get("style")
        if st and "display:none" in st.replace(" ", "").lower():
            to_drop.append(el)
    for el in to_drop:
        if el.getparent() is not None:
            el.drop_tree()

    # Capture front-matter text quickly before dropping numeric tables
    front_blocks = []
    for el in tree.iter("p", "div", "tr"):
        if len(front_blocks) >= 250:
            break
        if len(el) == 0 or el.tag in ("p", "tr"):
            t = " ".join(el.text_content().split())
            if t:
                front_blocks.append(t)
    cover = " ".join(front_blocks)[:15000]
    cover_low = cover.lower()

    bulge_hits = sum(1 for uw in BULGE_UNDERWRITERS if uw in cover_low)
    egc_mention = int(
        "we are an emerging growth company" in cover_low
        or "qualify as an emerging growth company" in cover_low
        or bool(re.search(r"emerging\s+growth\s+company\s*[☒☑x\u2612\u2611]", cover_low))
    )

    # Drop numeric and TOC tables in one pass using fast text ratios
    tbl_drop = []
    for tbl in tree.iter("table"):
        if tbl.getparent() is None:
            continue
        t = tbl.text_content()
        if len(t) < 40:
            tbl_drop.append(tbl)
            continue
        digits = sum(ch.isdigit() or ch in "$%,()." for ch in t)
        if digits / max(len(t), 1) > 0.30:
            tbl_drop.append(tbl)
    for tbl in tbl_drop:
        if tbl.getparent() is not None:
            tbl.drop_tree()

    # Single-pass block text extraction
    block_tags = {"p", "h1", "h2", "h3", "h4", "li", "div", "td"}
    container_tags = {"p", "div"}
    blocks = []
    for el in tree.iter():
        if el.tag not in block_tags:
            continue
        if el.tag in ("div", "td") and any(c.tag in container_tags for c in el):
            continue
        t = " ".join(el.text_content().split())
        if len(t) < 4:
            continue
        if re.fullmatch(r"[\d\.\-\s,_$%()]+", t):
            continue
        blocks.append(t)

    clean = [b for b in blocks if not (BOIL_RE.search(b) and len(b) < 6000)]

    start = -1
    if form in ("10-K", "10-K/A"):
        pat = re.compile(r"(?:^|\b)(?:part\s*i\s*)?item\s*1[\.\:\-\s]*(?:business|overview)?$", re.I)
        pat_wide = re.compile(r"item\s*1[\.\:\-\s]*business\b", re.I)
        stop_pat = re.compile(r"(?:^|\b)item\s*1a[\.\:\-\s]*risk", re.I)
    elif form in ("20-F", "20-F/A", "40-F"):
        pat = re.compile(r"item\s*4[\.\:\-\s]*information\s+on\s+the\s+company", re.I)
        pat_wide = pat
        stop_pat = re.compile(r"item\s*4a|item\s*5[\.\:\-\s]*operating", re.I)
    else:
        pat = re.compile(
            r"^(prospectus\s+summary|summary\s+of\s+the\s+prospectus|our\s+company|"
            r"company\s+overview|overview|our\s+business|business\s+overview|summary)$",
            re.I,
        )
        pat_wide = pat
        stop_pat = re.compile(r"^(risk\s+factors|summary\s+risk\s+factors|the\s+offering|use\s+of\s+proceeds)$", re.I)

    for idx, b in enumerate(clean):
        pair = f"{b} {clean[idx + 1]}" if idx + 1 < len(clean) else b
        matched = (len(b) <= 100 and (pat.search(b) or pat_wide.search(b))) or (len(pair) <= 120 and pat_wide.search(pair))
        if matched:
            nxt = [x for x in clean[idx + 1 : idx + 16] if len(x) > 55]
            if len(nxt) >= 2 and sum(len(x) for x in nxt[:4]) > 350:
                start = idx
                break

    if start == -1:
        for idx in range(max(0, len(clean) - 5)):
            if sum(1 for x in clean[idx : idx + 6] if len(x) >= 110) >= 3:
                start = idx
                break
    if start == -1:
        start = 0

    out = []
    words = 0
    for b in clean[start:]:
        if len(b) <= 70 and stop_pat.search(b) and words > 150:
            break
        if len(b) > 25:
            out.append(b)
            words += len(b.split())
        if words >= 1800:
            break

    biz_text = " ".join(out)
    # Fallback to clean prose anywhere in document if section isolate was too short
    if len(biz_text.split()) < 80:
        biz_text = " ".join(b for b in clean if len(b) > 40)[:12000]

    biz_low = biz_text[:5000].lower()
    spinoff_flag = int(
        form in ("10-12B", "10-12B/A")
        or ("spin-off" in biz_low or "separation from" in biz_low or "carve-out" in biz_low)
    )
    return {
        "business_text": biz_text,
        "word_count": len(biz_text.split()),
        "bulge_uw_hits": bulge_hits,
        "is_egc_text": egc_mention,
        "is_spinoff_text": spinoff_flag,
    }


def process_one(task: tuple[str, str, str, str]) -> dict[str, object]:
    cik_pad, acc, doc, form = task
    acc_nd = acc.replace("-", "")
    cache_json = Path(f"cache/edgar/parsed_docs/{cik_pad}_{acc_nd}.json")
    if cache_json.exists():
        return json.loads(cache_json.read_text(encoding="utf-8"))
    safe_doc = re.sub(r"[^A-Za-z0-9._-]", "_", doc)
    doc_path = Path(f"cache/edgar/filings/{cik_pad}_{acc_nd}_{safe_doc}")
    hdr_path = Path(f"cache/edgar/headers/{cik_pad}_{acc_nd}_hdr.html")
    hdr_info = parse_header_html(hdr_path)
    parsed = extract_clean_text_and_meta(doc_path.read_bytes(), form)
    out = {
        "sec_cik": cik_pad,
        "accessionNumber": acc,
        **hdr_info,
        **parsed,
    }
    cache_json.parent.mkdir(parents=True, exist_ok=True)
    cache_json.write_text(json.dumps(out), encoding="utf-8")
    return out


def main() -> None:
    man = pd.read_csv("cache/edgar/company_filing_manifest.csv", dtype=str)
    unique_jobs = (
        man[["sec_cik", "accessionNumber", "primaryDocument", "form"]]
        .drop_duplicates()
        .itertuples(index=False, name=None)
    )
    jobs = list(unique_jobs)
    print(f"Parsing {len(jobs)} unique filings...", flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for idx, res in enumerate(ex.map(process_one, jobs), 1):
            results.append(res)
            if idx % 25 == 0 or idx == len(jobs):
                print(f"Parsed {idx}/{len(jobs)} filings", flush=True)

    parsed_df = pd.DataFrame(results)
    merged = man.merge(parsed_df, on=["sec_cik", "accessionNumber"], how="left")
    merged["is_fpi"] = merged["form"].str.startswith(("F-", "20-F", "40-F")).astype(int)
    assert (merged["word_count"] >= 50).all(), "Empty or short text found!"

    out_p = Path("cache/parsed_company_docs.parquet")
    merged.to_parquet(out_p, index=False, compression="zstd")
    print(f"Saved {len(merged)} rows to {out_p}")
    print("Word count summary by status (prod):")
    prod = merged[merged["snapshot"] == "prod"]
    print(prod.groupby("status")["word_count"].describe())
    print("\nMissing SICs in prod:", (prod["hdr_sic"] == "").sum())
    print("Cohort coverage of FPI / EGC / BulgeUW in prod:")
    print(prod.groupby("status")[["is_fpi", "is_egc_text", "bulge_uw_hits", "is_spinoff_text"]].mean().round(3))


if __name__ == "__main__":
    main()

