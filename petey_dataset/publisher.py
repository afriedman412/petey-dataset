"""A form's publisher and title (petey/docs/PLAN_PUBLISHERS_2026-11-22.md; the rule: docs/DATASET_RULES.md, Splits).

The rule is that forms of one publisher never straddle sides, and the publisher is the form's **author**: the
organization that issued it, as printed on it. The site the file came from is often not the author (a township site
re-hosting a state treasury form; a bank hosting a vendor's form). So there are two readings:

    author     read from the blank by a model (`read_form`: Haiku, one call a form, cached; page 1's picture and every
               page's text), which also
               returns the form's title, as it would be cited (not the page's first line)
    host       read from the download address (`host_publisher`): its registrable domain; on a shared hosting
               service (data/shared_hosts.txt), the customer named in the address, else the page the link was found
               on, else unknown

and `decide` picks one: the author when the form names one, else the host, else unknown (the form counts as its own
publisher). `normalize` turns a name into the key that is compared, so that one author has one key.

`record` does all of it for a list of forms and keeps the result in one tracked file, runs/hand_review/form_about.json
({form: {title, author, author_basis, kind, place, government, body, host, host_how, publisher_read, publisher,
how, blank, prompt}}: `publisher_read` from the reading, `publisher` after spelling variants are merged). It runs
when forms come in (the staging script, petey/acquisition/safedocs_stage.py, at the end of a run) and on every key update
(scripts/update_key.py, before sides are given), so a form added any other way is read there. A form already read is
read again only when its blank changes or the prompt does; the review page's home table shows the titles.

NOT FOR PRODUCTION (Andrew, 2026-11-22: "haiku breaks our offline rule"): the reading calls a hosted model. It is
dataset bookkeeping; take it out of any ingestion path the product runs (petey/docs/TODO.md).
"""
from __future__ import annotations

import base64
import hashlib
import json
import re
import threading
from pathlib import Path
from typing import Literal, Optional
from urllib.parse import unquote, urlparse

import petey_dataset as D

SHARED_HOSTS = Path(__file__).parent / "data" / "shared_hosts.txt"
READS = D.RUNS / "publishers" / "reads.jsonl"          # the model's readings, one a line, by file and prompt version
ABOUT = D.HAND_REVIEW / "form_about.json"              # {form: about}, tracked: titles, authors, hosts, publishers
V2_FORMS = D.RUNS / "inventory" / "formats" / "v2" / "forms.csv"
BULK = D.RUNS / "publishers" / "bulk.json"             # the unvalidated bulk pool's readings (scripts/publishers.py bulk)
BULK_EXCLUDED = D.BENCHMARK / "bulk_excluded.json"     # tracked: bulk forms left out of training (`bulk_excluded`)


# ---- the host: who the download address says ----

def shared_hosts(path: Path = SHARED_HOSTS) -> list[str]:
    return [ln.strip().lower() for ln in Path(path).read_text().splitlines() if ln.strip() and not ln.startswith("#")]


_SHARED = None
_EXTRACT = None


def is_shared(host: str) -> bool:
    global _SHARED
    if _SHARED is None:
        _SHARED = shared_hosts()
    return any(s in host for s in _SHARED)


def norm_host(h: Optional[str]) -> str:
    h = (h or "").lower().split(":")[0].strip(".")
    return re.sub(r"^(www\d?|ww\d)\.", "", h)


def registrable(host: str) -> str:
    """The domain an organization registers: co.douglas.or.us -> douglas.or.us, forms.revenue.gov.uk ->
    revenue.gov.uk. From the Public Suffix List copy that ships with tldextract (no download)."""
    global _EXTRACT
    if _EXTRACT is None:
        import tldextract
        _EXTRACT = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)
    host = norm_host(host)
    x = _EXTRACT(host)
    return ".".join(p for p in (x.domain, x.suffix) if p) or host


def _random(label: str) -> bool:
    """A machine-made name (a hash, a bucket id, a uuid), not a customer's: long, with digits mixed in."""
    core = re.sub(r"-?(wpengine|media|files?|cdn|assets?|static)-?", "", label)
    return len(core) >= 16 and sum(c.isdigit() for c in core) >= 3


GENERIC = re.compile(r"^(www\d*|cms\d*(files)?|webgen\d*files\d*|static\d*|files?\d*|media|assets?|cdn\d*|s3|images?|"
                     r"docs?|uploads?|content|storage|ca|us)$")


def customer(url: str) -> Optional[str]:
    """The customer a shared host's address names: a Revize town (cms2.revize.com/revize/sheltonwa/...,
    cms7files.revize.com/bradburyca/...), or the first part of the host name (lifegatechurch.s3.amazonaws.com,
    ca-hemet.civicplus.com). None for a machine-made name or a file at the top of the path."""
    u = urlparse(url)
    h = norm_host(u.netloc)
    if "revize.com" in h:
        seg = [unquote(s) for s in u.path.split("/") if s][:-1]          # the folders, not the file
        if seg and seg[0].lower() == "revize":
            seg = seg[1:]
        return f"revize/{seg[0].lower()}" if seg and not GENERIC.match(seg[0].lower()) else None
    reg = registrable(h)
    first = h.split(".")[0]
    if h == reg or GENERIC.match(first) or _random(first):
        return None
    return f"{reg}/{first}"


def host_publisher(url: Optional[str], found_on: Optional[str] = None) -> tuple[Optional[str], str]:
    """(the publisher the address says, how it was read). The registrable domain of the download address; on a
    shared host, the customer named in the address, else the registrable domain of the page the link was found on,
    else (None, "unknown")."""
    h = norm_host(urlparse(url or "").netloc)
    if not h:
        return None, "no address"
    if not is_shared(h):
        return registrable(h), "own site"
    c = customer(url)
    if c:
        return c, "customer in address"
    f = norm_host(urlparse(found_on or "").netloc)
    if f and not is_shared(f):
        return registrable(f), "found-on page"
    return None, "unknown"


# ---- the author and title: what the form says ----

MODEL = "claude-haiku-4-5"
PROMPT_VERSION = 4
SYSTEM = """You read a blank form (an image of its first page, and the text layer of its pages) and report its title
and its issuer.

title: the form's name as someone would cite it: its printed title, with its form number in front when it has one
("Form W-9: Request for Taxpayer Identification Number and Certification", "MV-82: Vehicle Registration/Title
Application", "Employment Application"). Not a section heading, an instruction line, the agency's name or
whatever happens to be the first line of the page. Use the form's own words; tidy capitals (title case, not ALL
CAPS) and drop revision dates. If the page prints no title, give a short plain description of what the form is for.

The issuer: the organization whose form it is. Look at page 1's header, a seal's caption, the form-number line
("Michigan Department of Treasury 5278 (Rev. 05-17)"), footers on every page, and copyright or vendor lines.
- A name typed into a blank or answer, or named inside a question or option, is not the issuer ("Administrator Name:
  The City of Victoria"; "Are you employed by Bank of America?"). Nor is an agency the form merely cites (a court
  form quoting IRS figures is the court's).
- A local office or agent using a state or federal program's form: the agency that runs the program, when the form
  names it anywhere.
- A plan or program the form is for (a 529 plan, a benefits plan): the plan's issuer, not the firm that services it,
  unless the form is that firm's own product. A form-printing company's or standards body's line wins over a business
  that merely uses its form.

Report the issuer in parts:
kind: "local government" (a city, county, town, village, township, borough, school district, special district,
  local authority or tribe, and all their offices and departments); "state government" (a US state, Canadian
  province, Australian state or similar, and its agencies, courts and offices); "national government" (a country's
  government and its agencies and federal courts); "organization" (a company, university, hospital, church,
  association, foundation, plan or program); "none" when the form names no issuer.
place: the US state, province or state, or (for a national government, or anything outside the US) the country, in
  full ("Texas", "Ontario", "Western Australia", "United States", "Ireland"). From the text, an address, a seal or a
  web address. null only for an organization with no clear home, or kind "none".
government: for a local government only: its name without its state and without any office or department ("Gosper
  County", "City of Mendon", "Charter Township of Waterford", "Two Rivers Water Reclamation Authority"). Else null.
body: for a state or national government: the one agency, court or office that issued it, most specific, without
  the state or country's name and without a parent ("Department of Transportation", "Internal Revenue Service",
  "Second Judicial Circuit", "Secretary of State"); null when the form names only the state itself. For an
  organization: its name ("Blue Cross Blue Shield", "University of Florida"). For a local government: null.
author: the issuer as one readable name ("Hawaii Department of Transportation", "Gosper County, Nebraska").
author_basis: "printed" when the issuer's name is printed on the form; "inferred" when read from a logo, seal,
  address or web address; "none" when kind is "none"."""


def _schema():
    from pydantic import BaseModel

    class Reading(BaseModel):
        title: str
        kind: Literal["local government", "state government", "national government", "organization", "none"]
        place: Optional[str]
        government: Optional[str]
        body: Optional[str]
        author: Optional[str]
        author_basis: Literal["printed", "inferred", "none"]
    return Reading


PARTS = ("kind", "place", "government", "body")
READING = ("title", "author", "author_basis") + PARTS + ("prompt",)


def file_sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def form_input(path: Path, image: bool = True, first_chars: int = 6000, edge_chars: int = 400,
               max_pages: int = 12) -> dict:
    """The model's input from a blank: {"text", "meta_title", "image" (base64 JPEG or None), "pages"}. The text
    layer in reading order: page 1 whole (cut in the middle past `first_chars`), and the top and bottom `edge_chars`
    of each later page up to `max_pages`, where headers, footers and form-number lines sit (a state agency often
    named only past page 1); the PDF's own title; and page 1 as a picture when `image` or when there is no text."""
    import pymupdf
    pymupdf.TOOLS.mupdf_display_errors(False)

    def cut(t, n):
        return t if len(t) <= 2 * n else t[:n] + "\n[...]\n" + t[-n:]
    with pymupdf.open(str(path)) as doc:
        if not len(doc):
            return {"text": "", "meta_title": "", "image": None, "pages": 0}
        parts = []
        for i, p in enumerate(doc):
            if i >= max_pages:
                break
            t = re.sub(r"\n\s*\n+", "\n", p.get_text("text", sort=True)).strip()
            if t:
                parts.append(f"--- page 1 ---\n{cut(t, first_chars // 2)}" if i == 0 else
                             f"--- page {i + 1} (top and bottom) ---\n{cut(t, edge_chars)}")
        text = "\n".join(parts)
        img = None
        if image or not text:
            p = doc[0]
            zoom = min(2.0, 1100 / max(p.rect.width, p.rect.height))
            img = base64.standard_b64encode(p.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom)).tobytes("jpeg", 80)).decode()
        meta = " ".join(str((doc.metadata or {}).get("title") or "").split())
        return {"text": text, "meta_title": meta, "image": img, "pages": len(doc)}


_LOCK = threading.Lock()
_CACHE: Optional[dict] = None


def _cache(path: Optional[Path] = None) -> dict:
    global _CACHE
    path = path or READS
    if _CACHE is None:
        _CACHE = {}
        if Path(path).exists():
            for ln in Path(path).read_text().splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    _CACHE[r["key"]] = r
    return _CACHE


def cache_key(sha: str, image: bool) -> str:
    return f"{MODEL}|v{PROMPT_VERSION}|{'image' if image else 'text'}|{sha}"


def cached(sha: str, image: bool = True) -> Optional[dict]:
    return _cache().get(cache_key(sha, image))


def read_form(path: Path, *, image: bool = True, client=None, sha: Optional[str] = None,
              cache: Optional[Path] = None) -> dict:
    """The model's reading of a blank: {"title", "author", "author_basis", ...}, cached by the file's contents
    (`READS`), so a blank is read once. `image` sends page 1 as a picture as well as the text."""
    cache = cache or READS
    sha = sha or file_sha(path)
    key = cache_key(sha, image)
    hit = _cache(cache).get(key)
    if hit:
        return hit
    inp = form_input(path, image=image)
    content = []
    if inp["image"]:
        content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": inp["image"]}})
    content.append({"type": "text", "text": f"PDF title field: {inp['meta_title'] or '(none)'}\nPages: {inp['pages']}\n"
                                            f"Text layer:\n{inp['text'] or '(no text layer)'}"})
    if client is None:
        import anthropic
        client = anthropic.Anthropic()
    resp = client.messages.parse(model=MODEL, max_tokens=1024, system=SYSTEM,
                                 messages=[{"role": "user", "content": content}], output_format=_schema())
    got = resp.parsed_output
    row = {"key": key, "sha": sha, "model": MODEL, "prompt": PROMPT_VERSION, "image": bool(inp["image"]),
           "title": " ".join(got.title.split()), "author": " ".join(got.author.split()) if got.author else None,
           "author_basis": got.author_basis if got.author else "none", "had_text": bool(inp["text"]),
           **{k: (" ".join(v.split()) if isinstance(v, str) else v) for k in PARTS for v in [getattr(got, k)]},
           "tokens": [resp.usage.input_tokens, resp.usage.output_tokens]}
    with _LOCK:
        _cache(cache)[key] = row
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        with open(cache, "a") as fh:
            fh.write(json.dumps(row) + "\n")
    return row


# ---- the publisher ----

_WORDS = [(r"&", " and "), (r"\bdept\b\.?", "department"), (r"\bu ?s(?: ?a)?\b|\bunited states( of america)?\b", "us"),
          (r"\bdiv\b\.?", "division"), (r"\bco\b\.?(?=\s*$)", "company"), (r"\bcorp\b\.?", "corporation"),
          (r"\binc\b\.?", "incorporated"), (r"\bassn\b\.?|\bassoc\b\.?", "association")]


def normalize(name: Optional[str]) -> Optional[str]:
    """The key an author is compared by: lower case, punctuation and "the" dropped, common short forms spelled out,
    "State of X" / "Commonwealth of X" / "Town of X" as X, "County of San Diego" as "San Diego County", "U.S." dropped from the front
    (a federal agency is printed both ways), "X State Department of Y" as "X Department of Y". "Dept. of Revenue,
    State of Alabama" and "Alabama Department of Revenue" still differ: word order is otherwise left alone."""
    if not name:
        return None
    s = name.lower().replace("’", "'")
    s = re.sub(r"[©]|\(c\)", " ", s)
    s = re.sub(r"[.,'\"()]", "", s)
    for a, b in _WORDS:
        s = re.sub(a, b, s)
    s = re.sub(r"\b(state|commonwealth) of\s+", "", s)
    s = re.sub(r"[^a-z0-9]+", " ", s).strip()
    s = re.sub(r"^the\s+", "", s)
    s = re.sub(r"^(city|town|village|township|borough) of\s+", "", s)
    s = re.sub(r"^(county|parish) of\s+(.+)$", r"\2 \1", s)
    s = re.sub(r"^us\s+", "", s)                                        # "U.S. Department of X" = "Department of X"
    s = re.sub(r"\bstate (?=(department|office|board|division|commission|bureau|agency)\b)", "", s)
    return s or None


def issuer_key(r: dict) -> Optional[str]:
    """The publisher key from a reading's parts, built in code so that one issuer gets one key whatever order or
    level the model wrote its name in: a local government by its name and state ("gosper county nebraska"), never an
    office of it; a state or national agency by its place and body ("hawaii department of transportation"; a US
    federal one by its body alone, "internal revenue service"); an organization by its name. A reading with no parts
    (before prompt 4) by its author's name."""
    if not r or "kind" not in r:
        return normalize((r or {}).get("author"))
    kind, place = r.get("kind"), normalize(r.get("place")) or ""
    if kind == "local government" and r.get("government"):
        return " ".join(x for x in (normalize(r["government"]), place) if x)
    if kind in ("state government", "national government"):
        body = normalize(r.get("body")) or ""
        if place and body.startswith(place + " "):
            body = body[len(place) + 1:]
        if place in ("", "us"):
            return body or None
        return f"{place} {body}".strip() if body else place
    if kind == "organization":
        return normalize(r.get("body") or r.get("author"))
    return None


def decide(key: Optional[str], host: Optional[str]) -> dict:
    """{"publisher", "how"}: the issuer's key when the form names one, else the host the address says, else None
    (unknown: the form counts as its own publisher)."""
    if key:
        return {"publisher": key, "how": "author"}
    if host:
        return {"publisher": f"site:{host}", "how": "host"}
    return {"publisher": None, "how": "unknown"}


_SMALL_WORDS = {"of", "and", "the", "for", "on", "in", "at"}
_LEGAL_FORMS = {"incorporated", "inc", "llc", "ltd", "limited", "company", "co", "corporation", "corp", "na", "plc"}


def _singular(w: str) -> str:
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    return w[:-1] if w.endswith("s") and not w.endswith("ss") and len(w) > 3 else w


def same_words(key: str) -> Optional[tuple]:
    """What two keys of one publisher share when only their wording differs: the words in any order, singular, without
    of / and / the, a legal form at the end (Inc, LLC, Company, NA) or a place repeated at the end ("ohio supreme court
    of ohio"). None under two words (too little to go on: "care" / "cares")."""
    ws = key.split()
    while len(ws) > 2 and ws[-1] in _LEGAL_FORMS:
        ws = ws[:-1]
    for n in (3, 2, 1):
        if len(ws) > n and " ".join(ws[-n:]) in " ".join(ws[:-n]):
            ws = ws[:-n]
            break
    ws = [_singular(w) for w in ws if w not in _SMALL_WORDS]
    return tuple(sorted(ws)) if len(ws) >= 2 else None


def merge_variants(rec: dict[str, dict], side_of: Optional[dict[str, str]] = None,
                   skipped: Optional[list] = None) -> dict[str, str]:
    """Keys that name one publisher, merged. Three rules, all only between keys of the same kind of issuer and, for a
    government, the same place (the federal Office of Personnel Management is not an Arkansas office of that name):

    variants   two keys read off forms from the same website, where every word of one is in the other ("navy
               federal" / "navy federal credit union"). A key inside two or more different longer keys on its sites
               is left alone (ambiguous: "indiana" on in.gov).
    divisions  a state or national agency's division joins the agency, on any site, when the agency's key starts the
               division's ("new york department of taxation and finance" / "... office of real property tax
               services"; Andrew, 2026-11-22: coarser is fine). Not a bare place ("new york" alone starts every New
               York agency).
    same words keys that differ only in wording (`same_words`: "bankruptcy court" / "bankruptcy courts", "department
               of treasury" / "treasury department"; 2026-11-25), on any site; with `side_of` ({form: side}), not
               when the merge would put one publisher's forms on two sides: the split was checked with its own
               leakage measures and stands (Andrew, 2026-11-25); such pairs are appended to `skipped`.

    Each group takes its shortest key (the parent agency). {read key: merged key}, only the keys that change."""
    import collections
    read = {f: a.get("publisher_read", a.get("publisher")) for f, a in rec.items()}
    count = collections.Counter(read[f] for f, a in rec.items() if a.get("how") == "author")
    keys_on = collections.defaultdict(set)
    hosts_of = collections.defaultdict(set)
    sig = collections.defaultdict(set)              # the kind of issuer and, for a government, its place
    for f, a in rec.items():
        if a.get("how") == "author":
            gov = "government" in (a.get("kind") or "")
            sig[read[f]].add((a.get("kind"), normalize(a.get("place")) if gov else None))
            if a.get("host"):
                keys_on[a["host"]].add(read[f])
                hosts_of[read[f]].add(a["host"])
    parent = {k: k for k in count}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k
    for k in count:
        w = set(k.split())
        sup = {o for h in hosts_of[k] for o in keys_on[h] if o != k and w < set(o.split()) and sig[k] & sig[o]}
        if len(sup) == 1:
            parent[find(k)] = find(sup.pop())
    agency = ("state government", "national government")
    for o in count:
        ws = o.split()
        for n in range(2, len(ws)):
            k = " ".join(ws[:n])
            if k in count and sig[k] & sig[o] and any(kind in agency and place != k for kind, place in sig[k] & sig[o]):
                parent[find(o)] = find(k)
                break
    sides = collections.defaultdict(set)
    for f, a in rec.items():
        if side_of and f in side_of and read[f] in parent:
            sides[find(read[f])].add(side_of[f])
    by_words = collections.defaultdict(list)
    for k in sorted(count):
        if same_words(k):
            by_words[same_words(k)].append(k)
    for ks in by_words.values():
        for k in ks[1:]:
            a, b = find(ks[0]), find(k)
            if a == b or not sig[k] & sig[ks[0]]:
                continue
            if len(sides[a] | sides[b]) > 1:
                if skipped is not None:
                    skipped.append((ks[0], k, sorted(sides[a] | sides[b])))
                continue
            parent[b] = a
            sides[a] |= sides.pop(b, set())
    groups = collections.defaultdict(list)
    for k in count:
        groups[find(k)].append(k)
    out = {}
    for ks in groups.values():
        if len(ks) > 1:
            best = min(ks, key=lambda k: (len(k.split()), -count[k], k))
            out.update({k: best for k in ks if k != best})
    return out


# ---- the record: every form, read once ----

def about(path: Optional[Path] = None) -> dict[str, dict]:
    """{form: {title, author, author_basis, host, host_how, publisher, how, blank, prompt}} (`record`)."""
    path = path or ABOUT
    return json.loads(Path(path).read_text()) if Path(path).exists() else {}


def v2_orgs(path: Path = V2_FORMS) -> dict[str, str]:
    """Split v2's recorded publisher (its `org` column), for forms with no download address; its made-up keys (one
    form its own publisher, unknown) left out."""
    import csv
    if not Path(path).exists():
        return {}
    with Path(path).open() as fh:
        return {r["id"]: r["org"] for r in csv.DictReader(fh) if r["org"] and not r["org"].startswith(("cdn:", "unknown:"))}


def host_of(form: str, bp: dict, orgs: Optional[dict] = None) -> tuple[Optional[str], str]:
    """The host publisher of a form: from its blueprint's source record, else split v2's recorded one."""
    s = bp.get("x_petey_source") or {}
    host, how = host_publisher(s.get("url"), s.get("found_on"))
    if host is None and orgs and form in orgs:
        return orgs[form], "v2 org"
    return host, how


def _about(reading: Optional[dict], host: Optional[str], host_how: str, blank: Optional[str]) -> dict:
    r = reading or {}
    d = decide(issuer_key(r) if r else None, host)
    return {**{k: r.get(k) for k in READING}, "host": host, "host_how": host_how, "publisher": d["publisher"],
            "publisher_read": d["publisher"], "how": d["how"], "blank": blank}


def record(forms: Optional[list[str]] = None, *, paths: Optional[dict] = None, client=None, workers: int = 8,
           path: Optional[Path] = None, log=print) -> dict[str, dict]:
    """Bring the record up to date for `forms` (default: every form with a blueprint): read the ones never read, or
    whose blank or prompt changed (Haiku, cached by file); work out every one's host and publisher again (cheap).
    Saves the record and returns {form: about} for the forms asked about. A form whose reading fails keeps its old
    entry, or gets one with no title, and is read again next time."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    path = path or ABOUT
    paths = paths if paths is not None else D.blueprint_paths()
    forms = sorted(paths) if forms is None else sorted(set(forms) & set(paths))
    rec = about(path)
    orgs = v2_orgs()
    todo, out = [], {}
    for f in forms:
        bp = D.load(paths[f])
        host, how = host_of(f, bp, orgs)
        blank = bp.get("source_pdf_hash")
        old = rec.get(f)
        if old and old.get("title") and old.get("blank") == blank and old.get("prompt") == PROMPT_VERSION:
            out[f] = _about({k: old.get(k) for k in READING}, host, how, blank)
            continue
        pdf = D.resolve_blank(bp)
        if not pdf:
            out[f] = old or _about(None, host, how, blank)
            continue
        hit = cached(file_sha(pdf))
        if hit:
            out[f] = _about(hit, host, how, blank)
            continue
        todo.append((f, pdf, host, how, blank))
    if todo:
        log(f"reading {len(todo)} forms' titles and authors ({MODEL}) ...")
        if client is None:
            import anthropic
            client = anthropic.Anthropic(max_retries=6)
        failed = 0
        with ThreadPoolExecutor(workers) as ex:
            futs = {ex.submit(read_form, pdf, client=client): (f, host, how, blank) for f, pdf, host, how, blank in todo}
            for fu in as_completed(futs):
                f, host, how, blank = futs[fu]
                try:
                    out[f] = _about(fu.result(), host, how, blank)
                except Exception as e:  # noqa: BLE001
                    failed += 1
                    out[f] = rec.get(f) or _about(None, host, how, blank)
                    log(f"  {f}: not read ({type(e).__name__}: {str(e)[:120]})")
        if failed:
            log(f"{failed} forms not read; they are read again next time")
    rec.update(out)
    apply_merges(rec)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(dict(sorted(rec.items())), indent=0, ensure_ascii=False) + "\n")
    return out


def apply_merges(rec: dict[str, dict], skipped: Optional[list] = None) -> dict[str, tuple]:
    """Each form's `publisher` from its `publisher_read`, the variants merged (`merge_variants`) across the whole pool
    (the bulk readings too), the split's sides guarding the same-words rule. In place; {form: (old, new)} that changed."""
    from petey_dataset import split as SP
    merged = merge_variants({**rec, **bulk()}, SP.sides(), skipped)   # one key for one publisher across the pool
    changed = {}
    for f, a in rec.items():
        a.setdefault("publisher_read", a.get("publisher"))
        new = merged.get(a["publisher_read"], a["publisher_read"])
        if new != a.get("publisher"):
            changed[f] = (a.get("publisher"), new)
        a["publisher"] = new
    return changed


def remerge(path: Optional[Path] = None) -> tuple[dict[str, tuple], list]:
    """`apply_merges` on the saved record, no reading (no model calls) and no key rebuild: the publishers change, the
    sides do not. ({form: (old, new)}, [merges skipped as they would put a publisher on two sides])."""
    path = path or ABOUT
    rec, skipped = about(path), []
    changed = apply_merges(rec, skipped)
    Path(path).write_text(json.dumps(dict(sorted(rec.items())), indent=0, ensure_ascii=False) + "\n")
    return changed, skipped


def record_written(blueprints: list, **kw) -> dict[str, dict]:
    """`record` for blueprint files just written (a staging run): their form ids from the sections' folders. Never
    raises: a staging run must not fail on it (the next key update reads what was missed)."""
    try:
        paths = D.blueprint_paths()
        by_path = {Path(p).resolve(): f for f, p in paths.items()}
        forms = [by_path[Path(b).resolve()] for b in blueprints if Path(b).resolve() in by_path]
        return record(forms, paths=paths, **kw) if forms else {}
    except Exception as e:  # noqa: BLE001
        print(f"titles and authors not read ({type(e).__name__}: {str(e)[:160]}); the next key update reads them")
        return {}


def straddles(rec: dict[str, dict], side_of: dict[str, str]) -> list[dict]:
    """Publishers with forms on more than one side (the rule: never), biggest first:
    [{"publisher", "sides": {side: [forms]}}]. Forms with no publisher are left out (each its own)."""
    by = {}
    for f, s in side_of.items():
        p = (rec.get(f) or {}).get("publisher")
        if p:
            by.setdefault(p, {}).setdefault(s, []).append(f)
    out = [{"publisher": p, "sides": {s: sorted(fs) for s, fs in sorted(c.items())}} for p, c in by.items() if len(c) > 1]
    return sorted(out, key=lambda x: (-sum(map(len, x["sides"].values())), x["publisher"]))


def settle_straddles(rec: dict[str, dict], side_of: dict[str, str], fields: dict[str, int]) -> dict[str, tuple]:
    """The least moving that puts every publisher on one side: each straddling publisher's forms go to the side that
    holds most of its fields (ties: train, then val). {form: (new side, why)}, for `split.resplit`; moving forms is
    Andrew's call (2026-11-22: "minimal move is fine")."""
    out = {}
    for x in straddles(rec, side_of):
        f_of = {s: sum(fields.get(f, 0) for f in fs) for s, fs in x["sides"].items()}
        to = max(f_of, key=lambda s: (f_of[s], s == "train", s == "val"))
        why = f"publisher {x['publisher']} on " + ", ".join(f"{s} {len(fs)}" for s, fs in x["sides"].items())
        out.update({f: (to, why) for s, fs in x["sides"].items() if s != to for f in fs})
    return dict(sorted(out.items()))


def bulk(path: Optional[Path] = None) -> dict[str, dict]:
    """The bulk pool's readings {form: {..., publisher_read, pages, fields}} (scripts/publishers.py bulk)."""
    path = path or BULK
    if not Path(path).exists():
        return {}
    return {f: {**b, "publisher_read": b.get("publisher_read", b.get("publisher"))}
            for f, b in json.loads(Path(path).read_text()).items()}


def bulk_excluded(rec: dict[str, dict], pool: dict[str, dict], side_of: dict[str, str]) -> dict:
    """The bulk forms whose publisher has a val or test form: left out of training, so no publisher straddles
    through the bulk pool (Andrew, 2026-11-22: "lets just drop the bulk forms that would straddle the split. we can
    add them back in again later if we decide the data leakage isn't an issue"). Publishers as `record` merges them,
    over forms and pool together. {"rule", "forms": {form: publisher}, "counts": {forms, pages, fields}, "pool": ...}"""
    merged = merge_variants({**rec, **pool})
    pub = lambda a: merged.get(a.get("publisher_read"), a.get("publisher_read"))
    held = {pub(rec[f]) for f, s in side_of.items() if s in ("val", "test") and f in rec and rec[f].get("publisher")}
    out = {f: pub(b) for f, b in sorted(pool.items()) if b.get("publisher") and pub(b) in held}
    tot = lambda fs: {"forms": len(fs), "pages": sum(pool[f].get("pages", 0) for f in fs),
                      "fields": sum(pool[f].get("fields", 0) for f in fs)}
    return {"rule": "bulk forms whose publisher has a val or test form leave training (docs/DATASET_RULES.md)",
            "counts": tot(list(out)), "pool": tot(list(pool)), "forms": out}
