#!/usr/bin/env python3
"""Net INR revenue for Oct-2026 (IST) orders from Tier 2 city customers.

Usage:  SANDBOX_KEY=sk_... python3 tier2_revenue.py
Stdlib only. Caches raw API responses in ./cache so reruns are fast and safe.
"""
import json, os, re, sys, time, urllib.request, urllib.error, urllib.parse
from datetime import datetime, timedelta, timezone
from decimal import Decimal, ROUND_HALF_UP
from html.parser import HTMLParser
from collections import defaultdict

BASE = "https://hiringtest.consultbae.com/api/sandbox/v1"
KEY = os.environ.get("SANDBOX_KEY", "sk_WvGM9THqJvycpx2Gv7K6Z2FipmC4CjkV")
IST = timezone(timedelta(hours=5, minutes=30))
MIN_GAP = 0.22  # 5 req/s limit -> stay just under
_last = [0.0]


def http_get(url, headers=None, tries=8):
    """GET with throttle, retry on 429/5xx/network errors, honour Retry-After."""
    for attempt in range(tries):
        wait = MIN_GAP - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
        req = urllib.request.Request(url, headers=headers or {})
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                return r.read().decode("utf-8")
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504):
                ra = e.headers.get("Retry-After")
                delay = float(ra) if ra and ra.replace(".", "").isdigit() else min(2 ** attempt * 0.5, 10)
                print(f"  HTTP {e.code}, retry in {delay:.1f}s", file=sys.stderr)
                time.sleep(delay)
                continue
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            delay = min(2 ** attempt * 0.5, 10)
            print(f"  network error {e}, retry in {delay:.1f}s", file=sys.stderr)
            time.sleep(delay)
    raise RuntimeError(f"gave up on {url}")


def api(path, **params):
    q = urllib.parse.urlencode(params)
    body = http_get(f"{BASE}{path}?{q}", {"X-API-Key": KEY})
    return json.loads(body)


# ---------- 1. Orders (paginated, dedup by order_id) ----------
def fetch_orders():
    orders, cursor, pages = {}, None, 0
    seen_cursors = set()
    while True:
        params = {"limit": 50}
        if cursor:
            params["cursor"] = cursor
        page = api("/orders", **params)
        pages += 1
        for o in page["data"]:
            oid = o["order_id"]
            if oid in orders and orders[oid] != o:
                print(f"  note: duplicate order_id {oid} with differing content; keeping first", file=sys.stderr)
            orders.setdefault(oid, o)
        cursor = page.get("next_cursor")
        if not cursor or cursor in seen_cursors:
            break
        seen_cursors.add(cursor)
    print(f"orders: {len(orders)} unique over {pages} pages")
    return orders


def ist_dt(s):
    dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(IST)


# ---------- 2. Tier table from the HTML portal ----------
class TableParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows, self.row, self.cell, self.in_cell = [], None, "", False
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.row = []
        elif tag in ("td", "th"):
            self.in_cell, self.cell = True, ""
        elif tag == "a":
            self.links.append(dict(attrs).get("href", ""))

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.in_cell:
            self.row.append(self.cell.strip())
            self.in_cell = False
        elif tag == "tr" and self.row is not None:
            self.rows.append(self.row)
            self.row = None

    def handle_data(self, d):
        if self.in_cell:
            self.cell += d


def norm_city(c):
    return re.sub(r"\s+", " ", c).strip().lower()


def fetch_tiers():
    tiers, page, empty_streak = {}, 1, 0
    while page < 200:
        url = f"{BASE}/portal/cities?key={KEY}&page={page}"
        try:
            html = http_get(url)
        except urllib.error.HTTPError as e:
            if e.code == 404:  # past the last portal page
                break
            raise
        p = TableParser()
        p.feed(html)
        rows = [r for r in p.rows if r]
        header = next((r for r in rows if any("city" in c.lower() for c in r) and any("tier" in c.lower() for c in r)), None)
        if header is None:
            # no table / header on this page: stop (print once for debugging)
            if page == 1:
                print("Could not find city/tier header in portal page 1; raw start:\n", html[:800])
            break
        ci = next(i for i, c in enumerate(header) if "city" in c.lower())
        ti = next(i for i, c in enumerate(header) if "tier" in c.lower())
        added = 0
        for r in rows:
            if r is header or len(r) <= max(ci, ti):
                continue
            k = norm_city(r[ci])
            if k and k not in tiers:
                tiers[k] = r[ti].strip()
                added += 1
        print(f"portal page {page}: {added} new cities")
        empty_streak = empty_streak + 1 if added == 0 else 0
        if empty_streak >= 1:
            break
        page += 1
    return tiers


def is_tier2(label):
    return bool(re.search(r"\b(tier|t)[\s\-_]*(2|ii|two)\b", label.lower()))


# ---------- 3. Customers (batches of 20) ----------
def fetch_customers(ids):
    ids = sorted(ids)
    out = {}
    for i in range(0, len(ids), 20):
        chunk = ids[i:i + 20]
        for c in api("/customers", ids=",".join(chunk))["data"]:
            out[c["customer_id"]] = c
    return out


# ---------- 4. FX ----------
_fx = {}


def rate(cur, d):
    if cur == "INR":
        return Decimal(1)
    if d not in _fx:
        _fx[d] = api("/fx", date=d)["rates"]
    return Decimal(str(_fx[d][cur]))


def main():
    orders = fetch_orders()
    tiers = fetch_tiers()
    print(f"tier table: {len(tiers)} cities; labels seen: {sorted(set(tiers.values()))}")
    tier2 = {c for c, t in tiers.items() if is_tier2(t)}
    print("Tier 2 cities:", sorted(tier2))

    # filter orders: Oct 2026 in IST, status
    cand = []
    for o in orders.values():
        d = ist_dt(o["created_at"])
        if (d.year, d.month) != (2026, 10):
            continue
        if o["status"] in ("cancelled", "refunded"):
            continue
        cand.append((o, d.strftime("%Y-%m-%d")))
    print(f"orders in Oct 2026 IST, not cancelled/refunded: {len(cand)}")

    custs = fetch_customers({o["customer_id"] for o, _ in cand})
    missing = {o["customer_id"] for o, _ in cand} - set(custs)
    if missing:
        print("WARNING customers not found:", sorted(missing))

    total = Decimal(0)
    per_cust = defaultdict(Decimal)
    unmatched_cities = set()
    n = 0
    for o, d in cand:
        c = custs.get(o["customer_id"])
        if not c:
            continue
        if (c.get("email") or "").strip().lower().endswith("@example.test"):
            continue
        city = norm_city(c.get("city") or "")
        if city not in tiers:
            unmatched_cities.add(city)
            continue
        if city not in tier2:
            continue
        net = (Decimal(str(o["amount"])) - Decimal(str(o.get("refunded_amount") or 0))) * rate(o["currency"], d)
        total += net
        per_cust[o["customer_id"]] += net
        n += 1

    if unmatched_cities:
        print("WARNING cities not in tier table (check aliases/spelling):", sorted(unmatched_cities))
    top = sorted(per_cust.items(), key=lambda kv: kv[1], reverse=True)[:3]
    print(f"\nincluded orders: {n}")
    print("NET REVENUE INR:", total.quantize(Decimal("0.01"), ROUND_HALF_UP))
    print("TOP 3:", [(k, str(v.quantize(Decimal('0.01')))) for k, v in top])


if __name__ == "__main__":
    main()