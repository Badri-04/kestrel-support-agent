"""SQLite store for customers, orders, shipments, returns, refunds, tickets, approvals, feedback.

Seed dates are relative to the day you run `scripts/seed_db.py`, so the scenarios
(eligible return, expired window, delayed shipment, recent damage) stay valid.
"""
from __future__ import annotations
from contextlib import contextmanager
import sqlite3
import json
from datetime import date, timedelta
from pathlib import Path


SCHEMA = """
CREATE TABLE IF NOT EXISTS customers (customer_id TEXT PRIMARY KEY, name TEXT, email TEXT, tier TEXT);
CREATE TABLE IF NOT EXISTS products (sku TEXT PRIMARY KEY, name TEXT, price REAL, category TEXT, final_sale INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS orders (order_id TEXT PRIMARY KEY, customer_id TEXT REFERENCES customers,
    placed_on TEXT, status TEXT, shipping_method TEXT, shipping_paid REAL, total REAL);
CREATE TABLE IF NOT EXISTS order_items (order_id TEXT REFERENCES orders, sku TEXT REFERENCES products,
    qty INTEGER, unit_price REAL, PRIMARY KEY (order_id, sku));
CREATE TABLE IF NOT EXISTS shipments (order_id TEXT PRIMARY KEY REFERENCES orders, carrier TEXT, tracking_no TEXT,
    shipped_on TEXT, promised_on TEXT, delivered_on TEXT, status TEXT);
CREATE TABLE IF NOT EXISTS shipment_events (order_id TEXT, at TEXT, location TEXT, event TEXT);
CREATE TABLE IF NOT EXISTS refunds (refund_id TEXT PRIMARY KEY, order_id TEXT, sku TEXT, amount REAL,
    reason TEXT, status TEXT, created_at TEXT);
CREATE TABLE IF NOT EXISTS tickets (ticket_id TEXT PRIMARY KEY, customer_id TEXT, order_id TEXT, category TEXT,
    priority TEXT, summary TEXT, status TEXT, created_at TEXT, thread_id TEXT);
CREATE TABLE IF NOT EXISTS approvals (approval_id TEXT PRIMARY KEY, thread_id TEXT, customer_id TEXT,
    payload TEXT, status TEXT, created_at TEXT, decided_at TEXT, decided_by TEXT);
CREATE TABLE IF NOT EXISTS feedback (id INTEGER PRIMARY KEY AUTOINCREMENT, thread_id TEXT, turn_id TEXT,
    score INTEGER, comment TEXT, created_at TEXT);
"""


def connect(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


@contextmanager
def session(path: Path):
    conn = connect(path)
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def _next_id(conn: sqlite3.Connection, table: str, col: str, prefix: str) -> str:
    n = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] + 1
    return f"{prefix}-{1000 + n}"


def create_ticket(path: Path, customer_id: str, order_id: str | None, category: str,
                  priority: str, summary: str, thread_id: str | None = None) -> dict:
    with session(path) as c:
        tid = _next_id(c, "tickets", "ticket_id", "TCK")
        now = date.today().isoformat()
        c.execute("INSERT INTO tickets VALUES (?,?,?,?,?,?,?,?,?)",
                  (tid, customer_id, order_id, category, priority, summary[:500], "open", now, thread_id))
    return {"ticket_id": tid, "priority": priority, "status": "open", "category": category}


def record_approval(path: Path, approval_id: str, thread_id: str, customer_id: str, payload: dict) -> None:
    with session(path) as c:
        c.execute("INSERT OR IGNORE INTO approvals VALUES (?,?,?,?,?,?,?,?)",
                  (approval_id, thread_id, customer_id, json.dumps(payload), "pending",
                   date.today().isoformat(), None, None))


def decide_approval(path: Path, approval_id: str, status: str, by: str) -> None:
    with session(path) as c:
        c.execute("UPDATE approvals SET status=?, decided_at=?, decided_by=? WHERE approval_id=?",
                  (status, date.today().isoformat(), by, approval_id))


def seed(path: Path, today: date | None = None) -> None:
    """Create a fresh database with realistic, fictional records."""
    today = today or date.today()
    d = lambda days: (today - timedelta(days=days)).isoformat()      # days ago
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    with session(path) as c:
        c.executescript(SCHEMA)
        c.executemany("INSERT INTO customers VALUES (?,?,?,?)", [
            ("C001", "Maya Chen", "maya.chen@example.com", "member"),
            ("C002", "Daniel Okafor", "d.okafor@example.com", "member"),
            ("C003", "Sofia Ramirez", "sofia.r@example.com", "guest"),
        ])
        c.executemany("INSERT INTO products VALUES (?,?,?,?,?)", [
            ("TENT-2P", "Ridgeline 2P Tent", 289.00, "tents", 0),
            ("JKT-RAIN-M", "Stormline Rain Jacket (M)", 149.00, "apparel", 0),
            ("STOVE-EMB", "Ember Camp Stove", 79.00, "cooking", 0),
            ("PACK-30L", "Trailhead 30L Pack", 119.00, "packs", 0),
            ("SOCK-MW", "Merino Hiking Socks", 18.00, "apparel", 0),
            ("BOOT-SUM-9", "Summit Hiking Boots (US 9)", 179.00, "footwear", 0),
            ("LANT-CLR", "Glowworm Lantern (Clearance, Final Sale)", 25.00, "lighting", 1),
        ])
        orders = [  # order_id, customer, placed (days ago), status, method, shipping paid, items
            ("KO-10421", "C001", 16, "delivered", "standard", 0.0, [("JKT-RAIN-M", 1, 149.00)]),
            ("KO-10388", "C001", 52, "delivered", "standard", 6.95, [("SOCK-MW", 2, 18.00)]),
            ("KO-10530", "C001", 0, "processing", "expedited", 18.00, [("PACK-30L", 1, 119.00)]),
            ("KO-10502", "C002", 12, "in_transit", "standard", 0.0, [("TENT-2P", 1, 289.00)]),
            ("KO-10515", "C002", 3, "in_transit", "expedited", 18.00, [("BOOT-SUM-9", 1, 179.00)]),
            ("KO-10476", "C003", 7, "delivered", "standard", 6.95, [("STOVE-EMB", 1, 79.00)]),
            ("KO-10490", "C003", 9, "delivered", "standard", 6.95, [("LANT-CLR", 1, 25.00)]),
        ]
        for oid, cid, placed, status, method, ship, items in orders:
            total = sum(q * p for _, q, p in items) + ship
            c.execute("INSERT INTO orders VALUES (?,?,?,?,?,?,?)", (oid, cid, d(placed), status, method, ship, total))
            c.executemany("INSERT INTO order_items VALUES (?,?,?,?)", [(oid, s, q, p) for s, q, p in items])
        c.executemany("INSERT INTO shipments VALUES (?,?,?,?,?,?,?)", [
            ("KO-10421", "UPS", "1Z84K2A10421", d(15), d(11), d(12), "delivered"),
            ("KO-10388", "USPS", "9400110210388", d(51), d(46), d(45), "delivered"),
            ("KO-10502", "FedEx", "7712 5410 2502", d(11), d(6), None, "in_transit"),
            ("KO-10515", "UPS", "1Z84K2A10515", d(2), (today + timedelta(days=0)).isoformat(), None, "in_transit"),
            ("KO-10476", "UPS", "1Z84K2A10476", d(6), d(2), d(2), "delivered"),
            ("KO-10490", "USPS", "9400110210490", d(8), d(4), d(5), "delivered"),
        ])
        c.executemany("INSERT INTO shipment_events VALUES (?,?,?,?)", [
            ("KO-10502", d(11), "Boulder, CO", "Picked up by FedEx"),
            ("KO-10502", d(9), "Denver, CO", "Arrived at FedEx hub"),
            ("KO-10502", d(7), "Denver, CO", "Delay: severe weather, I-70 closed"),
            ("KO-10502", d(3), "Denver, CO", "Still at hub: awaiting outbound trailer"),
            ("KO-10515", d(2), "Boulder, CO", "Picked up by UPS"),
            ("KO-10515", d(1), "Salt Lake City, UT", "In transit"),
            ("KO-10476", d(6), "Boulder, CO", "Picked up by UPS"),
            ("KO-10476", d(2), "Austin, TX", "Delivered, left at front door"),
        ])
