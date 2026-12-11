"""Customer service tools over SQLite.

Each tool is a LangChain tool. Identity never comes from the model
tool node passes the signed-in customer through RunnableConfig
(`configurable.user_groups = ["customer:C001"]`), and every tool checks ownership.
Business rules here implement the policy PDFs and return the policy section IDs
they apply, so the answer can cite the rule the tool used.
"""
from __future__ import annotations
from datetime import date, timedelta
from typing import Literal

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from . import db
from .config import SETTINGS

RETURN_WINDOW_DAYS, DAMAGE_REPORT_DAYS, LABEL_FEE = 30, 14, 7.95

# read tools run directly, reversible writes run and are logged,
# irreversible tools pause the graph with interrupt() until a human approves.
TIERS = {
    "list_my_orders": "read", 
    "get_order_details": "read", 
    "track_shipment": "read",
    "check_return_eligibility": "read", 
    "create_support_ticket": "write_reversible",
    "request_refund": "irreversible"
}


class ToolError(ValueError):
    """Raised for bad arguments; tool node turns it into BAD_ARGUMENTS for the model."""
    pass


def _customer(config: RunnableConfig | None) -> str:
    groups = ((config or {}).get("configurable") or {}).get("user_groups") or []
    ids = [g.split(":", 1)[1] for g in groups if g.startswith("customer:")]
    if not ids:
        raise PermissionError("no signed-in customer")
    return ids[0]


def _today() -> date:
    return date.today()


def business_days_between(start: date, end: date) -> int:
    """Business days after `start` up to and including `end` (Mon-Fri)."""
    if end <= start:
        return 0
    days, d = 0, start
    while d < end:
        d += timedelta(days=1)
        if d.weekday() < 5:
            days += 1
    return days


def _order(conn, order_id: str, customer_id: str) -> dict:
    row = conn.execute("SELECT * FROM orders WHERE order_id = ?", (order_id.strip().upper(),)).fetchone()
    if row is None or row["customer_id"] != customer_id:
        # Same answer for "missing" and "not yours", so the tool cannot be used to probe other orders.
        raise ToolError(f"order {order_id} not found for this account")
    return dict(row)


def _items(conn, order_id: str) -> list[dict]:
    return [dict(r) | {"final_sale": bool(r["final_sale"])} for r in conn.execute(
        "SELECT i.sku, p.name, i.qty, i.unit_price, p.final_sale FROM order_items i JOIN products p USING (sku) "
        "WHERE i.order_id = ?", (order_id,))]


@tool
def list_my_orders(config: RunnableConfig) -> dict:
    """List the signed-in customer's orders, newest first. Use when the customer did not give an order number."""
    customer_id = _customer(config)
    with db.connect(SETTINGS.db_path) as conn:
        rows = conn.execute("SELECT order_id, placed_on, status, total FROM orders WHERE customer_id = ? "
                            "ORDER BY placed_on DESC", (customer_id,)).fetchall()
        return {"orders": [dict(r) | {"items": [i["name"] for i in _items(conn, r["order_id"])]} for r in rows]}


@tool
def get_order_details(order_id: str, config: RunnableConfig) -> dict:
        """Get items, prices, status and shipping method for one order, e.g. KO-10421."""
        cid = _customer(config)
        with db.session(SETTINGS.db_path) as c:
            o = _order(c, order_id, cid)
            return {"order": o, "items": _items(c, o["order_id"])}


@tool
def track_shipment(order_id: str, config: RunnableConfig) -> dict:
    """Get carrier, tracking events, promised date, delivery date and how many business days late a shipment is."""
    cid = _customer(config)
    with db.session(SETTINGS.db_path) as c:
        o = _order(c, order_id, cid)
        s = c.execute("SELECT * FROM shipments WHERE order_id = ?", (o["order_id"],)).fetchone()
        if s is None:
            return {"order_id": o["order_id"], "status": o["status"], "shipped": False,
                    "note": "The order has not shipped yet.", "policy": ["POL-SHP-2026#s1"]}
        ev = [dict(r) for r in c.execute("SELECT at, location, event FROM shipment_events WHERE order_id = ? "
                                         "ORDER BY at", (o["order_id"],))]

        s = dict(s)
        promised = date.fromisoformat(s["promised_on"])
        arrived = date.fromisoformat(s["delivered_on"]) if s["delivered_on"] else None
        late = business_days_between(promised, arrived or _today())
        out = {"order_id": o["order_id"], "carrier": s["carrier"], "tracking_no": s["tracking_no"],
                "status": s["status"], "shipping_method": o["shipping_method"], "shipped_on": s["shipped_on"],
                "promised_on": s["promised_on"], "delivered_on": s["delivered_on"], "events": ev,
                "business_days_late": late, "is_delayed": late > 0}

        if late > 0:
            out["policy"] = ["POL-SHP-2026#s4"]
            out["options_by_policy"] = ("carrier trace available" if late >= 3 else "wait for next tracking update")
            if late >= 5:
                out["options_by_policy"] = "free replacement or full refund including shipping"
        return out


@tool
def check_return_eligibility(order_id: str, sku: str | None = None,
                             reason: Literal["standard", "damaged"] = "standard",
                             config: RunnableConfig = None) -> dict:
    """Check if items in an order can be returned. reason='damaged' applies the damaged-item rules."""
    cid = _customer(config)
    with db.session(SETTINGS.db_path) as c:
        o = _order(c, order_id, cid)
        items = _items(c, o["order_id"])
        s = c.execute("SELECT delivered_on FROM shipments WHERE order_id = ?", (o["order_id"],)).fetchone()
    if sku:
        items = [i for i in items if i["sku"].upper() == sku.strip().upper()]
        if not items:
            raise ToolError(f"sku {sku} is not in order {order_id}")
    if not s or not s["delivered_on"]:
        return {"order_id": o["order_id"], "eligible": False, "code": "NOT_DELIVERED",
                "detail": "Returns start after delivery.", "policy": ["POL-RET-2026#s1"]}
    delivered = date.fromisoformat(s["delivered_on"])
    age = (_today() - delivered).days
    results = []
    for it in items:
        if reason == "damaged":
            ok = age <= DAMAGE_REPORT_DAYS
            results.append({"sku": it["sku"], "name": it["name"], "eligible": ok,
                            "code": "DAMAGE_REPORT_OK" if ok else "DAMAGE_REPORT_LATE",
                            "days_since_delivery": age, "report_by": (delivered + timedelta(DAMAGE_REPORT_DAYS)).isoformat(),
                            "label_fee": 0.0, "keep_item": it["unit_price"] < 50,
                            "needs_specialist_review": True, "policy": ["POL-DMG-2026#s1", "POL-DMG-2026#s2",
                                                                        "POL-DMG-2026#s3"]})
        elif it["final_sale"]:
            results.append({"sku": it["sku"], "name": it["name"], "eligible": False, "code": "FINAL_SALE",
                            "policy": ["POL-RET-2026#s2"]})
        else:
            ok = age <= RETURN_WINDOW_DAYS
            results.append({"sku": it["sku"], "name": it["name"], "eligible": ok,
                            "code": "IN_WINDOW" if ok else "WINDOW_EXPIRED", "days_since_delivery": age,
                            "return_by": (delivered + timedelta(RETURN_WINDOW_DAYS)).isoformat(),
                            "label_fee": LABEL_FEE if ok else None, "policy": ["POL-RET-2026#s1", "POL-RET-2026#s3"]})
    return {"order_id": o["order_id"], "delivered_on": s["delivered_on"], "items": results}
    

@tool
def create_support_ticket(category: Literal["carrier_trace", "damage_claim", "return", "refund", "warranty",
                                            "human_handoff", "other"],
                          summary: str, order_id: str | None = None,
                          priority: Literal["normal", "high"] = "normal", config: RunnableConfig = None) -> dict:
    """Open a support ticket for a Customer Care specialist. Use priority='high' for damage, safety, or handoff."""
    cid = _customer(config)
    if order_id:
        with db.session(SETTINGS.db_path) as c:
            _order(c, order_id, cid)
    thread = ((config or {}).get("configurable") or {}).get("thread_id")
    return db.create_ticket(SETTINGS.db_path, cid, order_id, category, priority, summary, thread)


@tool
def request_refund(order_id: str, sku: str, amount: float, reason: Literal["standard", "damaged", "late_delivery"],
                   config: RunnableConfig = None) -> dict:
    """Submit a refund for one item. Irreversible: the graph pauses for a specialist's approval before this runs."""
    cid = _customer(config)
    with db.session(SETTINGS.db_path) as c:
        o = _order(c, order_id, cid)
        item = next((i for i in _items(c, o["order_id"]) if i["sku"].upper() == sku.strip().upper()), None)
        if item is None:
            raise ToolError(f"sku {sku} is not in order {order_id}")
        cap = item["unit_price"] * item["qty"] + (o["shipping_paid"] if reason in ("damaged", "late_delivery") else 0)
        if amount <= 0 or amount > cap + 0.005:
            raise ToolError(f"amount must be between 0 and {cap:.2f}")
        rid = db._next_id(c, "refunds", "refund_id", "RF")
        c.execute("INSERT INTO refunds VALUES (?,?,?,?,?,?,?)",
                    (rid, o["order_id"], item["sku"], round(amount, 2), reason, "approved", _today().isoformat()))
    return {"refund_id": rid, "status": "approved", "amount": round(amount, 2),
                    "posting_time": "5 to 7 business days after approval", "policy": ["POL-RET-2026#s4", "POL-RET-2026#s6"]}
        

ALL_TOOLS = [list_my_orders, get_order_details, track_shipment, check_return_eligibility,
             create_support_ticket, request_refund]
    