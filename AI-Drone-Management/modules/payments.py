"""Payments for customer orders: Telebirr / CBE Birr QR codes and cash on delivery.

IMPORTANT: this is a SIMULATED payment rail for demos. `start()` creates a pending payment with a QR token,
`confirm()` plays the role of the wallet provider's callback. To go live, replace `confirm()` with a webhook
handler that verifies the provider's signature (Telebirr / CBE Birr merchant API) before calling `_mark_paid()`.
"""
import io
import random
import secrets

from database.db import execute, log_event, rows

METHODS = {"telebirr": {"en": "Telebirr", "am": "ቴሌብር"}, "cbebirr": {"en": "CBE Birr", "am": "ሲቢኢ ብር"},
           "cod": {"en": "Cash on delivery", "am": "ሲደርስ በጥሬ ገንዘብ"}}


def get_payment(order_id):
    r = rows("SELECT * FROM payments WHERE mission_id=? ORDER BY id DESC LIMIT 1", (int(order_id),))
    return r[0] if r else None


def start(order_id, method):
    """Create (or switch) the pending QR payment for an order awaiting payment."""
    m = rows("SELECT * FROM missions WHERE id=?", (int(order_id),))[0]
    p = get_payment(order_id)
    if p and p["status"] == "Pending":
        execute("UPDATE payments SET method=? WHERE id=?", (method, p["id"]))
    elif not p:
        execute("INSERT INTO payments(mission_id,method,token,amount) VALUES(?,?,?,?)",
                (int(order_id), method, secrets.token_urlsafe(9), m["price"]))
    execute("UPDATE missions SET pay_method=? WHERE id=?", (method, int(order_id)))
    return get_payment(order_id)


def qr_png(order_id):
    """PNG bytes of the payment QR (payload identifies the wallet, merchant, amount and token)."""
    import segno
    p = get_payment(order_id)
    payload = f"{p['method']}://pay?merchant=SKYDELIVER&amount={p['amount']:.0f}&cur=ETB&ref={p['token']}"
    buf = io.BytesIO()
    segno.make(payload, error="m").save(buf, kind="png", scale=8, border=2)
    return buf.getvalue()


def _release(order_id):
    from modules import orders       # late import: orders <-> payments
    return orders.release_order(order_id)


def confirm(token, method=None, payer_phone="", pin=""):
    """Wallet callback: mark the payment as paid and dispatch the drone. Returns the order dict or {'error'}."""
    r = rows("SELECT * FROM payments WHERE token=?", (token,))
    if not r:
        return {"error": "unknown payment"}
    p = r[0]
    if p["status"] == "Paid":
        return {"error": "already paid"}
    if len(str(pin)) < 4 or not str(pin).isdigit():
        return {"error": "bad_pin"}
    ref = f"SKY-{p['mission_id']:05d}-{random.randint(1000, 9999)}"
    execute("UPDATE payments SET status='Paid', ref=?, payer_phone=?, method=COALESCE(?,method), paid_at=CURRENT_TIMESTAMP "
            "WHERE id=?", (ref, payer_phone, method, p["id"]))
    execute("UPDATE missions SET pay_status='Paid', pay_method=? WHERE id=?", (method or p["method"], p["mission_id"]))
    log_event("INFO", f"Payment received for order #{p['mission_id']} ({method or p['method']}, {ref})")
    return _release(p["mission_id"])


def choose_cod(order_id):
    """Customer pays cash on delivery: release the order right away."""
    p = get_payment(order_id)
    if p and p["status"] == "Pending":
        execute("UPDATE payments SET method='cod', status='COD' WHERE id=?", (p["id"],))
    elif not p:
        m = rows("SELECT price FROM missions WHERE id=?", (int(order_id),))[0]
        execute("INSERT INTO payments(mission_id,method,token,amount,status,ref) VALUES(?,?,?,?,?,?)",
                (int(order_id), "cod", secrets.token_urlsafe(9), m["price"], "COD", f"COD-{int(order_id):05d}"))
    execute("UPDATE missions SET pay_status='COD', pay_method='cod' WHERE id=?", (int(order_id),))
    log_event("INFO", f"Order #{order_id}: cash on delivery chosen")
    return _release(order_id)
