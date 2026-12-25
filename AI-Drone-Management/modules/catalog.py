"""Product catalog: categories and products with weight, dimensions and handling rules."""
from database.db import BAY_CM, df, execute, get_setting, rows


def categories(active_only=True):
    return rows("SELECT * FROM categories" + (" WHERE active=1" if active_only else "") + " ORDER BY name")


def products(category=None, active_only=True):
    q = "SELECT p.*, c.name AS category FROM products p JOIN categories c ON c.id=p.category_id WHERE 1=1"
    args = []
    if active_only:
        q += " AND p.active=1 AND c.active=1"
    if category:
        q += " AND c.name=?"
        args.append(category)
    return rows(q + " ORDER BY c.name, p.name", tuple(args))


def get_product(pid):
    r = rows("SELECT p.*, c.name AS category FROM products p JOIN categories c ON c.id=p.category_id WHERE p.id=?", (int(pid),))
    return r[0] if r else None


def add_category(name):
    return execute("INSERT INTO categories(name) VALUES(?)", (name.strip(),))


def rename_category(cid, name):
    execute("UPDATE categories SET name=? WHERE id=?", (name.strip(), int(cid)))


def remove_category(cid):
    """Soft-remove: the category and its products disappear from ordering but old orders keep their data."""
    execute("UPDATE categories SET active=0 WHERE id=?", (int(cid),))


def add_product(category_id, name, weight_kg, length_cm=None, width_cm=None, height_cm=None, requirements="",
                restrictions="", max_wind_kmh=35, fragile=0):
    return execute("INSERT INTO products(category_id,name,weight_kg,length_cm,width_cm,height_cm,requirements,restrictions,"
                   "max_wind_kmh,fragile) VALUES(?,?,?,?,?,?,?,?,?,?)",
                   (int(category_id), name.strip(), float(weight_kg), length_cm, width_cm, height_cm, requirements, restrictions,
                    float(max_wind_kmh), int(bool(fragile))))


def update_product(pid, **fields):
    allowed = {"category_id", "name", "weight_kg", "length_cm", "width_cm", "height_cm", "requirements", "restrictions",
               "max_wind_kmh", "fragile", "active"}
    f = {k: v for k, v in fields.items() if k in allowed}
    if f:
        execute("UPDATE products SET " + ",".join(f"{k}=?" for k in f) + " WHERE id=?", (*f.values(), int(pid)))


def remove_product(pid):
    execute("UPDATE products SET active=0 WHERE id=?", (int(pid),))


def handling_check(product, wind_kmh=None, rain=None):
    """Reason code if this product can NOT be flown right now, else None. Codes: too_large, handling_wind, handling_rain."""
    dims = sorted([product.get("length_cm") or 0, product.get("width_cm") or 0, product.get("height_cm") or 0], reverse=True)
    bay = sorted(BAY_CM, reverse=True)
    if any(d > b for d, b in zip(dims, bay)):
        return "too_large"
    wind = float(get_setting("wind_kmh", 10)) if wind_kmh is None else wind_kmh
    rain = (get_setting("rain", "0") == "1") if rain is None else rain
    if wind > (product.get("max_wind_kmh") or 35):
        return "handling_wind"
    if rain and "rain" in (product.get("restrictions") or "").lower():
        return "handling_rain"
    return None
