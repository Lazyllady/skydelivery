"""Customer profiles: name, phone, house number, city, neighborhood, delivery address and simulated GPS coordinates."""
from database.db import PLACES, execute, rows


def get(cid):
    r = rows("SELECT * FROM customers WHERE id=?", (int(cid),))
    return r[0] if r else None


def save_address(cid, house_number, city, neighborhood, address, lat=None, lon=None):
    """Store the delivery address. Coordinates default to the chosen neighborhood's coordinates (simulated geocoding)."""
    if (lat is None or lon is None) and neighborhood in PLACES:
        lat, lon = PLACES[neighborhood]
    if lat is not None and not (-90 <= float(lat) <= 90 and -180 <= float(lon) <= 180):
        raise ValueError("invalid coordinates")
    execute("UPDATE customers SET house_number=?,city=?,neighborhood=?,address=?,lat=?,lon=? WHERE id=?",
            (house_number.strip(), city, neighborhood, address.strip(), lat, lon, int(cid)))


def update_contact(cid, name, phone):
    execute("UPDATE customers SET name=?,phone=? WHERE id=?", (name.strip(), phone.strip(), int(cid)))
