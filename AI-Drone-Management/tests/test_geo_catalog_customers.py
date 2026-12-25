import pytest

from modules import catalog, customers, locations


def test_required_locations_have_valid_coordinates(db):
    need = ["Bole", "Addis Ababa (Piassa)", "Megenagna", "Kazanchis", "Mexico", "Adama", "Bishoftu", "Hawassa", "Dire Dawa", "Bulbula"]
    for n in need:
        assert n in db.PLACES, n
        lat, lon = db.PLACES[n]
        assert 3 <= lat <= 15 and 33 <= lon <= 48            # inside Ethiopia's bounding box


def test_add_place_and_invalid_coordinates(db):
    locations.add_place("Test Town", "Test City", 9.5, 38.5)
    assert "Test Town" in db.PLACES
    with pytest.raises(ValueError):
        locations.add_place("Nowhere", "X", 123, 38)


def test_catalog_has_all_categories_and_products(db):
    cats = {c["name"] for c in catalog.categories()}
    assert cats == {"Medicine", "Electronics", "Food", "General Packages"}
    names = {p["name"] for p in catalog.products()}
    for n in ["Paracetamol", "Antibiotics", "First-aid kit", "Medical supplies", "Smartphone", "Laptop", "Tablet", "Headphones",
              "Pizza", "Burgers", "Groceries", "Drinks", "Documents", "Clothes", "Books", "Other package"]:
        assert n in names, n
    for p in catalog.products():
        assert p["weight_kg"] > 0 and p["length_cm"] and p["width_cm"] and p["height_cm"]


def test_admin_can_add_edit_remove(db):
    cid = catalog.add_category("Pets")
    pid = catalog.add_product(cid, "Dog treats", 0.5, 20, 15, 10, "Dry", "", 30)
    catalog.update_product(pid, weight_kg=0.7)
    assert catalog.get_product(pid)["weight_kg"] == 0.7
    catalog.remove_product(pid)
    assert "Dog treats" not in {p["name"] for p in catalog.products()}


def test_handling_rules(db):
    pizza = next(p for p in catalog.products() if p["name"] == "Pizza")
    assert catalog.handling_check(pizza, wind_kmh=10, rain=False) is None
    assert catalog.handling_check(pizza, wind_kmh=30, rain=False) == "handling_wind"
    assert catalog.handling_check({"length_cm": 90, "width_cm": 10, "height_cm": 10, "max_wind_kmh": 35}, 5, False) == "too_large"
    abx = next(p for p in catalog.products() if p["name"] == "Antibiotics")
    assert catalog.handling_check(abx, 10, True) == "handling_rain"


def test_customer_address_is_stored_separately(db):
    from modules import orders
    c = orders.get_or_create_customer("Abebe Kebede", "0911000000")
    customers.save_address(c["id"], "House 125", "Addis Ababa", "Bulbula", "Near the church")
    r = customers.get(c["id"])
    assert (r["name"], r["phone"], r["house_number"], r["city"], r["neighborhood"]) == \
           ("Abebe Kebede", "0911000000", "House 125", "Addis Ababa", "Bulbula")
    assert (r["lat"], r["lon"]) == db.PLACES["Bulbula"]
    customers.save_address(c["id"], "House 7", "Addis Ababa", "Bole", "New address")      # update
    assert customers.get(c["id"])["house_number"] == "House 7"
