SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}

MISSING = ["", "NA", "null", "None"]


def is_missing(value):
    return str(value).strip() in MISSING


def safe_int(value):
    try:
        return int(value)
    except (ValueError, TypeError):
        return None


def safe_float(value):
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


def validate_record(record, schema):
    problems = []
    for field, rules in schema.items():
        value = record.get(field, "")

        if is_missing(value):
            if rules.get("required"):
                problems.append((field, "required"))
            continue

        if rules["type"] == "int":
            number = safe_int(value)
        elif rules["type"] == "float":
            number = safe_float(value)
        else:
            number = value

        if number is None:
            problems.append((field, "type"))
            continue

        if "min" in rules and number < rules["min"]:
            problems.append((field, "min"))
        if "max" in rules and number > rules["max"]:
            problems.append((field, "max"))
        if "allowed" in rules and number not in rules["allowed"]:
            problems.append((field, "allowed"))
    return problems
