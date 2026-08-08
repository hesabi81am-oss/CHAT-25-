from __future__ import annotations

import itertools
import math
import re
import unicodedata
from dataclasses import dataclass
from typing import Any


_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")


def normalize_cargo_text(value: str) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).translate(_DIGITS)
    text = text.translate(str.maketrans({"ي": "ی", "ك": "ک"}))
    return re.sub(r"\s+", " ", text).strip()


def is_cargo_request(value: str) -> bool:
    """Return True only for an actual cargo-fit/check request.

    Vehicle names by themselves are *not* cargo intent.  This is important because
    ordinary chat questions such as "کنسلی نیسان چقدره؟" or "قیمت پیکان"
    must stay in the chat/training knowledge path instead of being redirected to
    the cargo calculator.  Cargo intent requires either an explicit fit phrase or
    a combination of cargo action + vehicle/load evidence.
    """
    text = normalize_cargo_text(value).lower()

    explicit_fit_phrases = (
        "بررسی بار",
        "جا میشه", "جا می‌شود", "جا میشود", "جا نمی‌شه", "جا نمیشه", "جا نمی‌شود",
        "جا میگیره", "جا می‌گیره", "جا می‌گیرد",
        "بیرون میزنه", "بیرون می‌زنه", "بیرون می‌زند",
        "بیرون نمی‌زنه", "بیرون نمیزنه",
    )
    if any(phrase in text for phrase in explicit_fit_phrases):
        return True

    tokens = set(re.findall(r"[\w‌]+", text, flags=re.UNICODE))
    vehicle_tokens = {"ماشین", "خودرو", "پیکان", "نیسان", "وانت", "خاور", "کامیون"}
    load_tokens = {
        "بار", "جعبه", "کارتن", "لوله", "میز", "سینی", "کابل", "وال", "پست",
        "تیرآهن", "پروفیل", "ورق", "پالت", "بسته", "کالا",
    }
    action_tokens = {"بارگیری", "حمل", "چیدمان", "چیدن", "مهاربندی", "گنجایش", "ظرفیت"}
    measurement_tokens = {"ابعاد", "ارتفاع", "عرض", "طول", "وزن", "کیلو", "کیلوگرم", "تناژ", "متر", "سانت"}

    has_vehicle = bool(tokens & vehicle_tokens)
    has_load = bool(tokens & load_tokens)
    has_action = bool(tokens & action_tokens)
    has_measurement = bool(tokens & measurement_tokens) or bool(re.search(r"\d", text))

    # Examples that should match: "حمل 20 کارتن با نیسان",
    # "ظرفیت نیسان برای 2 تن لوله".  A vehicle name plus a policy/price term
    # does not match and remains in ordinary chat.
    return (has_action and (has_vehicle or has_load)) or (has_vehicle and has_load and has_measurement)


@dataclass(frozen=True)
class CargoItem:
    name: str
    count: int
    length_cm: float
    width_cm: float
    height_cm: float
    weight_kg: float | None = None
    rotatable: bool = True


def _orientations(length: float, width: float, height: float, rotatable: bool = True) -> list[tuple[float, float, float]]:
    base = (float(length), float(width), float(height))
    return sorted(set(itertools.permutations(base))) if rotatable else [base]


def box_capacity(vehicle: tuple[float, float, float], item: CargoItem) -> dict[str, Any]:
    best_count = 0
    best_orientation = (item.length_cm, item.width_cm, item.height_cm)
    best_grid = (0, 0, 0)
    for a, b, c in _orientations(item.length_cm, item.width_cm, item.height_cm, item.rotatable):
        grid = (math.floor(vehicle[0] / a), math.floor(vehicle[1] / b), math.floor(vehicle[2] / c))
        capacity = grid[0] * grid[1] * grid[2]
        if capacity > best_count:
            best_count, best_orientation, best_grid = capacity, (a, b, c), grid
    return {"capacity": best_count, "orientation": best_orientation, "grid": best_grid}


def calculate_cargo_fit(
    vehicle: dict[str, Any],
    items: list[dict[str, Any]],
) -> dict[str, Any]:
    vl = float(vehicle["length_cm"])
    vw = float(vehicle["width_cm"])
    vh = float(vehicle["height_cm"])
    if min(vl, vw, vh) <= 0:
        raise ValueError("ابعاد خودرو باید بزرگ‌تر از صفر باشد.")
    vehicle_volume = vl * vw * vh
    max_weight = float(vehicle["max_weight_kg"]) if vehicle.get("max_weight_kg") not in (None, "") else None
    total_volume = 0.0
    total_weight = 0.0
    has_all_weights = True
    results: list[dict[str, Any]] = []
    rear_overhang = side_overhang = height_overflow = 0.0
    dimension_fit = True

    for raw in items:
        item = CargoItem(
            name=str(raw.get("name") or "بار").strip()[:100],
            count=max(1, int(raw.get("count") or 1)),
            length_cm=float(raw["length_cm"]),
            width_cm=float(raw["width_cm"]),
            height_cm=float(raw["height_cm"]),
            weight_kg=float(raw["weight_kg"]) if raw.get("weight_kg") not in (None, "") else None,
            rotatable=bool(raw.get("rotatable", True)),
        )
        if min(item.length_cm, item.width_cm, item.height_cm) <= 0:
            raise ValueError(f"ابعاد «{item.name}» باید بزرگ‌تر از صفر باشد.")
        capacity = box_capacity((vl, vw, vh), item)
        fits_by_grid = capacity["capacity"] >= item.count
        item_volume = item.length_cm * item.width_cm * item.height_cm * item.count
        total_volume += item_volume
        if item.weight_kg is None:
            has_all_weights = False
        else:
            total_weight += item.weight_kg * item.count

        # Minimum overflow after testing every legal orientation. Rear overhang is
        # preferred to unsafe side/height overflow when an item is longer than the bed.
        overflow_options = []
        for a, b, c in _orientations(item.length_cm, item.width_cm, item.height_cm, item.rotatable):
            overflow_options.append((max(0.0, a - vl), max(0.0, b - vw), max(0.0, c - vh), a, b, c))
        overflow = min(overflow_options, key=lambda x: (x[1] + x[2], x[0], x[1], x[2]))
        rear_overhang = max(rear_overhang, overflow[0])
        side_overhang = max(side_overhang, overflow[1])
        height_overflow = max(height_overflow, overflow[2])
        if not fits_by_grid:
            dimension_fit = False
        results.append(
            {
                "name": item.name,
                "requested_count": item.count,
                "capacity": int(capacity["capacity"]),
                "fits": fits_by_grid,
                "orientation": [round(x, 2) for x in capacity["orientation"]],
                "grid": list(capacity["grid"]),
                "rear_overhang_cm": round(overflow[0], 2),
                "side_overhang_cm": round(overflow[1], 2),
                "height_overflow_cm": round(overflow[2], 2),
            }
        )

    volume_fit = total_volume <= vehicle_volume + 1e-6
    weight_fit = None if max_weight is None or not has_all_weights else total_weight <= max_weight
    fits = dimension_fit and volume_fit and weight_fit is not False
    warnings: list[str] = []
    if len(items) > 1:
        warnings.append("در بار ترکیبی، نتیجه هندسی قطعی به شکل واقعی قطعات و امکان چیدمان آن‌ها وابسته است؛ حجم و محدودیت هر قطعه بررسی شده است.")
    if max_weight is not None and not has_all_weights:
        warnings.append("وزن همه اقلام وارد نشده است؛ ظرفیت وزنی خودرو قابل تأیید نیست.")
    if side_overhang > 0:
        warnings.append("بیرون‌زدگی از عرض، حتی در صورت امکان حجمی، ایمن تلقی نمی‌شود.")
    if height_overflow > 0:
        warnings.append("ارتفاع بار از ارتفاع مفید خودرو بیشتر است.")
    return {
        "fits": fits,
        "dimension_fit": dimension_fit,
        "volume_fit": volume_fit,
        "weight_fit": weight_fit,
        "vehicle_volume_cm3": round(vehicle_volume, 2),
        "cargo_volume_cm3": round(total_volume, 2),
        "volume_utilization_percent": round(total_volume / vehicle_volume * 100, 2),
        "total_weight_kg": round(total_weight, 2) if has_all_weights else None,
        "rear_overhang_cm": round(rear_overhang, 2),
        "side_overhang_cm": round(side_overhang, 2),
        "height_overflow_cm": round(height_overflow, 2),
        "items": results,
        "warnings": warnings,
    }


def format_cargo_result(result: dict[str, Any]) -> str:
    status = "بار با اطلاعات واردشده داخل خودرو جا می‌شود." if result["fits"] else "بار با چیدمان و محدودیت‌های واردشده به‌طور کامل داخل خودرو جا نمی‌شود."
    lines = [status]
    for item in result["items"]:
        grid = "×".join(str(x) for x in item["grid"])
        lines.append(
            f"{item['name']}: ظرفیت هندسی {item['capacity']} عدد (چیدمان {grid})؛ تعداد درخواستی {item['requested_count']} عدد."
        )
    lines.append(f"اشغال حجمی تقریبی: {result['volume_utilization_percent']}٪.")
    if result["rear_overhang_cm"] > 0:
        lines.append(f"بیرون‌زدگی حداقل از پشت: {result['rear_overhang_cm']} سانتی‌متر.")
    if result["side_overhang_cm"] > 0:
        lines.append(f"بیرون‌زدگی حداقل از عرض: {result['side_overhang_cm']} سانتی‌متر.")
    if result["height_overflow_cm"] > 0:
        lines.append(f"بالاتر از ارتفاع مفید خودرو: {result['height_overflow_cm']} سانتی‌متر.")
    if result.get("weight_fit") is False:
        lines.append("وزن بار از ظرفیت وزنی اعلام‌شده خودرو بیشتر است.")
    lines.extend(result.get("warnings") or [])
    return "\n".join(lines)
