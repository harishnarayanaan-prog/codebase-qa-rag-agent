"""Invoice line-item aggregation, tax rounding, and proration helpers."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal


@dataclass(frozen=True)
class LineCharge:
    description: str
    unit_cents: int
    quantity: int


def compute_prorated_charge(
    monthly_cents: int,
    active_days: int,
    days_in_cycle: int,
) -> int:
    """Calculate mid-cycle subscription cost rounded to nearest cent."""
    if days_in_cycle <= 0 or active_days < 0:
        raise ValueError("Invalid billing cycle bounds")
    ratio = Decimal(active_days) / Decimal(days_in_cycle)
    amount = (Decimal(monthly_cents) * ratio).quantize(Decimal("1"), rounding=ROUND_HALF_UP)
    return int(amount)


def summarize_ledger(items: list[LineCharge], tax_rate_bps: int = 0) -> dict[str, int]:
    """Sum subtotal and basis-point tax into integer cents."""
    subtotal = sum(item.unit_cents * item.quantity for item in items)
    tax = int(
        (Decimal(subtotal) * Decimal(tax_rate_bps) / Decimal(10000)).quantize(
            Decimal("1"), rounding=ROUND_HALF_UP
        )
    )
    return {"subtotal_cents": subtotal, "tax_cents": tax, "total_cents": subtotal + tax}
