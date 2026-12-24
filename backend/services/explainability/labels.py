import re

from backend.services.features.feature_contract import FeatureContract

WINDOWS = {"10m": "10 minutes", "1h": "1 hour", "6h": "6 hours", "24h": "24 hours", "3d": "3 days"}

PLAIN = {
    "amount_paid_log": "Amount paid (log scale)",
    "amount_received_log": "Amount received (log scale)",
    "is_currency_conversion": "Currency conversion",
    "is_self_transfer": "Transfer to own account",
    "hour": "Hour of day",
    "day_of_week": "Day of week",
    "day_of_month": "Day of month",
    "hour_sin": "Hour of day (cycle, sine)",
    "hour_cos": "Hour of day (cycle, cosine)",
    "day_of_week_sin": "Day of week (cycle, sine)",
    "day_of_week_cos": "Day of week (cycle, cosine)",
}

ACCOUNT = {
    "prior_activity_count": "earlier activity count",
    "observed_age_hours": "observed account age in hours",
    "seconds_since_previous_activity": "seconds since last activity",
    "has_no_prior_activity": "has no earlier activity",
    "is_new": "is new",
    "outgoing_prior_count": "earlier outgoing payments",
    "outgoing_seconds_since_previous": "seconds since last outgoing payment",
    "incoming_prior_count": "earlier incoming payments",
    "incoming_seconds_since_previous": "seconds since last incoming payment",
    "tx_count": "transactions",
    "amount_sum": "total amount",
    "unique_receivers": "different receivers",
    "unique_senders": "different senders",
    "recent_incoming_amount": "recent incoming amount",
    "recent_outgoing_amount": "recent outgoing amount",
    "amount_mean": "average amount",
    "amount_std": "amount spread",
    "amount_ratio_to_mean": "amount compared with average",
    "amount_zscore": "amount unusualness (z-score)",
    "inflow_outflow_ratio": "inflow to outflow ratio",
    "flow_balance": "flow balance",
    "pass_through_ratio": "pass-through ratio",
    "fund_retention": "funds retained",
}


def feature_label(name: str, overrides: dict, contract: FeatureContract) -> str | None:
    """Return a readable name, or None if the feature has none yet."""
    if name in overrides:
        return overrides[name]
    if name in PLAIN:
        return PLAIN[name]

    for source, value, column in contract.one_hot_features:
        if column == name:
            return f"{source.replace('_', ' ').capitalize()}: {value}"

    match = re.fullmatch(r"(sender|receiver)_(.+?)(?:_(10m|1h|6h|24h|3d))?", name)
    if not match:
        return None
    role, base, window = match.groups()
    if base not in ACCOUNT:
        return None
    suffix = f" ({WINDOWS[window]})" if window else ""
    return f"{role.capitalize()} {ACCOUNT[base]}{suffix}"
