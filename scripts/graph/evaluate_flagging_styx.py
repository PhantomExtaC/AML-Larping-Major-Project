"""T9 evaluation: flag accounts on the Styx sample and compare with the injected scenarios."""
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import polars as pl

from backend.services.graph.case_graph import build_case_graph
from backend.services.investigation.flagging import RULE_VERSION, flag_accounts, precision_recall
from backend.services.investigation.temporal_graph_store import TemporalGraphStore

SAMPLE = Path("fixtures/styx/styx_sample_v0")


def iso(epoch: int) -> str:
    return datetime.fromtimestamp(epoch, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")


tx = pl.read_parquet(SAMPLE / "transactions.parquet")
truth = pl.read_parquet(SAMPLE / "truth.parquet", columns=["transaction_id", "is_laundering", "scenario_id", "typology"])
rows = tx.join(truth, on="transaction_id").sort("timestamp_epoch", "transaction_id").to_dicts()

events = [SimpleNamespace(
    transaction_id=r["transaction_id"], timestamp=iso(r["timestamp_epoch"]),
    sender_id=f"{r['from_bank']}::{r['from_account']}", receiver_id=f"{r['to_bank']}::{r['to_account']}",
    amount_paid=r["amount_sent_minor"] / 100, payment_currency=r["currency_sent"]) for r in rows]

# The detector sees only transactions. Truth is used afterwards, to score it.
store = TemporalGraphStore()
store.add_events(events)
accounts = sorted({a for e in events for a in (e.sender_id, e.receiver_id)})
graph = build_case_graph(store, "styx-sample", accounts, iso(rows[-1]["timestamp_epoch"] + 1),
                         hops=1, max_nodes=len(accounts), lookback_days=60, neighbor_cap=100_000)
assert not graph["truncated"]
flagged = flag_accounts(graph)

scenarios: dict = {}
for r, e in zip(rows, events):
    if r["is_laundering"]:
        scenarios.setdefault((r["scenario_id"], r["typology"]), set()).update((e.sender_id, e.receiver_id))
injected = set().union(*scenarios.values())
overall = precision_recall(flagged, injected)
found = {f["account"] for f in flagged}

lines = [
    "# Account flagging on the Styx sample", "",
    f"Rule version {RULE_VERSION}. Sample: {len(events)} transactions, {len(accounts)} accounts, synthetic.",
    "The whole sample is examined afterwards (not live). Thresholds were set before this run and not tuned on it.", "",
    f"- Flagged accounts: {len(found)}",
    f"- Accounts in injected scenarios: {len(injected)} ({len(injected) / len(accounts):.1%} of all accounts)",
    f"- Precision: {overall['precision']:.3f}" if found else "- Precision: no accounts flagged",
    f"- Recall: {overall['recall']:.3f}", "",
    "| Scenario | Typology | Accounts | Flagged | Missed |", "|---|---|---|---|---|",
]
for (scenario, typology), members in sorted(scenarios.items()):
    lines.append(f"| {scenario} | {typology} | {len(members)} | {len(members & found)} | {len(members - found)} |")

lines += ["", "| Reason | Accounts flagged | Of them in a scenario |", "|---|---|---|"]
for reason in ("cycle", "fan_in", "fan_out", "rapid_pass_through"):
    having = {f["account"] for f in flagged if reason in f["reason_codes"]}
    lines.append(f"| {reason} | {len(having)} | {len(having & injected)} |")
lines += ["", "Missed accounts are those with none of the four patterns.",
          "One small sample, so these figures should not be generalised."]

out = Path("docs/experiments/graph/styx_flagging_evaluation.md")
out.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
