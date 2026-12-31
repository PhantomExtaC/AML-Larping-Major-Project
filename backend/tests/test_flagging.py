from backend.services.investigation.flagging import flag_accounts, precision_recall

GRAPH = {"nodes": [{"id": "A", "reasons": ["cycle"]}, {"id": "B", "reasons": []}]}


def test_every_flagged_account_lists_its_reasons():
    flagged = flag_accounts(GRAPH, [{"account": "C", "code": "rule_x"}])

    assert flagged == [{"account": "A", "reason_codes": ["cycle"]}, {"account": "C", "reason_codes": ["rule_x"]}]


def test_misses_are_reported():
    result = precision_recall(flag_accounts(GRAPH), {"A", "B"})

    assert result == {"precision": 1.0, "recall": 0.5, "missed": ["B"]}
