import asyncio

import pytest

from backend.core.schemas import TransactionScoredMessage
from backend.services.pipeline.event_bus import (
    EventBus,
    SubscriptionClosed,
)


def make_message(transaction_id):
    return TransactionScoredMessage(
        timestamp="2027-01-01T00:00:00Z",
        transaction_id=transaction_id,
        risk_score=0.95,
        decision="monitor",
    )


def test_multiple_subscribers_receive_messages():
    bus = EventBus()

    first = bus.subscribe()
    second = bus.subscribe()

    message = make_message(1)

    assert bus.publish(message) == 2

    assert first.receive_nowait() == message
    assert second.receive_nowait() == message

    assert bus.subscriber_count == 2


def test_fifo_order():
    bus = EventBus(max_pending=5)
    subscription = bus.subscribe()

    for transaction_id in range(1, 6):
        bus.publish(make_message(transaction_id))

    received = [
        subscription.receive_nowait().transaction_id
        for _ in range(5)
    ]

    assert received == [1, 2, 3, 4, 5]


def test_drop_oldest_on_overflow():
    bus = EventBus(max_pending=2)
    subscription = bus.subscribe()

    for transaction_id in range(1, 5):
        bus.publish(make_message(transaction_id))

    assert subscription.pending == 2
    assert subscription.dropped_messages == 2
    assert bus.dropped_messages == 2

    assert subscription.receive_nowait().transaction_id == 3
    assert subscription.receive_nowait().transaction_id == 4


def test_slow_subscriber_does_not_block_fast_subscriber():
    bus = EventBus()

    slow = bus.subscribe(max_pending=2)
    fast = bus.subscribe(max_pending=10)

    for transaction_id in range(1, 6):
        bus.publish(make_message(transaction_id))

        assert (
            fast.receive_nowait().transaction_id
            == transaction_id
        )

    assert fast.dropped_messages == 0
    assert slow.dropped_messages == 3
    assert bus.published_messages == 5


def test_publish_without_subscribers():
    bus = EventBus()

    assert bus.publish(make_message(1)) == 0
    assert bus.published_messages == 1
    assert bus.dropped_messages == 0


def test_invalid_queue_capacity():
    with pytest.raises(ValueError):
        EventBus(max_pending=0)

    bus = EventBus()

    with pytest.raises(ValueError):
        bus.subscribe(max_pending=-1)


def test_subscriber_messages_are_isolated():
    bus = EventBus()

    first = bus.subscribe()
    second = bus.subscribe()

    original = make_message(1)

    bus.publish(original)

    received = first.receive_nowait()
    received.risk_score = 0.01

    assert second.receive_nowait().risk_score == 0.95
    assert original.risk_score == 0.95


@pytest.mark.asyncio
async def test_unsubscribe_wakes_waiting_consumer():
    bus = EventBus()
    subscription = bus.subscribe()

    waiter = asyncio.create_task(
        subscription.receive()
    )

    await asyncio.sleep(0)

    bus.unsubscribe(subscription)

    with pytest.raises(SubscriptionClosed):
        await asyncio.wait_for(waiter, timeout=1.0)

    assert bus.subscriber_count == 0
    assert subscription.closed
    assert bus.publish(make_message(1)) == 0
