import asyncio

from backend.core.schemas import StreamMessage


class SubscriptionClosed(RuntimeError):
    """The event bus subscription has been closed."""


class Subscription:
    """One bounded message queue for one consumer."""

    def __init__(self, max_pending: int):
        self._queue: asyncio.Queue[StreamMessage | None] = (
            asyncio.Queue(maxsize=max_pending)
        )

        self.dropped_messages = 0
        self.closed = False

    @property
    def pending(self) -> int:
        if self.closed:
            return 0

        return self._queue.qsize()

    def _offer(self, message: StreamMessage) -> bool:
        if self.closed:
            return False

        copy = message.model_copy(deep=True)

        dropped = False

        if self._queue.full():
            self._queue.get_nowait()
            self._queue.task_done()

            self.dropped_messages += 1
            dropped = True

        self._queue.put_nowait(copy)

        return dropped

    async def receive(self) -> StreamMessage:
        if self.closed:
            raise SubscriptionClosed("Subscription is closed.")

        message = await self._queue.get()

        self._queue.task_done()

        if message is None:
            raise SubscriptionClosed("Subscription is closed.")

        return message

    def receive_nowait(self) -> StreamMessage:
        if self.closed:
            raise SubscriptionClosed("Subscription is closed.")

        message = self._queue.get_nowait()

        self._queue.task_done()

        if message is None:
            raise SubscriptionClosed("Subscription is closed.")

        return message

    def _close(self) -> None:
        if self.closed:
            return

        self.closed = True

        while not self._queue.empty():
            self._queue.get_nowait()
            self._queue.task_done()

        # Wake a consumer waiting for the next notification.
        self._queue.put_nowait(None)


class EventBus:
    """Non-blocking fan-out with drop-oldest backpressure.

    Publication and consumption must use the same event-loop
    thread. Each subscription has one consumer.
    """

    def __init__(self, max_pending: int = 256):
        self._validate_capacity(max_pending)

        self.max_pending = max_pending

        self._subscriptions: set[Subscription] = set()

        self.published_messages = 0
        self.dropped_messages = 0

    @staticmethod
    def _validate_capacity(value: int) -> None:
        if type(value) is not int or value <= 0:
            raise ValueError("Queue capacity must be positive.")

    @property
    def subscriber_count(self) -> int:
        return len(self._subscriptions)

    def subscribe(
        self,
        max_pending: int | None = None,
    ) -> Subscription:
        capacity = (
            self.max_pending
            if max_pending is None
            else max_pending
        )

        self._validate_capacity(capacity)

        subscription = Subscription(capacity)

        self._subscriptions.add(subscription)

        return subscription

    def unsubscribe(
        self,
        subscription: Subscription,
    ) -> None:
        if subscription in self._subscriptions:
            self._subscriptions.remove(subscription)
            subscription._close()

    def publish(self, message: StreamMessage) -> int:
        """Publish without waiting for slow subscribers."""

        self.published_messages += 1

        delivered = 0

        for subscription in tuple(self._subscriptions):
            if subscription._offer(message):
                self.dropped_messages += 1

            delivered += 1

        return delivered
