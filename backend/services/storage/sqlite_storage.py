import json
import sqlite3
from collections.abc import Iterable
from contextlib import contextmanager
from pathlib import Path

from backend.core.schemas import (
    DecisionRecord,
    GroundTruthRecord,
    TransactionEvent,
)


SCHEMA = """
CREATE TABLE IF NOT EXISTS transactions (
    run_id TEXT NOT NULL,
    transaction_id INTEGER NOT NULL,
    timestamp TEXT NOT NULL,
    sender_id TEXT NOT NULL,
    receiver_id TEXT NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY (run_id, transaction_id)
);

CREATE TABLE IF NOT EXISTS decisions (
    run_id TEXT NOT NULL,
    transaction_id INTEGER NOT NULL,
    risk_score REAL NOT NULL,
    risk_band TEXT NOT NULL,
    decision TEXT NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY (run_id, transaction_id),
    FOREIGN KEY (run_id, transaction_id)
        REFERENCES transactions(run_id, transaction_id)
);

CREATE TABLE IF NOT EXISTS ground_truth (
    run_id TEXT NOT NULL,
    transaction_id INTEGER NOT NULL,
    is_laundering INTEGER NOT NULL
        CHECK (is_laundering IN (0, 1)),
    payload TEXT NOT NULL,
    PRIMARY KEY (run_id, transaction_id)
);

CREATE TABLE IF NOT EXISTS alerts (
    run_id TEXT NOT NULL,
    transaction_id INTEGER NOT NULL,
    risk_band TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (run_id, transaction_id),
    FOREIGN KEY (run_id, transaction_id)
        REFERENCES decisions(run_id, transaction_id)
);

CREATE TABLE IF NOT EXISTS investigations (
    run_id TEXT NOT NULL,
    transaction_id INTEGER NOT NULL,
    attempt INTEGER NOT NULL,
    status TEXT NOT NULL
        CHECK (status IN ('completed', 'failed')),
    result_json TEXT,
    error_message TEXT,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (run_id, transaction_id, attempt),
    FOREIGN KEY (run_id, transaction_id)
        REFERENCES decisions(run_id, transaction_id)
);

CREATE INDEX IF NOT EXISTS idx_transactions_timestamp
    ON transactions(run_id, timestamp);

CREATE INDEX IF NOT EXISTS idx_decisions_outcome
    ON decisions(run_id, decision);
"""


class SQLiteStorage:
    """Persistent, run-scoped AML storage."""

    def __init__(
        self,
        path: str | Path,
        run_id: str = "default",
    ):
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError("run_id cannot be empty.")

        if str(path) == ":memory:":
            raise ValueError("A file-backed database is required.")

        self.path = Path(path).resolve()
        self.run_id = run_id

        self.path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with self._connection() as connection:
            mode = connection.execute(
                "PRAGMA journal_mode=WAL"
            ).fetchone()[0]

            if mode.lower() != "wal":
                raise RuntimeError("SQLite WAL could not be enabled.")

            connection.executescript(SCHEMA)

    @contextmanager
    def _connection(self):
        connection = sqlite3.connect(
            self.path,
            timeout=5.0,
        )

        try:
            connection.execute("PRAGMA foreign_keys=ON")

            with connection:
                yield connection

        finally:
            connection.close()

    def save_first_result(
        self,
        event: TransactionEvent,
        decision: DecisionRecord,
    ) -> None:
        self.save_first_results([(event, decision)])

    def save_first_results(
        self,
        results: Iterable[
            tuple[TransactionEvent, DecisionRecord]
        ],
    ) -> None:
        """Persist a complete batch atomically."""

        with self._connection() as connection:
            for event, decision in results:
                if event.transaction_id != decision.transaction_id:
                    raise ValueError(
                        "Transaction and decision IDs differ."
                    )

                connection.execute(
                    """
                    INSERT INTO transactions (
                        run_id,
                        transaction_id,
                        timestamp,
                        sender_id,
                        receiver_id,
                        payload
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        self.run_id,
                        event.transaction_id,
                        event.timestamp,
                        event.sender_id,
                        event.receiver_id,
                        event.model_dump_json(),
                    ),
                )

                connection.execute(
                    """
                    INSERT INTO decisions (
                        run_id,
                        transaction_id,
                        risk_score,
                        risk_band,
                        decision,
                        payload
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        self.run_id,
                        decision.transaction_id,
                        decision.risk_score,
                        decision.risk_band,
                        decision.decision,
                        decision.model_dump_json(),
                    ),
                )

                if decision.decision == "alert":
                    connection.execute(
                        """
                        INSERT INTO alerts (
                            run_id,
                            transaction_id,
                            risk_band,
                            created_at
                        ) VALUES (?, ?, ?, ?)
                        """,
                        (
                            self.run_id,
                            decision.transaction_id,
                            decision.risk_band,
                            decision.scoring_timestamp,
                        ),
                    )

    def get_transaction(
        self,
        transaction_id: int,
    ) -> TransactionEvent | None:
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT payload FROM transactions
                WHERE run_id = ? AND transaction_id = ?
                """,
                (self.run_id, transaction_id),
            ).fetchone()

        if row is None:
            return None

        return TransactionEvent.model_validate_json(row[0])

    def get_decision(
        self,
        transaction_id: int,
    ) -> DecisionRecord | None:
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT payload FROM decisions
                WHERE run_id = ? AND transaction_id = ?
                """,
                (self.run_id, transaction_id),
            ).fetchone()

        if row is None:
            return None

        return DecisionRecord.model_validate_json(row[0])

    def has_decision(self, transaction_id: int) -> bool:
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT 1 FROM decisions
                WHERE run_id = ? AND transaction_id = ?
                """,
                (self.run_id, transaction_id),
            ).fetchone()

        return row is not None

    def save_ground_truth(
        self,
        truth: GroundTruthRecord,
    ) -> None:
        """Research-only write path."""

        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO ground_truth (
                    run_id,
                    transaction_id,
                    is_laundering,
                    payload
                ) VALUES (?, ?, ?, ?)
                """,
                (
                    self.run_id,
                    truth.transaction_id,
                    truth.is_laundering,
                    truth.model_dump_json(),
                ),
            )

    def get_ground_truth(
        self,
        transaction_id: int,
    ) -> GroundTruthRecord | None:
        """Research-only read path."""

        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT payload FROM ground_truth
                WHERE run_id = ? AND transaction_id = ?
                """,
                (self.run_id, transaction_id),
            ).fetchone()

        if row is None:
            return None

        return GroundTruthRecord.model_validate_json(row[0])

    def save_investigation(
        self,
        transaction_id: int,
        status: str,
        result: dict | None = None,
        error_message: str | None = None,
        attempt: int = 1,
    ) -> None:
        """Store graph outcomes without updating initial decisions."""

        if attempt < 1:
            raise ValueError("Invalid investigation attempt.")

        if status == "completed":
            if result is None or error_message is not None:
                raise ValueError("Invalid completed investigation.")

        elif status == "failed":
            if not error_message or result is not None:
                raise ValueError("Invalid failed investigation.")

        else:
            raise ValueError("Invalid investigation status.")

        payload = (
            json.dumps(result, allow_nan=False)
            if result is not None
            else None
        )

        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO investigations (
                    run_id,
                    transaction_id,
                    attempt,
                    status,
                    result_json,
                    error_message
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    self.run_id,
                    transaction_id,
                    attempt,
                    status,
                    payload,
                    error_message,
                ),
            )

    def get_investigation(
        self,
        transaction_id: int,
        attempt: int = 1,
    ) -> dict | None:
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT status, result_json, error_message
                FROM investigations
                WHERE run_id = ?
                  AND transaction_id = ?
                  AND attempt = ?
                """,
                (self.run_id, transaction_id, attempt),
            ).fetchone()

        if row is None:
            return None

        return {
            "status": row[0],
            "result": json.loads(row[1]) if row[1] else None,
            "error_message": row[2],
        }

    def count_decisions(self) -> int:
        with self._connection() as connection:
            return connection.execute(
                """
                SELECT COUNT(*) FROM decisions
                WHERE run_id = ?
                """,
                (self.run_id,),
            ).fetchone()[0]

    def count_alerts(self) -> int:
        with self._connection() as connection:
            return connection.execute(
                """
                SELECT COUNT(*) FROM alerts
                WHERE run_id = ?
                """,
                (self.run_id,),
            ).fetchone()[0]


    def list_scored_transactions(
        self,
        limit: int = 100,
        offset: int = 0,
        alerts_only: bool = False,
    ) -> list[tuple[TransactionEvent, DecisionRecord]]:
        """Return scored transactions for the current run."""
        if not 1 <= limit <= 1000:
            raise ValueError("Limit must be between 1 and 1000.")

        if offset < 0:
            raise ValueError("Offset must be non-negative.")

        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT t.payload, d.payload
                FROM transactions AS t
                INNER JOIN decisions AS d
                    ON t.run_id = d.run_id
                   AND t.transaction_id = d.transaction_id
                WHERE t.run_id = ?
                  AND (? = 0 OR d.decision = 'alert')
                ORDER BY t.timestamp DESC, t.transaction_id DESC
                LIMIT ? OFFSET ?
                """,
                (
                    self.run_id,
                    int(alerts_only),
                    limit,
                    offset,
                ),
            ).fetchall()

        return [
            (
                TransactionEvent.model_validate_json(row[0]),
                DecisionRecord.model_validate_json(row[1]),
            )
            for row in rows
        ]

    def get_scored_transaction(
        self,
        transaction_id: int,
    ) -> tuple[TransactionEvent, DecisionRecord] | None:
        """Return a transaction and its original decision."""
        with self._connection() as connection:
            row = connection.execute(
                """
                SELECT t.payload, d.payload
                FROM transactions AS t
                INNER JOIN decisions AS d
                    ON t.run_id = d.run_id
                   AND t.transaction_id = d.transaction_id
                WHERE t.run_id = ?
                  AND t.transaction_id = ?
                """,
                (self.run_id, transaction_id),
            ).fetchone()

        if row is None:
            return None

        return (
            TransactionEvent.model_validate_json(row[0]),
            DecisionRecord.model_validate_json(row[1]),
        )
