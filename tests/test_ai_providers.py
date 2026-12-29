import unittest
from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal

from backend.ai_providers import (
    ChatAdapter, ChatAttempt, Money, TariffSnapshot, adapter_for,
)

MOMENT = datetime(2026, 12, 27, 12, 0, tzinfo=timezone.utc)


def paid_attempt(**changes):
    data = {
        "adapter": adapter_for("polza"),
        "profile_id": "profile-cloud",
        "profile_version": "2",
        "model_id": "model-x",
        "billing_source_id": "polza-account-fixture",
        "credential_id": "key-ref-fixture",
        "estimate": Money(Decimal("0.41"), "RUB", "polza-preflight", MOMENT),
        "tariff": TariffSnapshot(
            Decimal("12.34"), Decimal("49.35"), "1M tokens", "RUB",
            "polza-tariff", MOMENT,
        ),
    }
    data.update(changes)
    return ChatAttempt(**data)


class ContractsTest(unittest.TestCase):
    def test_modes_billing_and_unknown_provider(self):
        for name in ("ollama", "llama-cpp", "lm-studio"):
            adapter = adapter_for(name)
            self.assertEqual((adapter.provider_id, adapter.mode), (name, "local"))
            self.assertFalse(adapter.billing or adapter.history or adapter.balance)
            self.assertIsNone(adapter.usage)
            self.assertIsNone(adapter.stream_usage)
        polza = adapter_for("polza")
        self.assertEqual(polza.mode, "cloud")
        self.assertTrue(polza.billing and polza.history and polza.balance)
        self.assertIsNone(polza.stream_usage)
        with self.assertRaises(ValueError):
            adapter_for("unknown")
        with self.assertRaises(ValueError):
            ChatAdapter("fixture-cloud", "other")

    def test_fixture_cloud_has_no_billing_or_usage_data(self):
        adapter = ChatAdapter("fixture-cloud", "cloud")
        self.assertEqual(adapter.mode, "cloud")
        self.assertFalse(adapter.billing or adapter.history or adapter.balance)
        self.assertIsNone(adapter.usage)
        self.assertIsNone(adapter.stream_usage)

    def test_replace_refines_attempt_without_losing_context(self):
        original = paid_attempt()
        refined = replace(
            original,
            external_request_id="req-external-1",
            fact=Money(Decimal("0"), "RUB", "polza-history", MOMENT),
        )
        self.assertEqual(original.attempt_id, refined.attempt_id)
        self.assertIsNone(original.fact)
        self.assertIsNone(original.external_request_id)
        self.assertEqual(refined.fact.amount, Decimal("0"))
        self.assertEqual(refined.external_request_id, "req-external-1")
        for name in ("adapter", "attempt_id", "profile_id", "profile_version",
                     "model_id", "billing_source_id", "credential_id", "tariff",
                     "estimate"):
            self.assertEqual(getattr(refined, name), getattr(original, name), name)

    def test_new_send_is_a_new_attempt(self):
        first, second = paid_attempt(), paid_attempt()
        self.assertNotEqual(first.attempt_id, second.attempt_id)

    def test_money_time_is_utc_by_default_and_snapshot_can_be_passed(self):
        default = Money(Decimal("0"), "RUB", "polza-history")
        self.assertEqual(default.recorded_at.tzinfo, timezone.utc)
        snapshot = Money(Decimal("0.40"), "USD", "provider-fact", MOMENT)
        self.assertEqual(snapshot.recorded_at, MOMENT)

    def test_float_and_non_finite_prices_are_rejected(self):
        bad_values = (1.0, Decimal("NaN"), Decimal("Infinity"), Decimal("-Infinity"))
        for bad in bad_values:
            with self.subTest(bad=bad):
                with self.assertRaises((TypeError, ValueError)):
                    Money(bad, "RUB", "polza")
                with self.assertRaises((TypeError, ValueError)):
                    TariffSnapshot(bad, Decimal("1"), "1M tokens", "RUB", "polza", MOMENT)
                with self.assertRaises((TypeError, ValueError)):
                    TariffSnapshot(Decimal("1"), bad, "1M tokens", "RUB", "polza", MOMENT)


if __name__ == "__main__":
    unittest.main()
