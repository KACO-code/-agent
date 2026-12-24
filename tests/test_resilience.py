import time
import unittest

from app.resilience import CircuitBreaker


class CircuitBreakerTests(unittest.TestCase):
    def test_opens_after_failures_and_allows_one_half_open_probe(self):
        breaker = CircuitBreaker(failure_threshold=2, cooldown_seconds=0.03)
        self.assertTrue(breaker.allow())
        breaker.failure()
        self.assertTrue(breaker.allow())
        breaker.failure()
        self.assertFalse(breaker.allow())
        time.sleep(0.04)
        self.assertTrue(breaker.allow())
        self.assertFalse(breaker.allow())
        breaker.success()
        self.assertFalse(breaker.is_open)
        self.assertTrue(breaker.allow())
