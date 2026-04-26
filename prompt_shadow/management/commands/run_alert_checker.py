from __future__ import annotations

import logging
import signal
import time

from django.core.management.base import BaseCommand

from prompt_shadow.alerting.detector import run_check_cycle

logger = logging.getLogger(__name__)


class Command(BaseCommand):
    help = "Poll active AlertRules and dispatch notifications when verdicts change."

    def add_arguments(self, parser):
        parser.add_argument(
            "--interval",
            type=int,
            default=300,
            help="Seconds between check cycles (default: 300).",
        )
        parser.add_argument(
            "--once",
            action="store_true",
            help="Run a single check cycle then exit (useful for cron / tests).",
        )

    def handle(self, *args, **options):
        interval = options["interval"]
        run_once = options["once"]

        self._shutdown = False
        signal.signal(signal.SIGTERM, self._handle_sigterm)
        signal.signal(signal.SIGINT, self._handle_sigterm)

        self.stdout.write(f"Alert checker started (interval={interval}s).")

        while not self._shutdown:
            try:
                n = run_check_cycle()
                logger.info("alert check cycle complete rules_checked=%d", n)
                self.stdout.write(f"Checked {n} rules.")
            except Exception as exc:
                logger.error("alert check cycle error: %s", exc)

            if run_once or self._shutdown:
                break

            self._interruptible_sleep(interval)

        self.stdout.write("Alert checker stopped.")

    def _interruptible_sleep(self, seconds: int) -> None:
        """Sleep in 1-second ticks so SIGTERM is handled promptly."""
        for _ in range(seconds):
            if self._shutdown:
                break
            time.sleep(1)

    def _handle_sigterm(self, signum, frame):
        logger.info("shutdown signal received — stopping after current cycle")
        self._shutdown = True
