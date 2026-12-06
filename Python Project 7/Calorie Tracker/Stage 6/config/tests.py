"""The Vercel settings must accept the public URL the portfolio links to, and nothing broader."""

import importlib
import os
from unittest import mock

from django.http.request import validate_host
from django.test import SimpleTestCase

PUBLIC = "calorie-tracker-john-doan.vercel.app"
VERCEL_VARS = ("VERCEL_PROJECT_PRODUCTION_URL", "VERCEL_URL", "DJANGO_ALLOWED_HOSTS")


class VercelAllowedHostsTests(SimpleTestCase):
    def allowed_hosts(self, **env):
        """Import config.settings.vercel afresh under `env` and return its ALLOWED_HOSTS."""
        base = {"DJANGO_SECRET_KEY": "test-only", "DATABASE_URL": "sqlite:///unused.sqlite3"}
        with mock.patch.dict(os.environ, {**base, **env}):
            for var in VERCEL_VARS:
                if var not in env:
                    os.environ.pop(var, None)
            module = importlib.import_module("config.settings.vercel")
            return importlib.reload(module).ALLOWED_HOSTS

    def test_public_url_is_allowed_when_vercel_names_another_production_domain(self):
        hosts = self.allowed_hosts(
            VERCEL_PROJECT_PRODUCTION_URL="calorie-tracker-other.vercel.app",
            VERCEL_URL="calorie-tracker-abc123-john-doan.vercel.app",
        )
        self.assertTrue(validate_host(PUBLIC, hosts))
        self.assertTrue(validate_host("calorie-tracker-abc123-john-doan.vercel.app", hosts))
        self.assertFalse(validate_host("evil-john-doan.vercel.app", hosts))
        self.assertFalse(validate_host("attacker.example", hosts))

    def test_public_url_is_allowed_without_any_vercel_variables(self):
        self.assertTrue(validate_host(PUBLIC, self.allowed_hosts()))
