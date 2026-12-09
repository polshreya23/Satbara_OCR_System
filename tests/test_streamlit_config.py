import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest
from web_ui.app import (
    DEMO_CREDENTIALS,
    _custom_credentials_configured,
    _private_reference_data_configured,
    credentials_for,
    load_reference,
    logout,
)


class StreamlitConfigurationTests(unittest.TestCase):
    def test_demo_credentials_are_used_without_configuration(self):
        self.assertEqual(
            credentials_for("user", secrets={}, environment={}),
            DEMO_CREDENTIALS["user"],
        )
        self.assertEqual(
            credentials_for("admin", secrets={}, environment={}),
            DEMO_CREDENTIALS["admin"],
        )

    def test_environment_credentials_override_secret_and_demo_values(self):
        credentials = credentials_for(
            "user",
            secrets={"auth": {"user_email": "secret@example.com", "user_password": "secret-pass"}},
            environment={
                "USER_LOGIN_EMAIL": "env@example.com",
                "USER_LOGIN_PASSWORD": "env-pass",
            },
        )
        self.assertEqual(credentials, ("env@example.com", "env-pass"))

    def test_empty_environment_password_does_not_restore_demo_password(self):
        credentials = credentials_for(
            "admin",
            secrets={},
            environment={"ADMIN_LOGIN_EMAIL": "admin@example.com", "ADMIN_LOGIN_PASSWORD": ""},
        )
        self.assertEqual(credentials, ("admin@example.com", ""))
        self.assertFalse(_custom_credentials_configured({}, {
            "USER_LOGIN_EMAIL": "user@example.com",
            "USER_LOGIN_PASSWORD": "",
            "ADMIN_LOGIN_EMAIL": "admin@example.com",
            "ADMIN_LOGIN_PASSWORD": "",
        }))

    def test_custom_streamlit_secrets_credentials_are_supported(self):
        secrets = {
            "auth": {
                "user_email": "private-user@example.com",
                "user_password": "private-user-pass",
                "admin_email": "private-admin@example.com",
                "admin_password": "private-admin-pass",
            }
        }
        self.assertEqual(
            credentials_for("admin", secrets=secrets, environment={}),
            ("private-admin@example.com", "private-admin-pass"),
        )
        self.assertTrue(_custom_credentials_configured(secrets, {}))

    def test_private_secret_data_requires_non_demo_credentials(self):
        secrets = {
            "data": {"reference_csv": "document_id,pdf_filename,owner_name\n"},
        }
        self.assertTrue(_private_reference_data_configured(secrets, {}))
        self.assertFalse(_custom_credentials_configured(secrets, {}))

    def test_reference_csv_can_be_loaded_from_streamlit_secrets(self):
        csv_text = (
            "document_id,pdf_filename,owner_name,village,taluka,district,"
            "survey_number,area\n"
            "test-1,test-1.pdf,Example Person,Sample Village,Sample Taluka,"
            "Sample District,123/4,1.25\n"
        )
        frame = load_reference(
            secrets={"data": {"reference_csv": csv_text}},
            environment={},
        )
        self.assertEqual(len(frame), 1)
        self.assertEqual(frame.loc[0, "document_id"], "test-1")

    def test_missing_local_reference_data_has_actionable_error(self):
        with self.assertRaisesRegex(FileNotFoundError, "Reference data is unavailable"):
            load_reference(
                secrets={},
                environment={"SATBARA_REFERENCE_CSV": "missing-private-data.csv"},
            )


class DashboardSessionTests(unittest.TestCase):
    app_path = str(Path(__file__).resolve().parents[1] / "web_ui" / "app.py")

    def _login(self, role):
        app = AppTest.from_file(self.app_path, default_timeout=10).run()
        app.button[0 if role == "user" else 1].click().run()
        email, password = DEMO_CREDENTIALS[role]
        app.text_input[0].set_value(email)
        app.text_input[1].set_value(password)
        app.button[0].click().run()
        self.assertEqual(app.session_state["role"], role)
        return app

    def test_user_and_admin_dashboard_render_top_logout_buttons(self):
        for role in ("user", "admin"):
            with self.subTest(role=role):
                app = self._login(role)
                logout_key = f"{role}_top_logout"
                self.assertIn(logout_key, [button.key for button in app.button])
                self.assertEqual(len(app.exception), 0)

    def test_logout_clears_auth_and_role_data_then_opens_login(self):
        for role in ("user", "admin"):
            with self.subTest(role=role):
                state = {
                    "role": role,
                    "email": f"{role}@example.com",
                    "searched_documents": [{"document_id": "private-session-record"}],
                    "user_section": "My Documents",
                    "admin_section": "Filter & Search",
                    "admin_applied_filter": ("District", "Taluka", "Village"),
                    "admin_district": "District",
                    "admin_taluka": "Taluka",
                    "admin_village": "Village",
                }
                with patch("web_ui.app.st.session_state", state):
                    logout(role)

                self.assertEqual(state, {"screen": f"login_{role}"})


if __name__ == "__main__":
    unittest.main()
