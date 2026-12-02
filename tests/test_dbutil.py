from riskplatform.dbutil import describe_url, resolve_database_url

URL_A = "postgresql+psycopg://risk:s3cretPW@localhost:5433/riskplatform"
URL_B = "postgresql+psycopg://risk:other@localhost:5432/riskplatform"


def test_shell_variable_beats_env_file_and_the_conflict_is_flagged():
    assert resolve_database_url(URL_B, URL_A) == (URL_B, True)       # the stray-variable situation
    assert resolve_database_url(URL_A, URL_A) == (URL_A, False)
    assert resolve_database_url(None, URL_A) == (URL_A, False)
    assert resolve_database_url(URL_A, None) == (URL_A, False)
    assert resolve_database_url(None, None) == (None, False)


def test_description_never_contains_the_password():
    d = describe_url(URL_A)
    assert d == "localhost:5433/riskplatform as risk" and "s3cretPW" not in d
    assert describe_url(None) == "(not set)"
    assert "5432" in describe_url(URL_B)
