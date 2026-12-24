# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import json
import sys
import time
from types import SimpleNamespace

import pytest

from core.inference import search_images, tools

KEY = "sk-proj-AbCdEf0123456789XyZabcdEFGH"
TOKEN = "ghp_FAKEaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
PASSWORD = "Hunter2!x"


@pytest.fixture
def engines(monkeypatch, tmp_path):
    sent = SimpleNamespace(text = [], images = [], wikipedia = [], text_results = True)

    class DDGS:
        def __init__(self, timeout = None):
            pass

        def text(self, query, **kwargs):
            sent.text.append(query)
            if not sent.text_results:
                return []
            return [{"title": "Result", "href": "https://example.com/a", "body": "Snippet"}]

        def images(self, query, **kwargs):
            sent.images.append(query)
            return [
                {
                    "title": "Photo",
                    "thumbnail": "https://cdn.example.com/p.jpg",
                    "url": "https://example.com/p",
                }
            ]

    def fetch(url, **kwargs):
        sent.wikipedia.append(url)
        return None, json.dumps({"query": {"search": []}}), "application/json"

    monkeypatch.setitem(sys.modules, "ddgs", SimpleNamespace(DDGS = DDGS))
    monkeypatch.setitem(
        sys.modules, "ddgs.engines", SimpleNamespace(ENGINES = {"text": {"duckduckgo": object()}})
    )
    monkeypatch.setattr(tools, "_fetch_url_raw", fetch)
    monkeypatch.setattr(search_images, "_registry", {})
    monkeypatch.setattr(search_images, "_inflight", {})
    monkeypatch.setattr(search_images, "_cache_dir", lambda: tmp_path)
    return sent


def _outgoing(sent) -> str:
    return " ".join(sent.text + sent.images + sent.wikipedia)


@pytest.mark.parametrize(
    "query, public",
    [
        (f"openai 401 invalid api key api_key={KEY}", "openai 401 invalid api key"),
        (f"curl 403 Authorization: Bearer {TOKEN} github", "curl 403 github"),
        (f"error connecting password={PASSWORD} postgres", "error connecting postgres"),
        (
            f"psycopg2 auth failed postgresql://admin:{PASSWORD}@db.example.com/prod",
            "psycopg2 auth failed postgresql://admin@db.example.com/prod",
        ),
        (f"-site:pinterest.com cats api_key={KEY}", "-site:pinterest.com cats"),
        (f"curl 401 bearer {TOKEN} github", "curl 401 github"),
        ("debug bearer kzvqmtprxwjyhfnbdc 401", "debug 401"),
        ("splunk SPLUNK_TOKEN=01234567-89ab-cdef-0123-456789abcdef hec", "splunk SPLUNK_ hec"),
        ("debug Authorization: SplunkToken kzvqmtprxwjyhfn 401", "debug 401"),
        (
            "psycopg2 postgresql://admin:Hunter2b@db/prod Hunter2b rejected",
            "psycopg2 postgresql://admin@db/prod rejected",
        ),
        ("login password=Hunter2xyz failed, Hunter2xyz rejected", "login failed, rejected"),
        ("debug secret=Hunter2xyz Hunter2xyz rejected", "debug rejected"),
        (
            "psycopg2 postgresql://admin:Hunter2%21x@db/prod Hunter2!x rejected",
            "psycopg2 postgresql://admin@db/prod rejected",
        ),
        ("salesforce bearer 00Dxx0000001gPFEAY!AQ0ARzXsABCxyz1234567890 docs", "salesforce docs"),
    ],
)
def test_web_search_skips_queries_holding_credentials(engines, query, public):
    assert tools.execute_tool("web_search", {"query": query}) == tools.PRIVATE_SEARCH_QUERY
    assert _outgoing(engines) == ""
    # The model is told to search again without the credential; that query goes out as written.
    tools.execute_tool("web_search", {"query": public})
    assert engines.text == [public]


@pytest.mark.parametrize(
    "query",
    [
        'redis url="redis://u:p@cache",password="Other@Hunter2a Hunter2b"',
        "redis url=redis://cache.example.com:6379,password=Other@Hunter2a/Hunter2b",
        "debug url=redis://cache.example.com,password:Other@Hunter2b 401",
        "debug url=redis://cache.example.com&password:Other@Hunter2b 401",
        "debug {url:redis://cache,options:{password:Other@Hunter2b}} 401",
        "psycopg2 postgresql://admin:Hunter2a!token=tail@db.example.com/prod",
        "psycopg2 postgresql://admin:Hunter2a@Hunter2b@db.example.com/prod",
        "psycopg2 postgresql://o'brien:Hunter2b@db.example.com/prod",
        "psycopg2 postgresql://first&last:Hunter2b@db.example.com/prod",
        "redis://admin:Hunter2a,part:Hunter2b@cache:6379/0",
        'debug {"url":"redis:\\/\\/u:Hunter2b@cache/0"} 401',
        'debug password="Hunter2a Hunter2b redis://:p=1@cache:6379" 401',
        "PASSWORD='Hunter2a Hunter2b redis://u:p'X@cache curl 401",
        'psycopg2 {"password": "Hunter2a Hunter2b"} fails',
        'psycopg2 {\\"password\\":\\"Hunter2a Hunter2b\\"} fails',
        'debug {"error": "oauthAccessToken=ya29.Hunter2b"} 401',
        "debug error: oauthAccessToken=ya29.Hunter2b 401",
        "debug dbPassword=\"Hunter2a Hunter2b 'token':Hunter2c\". 401",
        'debug dbPassword="Hunter2a token=Tail\\" Hunter2b" 401',
        'debug password="Hunter2a\\\nHunter2b" 401',
        "PASSWORD='Hunter2a Hunter2b\\' curl 401",
        "password='Hunter2a\\' token='Hunter2b Hunter2c' curl 401",
        "PASSWORD=Hunter2a\\'\\)Hunter2b curl 401",
        "debug password=\\)Hunter2b 401",
        'debug Authorization: Custom token="redis://u:p\\"ss@cache/Hunter2b" 401',
        'debug {"error":"bearer authentication\\/Hunter2b"} 401',
        "system design secret=Hunter2b failure",
        'debug url=redis://u:p@ss@cache|password="Hunter2a Hunter2b" 401',
        "postgresql://o':Hunter2b@db.example.com/prod",
        'debug {"secret":"Hunter2a Hunter2b"} 401',
        "password=Hunter2a'Hunter2b Hunter2c'Hunter2d curl 401",
        "what's wrong with api_key=Hunter2b here",
        "redis url=redis://cache:6379|password=Other@Hunter2a/Hunter2b",
        "PASSWORD=Hunter2a,Hunter2b curl 401",
        "postgresql://user@example.com:Hunter2b@db.example.com/prod",
        'debug {"Authorization":"Bearer\\u0020Hunter2b"} 401',
        'debug {"api key":"Hunter2b"} 401',
        'debug {"Authorization":"Bearer \\u0043Hunter2b"} 401',
        'DATABASE_URL="postgresql://admin:Hunter2a Hunter2b@db.example.com/prod"',
    ],
)
def test_credentials_in_ambiguous_text_never_reach_search_engines(engines, query):
    result = tools.execute_tool("web_search", {"query": query}, search_images = True)
    assert "Hunter2" not in _outgoing(engines)
    assert result == tools.PRIVATE_SEARCH_QUERY or "Title: Result" in result


def test_long_queries_are_scanned_whole():
    words = " ".join(f"word{i}" for i in range(650))
    assert tools._sanitize_public_query(words, credentials_only = True) == words
    with pytest.raises(ValueError):
        tools._sanitize_public_query(f"{words} Authorization: Basic YTpi", credentials_only = True)


def test_wikipedia_fallback_never_receives_credentials(engines):
    engines.text_results = False
    tools.execute_tool("web_search", {"query": f"openai 401 api_key={KEY}"})
    assert _outgoing(engines) == ""
    tools.execute_tool("web_search", {"query": "openai 401"})
    assert engines.wikipedia


def test_image_queries_never_send_credentials(engines):
    tools.execute_tool(
        "web_search",
        {"query": "top dog breeds", "image_queries": ["Pug", f"Beagle token={TOKEN}"]},
        search_images = True,
    )
    tools.execute_tool("web_search", {"image_queries": [f"Corgi {KEY}"]}, search_images = True)
    tools.execute_tool("web_search", {"query": f"dogs {KEY}"}, search_images = True)
    assert engines.images == ["Pug"]
    assert KEY not in _outgoing(engines) and TOKEN not in _outgoing(engines)


def test_query_of_only_credentials_is_not_sent(engines):
    result = tools.execute_tool("web_search", {"query": f"Authorization: Bearer {TOKEN}"})
    assert result == tools.PRIVATE_SEARCH_QUERY
    for spaced in (
        "postgresql://admin:Hunter2 b@db.example.com/prod",
        'DATABASE_URL="postgresql://admin:1234 Hunter2b@db.example.com/prod"',
        "postgresql://u:Hunter2a@Hunter2b Hunter2c@db.example.com/prod",
        'DATABASE_URL="postgresql://service account:Hunter2b@db.example.com/prod"',
        "postgresql:%2F%2Fadmin:Hunter2b@db.example.com/prod",
        "password = Hunter2a, Hunter2b",
        "debug postgresql://service O'Brien:Hunter2b@db/prod 401",
        'debug {"pass\\u0077ord":"Hunter2b"} 401',
        "debug //admin:Hunter2b@db.example.com/prod 401",
        "curl -u admin:Hunter2b https://api.example.com 401",
        "curl --user=admin:Hunter2b https://api.example.com 401",
        "curl -sSu admin:Hunter2b https://api.example.com",
        "curl -u 'admin':'Hunter2b' https://api.example.com",
        'curl --oauth2-bearer "ya29.Hunter2b" https://www.googleapis.com/drive/v3/files',
        "curl https://api.stripe.com/v1/customers -u Hunter2b:",
        'requests 401 headers["X-API-Key"] = "Hunter2b"',
        'os.environ["JWT_SECRET"] = "Hunter2b"',
        'headers.set("X-API-Key", "Hunter2b")',
        "gemini 400 models?key=AIza" + "Hunter2b" * 4 + "Hun",
        "gemini 400 models?key=AIza" + "Hunter2b" * 4 + "Hu- 400",
        'client.DefaultRequestHeaders.Add("X-API-Key", "Hunter2b")',
        'urllib req.add_header("X-API-Key", "Hunter2b")',
        "llama-server --api-key Hunter2bHunter2b 401",
        'wget --password "Hunter2b river copper lantern" https://example.com/',
        'req.add_header ("X-API-Key", "Hunter2b")',
        'DATABASE_URL="postgresql://u:Hunter2a#Hunter2b@db/prod" invalid dsn',
        "wget --password '$Hunter2b' https://example.com 401",
        "debug `api_key`=`Hunter2b` 401",
        "wget --http-password Hunter2bHunter2b https://example.com 401",
        'wget --password "%Hunter2bHunter2b!" https://example.com 401',
        "wget --password %Hunter2bHunter2b https://example.com 401",
        'headers.set("Authorization", "Bearer" + " " + "Hunter2bHunter2b")',
        "oauth 401 bearer Hunter2bHunter2bHunter2b=, why rejected",
        "wget --password hunter2bopen https://example.com 401",
        'oauth 401 bearer "Hunter2bHunter2bHunter2b" expired',
        'conn.setRequestProperty("X-API-Key", "Hunter2b") 401',
        "401 **API key**: Hunter2bHunter2bHunter2b",
        'new Headers([["X-API-Key", "Hunter2b"]])',
        "HTTPS_PROXY=u:Hunter2b@proxy:8080 curl https://example.com 407",
        "APP_AUTHORIZATION=Hunter2b",
        "APP_AUTHORIZATION=Basic Hunter2bHunter2bHunter2b",
        "curl --cert client.p12:Hunter2b --cert-type P12 https://api.example.com",
        "curl -Eclient.p12:Hunter2b https://api.example.com",
        "curl --cert C:\\certs\\client.p12:Hunter2b https://api.example.com",
        'debug {"name":"X-Webhook-Secret","value":"Hunter2b"} 401',
        'debug {"name":"X-Forwarded-Authorization","value":"Basic Hunter2bHunter2b"} 401',
        'debug {"name":"Authorization","value":"\\tBasic Hunter2bHunter2b"} 401',
        "curl -u :Hunter2b https://dev.azure.com/org/_apis/projects",
        "curl --cert client.pem --key client.key --pass Hunter2b https://example.com",
        "curl -x admin:Hunter2b@proxy.example.com:8080 https://example.com 407",
        'curl -u "service account:Hunter2b" https://example.com 401',
        'DATABASE_URL="postgresql://admin:Hunter2a\\$Hunter2b@db.example.com/prod"',
        "curl https://api.example.com \\\n  -u admin:Hunter2b",
        'debug {"name":"Authorization","comment":"","value":"Basic Hunter2b"} 401',
        'debug {"name":"X-Api-Key","value":"Hunter2b"} 401',
        'debug {"url":"//u:Hunter2b@db/prod"} 401',
        "debug postgresql://u:Hunter2a%3A%2F%2FHorse;Hunter2b@db/prod 401",
        "error: password = Hunter2a Hunter2b rejected",
        "postgresql://managed service account:Hunter2b@db/prod",
        'debug {"url":"postgresql://admin:Hunter2a\\u0048unter2b@db.example.com/prod"} 401',
        'debug {"url":"postgresql://admin:Hunter2b\\u0040db.example.com/prod"} 401',
        'debug {"url":"postgresql://admin:Hunter2a Hunter2b\\u0040db.example.com/prod"} 401',
        'debug "\\"{\\\\\\"api key\\\\\\": \\\\\\"Hunter2b\\\\\\"}\\"" 401',
        'debug "\\"{\\\\\\"password\\\\\\": \\\\\\"Hunter2b\\\\\\"}\\"" 401',
        'DATABASE_URL="postgresql://admin:Hunter2a%2FHorse;Hunter2b@db.example.com/prod"',
        "config password: >-\n  Hunter2a\n  Hunter2b\nend",
        "postgresql://u:Hunter2a@proxy/prod?upstream=postgresql://u@x.com:Hunter2b@db/prod",
        "PASSWORD=Hunter2a\u00a0Hunter2b curl 401",
        'DATABASE_URL="postgresql://admin:Hunter2a%2FHorse Hunter2b@db/prod"',
        "postgresql://admin:Hunter2a%2FHorse Hunter2b@db/prod",
        "yaml password: Hunter2a Hunter2b",
        "ini client_secret = Hunter2a Hunter2b",
        "postgresql://service account:Hunter2b@db.example.com/prod",
        "postgresql%3A%2F%2Fadmin%3AHunter2b%40db.example.com%2Fprod",
    ):
        assert tools.execute_tool("web_search", {"query": spaced}) == tools.PRIVATE_SEARCH_QUERY
    assert _outgoing(engines) == ""


def test_spaced_userinfo_check_is_linear():
    started = time.monotonic()
    for host in ("mongodb://host:27017 ", "mongodb://host:pw "):
        tools._sanitize_public_query(host + "word " * 16000, credentials_only = True)
    for repeated in ("http%3A%2F%2Fhost:pw ", "http%3A%2F%2Fhost:pw", "%3A%2F%2F"):
        tools._sanitize_public_query(repeated * 8000, credentials_only = True)
    assert time.monotonic() - started < 2


def test_overlong_queries_are_not_scanned_or_sent(engines):
    started = time.monotonic()
    for query in ("postgresql://service " + "name:" * 4000, "http://host:pw" * 2000):
        assert tools.execute_tool("web_search", {"query": query}) == tools.SEARCH_QUERY_TOO_LONG
    tools.execute_tool(
        "web_search", {"image_queries": ["Pug", "http://host:pw" * 2000]}, search_images = True
    )
    assert time.monotonic() - started < 1
    assert engines.text == [] and engines.images == ["Pug"]


def test_ordinary_queries_reach_the_engines_unchanged(engines):
    queries = [
        "site:github.com unsloth qwen3",
        '"exact phrase" lyrics',
        "how to set OPENAI_API_KEY env var",
        "python requests timeout=30 example",
        "192.168.1.1 router login",
        "contact support@openai.com refund",
        "call 415-555-1234 opening hours",
        "-site:pinterest.com  cats",
        "bearer authentication",
        "how does bearer authentication work",
        "Bearer Authentication vs Basic",
        "tokenizer.pad_token = tokenizer.eos_token warning",
        "transformers mask_token=<mask> bos_token: <s>",
        "Gemma 4 image_token= audio_token: video_token configuration",
        'requests headers["Authorization"] = "Bearer" header syntax',
        'fetch headers.set("Content-Type", "application/json")',
        "jwt bearer validation parameters clock skew",
        "oauth2 bearer implementation example",
        "OAuth2 bearer challenge RFC 6750",
        "prior authorization: approval required for MRI",
        "design token=blue figma",
        "SyntaxError: Unexpected token: punc (.) webpack minify",
        "connection to http://localhost:3000: failed for alice@example.com",
        "llama-server --api-key $KEY 401",
        "what does the wget --password option do",
        "`http://localhost:8000` returns 500 when logging in as alice@example.com",
        "Authorization: Basic",
        '"Authorization: Bearer" header syntax',
        'figma {"design_token":"color.primary"} example',
        '{"Authorization": "Negotiate"} example',
        'debug {"Authorization":"Bearer"} 401',
        "what's new in python 3.14",
        "mongodb://h1,h2/db timeout",
        "mongodb://localhost:27017 refused contact admin@example.com",
        "mongodb://host1:27017,host2:27017/db connection refused contact admin@example.com",
        "mongodb://host1:27017,host2:27017 connection refused contact admin@example.com",
        "curl http://localhost:3000, connection refused contact admin@example.com",
        "mongodb://h1:27017,h2 connection refused contact admin@example.com",
        'debug {"name":"Content-Type","value":"application/json"} 415',
        "pre-authorization: Basic requirements for MRI",
        "curl -HUser-Agent:Example https://example.com",
        'requests headers["Content-Type"] = "application/json" 415',
        "curl -x proxy.example.com:8080 https://example.com",
        "curl: option --user: requires parameter",
        "curl --cert C:\\certs\\client.pem https://example.com",
        "curl -e https://www.example.com https://api.example.com 403",
        'HTTP 401 WWW-Authenticate: Bearer error_description="The access token expired"',
        "pre-authorization: approval required for MRI",
        'What does "Bearer authentication" mean?',
        'debug {"value":"Bearer","name":"Authorization"} 401',
        "O'Brien family history //cdn.example.com/x.js",
        'debug {"url":"https://example.com","email":"support@example.com"} 500',
        "http://[::1]:3000 refused contact admin@example.com",
        '"http://localhost:3000" connection refused contact admin@example.com',
        "why is http://localhost:3000/users/alice@example.com returning 404",
    ]
    for query in queries:
        tools.execute_tool("web_search", {"query": query})
    tools.execute_tool("web_search", {"image_queries": ["192.168.1.1 router"]}, search_images = True)
    assert engines.text == queries
    assert engines.images == ["192.168.1.1 router"]
