"""Tests of the doubt rate script, most of them against a stand-in for llama-server."""

from __future__ import annotations

import gzip
import json
import math
import re
from collections import Counter
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib import import_module
from threading import Thread
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    import idr
else:
    # mutmut needs the full path as the module's name, and "import" refuses a hyphen.
    idr = import_module("introduced-doubt-rate.scripts.idr")

TEMPLATE = """{%- for m in messages %}
<{{ m.role }}>{{ m.content }}</>
{% endfor %}
{%- if add_generation_prompt %}
<assistant>
{%- endif %}"""
TOP = ord("a")
SHIPPED = idr.TESTS
RIVAL = 4000  # stands at rank 4,000 of the original's list


class FakeLlama(HTTPServer):
    """A llama-server whose tokens are characters and whose predictions are fixed.

    It is 99.9% sure of one token. The original gives RIVAL a log probability of -12.
    A damaged file gives it -4, which closes two thirds of the lead.
    """

    def __init__(self) -> None:
        """Listen on a free port."""
        super().__init__(("127.0.0.1", 0), _Handler)
        self.url = f"http://127.0.0.1:{self.server_port}"
        self.props = {"chat_template": TEMPLATE, "model_path": "/models/good.gguf"}
        self.damaged = False
        self.top_probability = 0.999
        self.extra_token = False
        self.hang_up = False
        self.failures = 0
        self.status = 200
        self.bodies: list[dict[str, object]] = []
        self.prompts: list[str] = []

    def handle_error(self, request: object, client_address: object) -> None:
        """Count the requests that this server could not answer."""
        self.failures += 1

    def answer(self, path: str, body: dict[str, object]) -> object:
        """Return what llama-server would answer."""
        if path == "/props":
            return self.props
        if path == "/tokenize":
            assert body["add_special"] is False
            assert body["parse_special"] is True
            return {
                "tokens": [ord(c) for c in str(body["content"])]
                + [7] * self.extra_token
            }
        assert path == "/completion"
        self.bodies.append(body)
        prompt = body["prompt"]
        assert isinstance(prompt, list)
        self.prompts.append("".join(map(chr, prompt)))
        count = body["n_probs"]
        assert isinstance(count, int)
        rows = [{"id": TOP, "logprob": math.log(self.top_probability)}]
        rows += [
            {"id": token, "logprob": -8 - token / 1000}
            for token in range(1, count + 1)
            if token != TOP
        ]
        if self.damaged:
            rows.append({"id": RIVAL, "logprob": -4})
        return {"completion_probabilities": [{"top_logprobs": rows[::-1]}]}


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self) -> None:
        self._reply({})

    def do_POST(self) -> None:
        assert self.headers["Content-Type"] == "application/json"
        self._reply(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))

    def _reply(self, body: dict[str, object]) -> None:
        assert isinstance(self.server, FakeLlama)
        content = json.dumps(self.server.answer(self.path, body)).encode()
        self.send_response(self.server.status)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)
        self.close_connection = self.server.hang_up

    def log_message(self, format: str, *args: object) -> None:
        """Print nothing."""


@pytest.fixture
def llama() -> Iterator[FakeLlama]:
    """Run the stand-in server."""
    with FakeLlama() as server:
        thread = Thread(target=server.serve_forever, args=(0.01,))
        thread.start()
        yield server
        server.shutdown()
        thread.join()


@pytest.fixture(autouse=True)
def texts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Use three short texts of two kinds, in an empty working folder."""
    sources = [
        {
            "id": name,
            "kind": kind,
            "messages": [_say("user", "q"), _say("assistant", a)],
        }
        for name, kind, a in (
            ("1", "code", "x"),
            ("2", "code", "yz"),
            ("3", "data", "é"),
        )
    ]
    (tmp_path / "tests.json").write_text(json.dumps(sources))
    monkeypatch.setattr(idr, "TESTS", tmp_path / "tests.json")
    monkeypatch.chdir(tmp_path)


def _say(role: str, content: str) -> dict[str, object]:
    return {"role": role, "content": content}


def _capture(llama: FakeLlama, *options: str) -> None:
    idr.main(["capture", "--server", llama.url, *options])


def _table(capsys: pytest.CaptureFixture[str], *files: str) -> str:
    capsys.readouterr()
    idr.main(["compare", *files])
    return capsys.readouterr().out


def test_table_puts_the_healthy_file_first_and_finds_a_rival_far_down_the_list(
    llama: FakeLlama, capsys: pytest.CaptureFixture[str]
) -> None:
    _capture(llama, "--out", "reference")
    _capture(llama, "--like", "reference", "--out", "same", "--name", "healthy")
    llama.damaged = True
    llama.props["model_path"] = "/models/bad.gguf"
    _capture(llama, "--like", "reference", "--out", "bad")

    lines = _table(capsys, "reference", "bad", "same").splitlines()
    assert llama.failures == 0

    heads = "File", "Doubt rate", "Average EAR", "Same top token"
    kinds = "Doubt: code", "Doubt: data"
    assert lines[0] == "Reference: good.gguf, 13 sure tokens"
    assert lines[2] == "| " + " | ".join(heads + kinds) + " |"
    assert lines[3] == "| --- | ---: | ---: | ---: | ---: | ---: |"
    assert re.fullmatch(
        r"\| healthy \| 0.00% \| \d+.\d\d% \| 100.00% \| 0.00% \| 0.00% \|", lines[4]
    )
    assert re.fullmatch(
        r"\| bad.gguf \| 100.00% \| \d+.\d\d% \| 100.00% \| 100.00% \| 100.00% \|",
        lines[5],
    )
    assert len(lines) == 6


def test_one_candidate_is_enough(
    llama: FakeLlama, capsys: pytest.CaptureFixture[str]
) -> None:
    _capture(llama, "--out", "reference")

    assert "| good.gguf | 0.00% |" in _table(capsys, "reference", "reference")


def test_only_the_answers_of_the_chosen_texts_are_read(llama: FakeLlama) -> None:
    _capture(llama, "--out", "reference", "--per-kind", "1")

    start = "<user>q</>\n<assistant>"
    assert llama.prompts == [
        start + answer for answer in ("", "x", "x<", "x</", "", "é", "é<", "é</")
    ]


def test_a_candidate_reads_the_same_text_when_its_chat_template_differs(
    llama: FakeLlama,
) -> None:
    _capture(llama, "--out", "reference")
    of_reference, llama.prompts = llama.prompts, []
    llama.props["chat_template"] = "{{ messages[0].content }}"

    _capture(llama, "--like", "reference", "--out", "candidate")

    assert llama.prompts == of_reference


def test_the_saved_file_tells_another_engine_what_to_read(llama: FakeLlama) -> None:
    _capture(llama, "--out", "reference", "--per-kind", "1")

    with gzip.open("reference") as file:
        text = json.load(file)["tests"][0]

    assert "".join(map(chr, text["ids"])) == "<user>q</>\n<assistant>x</>"
    assert "".join(chr(text["ids"][i]) for i in text["scored"]) == "x</>"
    assert len(text["top"]) == len(text["scored"])


def test_all_four_texts_of_a_kind_are_read_by_default(llama: FakeLlama) -> None:
    text = {"kind": "code", "messages": [_say("user", "q"), _say("assistant", "x")]}
    idr.TESTS.write_text(json.dumps([{"id": str(i), **text} for i in range(5)]))

    _capture(llama, "--out", "reference")

    assert len(llama.prompts) == 4 * len("x</>")


def test_the_server_is_asked_for_probabilities_without_sampling(
    llama: FakeLlama,
) -> None:
    _capture(llama, "--out", "reference")

    # The fields of llama-server's /completion. The bias keeps it from picking half of
    # an emoji, for which it leaves the probabilities out.
    body = llama.bodies[0]
    del body["prompt"], body["n_probs"]
    assert body == {
        "n_predict": 1,
        "cache_prompt": True,
        "id_slot": 0,
        "temperature": 0,
        "samplers": [],
        "logit_bias": [[ord("a"), 1e6]],
        "post_sampling_probs": False,
    }


def test_long_lists_are_asked_only_from_the_reference_and_kept_only_where_it_is_sure(
    llama: FakeLlama, tmp_path: Path
) -> None:
    _capture(llama, "--out", "reference")
    asked_of_reference = llama.bodies[-1]["n_probs"]
    _capture(llama, "--like", "reference", "--out", "candidate")
    asked_of_candidate = llama.bodies[-1]["n_probs"]
    llama.top_probability = 0.98
    _capture(llama, "--out", "unsure")

    assert isinstance(asked_of_reference, int)
    assert isinstance(asked_of_candidate, int)
    assert asked_of_reference >= RIVAL > asked_of_candidate
    size = {p.name: p.stat().st_size for p in tmp_path.iterdir()}
    assert size["unsure"] < size["reference"] / 5


def test_a_connection_that_the_server_closed_is_opened_again(llama: FakeLlama) -> None:
    llama.hang_up = True

    _capture(llama, "--out", "reference")

    assert len(llama.prompts) == 13


def test_an_error_of_the_server_is_shown(llama: FakeLlama) -> None:
    llama.props["chat_template"] = "model is loading"
    llama.status = 503

    with pytest.raises(SystemExit, match=r"/props answered 503.*model is loading"):
        _capture(llama, "--out", "reference")


@pytest.mark.parametrize("url", ["https://127.0.0.1:8080", "127.0.0.1:8080", "http:"])
def test_an_address_without_http_is_refused(url: str) -> None:
    with pytest.raises(SystemExit, match=re.escape(url)):
        idr.main(["capture", "--server", url, "--out", "reference"])


def test_a_model_with_other_tokens_is_refused(llama: FakeLlama) -> None:
    _capture(llama, "--out", "reference")
    llama.extra_token = True

    with pytest.raises(SystemExit, match="other tokens"):
        _capture(llama, "--like", "reference", "--out", "candidate")


def test_a_candidate_that_read_other_texts_is_refused(llama: FakeLlama) -> None:
    _capture(llama, "--out", "reference")
    idr.TESTS.write_text(idr.TESTS.read_text().replace('"x"', '"w"'))
    _capture(llama, "--out", "other", "--name", "stranger")

    with pytest.raises(SystemExit, match="stranger was not captured with --like"):
        idr.main(["compare", "reference", "other"])


@pytest.mark.parametrize(
    "arguments",
    [
        [],
        ["capture", "--server", "http://127.0.0.1"],
        ["capture", "--out", "reference"],
        ["capture", "--server", "http://h", "--out", "x", "--per-kind", "5"],
        ["capture", "--server", "http://h", "--out", "x", "--per-kind", "0"],
        ["compare", "reference"],
    ],
)
def test_an_incomplete_command_is_refused(arguments: list[str]) -> None:
    with pytest.raises(SystemExit) as error:
        idr.main(arguments)

    assert error.value.code == 2


def test_help_shows_how_to_use_it(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        idr.main(["--help"])

    assert "\n  idr.py compare reference.json.gz a.json.gz" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("quantized", "damaged"),
    [
        ({1: -0.0, 2: -10.0, 3: -12.0}, False),  # nothing changed
        ({1: -0.0, 2: -5.0}, False),  # exactly half of the lead is left
        ({1: -0.0, 2: -4.9}, True),
        ({1: -3.0, 2: -7.9}, True),  # the top token fell instead
        ({2: -0.0, 1: -1.0}, True),  # another token took over
        ({2: -0.0, 3: -1.0}, True),  # the top token is gone
        ({1: -0.0, 9: -6.0}, False),  # 9 counts as likely as 3, the last one listed
        ({1: -0.0, 9: -5.9}, True),
    ],
)
def test_a_token_is_damaged_when_a_rival_closes_more_than_half_of_the_lead(
    quantized: dict[int, float], damaged: bool
) -> None:
    assert idr.is_damaged({1: -0.0, 2: -10.0, 3: -12.0}, quantized) is damaged


def _file(name: str, kinds: dict[str, list[dict[int, float]]]) -> idr.Capture:
    return {
        "name": name,
        "tests": [
            {
                "kind": kind,
                "parts": [],
                "ids": [1],
                "scored": [],
                "top": [
                    idr.pack({t: math.log(p) for t, p in chances.items()})
                    for chances in positions
                ],
            }
            for kind, positions in kinds.items()
        ],
    }


def test_rates_are_the_mean_over_kinds_and_doubt_counts_only_sure_tokens() -> None:
    sure, unsure = {1: 0.999, 2: 0.001}, {1: 0.6, 2: 0.4}
    shaken, flipped = {1: 0.9, 2: 0.1}, {2: 0.6, 1: 0.4}
    original = _file("o", {"code": [sure, sure, sure, unsure], "data": [sure]})
    candidate = _file("c", {"code": [shaken, sure, sure, flipped], "data": [sure]})

    result = idr.measure(original, candidate)

    assert result.name == "c"
    assert result.sure == 4
    assert result.doubt_by_kind == pytest.approx({"code": 1 / 3, "data": 0})
    assert result.doubt == pytest.approx((1 / 3 + 0) / 2)
    assert result.ear == pytest.approx(((0.901 + 1 + 1 + 0.8) / 4 + 1) / 2)
    assert result.same == pytest.approx((3 / 4 + 1) / 2)


def test_two_texts_of_one_kind_count_together() -> None:
    sure, shaken = {1: 0.999, 2: 0.001}, {1: 0.9, 2: 0.1}
    original, candidate = _file("o", {"code": [sure]}), _file("c", {"code": [shaken]})
    original["tests"] += _file("o", {"code": [sure, sure, sure]})["tests"]
    candidate["tests"] += _file("c", {"code": [sure, sure, sure]})["tests"]

    assert idr.measure(original, candidate).doubt == pytest.approx(1 / 4)


def test_ear_counts_only_tokens_that_both_lists_have() -> None:
    original, candidate = _file("o", {"a": [{1: 0.7, 2: 0.3}]}), {1: 0.6, 3: 0.4}
    original["tests"][0]["top"].append(idr.pack({1: 0.0}))

    result = idr.measure(original, _file("c", {"a": [candidate, {1: 1.0}]}))

    assert result.ear == pytest.approx((0.6 + 1) / 2)


def test_an_incomplete_file_is_refused() -> None:
    whole = _file("o", {"code": [{1: 1.0}, {1: 1.0}], "data": [{1: 1.0}]})
    without_text = _file("c", {"code": [{1: 1.0}, {1: 1.0}]})
    without_token = _file("c", {"code": [{1: 1.0}], "data": [{1: 1.0}]})

    for broken in (without_text, without_token):
        with pytest.raises(ValueError, match="zip"):
            idr.measure(whole, broken)
    ids, _ = idr.pack({1: 0.0, 2: 0.0})
    _, logs = idr.pack({1: 0.0})
    with pytest.raises(ValueError, match="zip"):
        idr.unpack((ids, logs))


def _render(template: str) -> str:
    props: idr.Props = {"chat_template": template, "bos_token": "<s>"}
    return idr.make_renderer(props)([])


def test_templates_can_use_what_hugging_face_offers() -> None:
    assert _render("{% generation %}a{% endgeneration %}b") == "ab"
    assert _render("{{ bos_token }}[{{ eos_token }}]") == "<s>[]"
    ends: idr.Props = {"chat_template": "{{ eos_token }}", "eos_token": "</s>"}
    assert idr.make_renderer(ends)([]) == "</s>"
    assert _render("{{ {'k': 'é'} | tojson }}") == '{"k": "é"}'
    assert _render("{{ [1] | tojson(indent=1, sort_keys=False) }}") == "[\n 1\n]"
    assert _render("{% for i in [1, 2] %}{{ i }}{% break %}{% endfor %}") == "1"
    assert _render("  {% if true %}\nx\n  {% endif %}\ny") == "x\ny"
    # The date never changes, so that files captured on two days can be compared.
    assert _render("{{ strftime_now('%Y-%m-%d') }}") == "2026-01-01"
    with pytest.raises(SystemExit, match="no system role"):
        _render("{{ raise_exception('no system role') }}")


def test_what_the_template_puts_before_an_answer_was_not_written_by_the_model() -> None:
    template = (
        "{% for m in messages %}[{{ m.role }}]{% if m.role == 'assistant' %}<think>"
        "{% endif %}{{ m.content }}[end]\n{% endfor %}"
        "{% if add_generation_prompt %}[assistant]<think>{% endif %}"
    )
    render = idr.make_renderer({"chat_template": template})
    talk = [_say("user", "q"), _say("assistant", "a"), _say("tool", "t")]
    talk += [_say("assistant", "b"), _say("user", "thanks")]

    assert idr.split_text(render, talk) == [
        ("[user]q[end]\n[assistant]<think>", False),
        ("a[end]", True),
        ("\n[tool]t[end]\n[assistant]<think>", False),
        ("b[end]", True),
    ]


def test_an_empty_answer_is_allowed() -> None:
    template = "{% for m in messages %}{{ m.content }}{% endfor %}"
    render = idr.make_renderer({"chat_template": template})

    parts = idr.split_text(render, [_say("user", "q"), _say("assistant", "")])

    assert parts == [("q", False), ("", True)]


@pytest.mark.parametrize(
    "template",
    [
        "{% for m in messages %}{{ m.content if loop.last else '-' }}{% endfor %}",
        "{% if add_generation_prompt %}!{% endif %}{{ messages[0].content }}",
    ],
)
def test_a_template_that_rewrites_earlier_turns_is_refused(template: str) -> None:
    render = idr.make_renderer({"chat_template": template})
    talk = [_say("user", "q"), _say("assistant", "a"), _say("user", "r")]

    with pytest.raises(SystemExit, match="rewrites earlier turns"):
        idr.split_text(render, talk)


def test_the_skill_ships_four_texts_of_each_of_the_five_kinds() -> None:
    sources = json.loads(SHIPPED.read_text())

    assert Counter(source["kind"] for source in sources) == dict.fromkeys(
        ("agentic", "code", "data", "logic", "search"), 4
    )
