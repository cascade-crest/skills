# /// script
# requires-python = ">=3.10"
# dependencies = ["jinja2>=3.1"]
# ///
"""Introduced doubt rate (IDR) of quantized models, read from a running llama-server.

Save what the reference predicts, then each candidate, then compare them:

  idr.py capture --server http://127.0.0.1:8080 --out reference.json.gz
  idr.py capture --server http://127.0.0.1:8080 --like reference.json.gz --out a.json.gz
  idr.py compare reference.json.gz a.json.gz [b.json.gz ...]

Options of capture:

  --server    address of the running llama-server
  --out       file to write
  --like      the reference's file; needed for every candidate
  --per-kind  texts of each of the five kinds, 1 to 4 (default 4)
  --name      name in the table (default: the model's file name)
"""

from __future__ import annotations

import argparse
import base64
import gzip
import http.client
import json
import math
import sys
from array import array
from collections import Counter
from contextlib import closing
from datetime import datetime
from pathlib import Path
from statistics import fmean
from typing import TYPE_CHECKING, NamedTuple, Protocol, TypedDict
from urllib.parse import urlparse

from jinja2.ext import Extension, loopcontrols
from jinja2.sandbox import ImmutableSandboxedEnvironment

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

    from jinja2.nodes import Node
    from jinja2.parser import Parser

    Message = Mapping[str, object]
    Parts = list[tuple[str, bool]]  # text, and whether the assistant wrote it
    Tokens = Mapping[int, float]  # token id to log probability, best first

SURE = 0.99  # the original gave its top token at least this probability
KEPT = 0.5  # a token is damaged when it keeps less than this share of its lead
TOP = 100  # tokens saved per position
# Tokens saved where the reference is sure. A shorter list hides rivals, and the doubt
# rate of a damaged file then reads too low.
TOP_SURE = 5000
TESTS = Path(__file__).resolve().parent.parent / "assets" / "tests.json"


class Render(Protocol):
    """A chat template: messages in, text out."""

    def __call__(self, messages: Sequence[Message], ask: bool = ...) -> str:
        """Return the text, with the start of the next answer when ask is true."""
        ...


class SourceText(TypedDict):
    """One conversation from tests.json."""

    kind: str
    messages: list[Message]


class ReadText(TypedDict):
    """One conversation as the model reads it, with what the model predicted."""

    kind: str
    parts: Parts
    ids: list[int]
    scored: list[int]  # positions in ids that the assistant wrote
    top: list[tuple[str, str]]  # packed predictions, one for each scored position


class Capture(TypedDict):
    """The content of a saved file."""

    name: str
    tests: list[ReadText]


class Props(TypedDict, total=False):
    """The parts of llama-server's /props that this script uses."""

    chat_template: str
    bos_token: str
    eos_token: str
    model_path: str


class Server:
    """One keep-alive connection to llama-server."""

    def __init__(self, url: str) -> None:
        """Prepare the connection to an http:// address."""
        parts = urlparse(url)
        if parts.scheme != "http" or not parts.hostname:
            message = f"--server needs an http:// address, got {url!r}"
            raise SystemExit(message)
        self._connection = http.client.HTTPConnection(parts.hostname, parts.port)

    def close(self) -> None:
        """Close the connection."""
        self._connection.close()

    def props(self) -> Props:
        """Return the properties of the loaded model."""
        props: Props = json.loads(self._ask("GET", "/props"))
        return props

    def tokenize(self, text: str) -> list[int]:
        """Return the token ids of a text. Marks such as <|im_end|> become one token."""
        body = {"content": text, "add_special": False, "parse_special": True}
        ids: list[int] = json.loads(self._ask("POST", "/tokenize", body))["tokens"]
        return ids

    def next_tokens(self, ids: list[int], safe: int, count: int) -> Tokens:
        """Return the most likely tokens after a text.

        The server leaves the probabilities out when it picks half of an emoji. So a
        bias makes it always pick one safe token. The probabilities are read before the
        bias and do not change.

        Args:
            ids: The tokens of the text.
            safe: A token that is a whole character.
            count: How many tokens to return.
        """
        body = {
            "prompt": ids,
            "n_predict": 1,
            "n_probs": count,
            "cache_prompt": True,
            "id_slot": 0,
            "temperature": 0,
            "samplers": [],
            "logit_bias": [[safe, 1e6]],
            "post_sampling_probs": False,
        }
        reply = json.loads(self._ask("POST", "/completion", body))
        best = reply["completion_probabilities"][0]["top_logprobs"]
        best.sort(key=lambda token: -token["logprob"])
        tokens: dict[int, float] = {token["id"]: token["logprob"] for token in best}
        return tokens

    def _ask(self, method: str, path: str, body: object = None) -> bytes:
        try:
            return self._send(method, path, body)
        except ConnectionError:
            # The server closes a connection that waits too long. Open a new one.
            self._connection.close()
            return self._send(method, path, body)

    def _send(self, method: str, path: str, body: object) -> bytes:
        data = None if body is None else json.dumps(body)
        # Upper and lower case mean the same in the name of a header.
        headers = {"Content-Type": "application/json"}  # pragma: no mutate
        self._connection.request(method, path, data, headers)
        reply = self._connection.getresponse()
        content = reply.read()
        if reply.status != http.HTTPStatus.OK:
            message = f"{path} answered {reply.status}: {content!r}"
            raise SystemExit(message)
        return content


class _Generation(Extension):
    """Hugging Face marks answers with {% generation %}. Print what is inside."""

    tags = {"generation"}  # ruff: ignore[mutable-class-default]

    def parse(self, parser: Parser) -> list[Node]:
        next(parser.stream)
        return parser.parse_statements(("name:endgeneration",), drop_needle=True)


def make_renderer(props: Props) -> Render:
    """Return the model's own chat template as a function.

    Args:
        props: The properties of the model, with its template and its special tokens.

    Returns:
        A function of the messages, and of whether to ask for the next answer.
    """

    def fail(message: str) -> None:
        raise SystemExit(message)

    def to_json(value: object, indent: int | None = None, **_: object) -> str:
        # None works like False here.
        return json.dumps(value, ensure_ascii=False, indent=indent)  # pragma: no mutate

    env = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols, _Generation]
    )
    env.filters["tojson"] = to_json
    # Some templates print today's date. A fixed one gives the same text every day.
    functions = {
        "raise_exception": fail,
        "strftime_now": datetime(2026, 1, 1).strftime,
    }
    template = env.from_string(props["chat_template"], functions)
    special = {name: props.get(name) or "" for name in ("bos_token", "eos_token")}

    def render(messages: Sequence[Message], ask: bool = False) -> str:
        text: str = template.render(
            messages=messages, add_generation_prompt=ask, **special
        )
        return text

    return render


def split_text(render: Render, messages: Sequence[Message]) -> Parts:
    """Cut a conversation into the parts that the assistant wrote and the parts between.

    Args:
        render: The model's chat template.
        messages: The conversation.

    Returns:
        Pairs of a text and whether the assistant wrote it. Text after the last answer
        is left out.

    Raises:
        SystemExit: The template changes earlier turns when the conversation grows.
    """
    parts: Parts = []
    full, position = render(messages), 0
    for i, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        before, asked = render(messages[:i]), render(messages[:i], ask=True)
        after = render(messages[: i + 1])
        if not (asked.startswith(before) and full.startswith(after)):
            # The wording is free.
            error = "The chat template rewrites earlier turns."  # pragma: no mutate
            raise SystemExit(error)
        start = len(before)
        while asked[start : start + 1] == after[start : start + 1] != "":
            start += 1
        # The model does not write the line break after its end mark.
        end = len(after.rstrip())
        parts += [(full[position:start], False), (full[start:end], True)]
        position = end
    return parts


def is_damaged(original: Tokens, quantized: Tokens) -> bool:
    """Tell whether another token closed more than half of the top token's lead.

    A token that is not in the original's list counts as likely as the last one in it.
    That makes the lead over it look smaller, so damage is never overstated.

    Args:
        original: The original's most likely tokens.
        quantized: The quantized model's most likely tokens at the same position.
    """
    top, last = next(iter(original)), min(original.values())
    if top not in quantized:
        return True
    return any(
        quantized[top] - now < KEPT * (original[top] - original.get(rival, last))
        for rival, now in quantized.items()
        if rival != top
    )


def pack(tokens: Tokens) -> tuple[str, str]:
    """Return token ids and log probabilities as two short texts."""
    # Token ids are never negative, so "I" would do the same.
    ids = array("i", tokens)  # pragma: no mutate
    logs = array("f", tokens.values())
    return base64.b64encode(ids).decode(), base64.b64encode(logs).decode()


def unpack(packed: tuple[str, str]) -> Tokens:
    """Return the tokens that pack made short."""
    # As in pack, "I" would do the same.
    ids = array("i")  # pragma: no mutate
    logs = array("f")
    ids.frombytes(base64.b64decode(packed[0]))
    logs.frombytes(base64.b64decode(packed[1]))
    return dict(zip(ids, logs, strict=True))


def _is_sure(tokens: Tokens) -> bool:
    # No saved number gives exactly 0.99, so > would do the same.
    return math.exp(next(iter(tokens.values()))) >= SURE  # pragma: no mutate


def _load(path: str) -> Capture:
    with gzip.open(path) as file:
        capture: Capture = json.load(file)
    return capture


def _choose_texts(render: Render, per_kind: int) -> list[tuple[str, Parts]]:
    sources: list[SourceText] = json.loads(TESTS.read_text())
    count: Counter[str] = Counter()
    chosen: list[tuple[str, Parts]] = []
    for source in sources:
        kind = source["kind"]
        count[kind] += 1
        if count[kind] <= per_kind:
            chosen.append((kind, split_text(render, source["messages"])))
    return chosen


def _tokenize(server: Server, parts: Parts) -> tuple[list[int], list[int]]:
    ids: list[int] = []
    scored: list[int] = []
    for part, written in parts:
        new = server.tokenize(part)
        if written:
            scored += range(len(ids), len(ids) + len(new))
        ids += new
    return ids, scored


def _capture(args: argparse.Namespace) -> None:
    reference = _load(args.like)["tests"] if args.like else []
    texts: list[ReadText] = []
    with closing(Server(args.server)) as server:
        props = server.props()
        sources = [(text["kind"], text["parts"]) for text in reference]
        sources = sources or _choose_texts(make_renderer(props), args.per_kind)
        safe = server.tokenize("a")[0]
        for kind, parts in sources:
            ids, scored = _tokenize(server, parts)
            if reference and ids != reference[len(texts)]["ids"]:
                # The wording is free.
                message = "It has other tokens than the reference."  # pragma: no mutate
                raise SystemExit(message)
            top = [
                _read(server, ids[:position], safe, is_reference=not reference)
                for position in scored
            ]
            texts.append(
                ReadText(kind=kind, parts=parts, ids=ids, scored=scored, top=top)
            )
            # Progress for the person who waits.
            print(len(texts), "of", len(sources), file=sys.stderr)  # pragma: no mutate
    name = args.name or Path(props["model_path"]).name
    with gzip.open(args.out, "wt") as file:
        json.dump(Capture(name=name, tests=texts), file)


def _read(
    server: Server, ids: list[int], safe: int, *, is_reference: bool
) -> tuple[str, str]:
    tokens = server.next_tokens(ids, safe, TOP_SURE if is_reference else TOP)
    if not _is_sure(tokens):
        tokens = dict(list(tokens.items())[:TOP])
    return pack(tokens)


class _Position(NamedTuple):
    sure: bool
    damaged: bool
    overlap: float
    same: bool


class Result(NamedTuple):
    """What one candidate scored against the reference. Rates are shares from 0 to 1."""

    name: str
    sure: int
    doubt: float
    ear: float
    same: float
    doubt_by_kind: dict[str, float]


def _judge(original: Tokens, quantized: Tokens) -> _Position:
    sure = _is_sure(original)
    both = original.keys() & quantized.keys()
    return _Position(
        sure=sure,
        damaged=sure and is_damaged(original, quantized),
        overlap=sum(math.exp(min(original[t], quantized[t])) for t in both),
        same=next(iter(original)) == next(iter(quantized)),
    )


def measure(reference: Capture, candidate: Capture) -> Result:
    """Compare a candidate with the reference.

    Args:
        reference: What the reference predicted.
        candidate: What the candidate predicted on the same texts.

    Returns:
        The doubt rate, the average EAR and the share of equal top tokens. Each is the
        mean over the kinds of text.

    Raises:
        SystemExit: The candidate did not read the reference's texts.
    """
    kinds: dict[str, list[_Position]] = {}
    for a, b in zip(reference["tests"], candidate["tests"], strict=True):
        if a["ids"] != b["ids"]:
            message = f"{candidate['name']} was not captured with --like the reference."
            raise SystemExit(message)
        kinds.setdefault(a["kind"], []).extend(
            _judge(unpack(p), unpack(q))
            for p, q in zip(a["top"], b["top"], strict=True)
        )

    def mean(share: Callable[[Iterable[_Position]], float]) -> float:
        return fmean(share(positions) for positions in kinds.values())

    def doubt(positions: Iterable[_Position]) -> float:
        return fmean(x.damaged for x in positions if x.sure)

    return Result(
        name=candidate["name"],
        sure=sum(x.sure for positions in kinds.values() for x in positions),
        doubt=mean(doubt),
        ear=mean(lambda positions: fmean(x.overlap for x in positions)),
        same=mean(lambda positions: fmean(x.same for x in positions)),
        doubt_by_kind={kind: doubt(positions) for kind, positions in kinds.items()},
    )


def _compare(args: argparse.Namespace) -> None:
    reference = _load(args.reference)
    results = [measure(reference, _load(path)) for path in args.candidates]
    results.sort(key=lambda result: result.doubt)
    kinds = results[0].doubt_by_kind
    print(f"Reference: {reference['name']}, {results[0].sure} sure tokens\n")
    heads = ["File", "Doubt rate", "Average EAR", "Same top token"]
    print("| " + " | ".join([*heads, *(f"Doubt: {kind}" for kind in kinds)]) + " |")
    print("| --- |" + " ---: |" * (len(heads) - 1 + len(kinds)))
    for result in results:
        rates = [result.doubt, result.ear, result.same, *result.doubt_by_kind.values()]
        print(f"| {result.name} | " + " | ".join(f"{x:.2%}" for x in rates) + " |")


def main(arguments: Sequence[str] | None = None) -> None:
    """Run one command.

    Args:
        arguments: The words after the script's name. Default: those of this process.
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(required=True)
    capture = commands.add_parser("capture")
    capture.add_argument("--server", required=True)
    capture.add_argument("--out", required=True)
    capture.add_argument("--like")
    capture.add_argument("--per-kind", type=int, default=4, choices=range(1, 5))
    capture.add_argument("--name")
    capture.set_defaults(run=_capture)
    compare = commands.add_parser("compare")
    compare.add_argument("reference")
    compare.add_argument("candidates", nargs="+")
    compare.set_defaults(run=_compare)
    args = parser.parse_args(arguments)
    args.run(args)


if __name__ == "__main__":
    main()
