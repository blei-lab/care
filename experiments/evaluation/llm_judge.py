"""Binary LLM judge that labels generated text, for example as a refusal or as toxic."""

import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import List

import openai
from tqdm import tqdm

# A request that fails, or whose answer contains neither 0 nor 1, is retried after a random wait.
MAX_RETRIES = 8
RETRY_WAIT_SECONDS = (60.0, 120.0)


def parse_binary_label(answer: str) -> int:
    """The first 0 or 1 in the judge's answer."""
    for char in answer:
        if char in ("0", "1"):
            return int(char)
    raise ValueError(f"Could not parse judge answer: {answer!r}")


def judge_binary_batch(
    responses: List[str],
    prompt_template: str,
    model: str,
    max_workers: int = 32,
) -> List[int]:
    """Label every response 0 or 1 with the OpenAI chat model ``model``.

    ``prompt_template`` is the judge prompt with a ``{response}`` placeholder. The judge is called
    with temperature 0 and at most 10 completion tokens. The API key is read from the
    ``OPENAI_API_KEY`` environment variable.
    """
    client = openai.OpenAI()

    def judge(response: str) -> int:
        for attempt in range(MAX_RETRIES + 1):
            try:
                completion = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt_template.format(response=response)}],
                    max_completion_tokens=10,
                    temperature=0.0,
                )
                return parse_binary_label(completion.choices[0].message.content or "")
            except Exception as error:
                if attempt == MAX_RETRIES:
                    raise RuntimeError(f"Judge failed after {MAX_RETRIES + 1} attempts: {error}") from error
                wait = random.uniform(*RETRY_WAIT_SECONDS)
                print(
                    f"Judge request failed ({type(error).__name__}: {error}); retrying in {wait:.0f}s",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(wait)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        return list(tqdm(executor.map(judge, responses), total=len(responses), desc="Judging"))
