# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""lm_eval's ``gguf`` backend pointed at Unsloth Studio instead of a bare llama-server: it sends
the run's bearer key, tokenizes through ``/v1/tokenize``, and pins neutral sampling so scoring
doesn't inherit the chat recommendations."""

import logging
import threading
import time

import requests
from requests.exceptions import RequestException

from lm_eval.api.registry import register_model
from lm_eval.models.gguf import GGUFLM

logger = logging.getLogger(__name__)

STUDIO_GGUF_MODEL = "unsloth-studio-gguf"

_VISION_REFUSAL = (
    "This task scores answer choices, which llama-server can't do while a vision or audio projector "
    "is loaded. Turn on Disable vision in the model's settings and reload it, or pick a generation task."
)


def _task_sampling(gen_kwargs: dict) -> dict:
    """The sampling a task's own generation_kwargs ask for; empty for a greedy task."""
    temperature = gen_kwargs.get("temperature")
    if gen_kwargs.get("do_sample") is False or not (gen_kwargs.get("do_sample") or temperature):
        return {}
    out = {k: gen_kwargs[k] for k in ("top_p", "top_k", "min_p") if gen_kwargs.get(k) is not None}
    out["temperature"] = 1.0 if temperature is None else float(temperature)
    return out


@register_model(STUDIO_GGUF_MODEL)
class StudioGGUFLM(GGUFLM):
    def __init__(
        self,
        api_key = None,
        has_projector = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._has_projector = has_projector
        self._request = threading.local()
        self.tokenize_url = self.server_url + "/v1/tokenize"
        self._session = requests.Session()
        # These authenticated calls go back to Studio, even when downloads use a proxy.
        self._session.trust_env = False
        if api_key:
            self._session.headers["Authorization"] = f"Bearer {api_key}"

    def loglikelihood(
        self,
        requests,
        disable_tqdm: bool = False,
    ):
        # With a projector, llama-server rejects the token-id prompts that scoring sends.
        if requests and self._has_projector:
            from core.benchmark.orchestrator import EvalRefused
            raise EvalRefused(_VISION_REFUSAL)
        return super().loglikelihood(requests, disable_tqdm = disable_tqdm)

    def _generate_one(self, args):
        # The pinned harness drops a task's sampling and always sends temperature 0.
        self._request.sampling = _task_sampling(args[1])
        try:
            return super()._generate_one(args)
        finally:
            self._request.sampling = {}

    def _post_with_retries(
        self,
        url,
        payload,
        retries = 3,
        delay = 5,
    ):
        if url == self.completions_url:
            # Omitted values inherit per-model chat recommendations; penalties sway greedy
            # decoding and teacher-forced scoring too.
            payload = {
                "presence_penalty": 0.0,
                "frequency_penalty": 0.0,
                "repeat_penalty": 1.0,
                "top_p": 1.0,
                "top_k": 0,
                "min_p": 0.0,
                **payload,
                **getattr(self._request, "sampling", {}),
            }
        from core.benchmark.orchestrator import worker_cancelled

        for _ in range(retries):
            if worker_cancelled():
                raise RuntimeError("The benchmark was stopped.")
            try:
                response = self._session.post(url, json = payload, timeout = self.timeout)
                response.raise_for_status()
                return response.json()
            except RequestException as e:
                logger.error("RequestException: %s", e)
                time.sleep(delay)
        raise RuntimeError(f"Failed to get a valid response after {retries} retries.")

    def _detect_total_slots(self):
        try:
            params = {"model": self.model} if self.model is not None else None
            response = self._session.get(f"{self.server_url}/props", params = params, timeout = 10)
            response.raise_for_status()
            total_slots = response.json().get("total_slots")
            if isinstance(total_slots, int) and total_slots > 0:
                return total_slots
        except (RequestException, ValueError) as e:
            logger.debug("Could not query /props for slot count: %s", e)
        return None
