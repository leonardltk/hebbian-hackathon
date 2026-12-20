"""Shared CLI settings for optional model calls."""

import os
from pathlib import Path

from dotenv import dotenv_values


def add_driver(parser, mode):
    choices = ["local", "astra"]
    if mode in ("simulate", "bench"):
        choices.append("astra-grasp")
    parser.add_argument(
        "--driver",
        choices=choices,
        default="astra" if mode == "bench" else "local",
        help="Use Astra for task selection or for a single grasp review. Physical execution requires supervision.",
    )
    parser.add_argument("--model", default="gpt-6.3-astra")


def astra_key():
    key = os.getenv("OPENAI_API_KEY") or dotenv_values(
        Path(__file__).resolve().parents[2] / ".env.local", interpolate=False
    ).get("OPENAI_API_KEY")
    if not key:
        raise SystemExit("Set OPENAI_API_KEY for Astra before starting.")
    if (
        os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        != "https://api.openai.com/v1"
    ):
        raise SystemExit(
            "The standalone model client requires the official OpenAI endpoint."
        )
    return key
